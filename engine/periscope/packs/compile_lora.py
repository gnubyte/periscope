"""Compile a knowledge pack into the loaded model, prove it helped, and make it permanent.

    from periscope.packs import compile_lora
    result = compile_lora.compile_pack(engine, pack)          # trains a strand on the pack, leaves it live
    with compile_lora.local_server(engine) as url:            # the engine's own OpenAI-style endpoint
        card = compile_lora.score_compiled(pack, url, engine.model_name)
    if card["verdict"]["promote"]:
        compile_lora.promote(engine, pack, "qwen3.5-godot")   # merged into the weights, exported, in Ollama

The compiled form is a strand (see periscope/strands.py): a small LoRA delta on the projections the pack's accepted
answers pull on, trained with the base weights frozen. One strand per pack (its id is kept in pack.json under
"strand_id"), with one fit per model, so the Strands screen can run it live, merge it, export it or re-fit it on
another model. A copy of the delta and its config go under the pack's compiled/<fingerprint>/lora/, so the pack
itself records what was compiled where and how it scored.

What it trains on: confirmed behaviours (an accepted answer to its conversation; with a rejected answer, a preference
pair) and confirmed facts, turned into questions and statements from the pack's usage corpus (augment.py), or from
the fact itself when there is no corpus. Facts are the weaker part: fine-tuning on facts a model doesn't know can
raise hallucination, so the scorecard — not the loss curve — decides whether a compile is kept.

Any model Periscope opens can be taught. All but the three families that are held in memory whole are read piece by piece from
their file (periscope/big, periscope/graph), where every pass over the model may cost a read of all of it, so each one is
shared: training takes several examples per step, and `local_server` answers all the questions of a scorecard side by side.
`plan_compile` says beforehand how long it will take, a compile that was interrupted goes on where it was when it is started
again, and `promote` writes an adapter of a few dozen MB instead of a second copy of the model, or that copy if asked.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import socket
import threading
import time
import uuid
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from . import evaluate
from .pack import Pack, now_iso

# A compile is kept only if, against the same tests:
PROMOTE_MARGIN = 0.05        # closed-book accuracy rises by at least this much with the strand on,
RETRIEVAL_TOLERANCE = 0.02   # it doesn't make answers with the pack's facts in front of them worse by more than this,
LOCALITY_TOLERANCE = 0.05    # and answers that must not change (locality, regression) drop by no more than this.
QA_FAMILIES = {"question", "chat_turn", "reverse", "qa"}
DOC_FAMILIES = {"statement", "paraphrase"}


# ---------------------------------------------------------------------------------------------------- examples


def examples_from_pack(pack: Pack) -> tuple[list[dict], dict]:
    """Training examples (in strands.py's example shape) from a pack's confirmed behaviours and facts, and counts.
    A behaviour something newer replaced ("superseded_by") is left out, so the old answer isn't trained alongside
    its replacement (counts["behaviours_superseded"] says how many)."""
    examples: list[dict] = []
    counts = {"behaviours": 0, "pairs": 0, "fact_questions": 0, "fact_statements": 0, "facts_without_usage": 0}
    current = pack.active_behaviours()
    counts["behaviours_superseded"] = len(pack.behaviours()) - len(current)
    for b in current:
        turns = [tuple(t) for t in b.get("turns") or [] if isinstance(t, (list, tuple)) and len(t) == 2]
        if not turns or not (b.get("accepted") or "").strip():
            continue
        ex = {"kind": "chat", "system": b.get("system"), "turns": turns, "target": b["accepted"],
              "weight": float(b.get("weight") or 1.0), "source": f"behaviour {b.get('id')}", "origin": "behaviour"}
        if (b.get("rejected") or "").strip():
            ex["pair"] = {"system": b.get("system"), "turns": turns, "rejected": b["rejected"]}
            counts["pairs"] += 1
        examples.append(ex)
        counts["behaviours"] += 1
    # Facts held out as controls (tests_build) never go into training: they measure what generalised.
    from .tests_build import pack_controls
    controls = pack_controls(pack)
    counts["controls_held_out"] = len(controls)
    facts = {f["id"]: f for f in pack.facts() if f["id"] not in controls}
    covered = set()
    for item in pack.usage():
        fid = item.get("fact_id")
        if fid not in facts:
            continue
        family, text, answer = item.get("family"), (item.get("text") or "").strip(), (item.get("answer") or "").strip()
        if not text:
            continue
        if family in QA_FAMILIES and answer:
            examples.append({"kind": "chat", "system": None, "turns": [("user", text)], "target": answer, "weight": 1.0,
                             "source": f"fact {fid}", "origin": "fact"})
            counts["fact_questions"] += 1
        elif family == "cloze" and answer:
            examples.append({"kind": "chat", "system": None, "turns": [("user", f"Fill in the blank: {text}")],
                             "target": answer, "weight": 0.8, "source": f"fact {fid}", "origin": "fact"})
            counts["fact_questions"] += 1
        elif family in DOC_FAMILIES or not answer:
            examples.append({"kind": "doc", "text": text, "weight": 0.7, "source": f"fact {fid}", "origin": "fact"})
            counts["fact_statements"] += 1
        else:
            continue
        covered.add(fid)
    for fid, f in facts.items():
        if fid in covered:
            continue
        counts["facts_without_usage"] += 1
        examples.append({"kind": "doc", "text": f["statement"], "weight": 0.7, "source": f"fact {fid}", "origin": "fact"})
        if (f.get("subject") or "").strip():
            examples.append({"kind": "chat", "system": None, "turns": [("user", f"What should I know about {f['subject']}?")],
                             "target": f["statement"], "weight": 1.0, "source": f"fact {fid}", "origin": "fact"})
    return examples, counts


# ---------------------------------------------------------------------------------------------------- compile


def _strands(E):
    from ..strand_jobs import _stores
    return _stores(E)[0]


def _job_like(job):
    return job if job is not None else SimpleNamespace(msg="", progress=0.0)


def _settings(E, cfg: dict | None, examples: list[dict]) -> dict:
    """What a pack asks for beyond strands.defaults. The steps of a model read from its file follow from the examples, the batch and
    the memory there is (strands.settings)."""
    cfg = dict(cfg or {})
    if not getattr(E.model, "big", False):
        cfg.setdefault("steps", max(60, min(600, 2 * len(examples))))
    return cfg


def plan_compile(E, pack: Pack, cfg: dict | None = None) -> dict:
    """What compiling this pack comes to on the open model before it starts: strand_jobs.plan_training's {"steps",
    "batch", "examples", "held_out", "seconds": [low, high] (None: minutes), "text", "measured"}."""
    from ..strand_jobs import plan_training
    E.require()
    examples, _ = examples_from_pack(pack)
    if not examples:
        raise RuntimeError(f"Nothing to compile in “{pack.name}”: confirm some facts or add behaviours first.")
    return plan_training(E, examples, _settings(E, cfg, examples))


def compile_pack(E, pack: Pack, cfg: dict | None = None, job=None, log=None) -> dict:
    """Train the pack into the loaded model as a strand (left live), record it in the pack, and return its config.

    `cfg`: rank (8), alpha (16), steps (2 per example, 60-600), lr (3e-4), beta (0.1, the DPO weight on pairs),
    layers ("auto": the projections the gradient probe ranks highest), max_len (384), probe (6), targets ("output"; or
    "mixer", more matrices of each layer). Models read from their file have defaults of their own (strands.defaults), and "fresh":
    true to start over where an interrupted compile would go on.

    "training" in the result says what came of it: loss before and after, on held-out examples too, whether it
    "learned" anything, and "text". If the job was stopped, what was learned so far is kept as the strand (live), and
    the stop is passed on to the caller."""
    from .. import strands as st
    from ..strand_jobs import _finished, _fit, _new_fit
    log = log or (lambda s: None)
    E.require()
    examples, counts = examples_from_pack(pack)
    if not examples:
        raise RuntimeError(f"Nothing to compile in “{pack.name}”: confirm some facts or add behaviours first.")
    cfg = _settings(E, cfg, examples)
    job = _job_like(job)
    store = _strands(E)
    sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
    log(f"compiling {pack.name} v{pack.version} ({len(examples)} examples) into {E.model_name}")
    if getattr(E.model, "big", False):
        log(plan_compile(E, pack, cfg)["text"])
    fit = _fit(E, job, examples, cfg, {"kind": "pack", "name": pack.name, "pack": str(pack.path)})
    cfg.pop("fresh", None)
    lws, curve, analysis, steer, trained = (fit[k] for k in ("lws", "curve", "analysis", "steer", "report"))
    log(trained["text"])
    sid = pack.meta.get("strand_id")
    try:
        s = store.get(sid) if sid else None
    except Exception:  # noqa: BLE001 — the strand was deleted: make a new one
        s = None
    if s is None:
        sid = uuid.uuid4().hex[:10]
        s = {"id": sid, "name": f"pack: {pack.name}", "created": time.time(), "fits": {}, "config": {},
             "sources": {"pack": pack.id, "pack_path": str(pack.path)}, "note": f"Compiled from the knowledge pack {pack.name}."}
    one, key = lws[next(iter(lws))], st.fit_key(s.get("fits") or {}, sig)
    s["evidence"] = {"examples": len(examples), **counts, "pack_version": pack.version}
    s["config"] = cfg
    s["analysis"] = {"model": key, **analysis}
    s.setdefault("fits", {})[key] = {**_new_fit(sig, fit, "compiled from pack"), "pack_version": pack.version}
    store.write_examples(sid, examples)
    store.save_delta(sid, key, lws)
    if steer is not None:
        store.save_steer(sid, key, steer)
    store.save(s)
    _finished(fit)
    E.strand_live = {"id": sid, "key": key, "k": 1.0}
    if pack.meta.get("strand_id") != sid:
        pack.set_meta(by="periscope", strand_id=sid)
    fp_id = (sig.get("fingerprint") or {}).get("id") if isinstance(sig.get("fingerprint"), dict) else sig.get("fingerprint")
    fp_id = fp_id or key
    out = pack.compiled_dir(str(fp_id), "lora")
    src = store.dir(sid) / "deltas" / f"{key}.npz"
    if src.exists():
        shutil.copyfile(src, out / "delta.npz")
    config = {"compiler": "lora", "pack_id": pack.id, "pack_version": pack.version, "model": E.model_name,
              "model_path": (E.model_info or {}).get("path"), "fingerprint": fp_id, "strand_id": sid, "fit_key": key,
              "targets": analysis["targets"], "rank": one.r, "alpha": one.alpha, "cfg": cfg, "counts": counts,
              "examples": len(examples), "loss": {"first": curve[0] if curve else None, "last": curve[-1] if curve else None},
              "settings": fit["settings"], "training": trained, "created": now_iso()}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log(f"compiled: {len(analysis['targets'])} projections, loss {config['loss']['first']} → {config['loss']['last']}")
    if trained["stopped"]:
        log("Stopped. What it learned so far is kept as a strand and is live; compile again to go on from there.")
        st._check(job)                                     # the scoring that would follow is stopped too
    return {**config, "path": str(out)}


# ---------------------------------------------------------------------------------------------------- score


def _merge_cards(base: dict, comp: dict) -> dict:
    """One card with four conditions: closed and retrieval from the base model, compiled and compiled+retrieval from
    the model with the strand on."""
    rename = {"closed": "compiled", "retrieval": "compiled+retrieval"}
    card = {k: v for k, v in base.items() if k not in ("conditions", "by_family", "items")}
    card["conditions"] = dict(base.get("conditions") or {})
    card["by_family"] = dict(base.get("by_family") or {})
    card["items"] = list(base.get("items") or [])
    for cond, summary in (comp.get("conditions") or {}).items():
        card["conditions"][rename.get(cond.split("+thinking")[0], cond) + ("+thinking" if "+thinking" in cond else "")] = summary
    for cond, fam in (comp.get("by_family") or {}).items():
        card["by_family"][rename.get(cond.split("+thinking")[0], cond) + ("+thinking" if "+thinking" in cond else "")] = fam
    for item in comp.get("items") or []:
        c = item.get("condition", "")
        card["items"].append({**item, "condition": rename.get(c, c)})
    return card


def _acc(card: dict, cond: str):
    c = (card.get("conditions") or {}).get(cond) or {}
    return c.get("accuracy")


def _fam(card: dict, cond: str, family: str):
    v = ((card.get("by_family") or {}).get(cond) or {}).get(family)
    if isinstance(v, dict):
        return v.get("accuracy")
    return v


def verdict(card: dict, margin: float = PROMOTE_MARGIN) -> dict:
    """Whether a compile is worth keeping, and why, from a merged card (see score_compiled)."""
    closed, comp = _acc(card, "closed"), _acc(card, "compiled")
    ret, comp_ret = _acc(card, "retrieval"), _acc(card, "compiled+retrieval")
    reasons, ok = [], True
    if closed is None or comp is None:
        return {"promote": False, "reasons": ["the scorecard has no closed-book results to compare"]}
    gain = comp - closed
    if gain >= margin:
        reasons.append(f"closed-book accuracy {closed:.0%} → {comp:.0%} with it")
    else:
        ok = False
        reasons.append(f"closed-book accuracy moved only {closed:.0%} → {comp:.0%} (needs +{margin:.0%})")
    if ret is not None and comp_ret is not None:
        if comp_ret < ret - RETRIEVAL_TOLERANCE:
            ok = False
            reasons.append(f"with the facts in front of it, it got worse: {ret:.0%} → {comp_ret:.0%}")
        else:
            reasons.append(f"with the facts in front of it: {ret:.0%} → {comp_ret:.0%}")
    for family in ("locality", "regression"):
        a, b = _fam(card, "closed", family), _fam(card, "compiled", family)
        if a is not None and b is not None:
            if b < a - LOCALITY_TOLERANCE:
                ok = False
                reasons.append(f"answers that must not change got worse ({family}: {a:.0%} → {b:.0%})")
            else:
                reasons.append(f"{family} held ({a:.0%} → {b:.0%})")
    return {"promote": ok, "gain": round(gain, 4), "reasons": reasons}


def score_compiled(pack: Pack, url: str, model_name: str, fingerprint: str | None = None, judge=None,
                   limit: int | None = None, parallel: int | None = None, save: bool = True, log=None) -> dict:
    """Test the base model and the model with its live strand against the pack (through an OpenAI-style endpoint on
    the engine — see local_server), merge the two cards and add a verdict. Saved into the pack (and next to the
    compiled delta) when `save`. `parallel`: questions in flight at once (default: 2, or as many as `local_server` of a
    big model answers side by side)."""
    beside = _BESIDE.get(url)
    parallel = parallel or (2 if beside is None else beside.most)
    more = {} if beside is None else {"timeout": 7 * 86400.0}          # its answers come when they come
    if beside is not None:                                             # both models, closed-book and with the facts
        beside.total += 4 * len(evaluate._select_probes(pack, None, limit, lambda s: None)[3])
    base_t = evaluate.Target(base_url=url, model=model_name, **more)
    comp_t = evaluate.Target(base_url=url, model=model_name + "@compiled", **more)

    def ask(target, **kw):
        try:
            return evaluate.score(pack, target, conditions=("closed", "retrieval"), judge=judge, limit=limit, parallel=parallel,
                                  save=False, fingerprint=fingerprint, log=log, **kw)
        finally:
            if beside is not None:
                beside.stop_if_asked()               # a stop, not the questions it left unanswered
    base = ask(base_t)
    comp = ask(comp_t, base_card=base)
    card = _merge_cards(base, comp)
    card["kind"] = "compile"
    card["verdict"] = verdict(card)
    if save:
        card["id"] = pack.save_scorecard(card)
        for c in pack.compiled():
            cfg_path = Path(c["path"]) / "config.json"
            if c["compiler"] == "lora" and cfg_path.exists():
                cfg = json.loads(cfg_path.read_text())
                if cfg.get("model") == model_name and cfg.get("pack_version") == pack.version:
                    (Path(c["path"]) / "scorecard.json").write_text(json.dumps(card, indent=1))
    return card


# ---------------------------------------------------------------------------------------------------- promote


def promote(E, pack: Pack, out_name: str, register: bool = True, form: str | None = None) -> dict:
    """Make the pack a permanent part of the model. The original model file is never changed.

    `form` "full" (the default for the families held in memory): merge its strand into the weights (as Periscope edits) and
    export a new GGUF, registered with Ollama unless `register=False`. "adapter" (the default for every other model, whose
    copy can be 170 GB): write the strand as a llama.cpp LoRA adapter with a README and a start script; "command" in the
    result serves the base model with it. Nothing is merged and nothing registered."""
    from ..strand_jobs import apply
    sid = pack.meta.get("strand_id")
    if not sid:
        raise RuntimeError(f"“{pack.name}” hasn't been compiled into a model yet.")
    big = getattr(E.require(), "big", False)
    form = form or ("adapter" if big else "full")
    if form == "adapter":
        from ..big import adapter
        try:
            out = adapter.export_strand(E, sid, name=out_name)
        except adapter.AdapterError as e:
            raise RuntimeError(f"{e} Compile the pack on this model first.") from None
        pack.touch("periscope", f"promoted into the adapter {out_name} for {E.model_name}")
        return {"merged": None, **out}
    if big and not E.project["edits"]:                 # written straight from the file: nothing of it has to be held in memory
        from ..big import adapter
        from ..gguf_io import ollama_create
        try:
            out = adapter.export_strand(E, sid, name=out_name, form="full")
        except adapter.AdapterError as e:
            raise RuntimeError(f"{e} Compile the pack on this model first.") from None
        if register:
            info = E.model_info or {}
            ollama_create(out_name, out["path"], info.get("renderer"), info.get("parser"), info.get("parameters") or "",
                          info.get("template"), info.get("system"))
            out["ollama"] = out_name
        pack.touch("periscope", f"promoted into {out_name} ({E.model_name})")
        return {"merged": out["tensors"], **out}
    res = apply(E, sid, "merge")
    if res.get("needs_refit"):
        raise RuntimeError(f"The pack's strand doesn't fit {E.model_name}: compile it on this model first.")
    exported = E.export(out_name, register=register, **({"form": "full"} if big else {}))
    pack.touch("periscope", f"promoted into {out_name} ({E.model_name})")
    return {"merged": res.get("merged"), **exported}


# ---------------------------------------------------------------------------------------------------- the engine's own endpoint


class SideBySide:
    """Answers the questions put to a big model all at once: every pass over the model gives each of them its next word, and
    new ones join as others finish. Twenty questions then take about as many passes as the longest answer has words, where
    one after the other they would take twenty times that."""

    def __init__(self, E, job=None):
        from .. import strands as st
        m = E.require()
        self.E, self.job, self.st = E, job, st
        # What the layers remember of a text, for a prompt with its facts and an answer (about 1000 tokens). It comes out of
        # what the weights may keep, a quarter of it at most.
        each = m.text_bytes(1000) if hasattr(m, "text_bytes") else \
            4.0 * sum(1000 * m.D if m.is_attn(l) else h * d * d for l in range(m.L) for h, d in [m.mixer_shape(l)])
        self.most = max(1, min(32, int(m.store.budget / 4 // each)))
        self.loan = m.store.lend(each * self.most)
        self.waiting: list[SimpleNamespace] = []
        self.wake, self.over, self.words, self.done = threading.Condition(), False, 0, 0
        # For the time left: how many questions there will be (whoever asks them says so), the passes made and their time,
        # and the words of the answers that ended.
        self.total, self.passes, self.spent, self.ended = 0, 0, 0.0, 0
        threading.Thread(target=self._work, daemon=True).start()

    def stop_if_asked(self):
        self.st._check(self.job)

    def ask(self, ids: list[int], most: int, temperature: float, compiled: bool) -> Future:
        """The answer's tokens, when they are there."""
        q = SimpleNamespace(ids=ids, most=most, temperature=temperature, compiled=compiled, out=[], state=None,
                            answer=Future())
        with self.wake:
            self.waiting.append(q)
            self.wake.notify()
        return q.answer

    def close(self):
        with self.wake:
            self.over = True
            self.wake.notify()
        self.loan.back()

    def _work(self):
        busy: list[SimpleNamespace] = []
        while True:
            with self.wake:
                while not (self.waiting or busy or self.over):
                    self.wake.wait()
                if self.over:
                    break
            if not busy:
                time.sleep(0.2)                               # the others of a scorecard arrive within moments
            with self.wake:
                kind = (busy or self.waiting)[0].compiled
                new = [q for q in self.waiting if q.compiled == kind][: self.most - len(busy)]
                self.waiting = [q for q in self.waiting if q not in new]
            busy += new
            try:
                self.stop_if_asked()
                busy = self._pass(busy, kind)
            except Exception as e:  # noqa: BLE001 - every question gets to hear of it
                with self.wake:
                    busy, self.waiting = busy + self.waiting, []
                for q in busy:
                    q.answer.set_exception(RuntimeError(f"{e.__class__.__name__}: {e}"))
                busy = []
        for q in busy + self.waiting:
            q.answer.set_exception(RuntimeError("Periscope stopped answering."))

    def _pass(self, busy, compiled) -> list:
        """One word more for each; those that aren't done yet."""
        import torch
        from ..openai_api import stop_ids
        t0, m, stop = time.monotonic(), self.E.model, stop_ids(self.E.gf.arch(), self.E.tok)
        for q in busy:
            q.state = q.state or m.new_state()
        with self.E.gpu:
            lws = self.st.live(m)
            before = {n: lw.on for n, lw in lws.items()}
            try:
                for lw in lws.values():
                    lw.on = compiled
                got = m.forward_many([q.ids if not q.out else q.out[-1:] for q in busy], [q.state for q in busy])
            finally:
                for n, lw in lws.items():
                    lw.on = before[n]
        left = []
        for q, (lg, _) in zip(busy, got):
            t = int(lg.argmax() if q.temperature <= 0 else
                    torch.multinomial((lg.float() / q.temperature).softmax(-1), 1))
            if t not in stop:
                q.out.append(t)
                self.words += 1
            if t in stop or len(q.out) >= q.most:
                self.done, self.ended = self.done + 1, self.ended + len(q.out)
                q.state = None
                q.answer.set_result(q.out)
            else:
                left.append(q)
        self.passes, self.spent = self.passes + 1, self.spent + time.monotonic() - t0
        if self.job is not None and hasattr(self.job, "msg"):
            asked = f"asking {len(busy)} question{'s' if len(busy) > 1 else ''} side by side · {self.done} "
            if self.total:
                self.st._say(self.job, f"{asked}of {self.total} answered", getattr(self.job, "progress", 0.0),
                             self._left(busy))
            else:
                self.job.msg = f"{asked}answered, {self.words} words so far"
        return left

    def _left(self, busy) -> float:
        """Seconds until every question is answered, at the pace of the passes so far. How long an answer gets: as long as
        those that ended (as if one of 60 words had ended before); one that is longer already gets a quarter more."""
        usual = min(max(q.most for q in busy), (self.ended + 60) / (self.done + 1))
        to_go = [max(usual - len(q.out), len(q.out) / 4, 1) for q in busy if q.state is not None]
        others = max(0, self.total - self.done - len(to_go))
        side = max(1, min(self.most, others + len(to_go)))
        return self.spent / self.passes * max([(sum(to_go) + others * usual) / side, *to_go])


_BESIDE: dict[str, SideBySide] = {}            # by the URL local_server gave out


def _chat_side_by_side(E, beside: SideBySide):
    """openai_api's POST /v1/chat/completions, answered by `beside`."""
    from fastapi.responses import JSONResponse
    from .. import openai_api, strands as st

    async def chat(req):
        body = await req.json()
        wanted = str(body.get("model") or E.model_name)
        compiled = wanted.endswith(openai_api.COMPILED_SUFFIX)
        if compiled and not st.live(E.model):
            return openai_api._err(404, f"No strand is live on {E.model_name}, so there is no {wanted}.")
        system, turns = openai_api.dialog(body.get("messages") or [])
        try:
            ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), system, turns))
        except ValueError as e:                                # the model's own chat template refuses this conversation
            return openai_api._err(400, str(e))
        most, room = max(1, min(int(body.get("max_tokens") or 256), 4096)), getattr(E.model, "n_ctx", None)
        if room and len(ids) >= room:                          # (asked with the others it would spoil the pass for all of them)
            return openai_api._err(400, f"This conversation is {len(ids):,} tokens long, and {E.model_name} can read at most {room:,} here.")
        most = min(most, room - len(ids)) if room else most
        try:
            out = await asyncio.wrap_future(beside.ask(ids, most, float(body.get("temperature") or 0.0), compiled))
        except RuntimeError as e:
            return openai_api._err(500, str(e), "server_error")
        text = openai_api.reply_text(E.gf.arch(), E.tok, out)
        return JSONResponse({
            "id": "chatcmpl-periscope-" + uuid.uuid4().hex[:8], "object": "chat.completion", "created": int(time.time()),
            "model": wanted, "choices": [{"index": 0, "message": {"role": "assistant", "content": text.strip()},
                                          "finish_reason": "length" if len(out) >= most else "stop"}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)}})
    return chat


@contextlib.contextmanager
def local_server(E, port: int = 0, job=None):
    """Serve the engine's OpenAI-style endpoint (periscope/openai_api.py) on 127.0.0.1 in a background thread, for
    scoring from the command line; yields its base URL (".../v1"). A big model answers what it is asked at the same time
    side by side (SideBySide). `job`: whose stop ends the answering, and which is told how far it is."""
    import uvicorn
    from fastapi import FastAPI
    from .. import openai_api
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    app, url, beside = FastAPI(), f"http://127.0.0.1:{port}/v1", None
    if getattr(E.model, "big", False):
        beside = _BESIDE[url] = SideBySide(E, job)
        # (the first route that fits answers)
        app.router.add_route("/v1/chat/completions", _chat_side_by_side(E, beside), methods=["POST"])
    app.include_router(openai_api.router)
    openai_api.bind(lambda: E)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    try:
        yield url
    finally:
        if beside is not None:
            _BESIDE.pop(url).close()
        server.should_exit = True
        t.join(timeout=10)
