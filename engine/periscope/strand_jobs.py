"""What the engine does with strands: build, apply (live or merged into the weights), re-fit, try, read PDFs.

Training can take hours, so it is announced (`plan_training`), stopped without losing what was learned, and
picked up again after a crash (`unfinished`, `resume`; the runs are kept under `<data>/training`)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid

import numpy as np

from . import strands as st
from .big import memory
from .gguf_io import total_memory


def _stores(E):
    if not hasattr(E, "_strands"):
        E._strands = st.StrandStore(E.data_dir / "strands")
        E._sources = st.SourceStore(E.data_dir / "sources")
    return E._strands, E._sources


# ---------------------------------------------------------------------------------------------------- settings


def reader_settings(E, patch: dict | None = None) -> dict:
    """The vision model PDFs are read with (any OpenAI-compatible server) and extra capture folders.

    The reader is Periscope's reader, settings.json "reader", the same one the Workshop's Helpers panel sets (POST
    /reader): it is read and written by packs.jobs.reader_settings, so the key rules are the same (shown masked, a
    masked key sent back keeps the stored one, another server forgets the stored key and key variable unless new
    ones are sent; "api_key_env" names an environment variable holding the key). Until someone saves one, the
    default (Ollama's gemma3:4b) is shown but not written: saving only capture folders leaves it unsaved.

    The reader's fields must be text (or null) and "capture_folders" a list of folder paths (or null): ValueError
    naming the field otherwise, checked before anything is saved and never quoting the value."""
    from .packs import jobs as PJ
    patch = patch or {}
    fields = {k: patch[k] for k in ("base_url", "model", "api_key", "api_key_env") if k in patch}
    bad = [k for k, v in fields.items() if v is not None and not isinstance(v, str)]
    if bad:
        raise ValueError(f'"{bad[0]}" must be text')
    folders = patch.get("capture_folders")
    if folders is not None and not (isinstance(folders, list) and all(isinstance(p, str) for p in folders)):
        raise ValueError('"capture_folders" must be a list of folder paths, such as ["/Users/me/captures"]')
    if fields:
        PJ.reader_settings(E, fields)
    s = E._settings()
    s.setdefault("capture_folders", [])
    if folders is not None:
        s["capture_folders"] = [p for p in folders if p.strip()]
        E._save_settings(s)
    view = PJ.reader_view(s)
    shown = {k: view[k] for k in ("base_url", "model", "api_key", "api_key_env", "saved")}
    return {"reader": shown, "capture_folders": s["capture_folders"],
            "scanned": [str(p) for p in st.capture_folders(s["capture_folders"])]}


def _reader(E) -> dict:
    """The saved reader to read PDFs with ({} when none was saved), its key filled in from its key variable
    (api_key_env) when no key is stored: in memory only, for this read."""
    r = E._settings().get("reader")
    r = dict(r) if isinstance(r, dict) else {}
    if r and not r.get("api_key") and r.get("api_key_env"):
        r["api_key"] = os.environ.get(str(r["api_key_env"]), "")
    return r


# ---------------------------------------------------------------------------------------------------- evidence


def captures(E) -> list[dict]:
    return st.list_captures(E._settings().get("capture_folders", []))


def import_capture(E, text: str, name: str) -> dict:
    """Store a capture sent straight to the engine (instead of dropped into a capture folder)."""
    inbox = E.data_dir / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in (name or "capture"))[:80] or "capture"
    p = inbox / f"{safe}.jsonl"
    p.write_text(text, encoding="utf-8")
    eps = st.read_capture(p)
    if not eps:
        p.unlink(missing_ok=True)
        raise RuntimeError("That isn't a Periscope capture: no periscope.trace/1 episodes in it.")
    s = E._settings()
    if str(inbox) not in s.get("capture_folders", []):
        s.setdefault("capture_folders", []).append(str(inbox))
        E._save_settings(s)
    return {"path": str(p), "episodes": len(eps)}


def gather(E, capture_paths: list[str], source_ids: list[str], include_unrated: bool) -> tuple[list[dict], dict]:
    _, sources = _stores(E)
    examples, eps_all = [], []
    for p in capture_paths or []:
        eps = st.read_capture(p)
        eps_all += eps
        examples += st.examples_from_episodes(eps, include_unrated)
    for sid in source_ids or []:
        examples += st.examples_from_source(sources.items(sid))
    ev = {"examples": len(examples), "episodes": len(eps_all),
          "accepted": sum(1 for e in eps_all if e.get("verdict") == "accepted"),
          "corrected": sum(1 for e in eps_all if e.get("verdict") in ("corrected", "rejected")),
          "pairs": sum(1 for x in examples if x.get("pair")),
          "docs": sum(1 for x in examples if x.get("origin") == "doc"),
          "qa": sum(1 for x in examples if x.get("origin") == "qa")}
    return examples, ev


# ---------------------------------------------------------------------------------------------------- build / refit


OPTIONS = ("rank", "alpha", "steps", "lr", "beta", "layers", "max_len", "probe", "targets", "batch", "rounds", "warmup",
           "final_lr", "hold_out", "eval_every", "patience", "fresh", "preset", "until", "enough", "own", "check")


def _runs(E) -> st.Runs:
    return st.Runs(E.data_dir / "training")


def _split(E, examples: list[dict], cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """(examples to train on, held-out ones, the settings with everything filled in) for the open model."""
    m, tok, arch = E.require(), E.tok, E.gf.arch()
    big, max_len = getattr(m, "big", False), st.fitting(m, cfg.get("max_len") or 384)
    share = cfg.get("hold_out")
    train, held = st.hold_out(examples, float(st.defaults(m, 1)["hold_out"] if share is None else share), asked=share is not None)
    items = st.encode_all(tok, arch, train, max_len)
    sizes = [st.example_size(it) for it in items]
    full = st.settings(m, sizes, cfg, st.longest(items), train)
    full.update(max_len=max_len, probe=int(cfg.get("probe") or 6), check=int(8 if cfg.get("check") is None else cfg["check"]))
    full["eval_every"] = full["eval_every"] if held else 0          # (the loss of the steps tells the rest)
    full["tokens_per_step"] = round(sum(sizes) / max(1, len(sizes)) * full["batch"]) + full["own"] * OWN_TOKENS
    full["longest"] = st.longest(items)
    names = st.likely_targets(m, full["targets"], full["layers"])
    full["way_back"] = st.way_back(m, names)
    full["at_once"] = st.tokens_at_once(m, longest=full["longest"], targets=names) if big else full["longest"]
    full["answer"] = min(st.SAID, max((len(it["ids"]) - it["start"] for it, ex in zip(items, train) if ex["kind"] == "chat"), default=0) + 8)
    return train, held, full


OWN_TOKENS = 32             # tokens of an everyday question with the beginning of the model's own answer


def _parts_of_it(E, c: dict, train: list, held: list) -> dict[str, tuple[float, float]]:
    """(low, high) seconds for what is done before the training, for the training (all of its steps) and for the check after it."""
    m, L = E.model, E.model.L
    each = c["tokens_per_step"] / (c["batch"] + c["own"])                               # tokens of a text
    passes = max(1, math.ceil(c["tokens_per_step"] / c["at_once"])) if getattr(m, "big", False) else 1
    add = lambda *xs: tuple(map(sum, zip(*xs)))                                                                     # noqa: E731
    times = lambda k, x: (k * x[0], k * x[1])                                                                       # noqa: E731

    def ask(n, tokens, words):
        """n questions of so many tokens read, and so many words of the answers written, side by side."""
        return add(E._seconds(n * tokens, n), times(words, E._seconds(n, n))) if n and words else (0.0, 0.0)
    n, asked = min(8, len(train)), min(8, len(train)) + min(8, len(held)) if c["check"] else 0
    before = add(ask(st.OWN if c["own"] else 0, 25, st.OWN_WORDS), E._seconds(n * each, n, L), E._seconds(n * each, n))
    looks = 1 + c["steps"] // c["eval_every"] if c["eval_every"] else 0
    steps = add(times(c["steps"] * passes, E._seconds(c["tokens_per_step"] / passes, (c["batch"] + c["own"]) / passes, c["way_back"])),
                times(looks, E._seconds(2 * st.LOOK * each, 2 * st.LOOK)))
    after = add(E._seconds(asked * each, asked), ask(asked, each / 2, c["answer"])) if asked else (0.0, 0.0)
    return {"before": before, "training": steps, "after": after}


def plan_training(E, examples: list[dict], cfg: dict | None = None) -> dict:
    """What training on these examples comes to on this computer, before it starts: {"examples", "held_out", "tokens" (of all the
    examples), "steps" (at most, if "until" is "learned"), "batch", "until", "tokens_per_step", "seconds": [low, high], "measured",
    "memory": {"pass", "model", "adapter", "needs", "has"} in bytes, "fits", "text", "warnings": [sentences], "settings"}.

    The low end of the time is that of a set that is learned soon, the high end that of all the steps there may be."""
    train, held, c = _split(E, examples, cfg or {})
    m, big, n, b = E.model, getattr(E.model, "big", False), len(train), c["batch"]
    parts = _parts_of_it(E, c, train, held)
    soon = soonest(c, n) / max(1, c["steps"])
    sec = [parts["before"][0] + soon * parts["training"][0] + parts["after"][0], sum(p[1] for p in parts.values())]
    mem = _memory(E, c)
    fits = mem["needs"] <= mem["has"]
    warn = []
    if n < 8:
        warn.append(f"With {n} example{'s' if n > 1 else ''} it may only learn the sentences by heart. Ask the same things in other words "
                    "too: ten or more examples work much better.")
    if all(ex["kind"] == "doc" for ex in train):
        warn.append("From documents alone it learns their wording. " + st.WORDING)
    if n > c["steps"] * b:
        warn.append(f"There are more examples than it gets to see: {c['steps']} steps of {b} are {c['steps'] * b:,} of {n:,}. Allow more steps "
                    "to use them all.")
    if sec[1] > 8 * 3600:
        warn.append(f"This can take {_time(sec[1])}. It can be stopped at any time and gone on with later; “quick”, or fewer examples, take less.")
    cut = sum(1 for ex in train if _too_long(E, ex, c["max_len"])) if n <= 2000 else 0
    if cut:
        warn.append(f"{cut} example{'s are' if cut > 1 else ' is'} longer than {c['max_len']} tokens and will be shortened (the setting “max_len”).")
    if not fits:
        warn.append(f"This may not fit in this computer's memory: about {_gb(mem['needs'])} are needed and {_gb(mem['has'])} are free for it. "
                    "It then goes on more slowly, with less at once; shorter examples or a smaller file of the model help.")
    what = f"{'At most ' if c['enough'] else ''}{c['steps']} steps of {b} example{'s' if b > 1 else ''} ({n} to learn from" \
           + (f", {len(held)} held out to check on" if held else "") + ")"
    text = f"{what}: {_between(*map(_time, sec))}, " + ("from the speed measured on this computer." if E.speed else "an estimate.") \
        + (" It ends by itself when it has learned them." if c["enough"] else "")
    return {"steps": c["steps"], "batch": b, "until": "learned" if c["enough"] else "steps", "examples": n, "held_out": len(held),
            "tokens": round((c["tokens_per_step"] - c["own"] * OWN_TOKENS) / b * n), "tokens_per_step": c["tokens_per_step"],
            "seconds": [round(x, 1) for x in sec], "parts": {k: [round(x, 1) for x in v] for k, v in parts.items()},
            "measured": bool(E.speed), "memory": mem, "fits": fits, "text": text, "warnings": warn,
            "settings": {k: c[k] for k in OPTIONS if k in c}}


SOON = 0.3                  # of the steps there may be, a small set of facts takes this part


def soonest(c: dict, n: int) -> float:
    """The steps that `n` examples take if they are learned soon (c: `strands.settings`). Not before all were seen twice: that they
    are known shows in a whole round of them."""
    return min(c["steps"], max(SOON * c["steps"], 2 * n / c["batch"])) if c["enough"] else c["steps"]


def _too_long(E, ex: dict, max_len: int) -> bool:
    enc = st.encode_example(E.tok, E.gf.arch(), ex, 1 << 20)
    return bool(enc) and len(enc[0]) > max_len


def _memory(E, c: dict) -> dict:
    """Bytes a step takes: {"pass": what is kept of its texts on the way back, "model": the weights in memory meanwhile, "adapter":
    what is learned, with what the optimizer keeps of it, "needs": all of it, "has": what there is for it}."""
    m, big = E.model, getattr(E.model, "big", False)
    names = st.likely_targets(m, c["targets"], c["layers"])
    adapter = 4.0 * 4 * int(c["rank"]) * sum(sum(m.W[n].shape) for n in names)
    once = min(c["tokens_per_step"], max(c["at_once"], c["longest"]))
    if big:
        used = m.pass_bytes(round(once), c["way_back"])
        # The weights give way to the pass: all but a quarter of what may be kept (big/memory.py).
        model = min(m.store.sizes["streamed"], max(0.25 * m.store.budget, m.store.budget + memory.PASS - used))
        has = m.store.budget + memory.PASS
    else:                               # (the examples go one by one; one matrix at a time is expanded: qwen35.py, int8_mm)
        used = 4.0 * (c["longest"] * (20 * m.D * c["way_back"] + 3 * len(E.tok.tokens)) + max(math.prod(m.W[n].shape) for n in names))
        model = float((E.model_info or {}).get("mem_need") or (E.model_info or {}).get("size") or 0)
        has = max(memory.usable(total_memory(), m.device), model)
    needs = used + model + adapter
    return {k: round(v) for k, v in (("pass", used), ("model", model), ("adapter", adapter), ("needs", needs), ("has", has))}


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"


def _time(s: float) -> str:
    return f"{s:.0f} seconds" if s < 90 else f"{s / 60:.0f} minutes" if s < 5400 else f"{s / 3600:.1f} hours"


def _between(low: str, high: str) -> str:
    if low == high:
        return f"about {high}"
    n, unit = low.split(" ")
    return f"{n} to {high}" if high.endswith(unit) else f"{low} to {high}"


@contextlib.contextmanager
def _awake():
    """Keep a Mac from falling asleep by itself while it trains. (Closing the lid still does it: the run then goes on when
    the lid opens.)"""
    p = None
    if sys.platform == "darwin":
        with contextlib.suppress(OSError):
            p = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        if p is not None:
            p.terminate()


def _fit(E, job, examples: list[dict], cfg: dict, about: dict | None = None) -> dict:
    """Analysis with hooks, then training, then asking what it was taught, on the loaded model: {"lws": the live LoRA weights,
    "curve", "analysis", "steer", "report" (strands.train's and .judge's), "settings" (every one, not only those asked for),
    "run"}. The caller saves the strand and then calls `_finished`. `about`: what `resume` needs to start this again."""
    m, tok, arch = E.require(), E.tok, E.gf.arch()
    train, held, c = _split(E, examples, cfg)
    fixed = ("steps", "batch", "warmup", "eval_every")
    sig = st.model_signature(m, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
    text = hashlib.sha256(json.dumps(examples, sort_keys=True, default=str).encode()).hexdigest()
    asked = {k: v for k, v in cfg.items() if v is not None and k != "fresh"}
    run = _runs(E).open({"model": sig.get("fingerprint") or sig, "edits": sig.get("edits_digest"), "examples": text, "cfg": asked},
                        {"model": E.model_name, "path": (E.model_info or {}).get("path"), "examples": len(examples), **(about or {})},
                        bool(cfg.get("fresh")))
    # The settings that were worked out (from the memory free then) stay what they were when a run goes on.
    c = {**c, **run.once("settings.json", lambda: {k: c[k] for k in fixed})}
    once = run.once
    parts = _parts_of_it(E, c, train, held)
    likely = {k: sum(v) / 2 for k, v in parts.items()}
    if c["enough"]:
        likely["training"] *= (1 + SOON) / 2
    tail = max(0.0, (getattr(job, "expect", None) or 0) - sum(likely.values()))        # what the caller does afterwards
    after = tail + likely["after"]
    chats = [x for x in train if x["kind"] == "chat"] or train

    def say(msg, p, done=0.0):
        """`done`: how much of what comes before the training is behind it."""
        st._say(job, msg, p, (1 - done) * likely["before"] + likely["training"] + after)
    note = lambda s: setattr(job, "msg", s)                                                                         # noqa: E731
    E.strand_live = None
    with E.gpu, _awake(), st.Room(m, note) as room:
        st.detach(m)
        try:
            def ask():
                say("asking the model a few everyday questions, so that it keeps its own answers", 0.02)
                return st.own_answers(m, tok, arch, st.own_questions(train, always=True), st.OWN_WORDS, job, room=room)
            own = once("own.json", ask) if c["own"] else []

            def probe():
                if c["layers"] == "all":
                    return dict.fromkeys(st.candidate_targets(m, c["targets"]), 1.0)
                say("analysing where the accepted behaviour lives (gradient probe)", 0.1, 0.5)
                return st.saliency(m, tok, arch, chats, max_len=c["max_len"], n=c["probe"], what=c["targets"], job=job,
                                   log=note, room=room)
            sal = once("saliency.json", probe)
            targets = st.pick_targets(sal, m, c["layers"])

            def record():
                say("recording which parts carry the accepted answers", 0.2, 0.9)
                got = st.contrast(m, tok, arch, chats, max_len=c["max_len"], job=job, room=room)
                return {**got, "steer": got["steer"].tolist() if got["steer"] is not None else None}
            con = once("contrast.json", record)
            say(f"training on {len(targets)} projections", 0.3, 1.0)
            report: dict = {}
            lws, curve = st.train(m, tok, arch, train, targets, r=int(c["rank"]), alpha=float(c["alpha"]),
                                  steps=int(c["steps"]), lr=float(c["lr"]), beta=float(c["beta"]), max_len=c["max_len"],
                                  job=job, log=note, batch=c["batch"], warmup=c["warmup"], final_lr=c["final_lr"], held=held,
                                  eval_every=c["eval_every"], patience=c["patience"], enough=c["enough"], own=own, own_batch=c["own"],
                                  run=run, report=report, after=after, pace=likely["training"] / max(1, c["steps"]), room=room)
            if c["check"] and not report["stopped"]:
                st._say(job, "asking it what it was taught", 0.96, after)
                st.judge(report, st.examine(m, tok, arch, train, held, c["max_len"], c["check"], job, room=room))
        except BaseException:
            st.detach(m)                              # a half-trained delta must not answer the next question
            raise
    labels = (E.labels or {}).get("components", {}) if E.labels else {}
    comps = [{**x, "label": (labels.get(x["id"]) or {}).get("label"), "cat": (labels.get(x["id"]) or {}).get("cat")}
             for x in con["components"]]
    analysis = {"saliency": sal, "targets": targets, "components": comps, "steer_norm": con.get("steer_norm"),
                "pairs": con.get("pairs", 0)}
    steer = con.get("steer")
    return {"lws": lws, "curve": curve, "analysis": analysis, "report": report, "run": run,
            "steer": None if steer is None else np.asarray(steer, np.float32),
            "settings": {k: c[k] for k in OPTIONS if k in c}}


def _finished(fit: dict) -> None:
    """The strand is saved, so its run isn't needed any more; unless it was stopped, and can still go on."""
    if not fit["report"]["stopped"]:
        fit["run"].remove()


def unfinished(E) -> list[dict]:
    """Training runs that were interrupted or stopped, newest first: {"id", "name", "kind", "model", "step", "steps",
    "updated", "here": whether it belongs to the open model}."""
    here = (E.model_info or {}).get("path") if E.model is not None else None
    return [{**{k: a.get(k) for k in ("id", "name", "kind", "model", "path", "step", "steps", "examples", "updated")},
             "here": bool(here and a.get("path") == here)} for a in _runs(E).list()]


def resume(E, rid: str) -> dict:
    """Go on with a run from `unfinished` (a job)."""
    a = next((a for a in _runs(E).list() if a["id"] == rid), None)
    if a is None:
        raise RuntimeError("That training run isn't there any more.")
    if a["kind"] == "strand":
        return build(E, a["body"])
    if a["kind"] == "refit":
        return refit(E, a["strand"], a["body"])
    raise RuntimeError(f"Compile {a.get('name')} again with the same settings: it goes on from step {a['step']}.")


def _in_turn(E, kind: str, work) -> dict:
    """`work(job)` as a job that takes turns with the pack jobs on a big model: a strand that started while a compile is
    tested would take the place of the one the questions are for."""
    from .engine import wait_for
    from .packs.jobs import model_lock
    m = E.model

    def alone(job):
        if not getattr(m, "big", False):
            return work(job)
        lock = model_lock(E)
        wait_for(lock, job, "Waiting for another training to finish")
        try:
            if E.model is not m:
                raise RuntimeError("Another model was opened before this could start. Open the first one again and start it anew.")
            return work(job)
        finally:
            lock.release()
    return E.run_job(kind, alone)


def _new_fit(sig: dict, fit: dict, how: str) -> dict:
    one = next(iter(fit["lws"].values()))
    return {"signature": sig, "targets": fit["analysis"]["targets"], "rank": one.r, "alpha": one.alpha, "curve": fit["curve"],
            "created": time.time(), "how": how, "settings": fit["settings"], "training": fit["report"]}


def plan(E, body: dict) -> dict:
    """What `build` with the same body would do, without doing it: `plan_training`'s answer."""
    E.require()
    examples, ev = gather(E, body.get("captures") or [], body.get("sources") or [], bool(body.get("include_unrated")))
    if not examples:
        raise RuntimeError(NOTHING)
    return {**plan_training(E, examples, {k: body[k] for k in OPTIONS if k in body}), "evidence": ev}


NOTHING = "Pick at least one capture with accepted answers, or a document set."


def _done(name: str, fit: dict, well: str) -> str:
    """What a finished job says: `well` if it was asked and knew, else what came out."""
    r = fit["report"]
    return f"{well} It remembers {r['remembers']}." if r["learned"] and r["checked"] else f"{name}: {r['text']}"


def build(E, body: dict) -> dict:
    E.require()
    strands, _ = _stores(E)
    name = (body.get("name") or "").strip() or f"strand {time.strftime('%Y-%m-%d %H:%M')}"
    examples, ev = gather(E, body.get("captures") or [], body.get("sources") or [], bool(body.get("include_unrated")))
    if not examples:
        raise RuntimeError(NOTHING)
    cfg = {k: body[k] for k in OPTIONS if k in body}
    fresh = {"fresh": bool(cfg.pop("fresh", False))}

    def work(job):
        sid = uuid.uuid4().hex[:10]
        sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
        key = st.sig_key(sig)
        fit = _fit(E, job, examples, {**cfg, **fresh}, {"kind": "strand", "name": name, "body": {**body, "fresh": False}})
        analysis, steer = fit["analysis"], fit["steer"]
        if fit["run"] is not None:                            # stopped and gone on with, it is still the same strand
            sid = fit["run"].once("strand.json", lambda: sid)
        s = {"id": sid, "name": name, "created": time.time(), "evidence": ev,
             "sources": {"captures": body.get("captures") or [], "documents": body.get("sources") or []},
             "config": cfg, "analysis": {"model": key, **analysis}, "fits": {key: _new_fit(sig, fit, "trained")},
             "note": body.get("note") or ""}
        strands.write_examples(sid, examples)
        strands.save_delta(sid, key, fit["lws"])
        if steer is not None:
            strands.save_steer(sid, key, steer)
        strands.save(s)
        _finished(fit)
        E.strand_live = {"id": sid, "key": key, "k": 1.0}
        job.msg = _done(name, fit, f"{name}: learned from {ev['examples']} examples, live on {E.model_name}.")
        return st.StrandStore.summary(s)
    return _in_turn(E, "strand", work)


def _where(E, cfg: dict, asked: dict) -> tuple[dict, str]:
    """The settings of a strand from another model, for this one, and what to say about it: matrices asked for by name when it was
    first built may not exist here (every kind of model has its own)."""
    if not cfg.get("targets") or asked.get("targets"):
        return cfg, ""
    try:
        st.candidate_targets(E.model, cfg["targets"])
        return cfg, ""
    except RuntimeError:
        was = cfg["targets"] if isinstance(cfg["targets"], str) else ", ".join(cfg["targets"])
        return {k: v for k, v in cfg.items() if k != "targets"}, \
            f" It was made for {was[:120]}, which this model doesn't have, so here it sits in what each layer writes with."


def refit(E, sid: str, body: dict) -> dict:
    """Fit the strand on the loaded model from the evidence it keeps (for a model of another shape or family)."""
    E.require()
    strands, _ = _stores(E)
    s = strands.get(sid)
    examples = strands.examples(sid)
    if not examples:
        raise RuntimeError("This strand keeps no evidence to re-fit from.")
    asked = {k: body[k] for k in OPTIONS if k in body}
    cfg, moved = _where(E, {**s.get("config", {}), **asked}, asked)
    fresh = {"fresh": bool(cfg.pop("fresh", False))}

    def work(job):
        sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
        key = st.fit_key(s.get("fits") or {}, sig)
        fit = _fit(E, job, examples, {**cfg, **fresh},
                   {"kind": "refit", "name": s["name"], "strand": sid, "body": {**body, "fresh": False}})
        analysis, steer = fit["analysis"], fit["steer"]
        s2 = strands.get(sid)
        s2.setdefault("fits", {})[key] = {**_new_fit(sig, fit, "re-fitted"), "analysis": analysis}
        strands.save_delta(sid, key, fit["lws"])
        if steer is not None:
            strands.save_steer(sid, key, steer)
        strands.save(s2)
        _finished(fit)
        E.strand_live = {"id": sid, "key": key, "k": 1.0}
        job.msg = _done(s2["name"], fit, f"{s2['name']} re-fitted on {E.model_name} and live.") + moved
        return st.StrandStore.summary(s2)
    return _in_turn(E, "strand-refit", work)


# ---------------------------------------------------------------------------------------------------- apply


def fit_for(E, s: dict) -> tuple[str | None, str]:
    """The fit of a strand that applies to the loaded model as it is: its own, or one from a same-shape model."""
    sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
    key = st.sig_key(sig)
    fits = s.get("fits", {})
    if key in fits and st.compatible(fits[key]["signature"], sig, fits[key]["targets"]):
        return key, "fitted on this model"
    for k, f in fits.items():
        if st.compatible(f["signature"], sig, f["targets"]):
            return k, f"same shape as {f['signature']['name']}, applied as it is"
    made = ", ".join(dict.fromkeys(str(f["signature"].get("name")) for f in fits.values())) or "another model"
    return None, f"needs re-fitting: it was learned on {made}, and what is learned fits only the weights it was learned on"


def apply(E, sid: str, mode: str, k: float = 1.0) -> dict:
    m = E.require()
    strands, _ = _stores(E)
    s = strands.get(sid)
    if mode == "off":
        with E.gpu:
            st.detach(m)
        E.strand_live = None
        return status(E)
    key, why = fit_for(E, s)
    if key is None:
        return {**status(E), "needs_refit": True, "why": why}
    fit = s["fits"][key]
    deltas = strands.load_delta(sid, key)
    if mode == "live":
        if _merged(E, sid):
            raise RuntimeError(f"{s['name']} is merged into the weights, so it is on already: live as well, it would count "
                               "twice. Undo its edits in Weights first.")
        with E.gpu:
            st.detach(m)
            lws = st.attach(m, fit["targets"], int(fit["rank"]), float(fit["alpha"]), deltas)
            for lw in lws.values():
                lw.k = float(k)
        E.strand_live = {"id": sid, "key": key, "k": float(k)}
        return {**status(E), "why": why}
    if mode == "merge":
        # Deposit it: each projection's delta becomes a Periscope weight edit, so the Weights screen shows it, saving
        # keeps it, and Export writes it into a new GGUF (and Ollama model).
        before, was = E.project["edits"], getattr(E, "strand_live", None)
        with E.gpu:
            st.detach(m)
        E.strand_live = None
        E.project["edits"] = [e for e in before if not (e.get("op") == "strand" and e.get("strand") == sid)]
        for t in fit["targets"]:
            E.project["edits"].append({"tensor": t, "op": "strand", "strand": sid, "key": key, "k": float(k),
                                       "rank": int(fit["rank"]), "alpha": float(fit["alpha"]), "name": s["name"],
                                       "id": uuid.uuid4().hex[:6], "created": time.time()})
        try:
            E.reapply_edits(set(fit["targets"]))
        except Exception as e:
            # Merged, a big model's matrices are held in memory whole, and that can be too much. Nothing was changed then:
            # an edit left in the project would keep the model from opening the next time.
            E.project["edits"] = before
            if was:
                apply(E, was["id"], "live", was["k"])
            if not getattr(m, "big", False):
                raise
            raise RuntimeError(f"{e} The strand does the same while it is live, and Export saves it as an adapter without "
                               "merging it.") from e
        E.save_project()
        return {**status(E), "merged": fit["targets"], "why": why}
    raise RuntimeError(f"Unknown mode {mode}")


def delta_array(E, e: dict) -> np.ndarray:
    """A merged strand edit's weight change (used when the engine rebuilds an edited tensor)."""
    strands, _ = _stores(E)
    A, B = strands.load_delta(e["strand"], e["key"])[e["tensor"]]
    return (B @ A) * (float(e["alpha"]) / int(e["rank"])) * float(e.get("k", 1.0))


def status(E) -> dict:
    live = getattr(E, "strand_live", None)
    if live and E.model is not None and not st.live(E.model):
        live = None
    merged = sorted({(e["strand"], e.get("name")) for e in (E.project or {}).get("edits", []) if e.get("op") == "strand"})
    return {"live": live, "merged": [{"id": i, "name": n} for i, n in merged]}


# ---------------------------------------------------------------------------------------------------- try it


def start_try(E, sid: str, prompt: str, max_new: int = 120, k: float = 1.0) -> dict:
    """`try_strand` in the background: with a big model, two answers can take minutes."""
    E.require()
    return E.run_job("try", lambda job: try_strand(E, sid, prompt, max_new, k, job), 2 * E._expect("trace", tokens=max_new))


def _merged(E, sid: str) -> bool:
    return any(e.get("op") == "strand" and e.get("strand") == sid for e in E.project["edits"])


def try_strand(E, sid: str, prompt: str, max_new: int = 120, k: float = 1.0, job=None) -> dict:
    """The same question with the strand off and on, side by side."""
    m, tok = E.require(), E.tok
    if _merged(E, sid):
        raise RuntimeError("This strand is merged into the weights, so there is no model without it to compare with. Undo its "
                           "edits in Weights first.")
    strands, _ = _stores(E)
    s = strands.get(sid)
    key, why = fit_for(E, s)
    if key is None:
        raise RuntimeError(f"{s['name']} {why}.")
    fit = s["fits"][key]
    ids = tok.encode(tok.chat_prompt(prompt))
    prior = st.live(m)
    with E.gpu:
        try:
            st.detach(m)
            if job is not None:
                job.msg = "Writing the answer without the strand"
            base = E.write(ids, max_new, job, 0.0, 0.5)
            lws = st.attach(m, fit["targets"], int(fit["rank"]), float(fit["alpha"]), strands.load_delta(sid, key))
            for lw in lws.values():
                lw.k = float(k)
            if job is not None:
                job.msg = "Writing it with the strand"
            tuned = E.write(ids, max_new, job, 0.5, 0.5)
        finally:                         # put back whatever was live before, also when this was stopped or failed
            st.detach(m)
            for n, W in prior.items():
                m.W[n] = W
    return {"prompt": prompt, "without": tok.decode(base), "with": tok.decode(tuned), "why": why,
            "changed": sum(1 for a, b in zip(base, tuned) if a != b) + abs(len(base) - len(tuned)), "n": max(len(base), len(tuned))}


# ---------------------------------------------------------------------------------------------------- PDFs


def read_pdfs(E, body: dict) -> dict:
    _, sources = _stores(E)
    paths = [p for p in body.get("paths") or [] if p]
    if not paths:
        raise RuntimeError("Pick one or more PDFs.")
    reader = _reader(E) if body.get("use_reader", True) else None
    if reader and not reader.get("model"):
        reader = None
    name = (body.get("name") or "").strip() or ", ".join(p.rsplit("/", 1)[-1] for p in paths)[:80]

    def work(job):
        items = st.read_pdfs(paths, reader, use_vision=bool(body.get("use_vision", True)),
                             qa_per_page=int(body.get("qa_per_page", 3)), job=job, log=lambda s: setattr(job, "msg", s))
        if not items:
            raise RuntimeError("No text came out of those PDFs (scanned pages need a vision model set in Reader).")
        meta = sources.save(name, items, paths)
        job.msg = f"{meta['pages']} pages ({meta['vision']} read with vision), {meta['qa']} questions"
        return meta
    return E.run_job("pdf", work)
