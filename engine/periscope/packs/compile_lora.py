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
"""
from __future__ import annotations

import contextlib
import json
import shutil
import socket
import threading
import time
import uuid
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


def compile_pack(E, pack: Pack, cfg: dict | None = None, job=None, log=None) -> dict:
    """Train the pack into the loaded model as a strand (left live), record it in the pack, and return its config.

    `cfg`: rank (8), alpha (16), steps (2 per example, 60-600), lr (3e-4), beta (0.1, the DPO weight on pairs),
    layers ("auto": the projections the gradient probe ranks highest), max_len (384), probe (6)."""
    from .. import strands as st
    from ..strand_jobs import _fit
    log = log or (lambda s: None)
    E.require()
    examples, counts = examples_from_pack(pack)
    if not examples:
        raise RuntimeError(f"Nothing to compile in “{pack.name}”: confirm some facts or add behaviours first.")
    cfg = dict(cfg or {})
    cfg.setdefault("steps", max(60, min(600, 2 * len(examples))))
    job = _job_like(job)
    store = _strands(E)
    sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
    key = st.sig_key(sig)
    log(f"compiling {pack.name} v{pack.version} ({len(examples)} examples) into {E.model_name}")
    lws, curve, analysis, steer = _fit(E, job, examples, cfg, None)
    sid = pack.meta.get("strand_id")
    try:
        s = store.get(sid) if sid else None
    except Exception:  # noqa: BLE001 — the strand was deleted: make a new one
        s = None
    if s is None:
        sid = uuid.uuid4().hex[:10]
        s = {"id": sid, "name": f"pack: {pack.name}", "created": time.time(), "fits": {}, "config": {},
             "sources": {"pack": pack.id, "pack_path": str(pack.path)}, "note": f"Compiled from the knowledge pack {pack.name}."}
    one = lws[next(iter(lws))]
    s["evidence"] = {"examples": len(examples), **counts, "pack_version": pack.version}
    s["config"] = cfg
    s["analysis"] = {"model": key, **analysis}
    s.setdefault("fits", {})[key] = {"signature": sig, "targets": analysis["targets"], "rank": one.r, "alpha": one.alpha,
                                     "curve": curve, "created": time.time(), "how": "compiled from pack",
                                     "pack_version": pack.version}
    store.write_examples(sid, examples)
    store.save_delta(sid, key, lws)
    if steer is not None:
        store.save_steer(sid, key, steer)
    store.save(s)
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
              "created": now_iso()}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log(f"compiled: {len(analysis['targets'])} projections, loss {config['loss']['first']} → {config['loss']['last']}")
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
                   limit: int | None = None, parallel: int = 2, save: bool = True, log=None) -> dict:
    """Test the base model and the model with its live strand against the pack (through an OpenAI-style endpoint on
    the engine — see local_server), merge the two cards and add a verdict. Saved into the pack (and next to the
    compiled delta) when `save`."""
    base_t = evaluate.Target(base_url=url, model=model_name)
    comp_t = evaluate.Target(base_url=url, model=model_name + "@compiled")
    base = evaluate.score(pack, base_t, conditions=("closed", "retrieval"), judge=judge, limit=limit, parallel=parallel,
                          save=False, fingerprint=fingerprint, log=log)
    comp = evaluate.score(pack, comp_t, conditions=("closed", "retrieval"), judge=judge, limit=limit, parallel=parallel,
                          save=False, fingerprint=fingerprint, base_card=base, log=log)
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


def promote(E, pack: Pack, out_name: str, register: bool = True) -> dict:
    """Make the pack a permanent part of the model: merge its strand into the weights (as Periscope edits) and export
    a new GGUF (registered with Ollama unless `register=False`). The original model file is never changed."""
    from ..strand_jobs import apply
    sid = pack.meta.get("strand_id")
    if not sid:
        raise RuntimeError(f"“{pack.name}” hasn't been compiled into a model yet.")
    res = apply(E, sid, "merge")
    if res.get("needs_refit"):
        raise RuntimeError(f"The pack's strand doesn't fit {E.model_name}: compile it on this model first.")
    exported = E.export(out_name, register=register)
    pack.touch("periscope", f"promoted into {out_name} ({E.model_name})")
    return {"merged": res.get("merged"), **exported}


# ---------------------------------------------------------------------------------------------------- the engine's own endpoint


@contextlib.contextmanager
def local_server(E, port: int = 0):
    """Serve the engine's OpenAI-style endpoint (periscope/openai_api.py) on 127.0.0.1 in a background thread, for
    scoring from the command line; yields its base URL (".../v1")."""
    import uvicorn
    from fastapi import FastAPI
    from .. import openai_api
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    app = FastAPI()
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
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        t.join(timeout=10)
