"""What the engine does with strands: build, apply (live or merged into the weights), re-fit, try, read PDFs.

Training a big model takes hours, so there it is announced (`plan_training`), stopped without losing what was learned, and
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
           "final_lr", "hold_out", "eval_every", "patience", "fresh")


def _runs(E) -> st.Runs:
    return st.Runs(E.data_dir / "training")


def _split(E, examples: list[dict], cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """(examples to train on, held-out ones, the settings with everything filled in) for the open model."""
    m, tok, arch = E.require(), E.tok, E.gf.arch()
    big, max_len = getattr(m, "big", False), st.fitting(m, cfg.get("max_len") or 384)
    share = cfg.get("hold_out")
    train, held = st.hold_out(examples, float(st.defaults(m, 1)["hold_out"] if share is None else share))
    items = st.encode_all(tok, arch, train, max_len) if big else [None] * len(train)
    full = st.settings(m, [st.example_size(it) for it in items] if big else [0] * len(items), cfg, st.longest(items) if big else 1)
    full.update(max_len=max_len, probe=int(cfg.get("probe") or 6))
    if big and items:
        full["tokens_per_step"] = round(sum(map(st.example_size, items)) / len(items) * full["batch"])
        full["at_once"] = st.tokens_at_once(m, longest=st.longest(items))
    return train, held, full


def plan_training(E, examples: list[dict], cfg: dict | None = None) -> dict:
    """What training on these examples comes to on this computer, before it starts: {"steps", "batch", "examples",
    "held_out", "tokens_per_step", "seconds": [low, high], "text", "measured"}; `seconds` is None for a model that is held
    in memory (minutes)."""
    train, held, c = _split(E, examples, cfg or {})
    out = {"steps": c["steps"], "batch": c["batch"], "examples": len(train), "held_out": len(held),
           "tokens_per_step": c.get("tokens_per_step"), "seconds": None, "measured": False,
           "text": f"{c['steps']} steps on {len(train)} examples"}
    if not getattr(E.model, "big", False):
        return out
    if not c.get("tokens_per_step"):
        return out
    passes = max(1, math.ceil(c["tokens_per_step"] / c["at_once"]))                    # (several if asked for a big batch)
    est = E.estimate("train", tokens=round(c["tokens_per_step"] / passes), steps=c["steps"] * passes)
    # The probe, the recorded pass and the looks at the held-out examples, in steps: a look is a third of one.
    more = (4 + (c["steps"] // c["eval_every"] + 1) * min(1.0, 2 * st.LOOK / c["batch"] / 3)) / c["steps"]
    sec = [round(x * (1 + more), 1) for x in est["seconds"]]
    return {**out, "seconds": sec, "measured": est["measured"],
            "text": f"{c['steps']} steps of {c['batch']} example{'s' if c['batch'] > 1 else ''} ({len(train)} to learn from"
                    + (f", {len(held)} held out to check on" if held else "") + f"): {_between(*map(_time, sec))}, "
                    + ("from the speed measured on this computer." if est["measured"] else "an estimate.")}


def _time(s: float) -> str:
    return f"{s:.0f} seconds" if s < 90 else f"{s / 60:.0f} minutes" if s < 5400 else f"{s / 3600:.1f} hours"


def _between(low: str, high: str) -> str:
    return f"about {high}" if low == high else f"{low} to {high}"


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
    """Analysis with hooks, then training, on the loaded model: {"lws": the live LoRA weights, "curve", "analysis",
    "steer", "report" (strands.train's), "settings" (every one, not only those asked for), "run"}. The caller saves the
    strand and then calls `_finished`. `about`: what `resume` needs to start this again."""
    m, tok, arch = E.require(), E.tok, E.gf.arch()
    big = getattr(m, "big", False)
    train, held, c = _split(E, examples, cfg)
    run, tail, plan = None, 0.0, None
    if big:
        sig = st.model_signature(m, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
        text = hashlib.sha256(json.dumps(examples, sort_keys=True, default=str).encode()).hexdigest()
        asked = {k: v for k, v in cfg.items() if v is not None and k != "fresh"}
        run = _runs(E).open({"model": sig.get("fingerprint") or sig, "edits": sig.get("edits_digest"), "examples": text,
                             "cfg": asked}, {"model": E.model_name, "path": (E.model_info or {}).get("path"),
                                             "examples": len(examples), **(about or {})}, bool(cfg.get("fresh")))
        # The settings that were worked out (from the memory free then) stay what they were when a run goes on.
        c = {**c, **run.once("settings.json", lambda: {k: c[k] for k in ("steps", "batch", "warmup", "eval_every")})}
        plan = plan_training(E, examples, {**cfg, **{k: c[k] for k in ("steps", "batch", "warmup", "eval_every")}})
        total = sum(plan["seconds"]) / 2
        tail = max(0.0, (getattr(job, "expect", None) or 0) - total)       # what the caller does afterwards
    chats = [x for x in train if x["kind"] == "chat"] or train

    def say(msg, p, left=None):
        st._say(job, msg, p, None if plan is None else tail + total * left)
    E.strand_live = None
    with E.gpu, _awake() if big else contextlib.nullcontext():
        st.detach(m)
        try:
            def probe():
                if c["layers"] == "all":
                    return dict.fromkeys(st.candidate_targets(m, c["targets"]), 1.0)
                say("analysing where the accepted behaviour lives (gradient probe)", 0.05, 1.0)
                return st.saliency(m, tok, arch, chats, max_len=c["max_len"], n=c["probe"], what=c["targets"], job=job,
                                   log=lambda s: setattr(job, "msg", s))
            sal = run.once("saliency.json", probe) if run else probe()
            targets = st.pick_targets(sal, m, c["layers"])

            def record():
                say("recording which parts carry the accepted answers", 0.2, 0.96)
                got = st.contrast(m, tok, arch, chats, max_len=c["max_len"], job=job)
                return {**got, "steer": got["steer"].tolist() if got["steer"] is not None else None}
            con = run.once("contrast.json", record) if run else record()
            say(f"training on {len(targets)} projections", 0.3, 0.95)
            report: dict = {}
            lws, curve = st.train(m, tok, arch, train, targets, r=int(c["rank"]), alpha=float(c["alpha"]),
                                  steps=int(c["steps"]), lr=float(c["lr"]), beta=float(c["beta"]), max_len=c["max_len"],
                                  job=job, batch=c["batch"], warmup=c["warmup"], final_lr=c["final_lr"], held=held,
                                  eval_every=c["eval_every"], patience=c["patience"], run=run, report=report, after=tail,
                                  pace=total * 0.95 / c["steps"] if plan else None)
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
    if fit["run"] is not None and not fit["report"]["stopped"]:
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


def build(E, body: dict) -> dict:
    E.require()
    strands, _ = _stores(E)
    name = (body.get("name") or "").strip() or f"strand {time.strftime('%Y-%m-%d %H:%M')}"
    examples, ev = gather(E, body.get("captures") or [], body.get("sources") or [], bool(body.get("include_unrated")))
    if not examples:
        raise RuntimeError("Pick at least one capture with accepted answers, or a document set.")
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
        job.msg = f"{name}: learned from {ev['examples']} examples, live on {E.model_name}"
        if fit["report"]["stopped"] or not fit["report"]["learned"]:
            job.msg = f"{name}: {fit['report']['text']}"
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
        job.msg = f"{s2['name']} re-fitted on {E.model_name} and live."
        if fit["report"]["stopped"] or not fit["report"]["learned"]:
            job.msg = f"{s2['name']}: {fit['report']['text']}"
        job.msg += moved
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
