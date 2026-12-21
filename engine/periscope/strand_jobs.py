"""What the engine does with strands: build, apply (live or merged into the weights), re-fit, try, read PDFs."""
from __future__ import annotations

import os
import threading
import time
import traceback
import uuid

import numpy as np
import torch

from . import strands as st


def _stores(E):
    if not hasattr(E, "_strands"):
        E._strands = st.StrandStore(E.data_dir / "strands")
        E._sources = st.SourceStore(E.data_dir / "sources")
    return E._strands, E._sources


def _job(E, kind, fn):
    from .engine import Job
    job = Job(kind)
    E.jobs[job.id] = job

    def run():
        try:
            job.result = fn(job)
            job.progress = 1.0
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job.error = str(e)
        finally:
            job.done = True
    threading.Thread(target=run, daemon=True).start()
    return job.as_dict()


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


def _fit(E, job, examples, cfg, analysis_into: dict | None):
    """Analysis with hooks, then training, on the loaded model. Returns (live LoRA weights, curve, analysis)."""
    m, tok = E.require(), E.tok
    arch = E.gf.arch()
    max_len = int(cfg.get("max_len", 384))
    chats = [x for x in examples if x["kind"] == "chat"] or examples
    with E.gpu:
        st.detach(m)
        job.msg, job.progress = "analysing where the accepted behaviour lives (gradient probe)", 0.05
        sal = st.saliency(m, tok, arch, chats, max_len=max_len, n=int(cfg.get("probe", 6)),
                          log=lambda s: setattr(job, "msg", s))
        targets = st.pick_targets(sal, m, cfg.get("layers", "auto"))
        job.msg, job.progress = "recording which parts carry the accepted answers", 0.2
        con = st.contrast(m, tok, arch, chats, max_len=max_len)
        job.msg, job.progress = f"training on {len(targets)} projections", 0.3
        lws, curve = st.train(m, tok, arch, examples, targets, r=int(cfg.get("rank", 8)),
                              alpha=float(cfg.get("alpha", 16)), steps=int(cfg.get("steps", 60)),
                              lr=float(cfg.get("lr", 3e-4)), beta=float(cfg.get("beta", 0.1)), max_len=max_len, job=job)
    labels = (E.labels or {}).get("components", {}) if E.labels else {}
    comps = [{**c, "label": (labels.get(c["id"]) or {}).get("label"), "cat": (labels.get(c["id"]) or {}).get("cat")}
             for c in con["components"]]
    analysis = {"saliency": sal, "targets": targets, "components": comps, "steer_norm": con.get("steer_norm"),
                "pairs": con.get("pairs", 0)}
    if analysis_into is not None:
        analysis_into.update(analysis)
    return lws, curve, analysis, con.get("steer")


def build(E, body: dict) -> dict:
    E.require()
    strands, _ = _stores(E)
    name = (body.get("name") or "").strip() or f"strand {time.strftime('%Y-%m-%d %H:%M')}"
    examples, ev = gather(E, body.get("captures") or [], body.get("sources") or [], bool(body.get("include_unrated")))
    if not examples:
        raise RuntimeError("Pick at least one capture with accepted answers, or a document set.")
    cfg = {k: body[k] for k in ("rank", "alpha", "steps", "lr", "beta", "layers", "max_len", "probe") if k in body}

    def work(job):
        sid = uuid.uuid4().hex[:10]
        sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
        key = st.sig_key(sig)
        lws, curve, analysis, steer = _fit(E, job, examples, cfg, None)
        s = {"id": sid, "name": name, "created": time.time(), "evidence": ev,
             "sources": {"captures": body.get("captures") or [], "documents": body.get("sources") or []},
             "config": cfg, "analysis": {"model": key, **analysis},
             "fits": {key: {"signature": sig, "targets": analysis["targets"], "rank": lws[next(iter(lws))].r,
                            "alpha": lws[next(iter(lws))].alpha, "curve": curve, "created": time.time(), "how": "trained"}},
             "note": body.get("note") or ""}
        strands.write_examples(sid, examples)
        strands.save_delta(sid, key, lws)
        if steer is not None:
            strands.save_steer(sid, key, steer)
        strands.save(s)
        E.strand_live = {"id": sid, "key": key, "k": 1.0}
        job.msg = f"{name}: learned from {ev['examples']} examples, live on {E.model_name}"
        return st.StrandStore.summary(s)
    return _job(E, "strand", work)


def refit(E, sid: str, body: dict) -> dict:
    """Fit the strand on the loaded model from the evidence it keeps (for a model of another shape or family)."""
    E.require()
    strands, _ = _stores(E)
    s = strands.get(sid)
    examples = strands.examples(sid)
    if not examples:
        raise RuntimeError("This strand keeps no evidence to re-fit from.")
    cfg = {**s.get("config", {}), **{k: body[k] for k in ("rank", "alpha", "steps", "lr", "beta", "layers") if k in body}}

    def work(job):
        sig = st.model_signature(E.model, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
        key = st.sig_key(sig)
        lws, curve, analysis, steer = _fit(E, job, examples, cfg, None)
        s2 = strands.get(sid)
        s2.setdefault("fits", {})[key] = {"signature": sig, "targets": analysis["targets"], "rank": lws[next(iter(lws))].r,
                                          "alpha": lws[next(iter(lws))].alpha, "curve": curve, "created": time.time(),
                                          "how": "re-fitted", "analysis": analysis}
        strands.save_delta(sid, key, lws)
        if steer is not None:
            strands.save_steer(sid, key, steer)
        strands.save(s2)
        E.strand_live = {"id": sid, "key": key, "k": 1.0}
        job.msg = f"{s2['name']} re-fitted on {E.model_name} and live"
        return st.StrandStore.summary(s2)
    return _job(E, "strand-refit", work)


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
    return None, "needs re-fitting: no fit of this strand has this model's shape"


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
        with E.gpu:
            st.detach(m)
        E.strand_live = None
        E.project["edits"] = [e for e in E.project["edits"] if not (e.get("op") == "strand" and e.get("strand") == sid)]
        for t in fit["targets"]:
            E.project["edits"].append({"tensor": t, "op": "strand", "strand": sid, "key": key, "k": float(k),
                                       "rank": int(fit["rank"]), "alpha": float(fit["alpha"]), "name": s["name"],
                                       "id": uuid.uuid4().hex[:6], "created": time.time()})
        E.reapply_edits(set(fit["targets"]))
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


def try_strand(E, sid: str, prompt: str, max_new: int = 120, k: float = 1.0) -> dict:
    """The same question with the strand off and on, side by side."""
    m, tok = E.require(), E.tok
    strands, _ = _stores(E)
    s = strands.get(sid)
    key, why = fit_for(E, s)
    if key is None:
        raise RuntimeError(f"{s['name']} {why}.")
    fit = s["fits"][key]
    ids = tok.encode(tok.chat_prompt(prompt))
    prior = {n: W for n, W in m.W.items() if isinstance(W, st.LoRAWeight)}
    with E.gpu:
        st.detach(m)
        base = m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids)
        lws = st.attach(m, fit["targets"], int(fit["rank"]), float(fit["alpha"]), strands.load_delta(sid, key))
        for lw in lws.values():
            lw.k = float(k)
        tuned = m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids)
        st.detach(m)
        for n, W in prior.items():   # put back whatever was live before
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
    return _job(E, "pdf", work)
