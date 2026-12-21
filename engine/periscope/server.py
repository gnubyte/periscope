"""HTTP API for the Periscope desktop app (localhost only).

At start, once it has its port, the engine writes a discovery file, ~/.periscope/engine.json ($PERISCOPE_DISCOVERY
to put it elsewhere): {"version": 1, "port", "pid", "started", "data_dir", "url"}, so Vision (or a script) can find
the running engine. It is removed when the engine exits cleanly. An engine that can't have its port stops without
touching the file, and a file naming another engine that is still running is left alone.

The knowledge-pack, teacher, model-inspection and /v1 routes refuse requests from web pages (see
PRIVATE_PREFIXES) and take bodies only as JSON."""
from __future__ import annotations

import argparse
import atexit
import datetime as _dt
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .engine import Engine

app = FastAPI(title="Periscope engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
E: Engine | None = None


@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse({"error": str(exc)}, status_code=400)


def ok(x):
    return x


@app.get("/status")
def status():
    import torch
    mem = None
    if E.model is not None and torch.backends.mps.is_available():
        mem = torch.mps.current_allocated_memory()
    elif E.model is not None and torch.cuda.is_available():
        mem = torch.cuda.memory_allocated()
    return {**E.status, "model": E.model_name, "gpu_bytes": mem, "jobs": [j.as_dict() for j in E.jobs.values() if not j.done],
            "n_edits": len(E.project.get("edits", [])) if E.project else 0, "pid": os.getpid()}


@app.get("/models")
def models():
    return E.models()


@app.get("/models/folders")
def model_folders():
    return E.model_folders()


@app.post("/models/folders")
async def set_model_folder(req: Request):
    b = await req.json()
    return E.set_model_folder(b.get("add"), b.get("remove"))


@app.post("/load")
async def load(req: Request):
    b = await req.json()
    E.load(b["name"], b.get("path"))
    return E.status


@app.get("/structure")
def structure():
    return E.structure()


@app.post("/project")
async def project(req: Request):
    return E.update_project(await req.json())


@app.post("/trace")
async def trace(req: Request):
    b = await req.json()
    return E.trace(b["prompt"], int(b.get("max_new", 160)), bool(b.get("think", False)), b.get("system"),
                   b.get("frozen"), b.get("steer"), bool(b.get("raw", False)))


@app.get("/trace/{tid}/lens")
def lens(tid: str, t: int, k: int = 5):
    return E.lens(tid, t, k)


@app.get("/trace/{tid}/fired")
def fired(tid: str, t: int, n: int = 16):
    return E.fired(tid, t, n)


@app.get("/trace/{tid}/story")
def story(tid: str, j: int | None = None):
    return E.story(tid, j)


@app.get("/trace/{tid}/stack")
def stack(tid: str, t: int):
    return E.layer_stack(tid, t)


@app.post("/trace/{tid}/breakpoints")
async def breakpoints(tid: str, req: Request):
    return E.eval_breakpoints(tid, (await req.json())["breakpoints"])


@app.post("/compare")
async def compare(req: Request):
    b = await req.json()
    return E.compare(b["prompt"], b.get("frozen"), b.get("steer"), int(b.get("max_new", 120)))


@app.post("/labels/run")
def labels_run():
    return E.start_labeling()


@app.post("/labels/name")
async def labels_name(req: Request):
    return E.name_component((await req.json())["id"])


@app.get("/jobs/{jid}")
def job(jid: str):
    return E.jobs[jid].as_dict()


@app.post("/skills/run")
async def skills_run(req: Request):
    b = await req.json()
    return E.start_skills(b.get("mode", "profile"), b.get("skill"), b.get("components"))


@app.get("/skills")
def skills():
    from .data import PROBES
    return {"results": E.skill_results, "map": E.skill_map(),
            "probes": {k: {"name": v["name"], "cat": v["cat"], "suite": v["suite"], "n": len(v["items"])} for k, v in PROBES.items()},
            "components": {k: E.skill_components(k) for k in PROBES}}


@app.post("/modules")
async def modules(req: Request):
    b = await req.json()
    return E.save_module(b["name"], b["components"], b.get("source", ""))


@app.get("/transplant/targets")
def targets(module: str):
    return E.transplant_targets(module)


@app.post("/transplant/build")
async def build(req: Request):
    b = await req.json()
    return E.build_module_model(b["module"], b["target"], b["method"], float(b.get("k", 1.0)), b["out_name"])


@app.get("/group")
def group(l: int, g: int):
    return {"neurons": E.group_neurons(l, g)}


@app.get("/tensor")
def tensor(name: str, w: int = 640, h: int = 280):
    return E.tensor_view(name, w, h)


@app.get("/tensor/value")
def tensor_value(name: str, x: int, y: int = 0):
    return {"v": E.tensor_value(name, x, y)}


@app.post("/edits")
async def edits_add(req: Request):
    return E.add_edit(await req.json())


@app.post("/edits/remove")
async def edits_remove(req: Request):
    b = await req.json()
    return E.remove_edit(b.get("id"), b.get("tensor"))


@app.post("/export")
async def export(req: Request):
    b = await req.json()
    return E.export(b["name"], bool(b.get("register", True)))


# ---------------------------------------------------------------------------------------------- strands
from . import strand_jobs as SJ  # noqa: E402


@app.get("/strands")
def strands_list():
    store, sources = SJ._stores(E)
    return {"strands": store.list(), "documents": sources.list(), "captures": SJ.captures(E), "status": SJ.status(E),
            "settings": SJ.reader_settings(E)}


@app.get("/strands/settings")
def strands_settings():
    return SJ.reader_settings(E)


@app.post("/strands/settings")
async def strands_settings_set(req: Request):
    return SJ.reader_settings(E, await req.json())


@app.post("/strands/captures/import")
async def strands_capture_import(req: Request):
    b = await req.json()
    return SJ.import_capture(E, b["jsonl"], b.get("name", "capture"))


@app.post("/strands/documents/pdf")
async def strands_pdf(req: Request):
    return SJ.read_pdfs(E, await req.json())


@app.post("/strands/documents/{did}/delete")
def strands_doc_delete(did: str):
    SJ._stores(E)[1].delete(did)
    return {"ok": True}


@app.post("/strands/build")
async def strands_build(req: Request):
    return SJ.build(E, await req.json())


@app.get("/strands/{sid}")
def strand_get(sid: str):
    s = SJ._stores(E)[0].get(sid)
    fit = SJ.fit_for(E, s) if E.model is not None else (None, "no model loaded")
    return {**s, "applies": {"key": fit[0], "why": fit[1]}, "status": SJ.status(E)}


@app.post("/strands/{sid}/apply")
async def strand_apply(sid: str, req: Request):
    b = await req.json()
    return SJ.apply(E, sid, b.get("mode", "live"), float(b.get("k", 1.0)))


@app.post("/strands/{sid}/refit")
async def strand_refit(sid: str, req: Request):
    return SJ.refit(E, sid, await req.json())


@app.post("/strands/{sid}/try")
async def strand_try(sid: str, req: Request):
    b = await req.json()
    return SJ.try_strand(E, sid, b["prompt"], int(b.get("max_new", 120)), float(b.get("k", 1.0)))


@app.post("/strands/{sid}/export")
def strand_export(sid: str):
    return {"path": SJ._stores(E)[0].export(sid, E.data_dir / "strand-exports")}


@app.post("/strands/import")
async def strand_import(req: Request):
    return SJ._stores(E)[0].import_file((await req.json())["path"])


@app.post("/strands/{sid}/delete")
def strand_delete(sid: str):
    if any(e.get("op") == "strand" and e.get("strand") == sid for e in (E.project or {}).get("edits", [])):
        raise RuntimeError("This strand is merged into the loaded model's weights. Remove its edits in Weights first "
                           "(or export the model), then delete it.")
    if (getattr(E, "strand_live", None) or {}).get("id") == sid:
        SJ.apply(E, sid, "off")
    SJ._stores(E)[0].delete(sid)
    return {"ok": True}


# ---------------------------------------------------------------------------------------------- knowledge packs
# The same work as `python -m periscope.packs ...` (packs/jobs.py), over HTTP. Anything slow (it calls the teacher
# or the model being tested) runs as a job: the route returns {"id", ...} at once and GET /jobs/{id} reports
# progress, the log, and the result or error.
from .packs import jobs as PJ  # noqa: E402
from .packs.pack import FACT_STATUS, PackStore  # noqa: E402


class PackNotFound(Exception):
    """A pack, fact or scorecard named in a request doesn't exist (answered as HTTP 404)."""


class NotJSON(Exception):
    """A request body that isn't sent as JSON (answered as HTTP 415)."""


@app.exception_handler(PackNotFound)
async def on_pack_not_found(request: Request, exc: PackNotFound):
    return JSONResponse({"error": str(exc)}, status_code=404)


@app.exception_handler(NotJSON)
async def on_not_json(request: Request, exc: NotJSON):
    return JSONResponse({"error": str(exc)}, status_code=415)


# Who may call the private routes below. Vision (URLSession), scripts and the command line send no Origin header;
# a web page open in the person's browser always sends one on a cross-site request and on every POST. These routes
# read and change private packs, the teacher (and its key) and the loaded model, so a request from a web page is
# refused, its CORS preflight included, whatever the app-wide CORS setting allows: only pages from this machine
# (http://127.0.0.1 or http://localhost, any port) and the desktop app's own file:// pages may call them.
# $PERISCOPE_ALLOWED_ORIGINS adds more (comma-separated, e.g. "http://192.168.1.20:3000").
PRIVATE_PREFIXES = ("/packs", "/teacher", "/fingerprint", "/engram", "/v1")


def _is_private(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in PRIVATE_PREFIXES)


def origin_allowed(origin: str) -> bool:
    """Whether a browser page from `origin` may call the private routes (see PRIVATE_PREFIXES)."""
    import urllib.parse
    origin = (origin or "").strip().rstrip("/")
    extra = {o.strip().rstrip("/") for o in os.environ.get("PERISCOPE_ALLOWED_ORIGINS", "").split(",") if o.strip()}
    if origin == "file:" or origin == "file://" or origin in extra:
        return True
    try:
        p = urllib.parse.urlsplit(origin)
        return p.scheme == "http" and (p.hostname or "") in ("127.0.0.1", "localhost", "::1") and not p.path
    except ValueError:
        return False


@app.middleware("http")
async def guard_private_routes(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin is not None and _is_private(request.url.path) and not origin_allowed(origin):
        return JSONResponse({"error": f"Periscope's {request.url.path.split('/')[1]} routes don't answer web pages "
                                      f"(this request came from {origin}). Set $PERISCOPE_ALLOWED_ORIGINS to allow "
                                      f"one."}, status_code=403)
    return await call_next(request)


def _pack_store() -> PackStore:
    # $KNOWLEDGE_PACKS or ~/KnowledgePacks, read on every request so a changed setting applies; a broken pack folder
    # is skipped instead of failing every request
    return PJ.pack_store()


def _pack(key: str):
    try:
        return _pack_store().get(key)
    except KeyError as e:
        raise PackNotFound(e.args[0] if e.args else f"No knowledge pack {key!r}") from None


async def _body(req: Request) -> dict:
    """The JSON body as a dict ({} when there is none). A body must be sent as JSON (Content-Type:
    application/json): a web page can send a text/plain POST without asking first, but not a JSON one."""
    raw = await req.body()
    if not raw.strip():
        return {}
    ctype = req.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/json" and not ctype.endswith("+json"):
        raise NotJSON(f"Send the body as JSON, with Content-Type: application/json (got {ctype or 'no Content-Type'})")
    try:
        b = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"The request body isn't valid JSON ({e})") from None
    if not isinstance(b, dict):
        raise ValueError("The request body must be a JSON object")
    return b


def _flag(b: dict, key: str, default: bool) -> bool:
    """A yes/no field of a request body: true/false, or "true"/"false"/"yes"/"no"/"on"/"off"/1/0."""
    v = b.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("true", "yes", "on", "1", "false", "no", "off", "0"):
        return v.strip().lower() in ("true", "yes", "on", "1")
    raise ValueError(f'"{key}" must be true or false (got {v!r})')


def _teacher_for(pack, b: dict):
    """The teacher a request asks for: none if "use_teacher" is false, else the body's "teacher" over the pack's
    over Periscope's setting over Vision's local API server (PJ.resolve_teacher)."""
    if b.get("use_teacher") is False:
        return None
    return PJ.resolve_teacher(pack, b.get("teacher") if isinstance(b.get("teacher"), dict) else None, E._settings())


def _status_filter(status: str | None) -> str | None:
    if status in (None, "", "all"):
        return None
    if status not in FACT_STATUS:
        raise ValueError(f"status must be one of all, {', '.join(FACT_STATUS)}")
    return status


@app.get("/packs")
def packs_list():
    store = _pack_store()
    return {"packs": [PJ.pack_summary(p) for p in store.list()], "roots": [str(r) for r in store.roots],
            "home": str(store.home)}


@app.post("/packs")
async def packs_create(req: Request):
    b = await _body(req)
    name = str(b.get("name") or "").strip()
    if not name:
        raise ValueError("A pack needs a name")
    meta = {}
    if isinstance(b.get("teacher"), dict) and b["teacher"].get("base_url"):
        meta["teacher"] = {k: str(b["teacher"].get(k) or "") for k in ("base_url", "model", "api_key_env")}
    pack = _pack_store().create(name, description=str(b.get("description") or ""), by=str(b.get("by") or "user"),
                                **meta)
    return PJ.pack_summary(pack)


@app.post("/packs/import")
async def packs_import(req: Request):
    path = Path(str((await _body(req)).get("path") or "")).expanduser()
    if not path.is_file():
        raise PackNotFound(f"No such file: {path}")
    return PJ.pack_summary(PJ.import_pack_file(_pack_store(), path))   # checked first; a failed import leaves nothing


@app.get("/packs/{key}")
def pack_get(key: str):
    pack = _pack(key)
    return {**PJ.pack_summary(pack), "meta": pack.meta, "compiled_detail": PJ.compiled_summary(pack)}


@app.get("/packs/{key}/facts")
def pack_facts(key: str, status: str | None = None):
    st_ = _status_filter(status)
    facts = _pack(key).all_facts()
    return {"facts": [f for f in facts if st_ is None or f.get("status") == st_]}


@app.post("/packs/{key}/facts")
async def pack_facts_add(key: str, req: Request):
    """{"facts": [...]} or one fact; "by" (default "user": confirmed; anything else proposes them). A fact already
    in the pack (same statement, or same full subject/relation/object) comes back as the stored one."""
    b = await _body(req)
    pack = _pack(key)
    items = b.get("facts") if isinstance(b.get("facts"), list) else [{k: v for k, v in b.items() if k != "by"}]
    # the same statement, or the same full subject/relation/object, is the same fact; see PJ.add_facts
    return PJ.add_facts(pack, items, by=str(b.get("by") or "user"))


def _fact_ids(b: dict) -> list[str]:
    ids = b.get("ids") or b.get("fact_ids") or []
    if isinstance(ids, str):
        ids = [ids]
    return [str(i) for i in ids]


@app.post("/packs/{key}/facts/confirm")
async def pack_facts_confirm(key: str, req: Request):
    b = await _body(req)
    pack = _pack(key)
    known = {f.get("id") for f in pack.all_facts()}
    ids = _fact_ids(b)
    n = pack.confirm([i for i in ids if i in known], by=str(b.get("by") or "user"))
    return {"confirmed": n, "unknown": [i for i in ids if i not in known], "version": pack.version}


@app.post("/packs/{key}/facts/reject")
async def pack_facts_reject(key: str, req: Request):
    b = await _body(req)
    pack = _pack(key)
    known = {f.get("id") for f in pack.all_facts()}
    ids = _fact_ids(b)
    n = pack.reject([i for i in ids if i in known], by=str(b.get("by") or "user"))
    return {"rejected": n, "unknown": [i for i in ids if i not in known], "version": pack.version}


@app.get("/packs/{key}/behaviours")
def pack_behaviours(key: str, status: str | None = None):
    st_ = _status_filter(status)
    return {"behaviours": [x for x in _pack(key).all_behaviours() if st_ is None or x.get("status") == st_]}


@app.post("/packs/{key}/behaviours")
async def pack_behaviours_add(key: str, req: Request):
    """{"behaviours": [...]} or one behaviour; "by" (default "user"; user, me and vision confirm them)."""
    b = await _body(req)
    pack = _pack(key)
    items = b.get("behaviours") if isinstance(b.get("behaviours"), list) else [{k: v for k, v in b.items() if k != "by"}]
    added = pack.add_behaviours(items, by=str(b.get("by") or "user"))
    return {"behaviours": added, "added": len(added), "version": pack.version}


@app.post("/packs/{key}/import/capture")
async def pack_import_capture(key: str, req: Request):
    """{"jsonl": capture text} or {"path": a capture file}. Behaviours are added at once; with "facts": true the
    teacher's reading of the corrections runs as a job (returned as "job")."""
    b = await _body(req)
    pack = _pack(key)
    if not b.get("jsonl") and not b.get("path"):
        raise ValueError('Send the capture as "jsonl" (its text) or "path" (a capture file)')
    if b.get("jsonl"):
        episodes = PJ.episodes_from_jsonl(b["jsonl"])
    else:
        try:
            episodes = PJ.read_capture_file(b["path"])
        except FileNotFoundError as e:
            raise PackNotFound(str(e)) from None
    res = PJ.import_capture(pack, episodes, None)
    res["job"] = None
    if _flag(b, "facts", False):
        teacher = PJ.resolve_teacher(pack, b.get("teacher") if isinstance(b.get("teacher"), dict) else None,
                                     E._settings())
        res["job"] = PJ.start(E, "pack-capture-facts", lambda job: PJ.import_capture(
            pack, episodes, teacher, behaviours=False, log=job.line), pack)
    return res


@app.post("/packs/{key}/import/pdf")
async def pack_import_pdf(key: str, req: Request):
    """Job. {"paths": [...], "use_vision": true, "propose": true, "max_facts": 40, "max_pages": 200, "verify": true,
    "teacher": {...}}"""
    b = await _body(req)
    pack = _pack(key)
    paths = b.get("paths") or ([b["path"]] if b.get("path") else [])
    teacher = _teacher_for(pack, b)
    use_vision, verify, propose = _flag(b, "use_vision", True), _flag(b, "verify", True), _flag(b, "propose", True)
    max_facts, max_pages = int(b.get("max_facts", 40)), int(b.get("max_pages", 200))
    return PJ.start(E, "pack-pdf", lambda job: PJ.import_pdfs(
        pack, paths, teacher, use_vision=use_vision, max_facts=max_facts, verify=verify, propose=propose,
        max_pages=max_pages, log=job.line), pack)


@app.post("/packs/{key}/import/text")
async def pack_import_text(key: str, req: Request):
    """Job. {"text": "...", "name": "notes.md"} or {"path": a text file}; "max_facts", "verify", "teacher"."""
    b = await _body(req)
    pack = _pack(key)
    text, name = b.get("text"), b.get("name")
    if text is None and b.get("path"):
        p = Path(str(b["path"])).expanduser()
        if not p.is_file():
            raise PackNotFound(f"No such file: {p}")
        text, name = p.read_text(encoding="utf-8", errors="replace"), name or p.name
    teacher = _teacher_for(pack, b)
    max_facts, verify = int(b.get("max_facts", 40)), _flag(b, "verify", True)
    return PJ.start(E, "pack-text", lambda job: PJ.import_text(
        pack, text or "", name or "note", teacher, max_facts=max_facts, verify=verify, log=job.line), pack)


@app.post("/packs/{key}/tests")
async def pack_tests(key: str, req: Request):
    """Job. {"seed": 1, "control_frac": 0.1, "use_teacher": true, "teacher": {...}, "force": false}. If the teacher's
    replies had errors and the new tests would be fewer than the pack's, the old ones are kept and the job fails
    (its result is {"written": false, "report"}) unless "force" is true."""
    b = await _body(req)
    pack = _pack(key)
    teacher = _teacher_for(pack, b)
    seed, frac, force = int(b.get("seed", 1)), float(b.get("control_frac", 0.1)), _flag(b, "force", False)
    return PJ.start(E, "pack-tests", lambda job: PJ.build_tests(
        pack, teacher, seed=seed, control_frac=frac, log=job.line, force=force), pack)


@app.post("/packs/{key}/augment")
async def pack_augment(key: str, req: Request):
    """Job. {"n_per_fact": 24, "seed": 0, "recipe": "v1", "facts_per_call": 4, "use_teacher": true, "force": false}.
    If the teacher's replies had errors and the new text is smaller than the pack's, the old text is kept and the
    job fails unless "force" is true."""
    b = await _body(req)
    pack = _pack(key)
    teacher = _teacher_for(pack, b)
    n, seed, recipe = int(b.get("n_per_fact", 24)), int(b.get("seed", 0)), str(b.get("recipe") or "v1")
    per_call, force = int(b.get("facts_per_call", 4)), _flag(b, "force", False)
    return PJ.start(E, "pack-augment", lambda job: PJ.augment(
        pack, teacher, n_per_fact=n, seed=seed, recipe=recipe, facts_per_call=per_call, log=job.line, force=force),
        pack)


@app.post("/packs/{key}/score")
async def pack_score(key: str, req: Request):
    """Job. {"target": {"base_url", "model", "kind", "api_key_env", ...}} (or those fields at the top level, with
    "target_url" for base_url), "thinking": false | true | "off" | "on" | "both", "judge": false | true (the
    teacher) | {teacher fields}, "limit", "conditions": ["closed", "retrieval"] or "closed,retrieval", "parallel",
    "fingerprint": a GGUF path or id, "base_card": a scorecard id}. The result is the scorecard without its items
    (GET /packs/{key}/scorecards/{id} has them). A "thinking" or "conditions" it can't read is a 400."""
    b = await _body(req)
    pack = _pack(key)
    target = dict(b["target"]) if isinstance(b.get("target"), dict) else {
        k: b[k] for k in ("base_url", "model", "kind", "api_key_env") if k in b}
    if not target.get("base_url") and (b.get("target_url") or target.get("target_url")):
        target["base_url"] = b.get("target_url") or target.get("target_url")
    target.pop("target_url", None)
    thinking = PJ.thinking_modes(b.get("thinking", False))
    conditions = PJ.condition_list(b.get("conditions"))
    judge = None
    if b.get("judge"):
        judge = PJ.resolve_teacher(pack, b["judge"] if isinstance(b["judge"], dict) else b.get("teacher"),
                                   E._settings())
    limit = int(b["limit"]) if b.get("limit") not in (None, "") else None
    parallel = int(b.get("parallel", 4))

    def work(job):
        card = PJ.score(pack, target, conditions=conditions, thinking=thinking, judge=judge, limit=limit,
                        parallel=parallel, fingerprint=b.get("fingerprint"),
                        base_card=b.get("base_card"), cache_dir=E.data_dir, log=job.line)
        return PJ.brief_card(card)
    return PJ.start(E, "pack-score", work, pack)


@app.post("/packs/{key}/compile")
async def pack_compile(key: str, req: Request):
    """Job, on the loaded model. {"steps", "rank", "alpha", "lr", "beta", "layers", "max_len", "score": true,
    "judge": false | true | {teacher fields}, "limit"}. Trains the pack in as a strand (left live) and scores base
    vs compiled; the result has "compiled", "scorecard" (no items) and "verdict". Jobs that use the loaded model
    (compile, promote) run one at a time, whatever their pack."""
    b = await _body(req)
    pack = _pack(key)
    E.require()
    cfg = {k: b[k] for k in ("steps", "rank", "alpha", "lr", "beta", "layers", "max_len", "probe") if k in b}
    judge = None
    if b.get("judge"):
        judge = PJ.resolve_teacher(pack, b["judge"] if isinstance(b["judge"], dict) else b.get("teacher"),
                                   E._settings())
    limit = int(b["limit"]) if b.get("limit") not in (None, "") else None
    score = _flag(b, "score", True)
    return PJ.start(E, "pack-compile", lambda job: PJ.compile_pack(
        E, pack, cfg, score=score, judge=judge, limit=limit, job=job, log=job.line), pack)


@app.post("/packs/{key}/promote")
async def pack_promote(key: str, req: Request):
    """Job, on the loaded model. {"name": the new model's name, "register": true (Ollama), "force": false}."""
    b = await _body(req)
    pack = _pack(key)
    E.require()
    register, force = _flag(b, "register", True), _flag(b, "force", False)
    return PJ.start(E, "pack-promote", lambda job: PJ.promote(
        E, pack, str(b.get("name") or ""), register=register, force=force, log=job.line), pack)


@app.get("/packs/{key}/scorecards")
def pack_scorecards(key: str):
    return {"scorecards": [PJ.brief_card(c) for c in _pack(key).scorecards()]}


@app.get("/packs/{key}/scorecards/{sid}")
def pack_scorecard(key: str, sid: str):
    try:
        return PJ.find_scorecard(_pack(key), sid)
    except KeyError as e:
        raise PackNotFound(e.args[0]) from None


@app.get("/packs/{key}/compare")
def pack_compare(key: str, a: str, b: str):
    from .packs import evaluate
    pack = _pack(key)
    try:
        return evaluate.compare(PJ.find_scorecard(pack, a), PJ.find_scorecard(pack, b))
    except KeyError as e:
        raise PackNotFound(e.args[0]) from None


@app.post("/packs/{key}/export")
async def pack_export(key: str, req: Request):
    b = await _body(req)
    pack = _pack(key)
    out = Path(str(b.get("out") or E.data_dir / "pack-exports")).expanduser()
    return {"path": _pack_store().export(pack.slug, out)}


@app.get("/teacher")
def teacher_get(check: bool = False):
    """The teacher Periscope uses when a pack names none (key masked). With ?check=true, also whether it answers
    and the models it lists (Vision lists every route)."""
    out = PJ.teacher_settings(E)
    if check:
        t = PJ.resolve_teacher(None, None, E._settings())
        why = PJ.why_unreachable(t.base_url)
        out["reachable"] = why is None
        out["error"] = PJ.unreachable_message(t.base_url, why) if why else None
        out["models"] = None
        if why is None:
            try:
                out["models"] = t.models()
            except Exception as e:  # noqa: BLE001 — answering but not listing models is fine
                out["models_error"] = str(e)
    return out


@app.post("/teacher")
async def teacher_set(req: Request):
    return PJ.teacher_settings(E, await _body(req))


@app.get("/fingerprint")
def fingerprint_get(path: str, against: str | None = None, full: bool = False, refresh: bool = False):
    try:
        return PJ.fingerprint_report(path, against=against, cache_dir=E.data_dir, full=full, refresh=refresh)
    except FileNotFoundError as e:
        raise PackNotFound(str(e)) from None


@app.get("/engram/rows")
def engram_rows_get(path: str, text: str | None = None, tokens: str | None = None, tokenizer: str | None = None,
                    variants: bool = False):
    ids = [int(x) for x in tokens.replace(" ", "").split(",") if x] if tokens else None
    try:
        return PJ.engram_rows(path, text=text, tokens=ids, tokenizer=tokenizer, variants=variants)
    except FileNotFoundError as e:
        raise PackNotFound(str(e)) from None


# ---------------------------------------------------------------------------------------------- the engine's own OpenAI-style endpoint
# GET /v1/models and POST /v1/chat/completions on the loaded model ("<model>@compiled" with live strands on), so
# Vision, scorecards and scripts can ask it questions (see openai_api.py).
from . import openai_api  # noqa: E402

app.include_router(openai_api.router)
openai_api.bind(lambda: E)


# ---------------------------------------------------------------------------------------------- discovery file
DISCOVERY_VERSION = 1


def discovery_path() -> Path:
    """Where the engine says it is running: $PERISCOPE_DISCOVERY, else ~/.periscope/engine.json (a fixed place,
    whatever --data is, so Vision always knows where to look)."""
    return Path(os.environ.get("PERISCOPE_DISCOVERY") or Path.home() / ".periscope" / "engine.json").expanduser()


def write_discovery(port: int, data_dir, path=None) -> Path:
    """Write the discovery file ({"version", "port", "pid", "started", "data_dir", "url"}) atomically; returns it."""
    p = Path(path) if path else discovery_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    info = {"version": DISCOVERY_VERSION, "port": int(port), "pid": os.getpid(),
            "started": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "data_dir": str(Path(data_dir).resolve()), "url": f"http://127.0.0.1:{int(port)}"}
    fd, tmp = tempfile.mkstemp(prefix=".engine.", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def remove_discovery(path=None) -> bool:
    """Remove the discovery file if this process wrote it (another engine's file is left alone); returns whether it
    was removed."""
    p = Path(path) if path else discovery_path()
    try:
        if json.loads(p.read_text(encoding="utf-8")).get("pid") != os.getpid():
            return False
        p.unlink()
        return True
    except (OSError, ValueError, AttributeError):
        return False


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except PermissionError:          # it exists; it just isn't ours to signal
        return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    return True


def _port_answers(port, timeout: float = 0.5) -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout):
            return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False


def live_discovery(path=None) -> dict | None:
    """What the discovery file says if it names another engine that is still running (its process is alive and
    something answers at its port); else None (no file, a stale one, or this process's own)."""
    p = Path(path) if path else discovery_path()
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or info.get("pid") == os.getpid():
        return None
    return info if _pid_alive(info.get("pid")) and _port_answers(info.get("port")) else None


def bind_port(port: int):
    """A socket bound to 127.0.0.1:`port` and listening, for uvicorn to serve on. Binding before anything else means
    an engine started on a port another engine already uses fails here (OSError), before it writes or removes the
    discovery file, so the running engine stays findable."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":          # as uvicorn does: rebind at once after a restart (never a second listener)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", int(port)))
        sock.listen(2048)
    except OSError:
        sock.close()
        raise
    return sock


def main():
    global E
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PERISCOPE_PORT", 8977)))
    ap.add_argument("--data", default=os.environ.get("PERISCOPE_DATA", os.path.expanduser("~/.periscope")))
    ap.add_argument("--load", default=os.environ.get("PERISCOPE_LOAD"))
    a = ap.parse_args()
    E = Engine(a.data)
    if a.load:
        try:
            E.load(a.load)
        except Exception as e:
            print("autoload failed:", e, file=sys.stderr)
    # The port is taken before the discovery file is touched: an engine that can't have the port says so and stops,
    # leaving the file of the engine that has it alone.
    try:
        sock = bind_port(a.port)
    except OSError as e:
        print(f"Periscope's engine can't listen on 127.0.0.1:{a.port} ({e}). Is another engine already running "
              f"there?", file=sys.stderr, flush=True)
        raise SystemExit(1)
    print(f"PERISCOPE_ENGINE_READY port={a.port}", flush=True)
    disc = None
    other = live_discovery()
    if other is not None:
        print(f"another engine (pid {other.get('pid')}, port {other.get('port')}) is running and named in "
              f"{discovery_path()}; leaving that file as it is", file=sys.stderr)
    else:
        try:
            disc = write_discovery(a.port, E.data_dir)
            atexit.register(remove_discovery, disc)
        except OSError as e:   # Vision then can't find the engine by itself, but the engine works
            print("couldn't write the discovery file:", e, file=sys.stderr)
    try:
        uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning")).run(sockets=[sock])
    finally:
        sock.close()
        if disc is not None:
            remove_discovery(disc)


if __name__ == "__main__":
    main()
