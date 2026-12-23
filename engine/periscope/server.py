"""HTTP API for the Periscope desktop app (localhost only).

At start, once it has its port, the engine writes a discovery file, ~/.periscope/engine.json ($PERISCOPE_DISCOVERY
to put it elsewhere): {"version": 1, "port", "pid", "started", "data_dir", "url"}, so Vision (or a script) can find
the running engine. It is removed when the engine exits cleanly. An engine that can't have its port stops without
touching the file, and a file naming another engine that is still running is left alone.

The knowledge-pack, teacher, helper and reader, model-inspection, Godot, variant, LoRA/cloud and /v1 routes refuse
requests from web pages (see PRIVATE_PREFIXES) and take bodies only as JSON; so do the jobs they start (GET
/jobs/{id})."""
from __future__ import annotations

import argparse
import atexit
import datetime as _dt
import functools
import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from .engine import Engine

app = FastAPI(title="Periscope engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
E: Engine | None = None


# Exceptions of the pack modules, matched by class name so the modules are only imported when a route needs them.
# Their messages are written for the person (and never hold a credential: cloud_train scrubs them), so they are
# answered without a traceback in the log: 400, unless ERROR_STATUS gives another status.
PLAIN_ERRORS = ("VariantError", "GodotError", "DemoError", "BookError", "CloudError", "ProviderUnavailable",
                "UnknownProvider", "AdapterEvalError", "EvalError")
ERROR_STATUS = {"ConsentError": 403,        # cloud upload refused: no consent naming the provider, no book opt-in
                "ForeignJobError": 403,     # a cloud job record this machine didn't submit: no credentials sent
                "UnknownProvider": 404,     # no cloud provider by that name
                "ProviderUnavailable": 503}  # a provider whose optional package isn't installed here


def _plain_status(exc: Exception) -> int | None:
    """The HTTP status of an error the person can fix (a ValueError, or a class named in PLAIN_ERRORS or
    ERROR_STATUS): 400 unless ERROR_STATUS gives another. None for anything else, which may be a bug."""
    names = [c.__name__ for c in type(exc).__mro__]
    if not (isinstance(exc, ValueError) or any(n in PLAIN_ERRORS or n in ERROR_STATUS for n in names)):
        return None
    return next((ERROR_STATUS[n] for n in names if n in ERROR_STATUS), 400)


async def on_plain_error(request: Request, exc: Exception):
    # A request the person can fix (a field of the wrong type, a refused book, no such variant...) is answered here,
    # inside CORSMiddleware: the answer carries Access-Control-Allow-Origin, so the app's own pages (file://, a page
    # on 127.0.0.1) can read the message, and nothing is logged. Starlette hands an Exception handler (on_error
    # below) to the outermost middleware, outside CORS, which also logs the error as a crash after answering.
    # Anything else is passed on to on_error.
    status = _plain_status(exc)
    if status is None:
        raise exc
    return JSONResponse({"error": str(exc)}, status_code=status)


for _cls in (ValueError, RuntimeError, LookupError, PermissionError):     # every base of the plain errors
    app.add_exception_handler(_cls, on_plain_error)


@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception):
    # Anything on_plain_error passed on, which may be a bug: a 400 with its message (or ERROR_STATUS's status), and
    # its traceback in the engine's log.
    status = _plain_status(exc)
    if status is None:
        traceback.print_exc()
    # This answer doesn't pass CORSMiddleware, and without the header the app's own page can't read why it was refused: it
    # would show "Failed to fetch". (The private routes have turned other pages away before anything can fail.)
    return JSONResponse({"error": str(exc)}, status_code=status or 400, headers={"Access-Control-Allow-Origin": "*"})


def ok(x):
    return x


@app.get("/status")
def status(request: Request):
    """The engine's state and its running jobs. A web page from another site (see origin_allowed and host_allowed)
    gets the jobs of the private routes left out (packs, books, Godot, variants, benchmarks, training exports, LoRA
    recipes and evaluations, cloud fetches: _private_job): their results hold private material. "opened" counts the models
    opened since the engine started: when it changes, everything known about the open model is out of date."""
    import torch
    mem = None
    if E.model is not None and torch.backends.mps.is_available():
        mem = torch.mps.current_allocated_memory()
    elif E.model is not None and torch.cuda.is_available():
        mem = torch.cuda.memory_allocated()
    foreign = _foreign_origin(request)
    return {**E.status, "model": E.model_name, "path": None if foreign else (E.model_info or {}).get("path"), "opened": E.opened,
            "gpu_bytes": mem,
            "jobs": [j.as_dict() for j in E.jobs.values() if not j.done and not (foreign and _private_job(j))],
            "n_edits": len(E.project.get("edits", [])) if E.project else 0, "pid": os.getpid()}


@app.get("/busy")
def busy():
    """{"busy": whether something runs that a sleeping computer would break off: a job, or a download}. The app keeps the computer
    awake meanwhile."""
    return {"busy": any(not j.done for j in list(E.jobs.values())) or routes_hub.coming()}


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
    await run_in_threadpool(E.load, b["name"], b.get("path"))
    return E.status


@app.get("/structure")
def structure():
    # Written out here: FastAPI would first walk through every value, and the labels of a big model's 20,000 experts are
    # some twenty MB.
    return Response(json.dumps(E.structure(), ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                    media_type="application/json")


@app.get("/estimate")
def estimate(op: str, tokens: int | None = None, steps: int | None = None, mode: str = "profile",
             skill: str | None = None, form: str = "full", quant: str | None = None):
    """How long something will take on this computer, before it starts: {"seconds": [low, high], "text", "measured"}. See
    Engine.estimate for the operations and what they take."""
    for name, v in (("tokens", tokens), ("steps", steps)):
        if v is not None and v < 1:
            raise ValueError(f'"{name}" must be 1 or more')
    return E.estimate(op, tokens, steps, mode, skill, form, quant)


@app.post("/project")
async def project(req: Request):
    return E.update_project(await req.json())


# What uses the model runs on a thread of its own: a big model takes minutes, and meanwhile the engine must still say how
# far it is and take a "stop".
@app.post("/trace")
async def trace(req: Request):
    """The trace, or with "stream": true a job whose "partial" grows word by word and whose result is the trace."""
    b = await req.json()
    kw = {"max_new": _number(b, "max_new", 160, int, 1), "think": bool(b.get("think", False)), "system": b.get("system"),
          "frozen": b.get("frozen"), "steer": b.get("steer"), "raw": bool(b.get("raw", False))}
    return await run_in_threadpool(E.start_trace if b.get("stream") else E.trace, b["prompt"], **kw)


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
    """Both answers, or with "stream": true a job whose result they are."""
    b = await req.json()
    return await run_in_threadpool(E.start_compare if b.get("stream") else E.compare, b["prompt"], frozen=b.get("frozen"),
                                   steer=b.get("steer"), max_new=_number(b, "max_new", 120, int, 1))


@app.post("/labels/run")
def labels_run():
    return E.start_labeling()


@app.post("/labels/name")
async def labels_name(req: Request):
    """The component's label with its new name, or with "stream": true a job whose result it is."""
    b = await req.json()
    return await run_in_threadpool(E.start_name if b.get("stream") else E.name_component, b["id"])


@app.get("/labels/{cid}")
def label(cid: str):
    """All there is about one labeled part. (Of a model with very many, /structure sends the short form of each: "short".)"""
    return E.label(cid)


@app.get("/jobs/{jid}")
def job(jid: str):
    """A job's progress, log and result. A job of the knowledge-pack routes (its result can hold book titles, code,
    model paths) is refused with 403 to a web page from another site, as those routes are (guard_private_routes)."""
    return E.jobs[jid].as_dict()


@app.post("/jobs/{jid}/stop")
def job_stop(jid: str):
    """Ask a job to stop. It ends at the next point where it can (within a layer of a big model), with "stopped": true and
    no error; a trace keeps the words it has. Jobs of the knowledge-pack routes are guarded as in GET /jobs/{id}."""
    return E.stop_job(jid)


@app.post("/skills/run")
async def skills_run(req: Request):
    b = await req.json()
    return await run_in_threadpool(E.start_skills, b.get("mode", "profile"), b.get("skill"), b.get("components"))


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
    """A new model file with a module in it: the result, or for a big model (its copy takes minutes), or with "stream": true, a
    job. "register": also make it an Ollama model (default: if the target is one of Ollama's, and not a big model)."""
    b = await req.json()
    args = (b["module"], b["target"], b["method"], _number(b, "k", 1.0, float), b["out_name"], b.get("register"))
    if b.get("stream", E.big):
        return E.run_job("export", lambda job: E.build_module_model(*args, job=job))
    return await run_in_threadpool(E.build_module_model, *args)


@app.get("/group")
def group(l: int, g: int):
    return {"neurons": E.group_neurons(l, g)}


@app.get("/tensor")
def tensor(name: str, w: int = 640, h: int = 280, expert: int | None = None):
    return E.tensor_view(name, w, h, expert)


@app.get("/tensor/value")
def tensor_value(name: str, x: int, y: int = 0, expert: int | None = None):
    return {"v": E.tensor_value(name, x, y, expert)}


@app.post("/edits")
async def edits_add(req: Request):
    E.unchanged_by_hand()
    return await run_in_threadpool(E.add_edit, await req.json())


@app.post("/edits/remove")
async def edits_remove(req: Request):
    b = await req.json()
    E.unchanged_by_hand()
    return await run_in_threadpool(E.remove_edit, b.get("id"), b.get("tensor"))


@app.post("/export")
async def export(req: Request):
    """Save the changed model. A model held in memory: a new GGUF, registered with Ollama. A big one: a job, whose result
    says how to serve what it wrote. "form": "adapter", a LoRA file of what a strand learned (the default when that is all
    that changed), or "full", a whole new GGUF; its size is checked against the free space before it starts. "quant": "same"
    (the default), or the size to save a full copy in, of those GET /export/sizes lists; that is always a job."""
    b = await req.json()
    if E.big or (b.get("quant") or "same").lower() != "same":
        return await run_in_threadpool(E.start_export, b["name"], b.get("form"), bool(b.get("register", False)), b.get("quant"))
    return await run_in_threadpool(E.export, b["name"], bool(b.get("register", True)), b.get("form"))


# ---------------------------------------------------------------------------------------------- strands
from . import strand_jobs as SJ  # noqa: E402


@app.get("/strands")
def strands_list():
    """Strands and what they can be learned from. "unfinished": trainings that were stopped or interrupted, and can go on."""
    store, sources = SJ._stores(E)
    return {"strands": store.list(), "documents": sources.list(), "captures": SJ.captures(E), "status": SJ.status(E),
            "unfinished": SJ.unfinished(E), "settings": SJ.reader_settings(E)}


@app.post("/strands/resume")
async def strands_resume(req: Request):
    """Job: go on with one of `unfinished` ({"id"}), with the evidence and settings it was started with."""
    return await run_in_threadpool(SJ.resume, E, (await req.json())["id"])


@app.get("/strands/settings")
def strands_settings():
    return SJ.reader_settings(E)


@app.post("/strands/settings")
async def strands_settings_set(req: Request):
    # a private route (it sets the reader books send pages to): its body only as JSON, like every other one
    return SJ.reader_settings(E, await _body(req))


@app.post("/strands/captures/import")
async def strands_capture_import(req: Request):
    b = await req.json()
    return SJ.import_capture(E, b["jsonl"], b.get("name", "capture"))


@app.post("/strands/documents/pdf")
async def strands_pdf(req: Request):
    """{"paths", "name"?, "qa_per_page"?, "use_reader"?, "use_vision"?, "allow_hosted"?}. Without "allow_hosted": true nothing is sent to
    a reader that isn't on this computer or in the person's own network."""
    b = await req.json()
    if b.get("use_reader", True) and (reader := SJ._reader(E)) and reader.get("model"):
        await run_in_threadpool(routes_data._may_read, reader, b)
    return SJ.read_pdfs(E, b)


@app.post("/strands/documents/{did}/delete")
def strands_doc_delete(did: str):
    SJ._stores(E)[1].delete(did)
    return {"ok": True}


@app.post("/strands/plan")
async def strands_plan(req: Request):
    """What /strands/build with the same body would do, without doing it: {"examples", "held_out", "tokens", "steps" (at most, when
    "until" is "learned"), "batch", "seconds": [low, high], "memory", "fits", "text", "warnings", "settings", …}
    (strand_jobs.plan_training). "preset": "quick", "balanced" or "thorough", next to any setting of strand_jobs.OPTIONS."""
    return await run_in_threadpool(SJ.plan, E, await req.json())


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
    E.unchanged_by_hand()
    return await run_in_threadpool(SJ.apply, E, sid, b.get("mode", "live"), _number(b, "k", 1.0, float))


@app.post("/strands/{sid}/refit")
async def strand_refit(sid: str, req: Request):
    return SJ.refit(E, sid, await req.json())


@app.post("/strands/{sid}/try")
async def strand_try(sid: str, req: Request):
    """Both answers, or with "stream": true a job whose result they are."""
    b = await req.json()
    return await run_in_threadpool(SJ.start_try if b.get("stream") else SJ.try_strand, E, sid, b["prompt"], _number(b, "max_new", 120, int, 1),
                                   _number(b, "k", 1.0, float))


@app.post("/strands/{sid}/export")
def strand_export(sid: str):
    return {"path": SJ._stores(E)[0].export(sid, E.data_dir / "strand-exports")}


@app.post("/strands/{sid}/adapter")
async def strand_adapter(sid: str, req: Request):
    """Write a strand of any model as a LoRA file for llama-server --lora, in a folder with a README and a start script:
    {"name"?, "k"? (strength), "peft"?: true for transformers' format too (Qwen4 and GLM-5.3), "folder"?, "form"?: "full" for a
    whole copy of the model with the strand built in, instead of an "adapter"}. A whole copy takes minutes, so it is a job, whose
    result this is; for it also "quant"? (its size: GET /export/sizes) and "register"? (true: add it to Ollama)."""
    from .big import adapter
    b = await req.json()
    k = None if b.get("k") is None else _number(b, "k", 1.0, float)
    form, quant = str(b.get("form") or "adapter"), E._quant(b.get("quant"))
    write = functools.partial(adapter.export_strand, E, sid, b.get("folder"), b.get("name"), k, bool(b.get("peft")), form, quant=quant)
    if form != "full":
        return await run_in_threadpool(write)
    E.require()
    SJ._stores(E)[0].get(sid)
    return E.run_job("export", lambda job: write(register=bool(b.get("register")), job=job))


@app.post("/strands/import")
async def strand_import(req: Request):
    """A strand from a file: one Periscope exported, or a LoRA adapter for the open model (.gguf, or a PEFT folder)."""
    path = Path((await req.json())["path"]).expanduser()
    if path.is_dir() or path.suffix.lower() == ".gguf":
        from .big import adapter
        return await run_in_threadpool(adapter.import_adapter, E, path)
    return SJ._stores(E)[0].import_file(str(path))


@app.post("/strands/{sid}/delete")
def strand_delete(sid: str):
    if any(e.get("op") == "strand" and e.get("strand") == sid for e in (E.project or {}).get("edits", [])):
        raise RuntimeError("This strand is merged into the loaded model's weights. Remove its edits in Weights first "
                           "(or export the model), then delete it.")
    if (getattr(E, "strand_live", None) or {}).get("id") == sid:
        E.unchanged_by_hand()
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


class Refused(Exception):
    """A request Periscope won't carry out as asked (exporting a pack built from personal copies of books without
    "force", deleting a pack that isn't empty): answered as HTTP 403 with the reason."""


@app.exception_handler(Refused)
async def on_refused(request: Request, exc: Refused):
    return JSONResponse({"error": str(exc)}, status_code=403)


# Who may call the private routes below. Vision (URLSession), scripts and the command line send no Origin header;
# a web page open in the person's browser always sends one on a cross-site request and on every POST. These routes
# read and change private packs, the teacher (and its key) and the loaded model, so a request from a web page is
# refused, its CORS preflight included, whatever the app-wide CORS setting allows: only pages from this machine
# (http://127.0.0.1 or http://localhost, any port) and the desktop app's own file:// pages may call them.
# $PERISCOPE_ALLOWED_ORIGINS adds more (comma-separated, e.g. "http://192.168.1.20:3000"). /lora covers the LoRA
# recipes, adapter evaluations and cloud training, including the route that saves cloud credentials. A request whose
# Host header names a domain (anything with a dot that isn't an IP address, localhost or a host in
# $PERISCOPE_ALLOWED_ORIGINS) is refused too: that is a page that pointed its own domain at 127.0.0.1 (DNS
# rebinding), whose requests carry no Origin header (see host_allowed). /helpers and /reader are the Workshop's
# helper picker (Periscope's teacher and reader, their keys, and listing a server's models with a saved key);
# /strands/settings writes the same reader setting; the other /strands routes hold what a person teaches (their chats
# and documents, and what the model answers to them).
PRIVATE_PREFIXES = ("/packs", "/teacher", "/fingerprint", "/engram", "/v1", "/variants", "/godot", "/lora",
                    "/helpers", "/reader", "/strands", "/convert", "/data", "/hub")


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


def _allowed_origin_hosts() -> set[str]:
    """The host names of the origins in $PERISCOPE_ALLOWED_ORIGINS (lowercase)."""
    import urllib.parse
    out = set()
    for o in os.environ.get("PERISCOPE_ALLOWED_ORIGINS", "").split(","):
        o = o.strip()
        if not o:
            continue
        try:
            h = urllib.parse.urlsplit(o if "//" in o else "//" + o).hostname
        except ValueError:
            h = None
        if h:
            out.add(h.rstrip(".").lower())
    return out


def host_allowed(host: str | None) -> bool:
    """Whether a request's Host header is one a web page can't make the browser send to this engine. A page can
    point its own domain at 127.0.0.1 (DNS rebinding); its requests then carry no Origin header (to the browser they
    are same-origin) but do carry its domain as Host. Allowed: no Host at all, an IP address, localhost or a name
    under .localhost, a name with no dot (this computer's own name; what test clients send: nobody can register
    one), and the host of an origin in $PERISCOPE_ALLOWED_ORIGINS. Any other name with a dot in it is refused."""
    import ipaddress
    import urllib.parse
    raw = (host or "").strip()
    if not raw:
        return True
    try:
        name = (urllib.parse.urlsplit("//" + raw).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    if name == "localhost" or name.endswith(".localhost") or "." not in name:
        return True
    return name in _allowed_origin_hosts()


def _foreign_origin(request: Request) -> bool:
    """Whether the request comes from a web page that may not call the private routes: an Origin header that
    origin_allowed refuses, or a Host header that host_allowed refuses (a page that pointed its own domain at this
    machine). Vision, scripts and the command line send no Origin and address 127.0.0.1 or localhost."""
    origin = request.headers.get("origin")
    return (origin is not None and not origin_allowed(origin)) or not host_allowed(request.headers.get("host"))


def _private_job(job) -> bool:
    """Whether a job belongs to the private routes: any job the knowledge-pack runner started (packs/jobs.py: packs,
    books, the Godot docs, Godot, variants, benchmarks, training exports, LoRA recipes and evaluations, cloud
    fetches), whose results can hold book titles, code, model answers and file paths."""
    return isinstance(job, PJ.PackJob) or str(getattr(job, "kind", "")).startswith(
        ("pack-", "variant-", "godot-", "lora-", "cloud-", "convert", "data-", "strand", "try", "pdf"))


def _private_job_path(path: str) -> bool:
    """Whether `path` is GET /jobs/{id} or POST /jobs/{id}/stop for a job of the private routes (_private_job)."""
    if not path.startswith("/jobs/") or E is None:
        return False
    j = getattr(E, "jobs", {}).get(path[len("/jobs/"):].strip("/").split("/")[0])
    return j is not None and _private_job(j)


@app.middleware("http")
async def guard_private_routes(request: Request, call_next):
    # Outside CORSMiddleware, so a refusal carries no Access-Control-Allow-Origin and the page can't read it.
    # The Host check covers a page that pointed its own domain at 127.0.0.1 (DNS rebinding): no Origin header then.
    origin = request.headers.get("origin")
    path = request.url.path
    if _is_private(path) or _private_job_path(path):
        what = "jobs of the pack" if path.startswith("/jobs/") else path.split("/")[1]
        if origin is not None and not origin_allowed(origin):
            return JSONResponse({"error": f"Periscope's {what} routes don't answer web pages (this request came from "
                                          f"{origin}). Set $PERISCOPE_ALLOWED_ORIGINS to allow one."}, status_code=403)
        host = request.headers.get("host")
        if not host_allowed(host):
            return JSONResponse({"error": f"Periscope's {what} routes answer only requests addressed to this computer "
                                          f"(127.0.0.1 or localhost); this one was addressed to {host}. Set "
                                          f"$PERISCOPE_ALLOWED_ORIGINS to allow a name."}, status_code=403)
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
    raise ValueError(f'"{key}" must be true or false')      # the value isn't quoted: it may be a key pasted there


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
    max_facts, max_pages = _number(b, "max_facts", 40, int, 1), _number(b, "max_pages", 200, int, 1)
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
    max_facts, verify = _number(b, "max_facts", 40, int, 1), _flag(b, "verify", True)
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
    seed, frac, force = _number(b, "seed", 1), _number(b, "control_frac", 0.1, float, 0, 0.9), _flag(b, "force", False)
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
    n, seed, recipe = _number(b, "n_per_fact", 24, int, 1), _number(b, "seed", 0), str(b.get("recipe") or "v1")
    per_call, force = _number(b, "facts_per_call", 4, int, 1), _flag(b, "force", False)
    return PJ.start(E, "pack-augment", lambda job: PJ.augment(
        pack, teacher, n_per_fact=n, seed=seed, recipe=recipe, facts_per_call=per_call, log=job.line, force=force),
        pack)


@app.post("/packs/{key}/score")
async def pack_score(key: str, req: Request):
    """Job. {"target": {"base_url", "model", "kind", "api_key_env", ...}} (or those fields at the top level, with
    "target_url" for base_url), "thinking": false | true | "off" | "on" | "both", "judge": false | true (the
    teacher) | {teacher fields}, "limit", "conditions": ["closed", "retrieval"] or "closed,retrieval", "parallel",
    "fingerprint": a GGUF path or id, "base_card": a scorecard id, "allow_hosted": false}. The result is the
    scorecard without its items (GET /packs/{key}/scorecards/{id} has them), plus "privacy_warnings". A "thinking"
    or "conditions" it can't read is a 400. A pack built from personal copies of books has its test questions (and,
    for retrieval, its facts) sent only to a model and a judge on your machines unless "allow_hosted": 403 when
    their URL or model name alone says otherwise, and the job asks Vision about its routes before any request."""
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
    limit = _number(b, "limit", None, int, 1)
    parallel = _number(b, "parallel", 4, int, 1, 64)
    allow_hosted = _flag(b, "allow_hosted", False)
    who = [("model being scored", target)] + ([("judge", judge)] if judge is not None else [])
    _refuse_hosted([key], who, allow_hosted, "its test questions")

    def work(job):
        # asked again in the job, where a Vision route counts as yours only when Vision says it is private
        warnings = PJ.require_private_targets([pack], who, allow_hosted, what="its test questions")
        card = PJ.score(pack, target, conditions=conditions, thinking=thinking, judge=judge, limit=limit,
                        parallel=parallel, fingerprint=b.get("fingerprint"),
                        base_card=b.get("base_card"), cache_dir=E.data_dir, log=job.line)
        return {**PJ.brief_card(card), "privacy_warnings": warnings}
    return PJ.start(E, "pack-score", work, pack)


@app.post("/packs/{key}/compile")
async def pack_compile(key: str, req: Request):
    """Job, on the loaded model. {"steps", "rank", "alpha", "lr", "beta", "layers", "max_len" and the other settings of
    strand_jobs.OPTIONS, "score": true, "judge": false | true | {teacher fields}, "limit"}. Trains the pack in as a
    strand (left live) and scores base vs compiled; the result has "compiled", "scorecard" (no items) and "verdict". On a
    big model a compile that was stopped goes on where it was when it is asked for again ("fresh": true starts over).
    Jobs that use the loaded model (compile, promote) run one at a time, whatever their pack."""
    b = await _body(req)
    pack = _pack(key)
    E.require()
    cfg = {k: b[k] for k in SJ.OPTIONS if k in b}
    judge = None
    if b.get("judge"):
        judge = PJ.resolve_teacher(pack, b["judge"] if isinstance(b["judge"], dict) else b.get("teacher"),
                                   E._settings())
    limit = _number(b, "limit", None, int, 1)
    score = _flag(b, "score", True)
    return PJ.start(E, "pack-compile", lambda job: PJ.compile_pack(
        E, pack, cfg, score=score, judge=judge, limit=limit, job=job, log=job.line), pack)


@app.post("/packs/{key}/promote")
async def pack_promote(key: str, req: Request):
    """Job, on the loaded model. {"name": the new model's name, "register": true (Ollama), "force": false, "form": "adapter" or
    "full" (default: a full copy of a model held in memory whole, an adapter for every other)}."""
    b = await _body(req)
    pack = _pack(key)
    E.require()
    register, force = _flag(b, "register", True), _flag(b, "force", False)
    return PJ.start(E, "pack-promote", lambda job: PJ.promote(
        E, pack, str(b.get("name") or ""), register=register, force=force, log=job.line,
        form=b.get("form") or None), pack)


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
    """{"out": folder, "force": false}. A pack built from personal copies of books (licence "personal-copy") is
    refused with 403 unless "force" is true: what was read from books the person owns is for their own use."""
    from .packs.pack import holds_personal_copies
    b = await _body(req)
    pack = _pack(key)
    out = Path(str(b.get("out") or E.data_dir / "pack-exports")).expanduser()
    force = _flag(b, "force", False)
    if holds_personal_copies(pack.meta) and not force:
        raise Refused(f"{pack.name!r} holds material from personal copies of books (licence 'personal-copy'), which "
                      f"is for your own use, so it isn't exported. To back it up or move it to another machine of "
                      f"yours, send \"force\": true.")
    try:
        return {"path": _pack_store().export(pack.slug, out, force=force)}
    except OSError as e:      # a folder that can't be written: an ordinary error, nothing to do with the licence
        raise ValueError(f"Couldn't write the export to {out}: {e.strerror or e}") from None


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


# ---------------------------------------------------------------------------------------------- helpers
# The Workshop's helper picker: the helper (Periscope's teacher: proposes facts, writes tests, explains plans,
# judges), the reader (the vision model that reads PDF pages and photos of pages) and a pack's own pack.json
# "teacher" and "reader". API keys are only ever shown masked; a key typed to list a server's models is used for that
# one request and never stored or sent back.


def _text_fields(b: dict, keys) -> dict:
    """The fields of `b` named in `keys` that are present, each text or null (ValueError naming the field, never
    echoing its value: it may be a key)."""
    out = {}
    for k in keys:
        if k in b:
            if b[k] is not None and not isinstance(b[k], str):
                raise ValueError(f'"{k}" must be text')
            out[k] = b[k]
    return out


@app.get("/helpers")
def helpers_get(pack: str | None = None):
    """Every helper at once, with where each runs (no network calls): {"vision_url", "teacher": {"base_url",
    "model", "api_key" (masked), "api_key_env", "is_vision", "saved", "default_url", "privacy"}, "reader": {"saved",
    "base_url", "model", "api_key" (masked), "api_key_env", "default_url", "privacy"}, "pack": null | {"slug",
    "name", "personal_copy", "teacher", "reader", "book_readers"}}. ?pack=<slug> adds that pack's own helpers (404 for
    no such pack). privacy: {"where": "this computer" | "your network" | "vision" | "hosted", "local", "host",
    "warning", "via"} (jobs.helper_privacy, jobs.helpers_overview)."""
    p = _pack(pack) if pack else None
    return PJ.helpers_overview(E._settings(), p)


@app.post("/helpers/models")
async def helpers_models(req: Request):
    """{"base_url" (required, http/https), "api_key_env"?, "api_key"? (typed: used for this one request, never stored
    or sent back), "for"?: "teacher" | "reader"} -> {"base_url", "reachable", "error", "models": [ids] | null,
    "routes": [{"id", "name", "main", "private"}] | null (Vision's routes)}. Lists the models a server offers without
    saving anything. With no key given, "for" naming a saved helper on the same server uses that helper's saved key
    or key variable, never on another server; with "for", that helper's own key variable sent along with another
    server isn't used either (a form still holding it). A URL with user:password@, ?query or #fragment is a 400, and
    no error quotes what was sent (jobs.list_models, jobs.check_base_url)."""
    b = await _body(req)
    f = _text_fields(b, ("base_url", "api_key", "api_key_env", "for"))
    settings = E._settings()
    return await run_in_threadpool(PJ.list_models, f.get("base_url"), f.get("api_key"), f.get("api_key_env"),
                                   (f.get("for") or "").strip() or None, settings)


@app.post("/reader")
async def reader_set(req: Request):
    """{"base_url", "model", "api_key"?, "api_key_env"?} or {"clear": true} -> Periscope's reader, as GET /helpers
    shows it. Saved in settings.json "reader", the same setting the Strands screen uses, by POST /teacher's rules: the
    URL must be http(s), the key is shown masked, a masked key sent back keeps the stored one, and another server
    forgets the stored key and key variable unless new ones are sent (the one saved, sent again, isn't new). While
    none is saved, a key or key variable alone is a 400. {"clear": true} removes it: books read pages with the helper
    again, and the Strands screen shows its default (jobs.reader_settings)."""
    b = await _body(req)
    if _flag(b, "clear", False):
        return PJ.reader_settings(E, clear=True)
    fields = _text_fields(b, ("base_url", "model", "api_key", "api_key_env"))
    if not fields:
        raise ValueError('Send the reader as "base_url" and "model" (and "api_key_env", the name of an environment '
                         'variable holding its key, if it needs one), or "clear": true to stop using one.')
    return PJ.reader_settings(E, fields)


@app.post("/packs/{key}/helpers")
async def pack_helpers_set(key: str, req: Request):
    """{"teacher": {"base_url", "model", "api_key_env"} | null, "reader": {...} | null} (a field left out is unchanged;
    null removes it) -> the pack's helpers, as GET /helpers?pack= shows them. Writes pack.json's own "teacher" /
    "reader" with only base_url, model and api_key_env, as a pack.json change (version + 1, a history line). An
    "api_key" is refused with 400: pack.json goes with the pack when it is exported or backed up. So are a base_url
    with user:password@, ?query or #fragment, and an api_key_env saved for another server (Periscope's helper or
    reader, or this pack's own: jobs.set_pack_helpers). 404 for no such pack; 403 while a job is working on the pack
    (its own later write of pack.json would undo the change). pack.json is read again once the pack's lock is held,
    so what a job that just finished wrote is kept."""
    b = await _body(req)
    pack = _pack(key)
    lock = PJ._pack_lock(pack)
    if not lock.acquire(blocking=False):
        raise Refused(f"A job is working on {pack.name!r} right now, so its helpers weren't changed. Try again when "
                      f"the job has finished.")
    try:
        with _NotFoundAs404():
            PJ._reload(pack)        # what a job that finished just now wrote, so this change doesn't undo it
        settings = E._settings()
        PJ.set_pack_helpers(pack, b, by=str(b.get("by") or "user"), settings=settings)
    finally:
        lock.release()
    return PJ.pack_helpers(pack, settings)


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


# ---------------------------------------------------------------------------------------------- books, the Godot docs, Godot, variants
# What the app's Workshop screen and Vision's periscope tool call to make a private variant of a model file: books
# the person owns read into packs (never DRM-protected ones; book pages only to a model on their machines unless
# "allow_hosted"), the official Godot docs pack, a real Godot binary as the judge of code, and variants (a model file
# plus packs, kept as a recipe and rebuilt on a newer base). The work is in packs/jobs.py, packs/books.py,
# packs/godot.py, packs/godot_docs.py and packs/variant.py; slow work runs as a job (GET /jobs/{id}). Builds that
# train use the loaded model, so they share the one-at-a-time model lock with compile and promote. A request body
# can't name a Godot program to run (only $GODOT_BIN, Periscope's own copy or godot on PATH are used), code is
# always screened for risky calls before Godot runs it, and the only other text pasted into a script ("extends") must
# be a class name or a res:// path. The jobs these routes start are private too: GET /jobs/{id} refuses them to web
# pages, and GET /status leaves them out for such pages.
import re as _re  # noqa: E402
import threading as _threading  # noqa: E402


from .packs import godot as PG  # noqa: E402
from .packs import variant as PV  # noqa: E402

_GODOT_INSTALL_LOCK = _threading.Lock()
_GODOT_VERSION = _re.compile(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?-[A-Za-z0-9.]+")


@app.exception_handler(PG.GodotNotFound)
async def on_no_godot(request: Request, exc: PG.GodotNotFound):
    return JSONResponse({"error": f"{exc} Over HTTP: POST /godot/install downloads Godot {PG.DEFAULT_VERSION}.",
                         "godot": None}, status_code=503)


class _NotFoundAs404:
    """`with _NotFoundAs404():` turns "no such pack / variant / file / task" into HTTP 404."""

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        if exc is not None and isinstance(exc, (PJ.NotFound, FileNotFoundError)):
            raise PackNotFound(str(exc)) from None
        return False


def _text(b: dict, key: str, missing: str | None = None) -> str | None:
    """A text field of a request body, stripped (None when absent or empty; ValueError `missing` if required, or
    naming the field when it isn't text)."""
    v = b.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        if missing:
            raise ValueError(missing)
        return None
    if not isinstance(v, str):
        raise ValueError(f'"{key}" must be text (got {type(v).__name__})')     # not the value: it may hold a key
    return v.strip()


def _range_text(lo, hi) -> str:
    """"between 1 and 50", "at least 0" or "at most 120", by which bounds there are."""
    if lo is not None and hi is not None:
        return f"between {lo} and {hi}"
    return f"at least {lo}" if lo is not None else f"at most {hi}"


def _number(b: dict, key: str, default, kind=int, lo=None, hi=None):
    """A number field of a request body (default when absent): a JSON number or a numeric string. ValueError naming
    the field when it isn't a finite number (NaN and Infinity are refused: NaN would pass every range check, and a
    NaN time limit would switch the limit off), when `kind` is int and it has a fraction (2.9 isn't taken as 2), or
    when it is out of range. Nothing is clipped or rounded quietly."""
    v = b.get(key)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        raise ValueError(f'"{key}" must be a number (got {v!r})')
    if isinstance(v, str):
        try:
            v = int(v.strip())
        except ValueError:
            try:
                v = float(v.strip())
            except ValueError:
                raise ValueError(f'"{key}" must be a number (got {v!r})') from None
    if not isinstance(v, (int, float)):
        raise ValueError(f'"{key}" must be a number (got {v!r})')
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError(f'"{key}" must be a finite number (got {v!r})')
    if kind is int and isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f'"{key}" must be a whole number (got {v!r})')
        v = int(v)
    try:
        n = kind(v)
    except OverflowError:
        raise ValueError(f'"{key}" must be a finite number (got {v!r})') from None
    if (lo is not None and n < lo) or (hi is not None and n > hi):
        raise ValueError(f'"{key}" must be {_range_text(lo, hi)} (got {n})')
    return n


def _model_path(b: dict, missing: str) -> str:
    """The model file a body names: "model_path" (what the app sends) or "model" (variant.py's own name for it)."""
    return _text(b, "model_path") or _text(b, "model", missing)


def _variant_body(b: dict, missing: str) -> dict:
    """The body as packs/variant.py's HTTP helpers read it: the model file under "model"."""
    out = {k: v for k, v in b.items() if k != "model_path"}
    out["model"] = _model_path(b, missing)
    return out


def _godot_version(b: dict) -> str:
    v = _text(b, "version") or PG.DEFAULT_VERSION
    if not _GODOT_VERSION.fullmatch(v):
        raise ValueError(f'"version" must be a Godot release such as "4.8-stable" (got {v!r})')
    return v


def _require_godot():
    """Fail now (503, saying how to install it), not in a job, when no usable Godot is found."""
    if not PG.find_godot():
        raise PG.GodotNotFound(PG.godot_info()["error"])


@app.post("/packs/seed/godot-docs")
async def packs_seed_godot_docs(req: Request):
    """Job. {"version": "4.8-stable", "classes": "curated" (the gameplay set, default) | "all" | ["Camera3D", ...] |
    "A,B", "name": default "Godot 4.8 (official docs)", "refresh": false, "into_existing": false}. Makes or brings
    up to date the official-docs pack (no teacher, no model); the result has "slug", "name", "pack" and the counts
    (facts_added, facts_already_there, ..., "fetch": what was found, missing and failed)."""
    from .packs import godot_docs
    b = await _body(req)
    version = _godot_version(b)
    godot_docs.minor(version)
    classes = PJ.docs_classes(b.get("classes"))
    name = _text(b, "name") or f"Godot {godot_docs.minor(version)} (official docs)"
    refresh, into = _flag(b, "refresh", False), _flag(b, "into_existing", False)
    store = _pack_store()
    existing = next((p for p in store.list() if p.name == name), None)   # its jobs wait for each other
    return PJ.start(E, "pack-seed-godot-docs", lambda job: PJ.seed_godot_docs(
        store, version, classes, name=name, refresh=refresh, into_existing=into, log=job.line), existing)


@app.post("/packs/{key}/import/book")
async def pack_import_book(key: str, req: Request):
    """Job. {"paths": [EPUB, PDF, folder of page photos, .jpg/.png...], "allow_hosted": false, "reader": {"base_url",
    "model", "api_key_env"}, "teacher": {...} (fields over the pack's and Periscope's teacher), "use_teacher": true,
    "max_sections", "max_facts": 20, "use_vision": true, "verify": true}. A DRM-protected book is refused, and so is
    a reader or teacher outside the person's machines unless "allow_hosted" (only the person can agree to that); the
    job's error then says why ("Refusing to send book pages to the reader at <host>: ..."). With no reader or
    teacher named, the first local one of the pack's reader, Periscope's reader (only if one was saved: POST
    /reader), the pack's teacher and Periscope's teacher reads the pages (jobs.default_book_reader). A teacher picked
    so also proposes the facts; for a reader picked so, the first local teacher does (the pack's, then Periscope's;
    jobs.default_book_teacher), and the reader only when neither may have the book's text. A "reader" named alone
    proposes them too. "use_teacher": false proposes no facts and hands pages only to "reader", the pack's own reader
    or Periscope's saved reader, never to Periscope's teacher (photos of pages with no reader are then refused)."""
    b = await _body(req)
    pack = _pack(key)
    paths = b.get("paths") if b.get("paths") is not None else ([b["path"]] if b.get("path") else [])
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError('Send the books as "paths": a list of file or folder paths (EPUB, PDF, page photos)')
    for p in paths:
        if not Path(p).expanduser().exists():
            raise PackNotFound(f"No such book file or folder: {p}")
    reader = PJ._teacher_from(b.get("reader"), "reader")
    use_teacher = _flag(b, "use_teacher", True)
    teacher = None
    if b.get("teacher") is not None and use_teacher:
        if not isinstance(b["teacher"], dict):
            raise ValueError('"teacher" must be an object such as {"base_url": "...", "model": "..."}')
        teacher = PJ.resolve_teacher(pack, b["teacher"], E._settings())
    allow_hosted = _flag(b, "allow_hosted", False)
    if not allow_hosted:
        # Refused now (400, books' own message) when the URL alone says the pages would leave the person's machines;
        # a Vision route is judged in the job, where books asks Vision whether it is private.
        from .packs import books
        for role, who in (("reader", reader), ("teacher", teacher)):
            if who is not None and not books.reader_privacy(who)["local"]:
                try:
                    books._require_private(role, who, False, [], {})
                except books.BookError as e:     # books words it for Python callers
                    raise ValueError(str(e).replace("Pass allow_hosted=True", 'Send "allow_hosted": true')) from None
    max_sections = _number(b, "max_sections", None, int, 0) if use_teacher else 0
    max_facts = _number(b, "max_facts", 20, int, 1, 200)
    use_vision, verify = _flag(b, "use_vision", True), _flag(b, "verify", True)
    settings = E._settings()
    return PJ.start(E, "pack-book", lambda job: PJ.import_books(
        pack, paths, reader=reader, teacher=teacher, allow_hosted=allow_hosted, max_sections=max_sections,
        use_vision=use_vision, max_facts=max_facts, verify=verify, settings=settings, log=job.line,
        use_teacher=use_teacher), pack)


@app.post("/packs/{key}/delete")
async def pack_delete(key: str, req: Request):
    """Delete a pack that holds nothing yet and was only just made (a pack made for a book that was then refused).
    A pack with anything in it besides pack.json, one changed since it was made (unless made in the last few
    minutes: jobs.delete_pack_if_empty), or one a job is working on, is refused with 403: those are deleted by
    hand."""
    await _body(req)
    pack = _pack(key)
    lock = PJ._pack_lock(pack)
    if not lock.acquire(blocking=False):
        raise Refused(f"A job is working on {pack.name!r}, so it wasn't deleted.")
    try:
        with _NotFoundAs404():
            PJ._reload(pack)        # judged on what is there now: a job that finished just now may have added to it
        return PJ.delete_pack_if_empty(_pack_store(), pack)
    except PermissionError as e:
        raise Refused(str(e)) from None
    finally:
        lock.release()


@app.post("/packs/{key}/godot/verify")
async def pack_godot_verify(key: str, req: Request):
    """Job. {"timeout": seconds per Godot run}. Every GDScript block in the pack (facts, behaviours, samples.jsonl)
    checked by Godot; verdicts written into the records, nothing demoted. The result has "counts" and "items" (every
    part Godot rejected, with its errors)."""
    b = await _body(req)
    pack = _pack(key)
    timeout = _number(b, "timeout", None, float, 1, 3600)
    _require_godot()
    return PJ.start(E, "pack-godot-verify", lambda job: PJ.verify_code(pack, timeout=timeout, log=job.line), pack)


@app.post("/packs/{key}/godot/loop")
async def pack_godot_loop(key: str, req: Request):
    """Job. {"task": a task id (GET /godot/tasks), "n": 4, "generator": {"base_url", "model", "api_key_env"} (the
    model that writes the candidates; default the teacher), "teacher": {...}, "temperature": 0.7, "seed": 0,
    "reference_fallback": false}. Godot runs each candidate script; passing ones become confirmed behaviours, paired
    with a failing one. The result is godot.verified_behaviours' report (passed, failed, most_failed, added...)."""
    b = await _body(req)
    pack = _pack(key)
    task = _text(b, "task", 'Name the behaviour test: "task": "move3d_camera_relative" (see GET /godot/tasks)')
    with _NotFoundAs404():
        PJ.godot_task(task)
    n = _number(b, "n", 4, int, 1, 64)
    temperature = _number(b, "temperature", 0.7, float, 0, 2)
    seed = _number(b, "seed", 0, int)
    fallback = _flag(b, "reference_fallback", False)
    if b.get("teacher") is not None and not isinstance(b["teacher"], dict):
        raise ValueError('"teacher" must be an object such as {"base_url": "...", "model": "..."}')
    gen, _url = PJ.godot_generator(b.get("generator"), pack, b.get("teacher"), E._settings())
    _require_godot()
    return PJ.start(E, "pack-godot-loop", lambda job: PJ.teach_godot(
        pack, task, gen, n=n, temperature=temperature, seed=seed, reference_fallback=fallback, log=job.line), pack)


@app.get("/godot")
def godot_get(version: str | None = None):
    """Which Godot is used: {"binary", "version", "available", "error"?, "wanted", "min_version", "home",
    "install_url"}."""
    return PJ.godot_status(_godot_version({"version": version}))


@app.post("/godot/install")
async def godot_install(req: Request):
    """Job. {"version": "4.8-stable", "force": false}: download the official Godot build for this computer into
    Periscope's data folder (a working copy already there is kept unless "force"). One install at a time."""
    b = await _body(req)
    version, force = _godot_version(b), _flag(b, "force", False)

    def work(job):
        with _GODOT_INSTALL_LOCK:
            return PJ.install_godot(version, force=force, log=job.line)
    return PJ.start(E, "godot-install", work)


@app.get("/godot/tasks")
def godot_tasks(category: str | None = None):
    """The behaviour tests Godot runs: {"tasks": [{"id", "title", "category", "pain_point", "script", "base",
    "actions", "prompt", "checks", "max_frames"}], "categories": [...]}, in the suite's order. A task's "category" is
    the pain point it belongs to (task.json's, else godot_bench.category_of's reading of its id and title), for
    grouping. ?category= lists one category's tasks (any case; 400 naming the categories for another)."""
    from .packs import godot_bench as GB
    tasks = PG.list_tasks()
    for t in tasks:
        t["category"] = t.get("category") or GB.category_of(t)
    cats = list(dict.fromkeys(t["category"] for t in tasks))
    if category is not None and category.strip():
        want = next((c for c in cats if c.lower() == category.strip().lower()), None)
        if want is None:
            raise ValueError(f"No Godot task is in the category {category!r}; the categories are: {', '.join(cats)}")
        tasks = [t for t in tasks if t["category"] == want]
    return {"tasks": tasks, "categories": cats}


def _strict_level(b: dict) -> str | None:
    """A body's "strict": None for a plain check (absent, null, "", false); true means "typed"; else "off", "typed"
    or "all" (400 for anything else)."""
    from .packs import godot_strict as GS
    v = b.get("strict")
    if v is None or v is False or v == "":
        return None
    if v is True:
        return GS.DEFAULT_LEVEL
    if isinstance(v, str) and v.strip().lower() in GS.LEVELS_ORDER:
        return v.strip().lower()
    raise ValueError(f'"strict" must be null, {", ".join(repr(x) for x in GS.LEVELS_ORDER)} (got {v!r})')


@app.post("/godot/check")
async def godot_check(req: Request):
    """{"code": GDScript, "extends": a base class to add when it has none ("auto" guesses), "fragment": false,
    "lenient": false, "timeout", "strict": null, "warn": {}, "lint": false}: does Godot accept it? godot.check_script's
    result (ok, errors with line, message and a hint, godot3 habits, unresolved names...). Code that calls risky things
    as it loads is never run from here. "extends" must be "auto", a class name or a quoted res:// path (400 otherwise,
    before Godot runs): it is pasted into the script, where anything else could add code the risky-call screen never
    sees.

    - "strict": "typed" (or true) makes Godot itself refuse untyped declarations and unsafe access; "all" adds most
      warnings; "off" is Godot's defaults with the editor's warnings listed (godot_strict.check_strict). The result
      then also has "warnings", "strict" and "summary". "warn": {warning name: 0 ignore | 1 list | 2 fail} changes
      single warnings on top of the level ("off" when no "strict" is given). A bad level or warning name is a 400
      before Godot runs. "lenient" works only without "strict". "typed" is stricter than "correct": plenty of working
      Godot 4 fails it.
    - "lint": true adds "lint": godot_lint's static findings ({findings, counts, has_errors, text}; see POST
      /godot/lint)."""
    from .packs import godot_strict as GS
    b = await _body(req)
    code = b.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError('Send the GDScript as "code"')
    extends = PJ.godot_extends_hint(b.get("extends") if b.get("extends") not in (None, "") else b.get("extends_hint"))
    fragment = b.get("fragment") if b.get("fragment") == "auto" else _flag(b, "fragment", False)
    lenient = _flag(b, "lenient", False)
    timeout = _number(b, "timeout", None, float, 1, 600)
    strict = _strict_level(b)
    warn = b.get("warn")
    if warn in ({}, None):
        warn = None
    elif not isinstance(warn, dict):
        raise ValueError(f'"warn" must be an object such as {{"unused_variable": 2}} (got {warn!r})')
    elif strict is None:
        strict = "off"
    if strict is not None:
        if lenient:
            raise ValueError('"lenient" works only without "strict": a strict check is Godot\'s own verdict on the '
                             'whole script')
        GS.strict_settings(strict, warn)        # unknown warning names or levels: 400 now, before Godot runs
    want_lint = _flag(b, "lint", False)
    _require_godot()
    # Godot runs for up to `timeout` seconds: off the event loop, so job polling and other requests carry on
    if strict is not None:
        res = await run_in_threadpool(PJ.godot_check_strict, code, level=strict, warn=warn, extends_hint=extends,
                                      fragment=fragment, timeout=timeout)
    else:
        res = await run_in_threadpool(PJ.godot_check, code, extends_hint=extends, fragment=fragment, lenient=lenient,
                                      timeout=timeout)
    if want_lint:
        res["lint"] = PJ.godot_lint(code, base=PJ.lint_base(extends))
    return res


@app.post("/godot/lint")
async def godot_lint_route(req: Request):
    """{"code": GDScript, "base": the class a snippet with no extends line extends (a class name), "rules": [...] or
    "a,b" (default every rule)} -> {"findings": [{"line", "rule", "severity" (error | warning | info), "message",
    "hint"}], "counts": {"error", "warning", "info"}, "has_errors", "text"}. Static checks for Godot 4 mistakes
    (direction, delta, Godot 3 names, node paths, signal habits), in milliseconds and without Godot: Godot stays the
    judge of whether a script loads (POST /godot/check) and what it does (POST /godot/run)."""
    b = await _body(req)
    code = b.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError('Send the GDScript as "code"')
    return PJ.godot_lint(code, base=_text(b, "base"), rules=PJ.name_list(b.get("rules"), "rules"))


@app.get("/variants")
def variants_list():
    """Every variant, newest first: {"variants": [{slug, name, path, base, packs, method, private, builds, last,
    updated, model, model_path, verdict, outputs}], "root"}."""
    store = _pack_store()
    return {"variants": PJ.variants_listing(store), "root": str(PV.variants_root(store))}


@app.get("/variants/{slug}")
def variant_get(slug: str):
    """A variant's recipe (model-variant/1, see docs/knowledge-packs.md) with "path", its folder."""
    with _NotFoundAs404():
        return PV.get_variant(_pack_store(), slug)


@app.post("/variants/inspect")
async def variants_inspect(req: Request):
    """{"model_path"}: what the model file is, whether Periscope can train it here and how (supported: "compile" for the
    families held in memory, "local-lora" for Qwen4 and GLM-5.3-Flash) or why not, and every way to a variant of it."""
    b = await _body(req)
    path = _model_path(b, 'Name the model file: "model_path": "/path/to/model.gguf"')
    with _NotFoundAs404():
        return await run_in_threadpool(PV.inspect_model, path, cache_dir=E.data_dir)   # reads (and hashes) the file


@app.post("/variants/plan")
async def variants_plan(req: Request):
    """{"model_path", "packs": [...] or "a,b", "name", "cfg", "teacher": {base_url, model}, "target_url",
    "target_model", "register", "full_copy": false}: the plan (variant.plan): method, steps with commands, what is missing,
    warnings. "full_copy": besides an adapter, write the whole model with the adapter built in. Changes nothing."""
    b = _variant_body(await _body(req), 'Name the model file: "model_path": "/path/to/model.gguf"')
    with _NotFoundAs404():
        return await run_in_threadpool(PV.http_plan, b, _pack_store(), data=E.data_dir, engine=E)


@app.post("/variants/build")
async def variants_build(req: Request):
    """Job. {"name", "model_path", "packs", "register" (default: if Ollama is installed), "force": false, "cfg",
    "recompile", "replace", "target_url", "target_model", "full_copy"}. A compile build trains on the loaded model, so it waits
    for any compile or promote (one at a time); a retrieval build records the recipe at once."""
    b = _variant_body(await _body(req), 'Name the model file: "model_path": "/path/to/model.gguf"')
    with _NotFoundAs404():
        return await run_in_threadpool(PV.start_build, E, b, _pack_store())


@app.post("/variants/{slug}/rebuild")
async def variants_rebuild(slug: str, req: Request):
    """Job. {"model_path": the newer base file, "register", "force", "recompile", "cfg", "target_url",
    "target_model", "full_copy"}: the variant made again on a new base, with its packs at their current versions."""
    b = _variant_body(await _body(req), 'Name the new base model file: "model_path": "/path/to/model.gguf"')
    with _NotFoundAs404():
        return await run_in_threadpool(PV.start_rebuild, E, slug, b, _pack_store())


@app.post("/variants/{slug}/eval")
async def variants_record_eval(slug: str, req: Request):
    """{"report": the adapter-eval/1 report `lora eval` returned, the path of the JSON it saved, or "latest" (the
    newest eval-<time>.json in the variant's LoRA recipe folder)}: record the verdict (keep the adapter or not) in an
    external-lora variant (variant.record_eval). Returns the output entry it added. 400 for a report that isn't one,
    has no verdict or is about another LoRA recipe, or a variant with no LoRA recipe; 404 for no such variant or
    report file."""
    b = await _body(req)
    with _NotFoundAs404():
        return await run_in_threadpool(PV.http_record_eval, slug, b, _pack_store())


@app.post("/variants/explain")
async def variants_explain(req: Request):
    """{"plan": a plan from POST /variants/plan} (or {"model_path", "packs"} to plan first), "teacher": {...},
    "use_teacher": true, "allow_hosted": false} -> {"text", "source": "teacher" | "summary", "error", "warning",
    "refused", "missing_commands"}. The teacher writes step-by-step instructions from the plan; a private plan (built
    from personal copies of books) isn't sent to a teacher outside the person's machines unless "allow_hosted":
    a route of Vision's local API server counts as on their machines only when Vision reports it as private
    (jobs.explain_variant)."""
    b = await _body(req)
    plan = b.get("plan")
    if plan is None and (b.get("model_path") or b.get("model")):
        with _NotFoundAs404():
            plan = await run_in_threadpool(PV.http_plan, _variant_body(b, "Name the model file"), _pack_store(),
                                           data=E.data_dir, engine=E)
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        raise ValueError('Send the plan from POST /variants/plan as "plan"')
    teacher = None
    if _flag(b, "use_teacher", True):
        if b.get("teacher") is not None and not isinstance(b["teacher"], dict):
            raise ValueError('"teacher" must be an object such as {"base_url": "...", "model": "..."}')
        teacher = PJ.resolve_teacher(None, b.get("teacher"), E._settings())
    # the teacher may take a minute to write it (and Vision is asked whether its route is private): off the event
    # loop, so job polling and other requests carry on
    return await run_in_threadpool(PJ.explain_variant, plan, teacher, allow_hosted=_flag(b, "allow_hosted", False))


# ---------------------------------------------------------------------------------------------- the Godot tiers
# The manual's best practices, Godot's official demo projects, the game-feel catalog, the Godot suite's own reference
# answers, pack-wide lint (all jobs), and the game-feel checklist. The work is in packs/jobs.py over
# packs/godot_manual.py, godot_demos.py, game_feel.py, suite_seed.py and godot_lint.py. Seeds that run long Godot
# batches (demos checked by Godot, the suite's references, game feel with references) take the one-at-a-time lock
# compile and promote use, as well as their pack's lock. No body names a Godot program or a folder to write: Godot is
# $GODOT_BIN, Periscope's own copy or godot on PATH, and packs live under $KNOWLEDGE_PACKS.
_MANUAL_PAGE = _re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*\.rst")


def _manual_pages(b: dict) -> list[str] | None:
    """"pages": manual paths such as "tutorials/best_practices/scene_organization.rst" (relative, .rst, no "..")."""
    pages = PJ.name_list(b.get("pages"), "pages")
    for p in pages or []:
        if not _MANUAL_PAGE.fullmatch(p) or ".." in p.split("/"):
            raise ValueError(f'"pages" must be manual paths such as "tutorials/best_practices/scene_organization.rst" '
                             f'(got {p!r})')
    return pages


def _task_ids(b: dict, key: str = "tasks") -> list[str] | None:
    """A body's Godot task ids ("tasks": [...] or "a,b"); 404 naming the tasks there are for one that doesn't exist."""
    ids = PJ.name_list(b.get(key), key)
    with _NotFoundAs404():
        for t in ids or []:
            PJ.godot_task(t)
    return ids


@app.post("/packs/seed/godot-manual")
async def packs_seed_godot_manual(req: Request):
    """Job. {"version": "4.8-stable", "pages": [manual paths] or "a,b" (default: the best-practice pages and a few
    others), "discover": false (also every page the manual lists under best_practices/), "refresh": false,
    "into_existing": false, "name": default "Godot 4.8 (official docs)", "seed": 1, "control_frac": 0.1, "max_rules":
    60 (rule sentences kept per page; the rest are recorded), "sources": true (store the cleaned pages), "check": true
    (Godot checks the code samples when one is found)}. The manual's best practices into the official-docs pack: no
    teacher, no model. The result has "summary_line", the counts (facts_added, samples_added, samples_checked,
    samples_flagged_godot3, probes...), "withdrawn_facts", "pages", "fetch" and "checked" (False when no Godot
    checked the samples). A same-named pack the docs didn't make needs "into_existing" (the job's error says so)."""
    from .packs import godot_docs
    b = await _body(req)
    version = _godot_version(b)
    name = _text(b, "name") or f"Godot {godot_docs.minor(version)} (official docs)"
    pages = _manual_pages(b)
    discover, refresh, into = _flag(b, "discover", False), _flag(b, "refresh", False), _flag(b, "into_existing", False)
    seed = _number(b, "seed", 1, int)
    frac = _number(b, "control_frac", 0.1, float, 0, 0.9)
    max_rules = _number(b, "max_rules", None, int, 1, 10000)
    sources, check = _flag(b, "sources", True), _flag(b, "check", True)
    store = _pack_store()
    existing = next((p for p in store.list() if p.name == name), None)   # its jobs wait for each other
    return PJ.start(E, "pack-seed-godot-manual", lambda job: PJ.seed_godot_manual(
        store, version, pages, name=name, discover=discover, refresh=refresh, into_existing=into, seed=seed,
        control_frac=frac, max_rules=max_rules, store_sources=sources, check=check, log=job.line), existing)


@app.post("/packs/seed/godot-demos")
async def packs_seed_godot_demos(req: Request):
    """Job. {"pack": the pack to import into, as the command line's --pack takes it: an existing pack's slug, id or
    folder name, else a pack name (the pack of that name, made if it isn't there), "name": the same as "pack" (give
    one, or both the same), default "Godot 4.8 (official demos)", "version": "4.8-stable", "ref": a branch or tag of
    godot-demo-projects (default: the one matching the version), "demos": "curated" (default) | "all" | ["2d/platformer",
    ...] or "a,b", "verify": true (Godot checks every script in its own project; 503 now when there is no Godot),
    "reverify": false, "refresh": false, "jobs": demos checked at once (default up to 4), "max_behaviour_lines": 250}.
    A ref of another major version is a 400 before anything is fetched. The result is godot_demos.import_demos'
    summary: ref, commit, demos, refused ([{demo, why}]), scripts_unfinished, samples_added, behaviours_added,
    behaviours_rejected_by_godot, behaviours_restored, behaviours_requests_rewritten,
    behaviours_duplicates_set_aside, failing..."""
    from .packs import godot_demos as GDm
    b = await _body(req)
    version = _godot_version(b)
    ref = _text(b, "ref")
    if ref is not None and not _re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", ref):
        raise ValueError(f'"ref" must be a branch or tag name such as "4.8" (got {ref!r})')
    GDm._check_ref_major(ref, version)          # DemoError (400): Godot 3 code must never pass as Godot 4 code
    demos = b.get("demos")
    if isinstance(demos, str) and demos.strip().lower() in ("", "curated", "default"):
        demos = None
    elif not (isinstance(demos, str) and demos.strip().lower() == "all"):
        demos = PJ.name_list(demos, "demos")
    else:
        demos = "all"
    pack_ref, name = _text(b, "pack"), _text(b, "name")
    if pack_ref and name and pack_ref != name:
        raise ValueError(f'Name the pack once: "pack" and "name" both mean the pack to import into (got {pack_ref!r} '
                         f'and {name!r})')
    pack = None
    if pack_ref:
        try:
            pack, name = _pack_store().get(pack_ref), None   # an existing pack by slug, id or folder name
        except KeyError:
            name = pack_ref                                  # else a pack of that name, found or made
    verify, reverify, refresh = _flag(b, "verify", True), _flag(b, "reverify", False), _flag(b, "refresh", False)
    n_jobs = _number(b, "jobs", None, int, 1, 16)
    max_lines = _number(b, "max_behaviour_lines", None, int, 1, 100000)
    if verify:
        _require_godot()
    store = _pack_store()
    target = pack or next((p for p in store.list() if p.name == (name or GDm.pack_name(version))), None)
    return PJ.start(E, "pack-seed-godot-demos", lambda job: PJ.import_godot_demos(
        store, pack, version, demos, ref=ref, name=name, verify=verify, reverify=reverify, refresh=refresh,
        jobs=n_jobs, max_behaviour_lines=max_lines, log=job.line), target, uses_model=verify)


@app.post("/packs/seed/game-feel")
async def packs_seed_game_feel(req: Request):
    """Job. {"name": default "Game feel & 3Cs", "confirm": false (true confirms every catalog fact as yours),
    "with_references": true (the Godot suite's reference answers for the feel tasks as behaviours, judged by Godot
    when one is found), "seed": 1, "control_frac": 0.1, "timeout": seconds per Godot run}. The result has
    "summary_line", facts_added, confirmed, proposed ([{id, reason}]), reopened, tasks_missing and "references"
    (suite_seed's report)."""
    from .packs import game_feel as GF
    b = await _body(req)
    name = _text(b, "name") or GF.PACK_NAME
    confirm, refs = _flag(b, "confirm", False), _flag(b, "with_references", True)
    seed = _number(b, "seed", 1, int)
    frac = _number(b, "control_frac", 0.1, float, 0, 0.9)
    timeout = _number(b, "timeout", None, float, 1, 600)
    store = _pack_store()
    existing = next((p for p in store.list() if p.name == name), None)
    return PJ.start(E, "pack-seed-game-feel", lambda job: PJ.seed_game_feel(
        store, name, confirm=confirm, with_references=refs, seed=seed, control_frac=frac, timeout=timeout,
        log=job.line), existing, uses_model=refs)


@app.get("/packs/game-feel/checklist")
def packs_game_feel_checklist(topic: str | None = None, format: str = "json"):
    """The game-feel review checklist (the 3Cs and juice first; one yes/no question per catalog entry, with the Godot
    task that proves the pattern where there is one): {"text", "topic", "topics": [{id, title}]}, or the text alone
    with ?format=text. ?topic= limits it to one topic (by id or title; 400 naming the topics for another)."""
    from fastapi.responses import PlainTextResponse
    if format not in ("json", "text"):
        raise ValueError('"format" must be json or text')
    res = PJ.game_feel_checklist(topic)
    return PlainTextResponse(res["text"]) if format == "text" else res


@app.post("/packs/{key}/godot/references")
@app.post("/packs/{key}/godot/seed-references")
async def pack_godot_references(key: str, req: Request):
    """Job. {"tasks": [task ids] or "a,b" (default: the whole suite; 404 for one that doesn't exist), "verify": true
    (Godot runs every reference: confirmed only when the good script passes and the bad one fails; 503 now when there
    is no Godot; false proposes everything new), "timeout": seconds per Godot run}. The Godot suite's own reference
    answers as preference pairs in the pack (suite_seed.seed_reference_behaviours). The result has added, updated,
    confirmed, proposed ([{id, reason}]), kept_confirmed, kept_feedback, suite_problems and godot_version."""
    b = await _body(req)
    pack = _pack(key)
    tasks = _task_ids(b)
    verify = _flag(b, "verify", True)
    timeout = _number(b, "timeout", None, float, 1, 600)
    if verify:
        _require_godot()
    return PJ.start(E, "pack-godot-references", lambda job: PJ.seed_godot_references(
        pack, tasks, verify=verify, timeout=timeout, log=job.line), pack, uses_model=verify)


@app.post("/packs/{key}/lint")
async def pack_lint(key: str, req: Request):
    """Job. {"write": true}: lint every piece of GDScript in the pack's samples and behaviours (godot_lint) and record
    the findings in them ("write": false only reports). Nothing is dropped or demoted. The result has counts,
    by_rule, items (every record with findings), accepted_with_errors and rejected_flagged."""
    b = await _body(req)
    pack = _pack(key)
    write = _flag(b, "write", True)
    return PJ.start(E, "pack-lint", lambda job: PJ.lint_pack(pack, write=write, log=job.line), pack)


@app.post("/packs/{key}/godot-manual/propose")
async def pack_godot_manual_propose(key: str, req: Request):
    """Job. {"pages": [manual paths] (default: every stored manual section), "max_facts_per_section": 8, "redo":
    false (ask again about sections already read), "verify": true (the teacher checks each quote supports its fact),
    "teacher": {...}}. A teacher reads the manual sections the pack holds for the rules the rule-based reading missed;
    each fact must quote its section and is added as proposed. The result has asked, already_read, failed,
    facts_proposed, facts_added and sections_failed."""
    b = await _body(req)
    pack = _pack(key)
    pages = _manual_pages(b)
    per = _number(b, "max_facts_per_section", 8, int, 1, 100)
    redo, verify = _flag(b, "redo", False), _flag(b, "verify", True)
    if b.get("teacher") is not None and not isinstance(b["teacher"], dict):
        raise ValueError('"teacher" must be an object such as {"base_url": "...", "model": "..."}')
    teacher = PJ.resolve_teacher(pack, b.get("teacher"), E._settings())
    return PJ.start(E, "pack-godot-manual-propose", lambda job: PJ.propose_godot_manual(
        pack, teacher, pages=pages, max_facts_per_section=per, redo=redo, verify=verify, log=job.line), pack)


# ---------------------------------------------------------------------------------------------- the Godot benchmark
# How good is a model at Godot, and does context fix it (packs/godot_bench.py through jobs.godot_bench)? A benchmark
# runs hundreds of Godot checks, so it takes the one-at-a-time lock (jobs.HEAVY_KINDS). The report is saved under
# <periscope data>/godot-bench/ and read back by its id; no body names a folder or a file to read.
_ENV_NAME = _re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _target(b: dict, missing: str) -> dict:
    """The model a body names: "target": {"base_url", "model", "kind", "api_key_env"}, or those fields at the top
    level ("target_url" for base_url). An API key is never taken from a body, only the name of the environment
    variable holding it."""
    from .packs import evaluate as EV
    t = b.get("target")
    if t is not None and not isinstance(t, dict):
        raise ValueError('"target" must be an object such as {"base_url": "http://127.0.0.1:8080/v1", "model": "..."}')
    t = dict(t) if t else {k: b[k] for k in ("base_url", "model", "kind", "api_key_env") if k in b}
    if not t.get("base_url") and b.get("target_url"):
        t["base_url"] = b["target_url"]
    if "api_key" in t or "api_key" in b:
        raise ValueError('An API key is never sent in a body: name the environment variable that holds it, '
                         '"api_key_env": "MY_KEY"')
    out = {"base_url": _text(t, "base_url", missing), "model": _text(t, "model") or "",
           "kind": _text(t, "kind") or "openai", "api_key_env": _text(t, "api_key_env") or ""}
    if not out["base_url"].startswith(("http://", "https://")):
        raise ValueError(f'The model\'s base_url must start with http:// or https:// (got {out["base_url"]!r})')
    if out["kind"] not in EV.KINDS:
        raise ValueError(f'"kind" must be one of {", ".join(EV.KINDS)} (got {out["kind"]!r})')
    if out["api_key_env"] and not _ENV_NAME.fullmatch(out["api_key_env"]):
        raise ValueError(f'"api_key_env" must be an environment variable name (got {out["api_key_env"]!r})')
    return out


def _pack_keys(b: dict, key: str = "packs") -> list[str]:
    """A body's pack keys ("packs": [...] or "a,b"), each checked to exist (404 otherwise)."""
    keys = PJ.name_list(b.get(key), key) or []
    for k in keys:
        _pack(k)
    return keys


def _refuse_hosted(packs: list[str], targets, allow_hosted: bool, what: str):
    """403 now, before a job starts, when a pack built from personal copies of books would go to a model whose URL
    or model name alone says it is outside the person's machines (jobs.require_private_targets without asking
    Vision; the job asks Vision about its routes before any request)."""
    try:
        PJ.require_private_targets([_pack(k) for k in packs], targets, allow_hosted, check_vision=False, what=what)
    except PermissionError as e:
        raise Refused(str(e)) from None


@app.post("/godot/bench")
async def godot_bench_route(req: Request):
    """Job. {"target": {"base_url", "model", "kind": openai | llama-server | tensorfold, "api_key_env"} (or
    "target_url", "model", ... at the top level), "tasks": [ids] or "a,b" | "category": a pain point (default: the
    whole suite), "n": 3 tries per task and condition, "conditions": some of closed, rules, retrieval,
    rules+retrieval (default closed, rules, retrieval; with no packs the report lists retrieval under "skipped", and
    asking for it by name without packs is a 400), "packs": [keys] (for the retrieval conditions), "temperature":
    0.7, "seed": 0 (null sends none), "thinking": false, "parallel": 2, "timeout": seconds per Godot run, "max_tokens":
    3000, "request_timeout": 300, "allow_hosted": false}. Godot judges every script (503 now when there is no Godot).
    A pack built from personal copies of books is put in front of a model outside your machines only with
    "allow_hosted" (403 otherwise). The result is the godot-bench/1 report without each try's script ("id" names the
    saved report: GET /godot/bench/{id} has every try), plus "summary". One benchmark runs at a time, and not beside
    a compile or an adapter evaluation."""
    from .packs import godot_bench as GB
    b = await _body(req)
    target = _target(b, 'Name the model to benchmark: "target": {"base_url": "http://127.0.0.1:8080/v1", "model": ...}')
    tasks = PJ.bench_tasks(_task_ids(b), _text(b, "category"))
    n = _number(b, "n", 3, int, 1, 50)
    asked = PJ.name_list(b.get("conditions"), "conditions")
    conditions = asked or list(GB.DEFAULT_CONDITIONS)
    bad = [c for c in conditions if c not in GB.CONDITIONS]
    if bad:
        raise ValueError(f'"conditions" must be some of {", ".join(GB.CONDITIONS)} (got {", ".join(bad)})')
    packs = _pack_keys(b)
    if asked and any("retrieval" in c.split("+") for c in asked) and not packs:
        raise ValueError('The retrieval conditions put facts from your packs in front of the prompt: name them, '
                         '"packs": ["godot-4-8-official-docs"], or leave retrieval out of "conditions"')
    temperature = _number(b, "temperature", 0.7, float, 0, 2)
    seed = None if "seed" in b and b["seed"] is None else _number(b, "seed", 0, int)
    thinking = _flag(b, "thinking", False)
    parallel = _number(b, "parallel", 2, int, 1, 16)
    timeout = _number(b, "timeout", None, float, 1, 600)
    max_tokens = _number(b, "max_tokens", 3000, int, 16, 200000)
    request_timeout = _number(b, "request_timeout", 300, float, 1, 3600)
    allow_hosted = _flag(b, "allow_hosted", False)
    if any("retrieval" in c.split("+") for c in conditions):
        _refuse_hosted(packs, [("model being benchmarked", target)], allow_hosted, "their facts")
    _require_godot()
    store = _pack_store()
    return PJ.start(E, "godot-bench", lambda job: PJ.godot_bench(
        target, tasks=tasks, n=n, conditions=conditions, packs=packs, store=store, temperature=temperature, seed=seed,
        thinking=thinking, parallel=parallel, timeout=timeout, max_tokens=max_tokens, request_timeout=request_timeout,
        allow_hosted=allow_hosted, log=job.line))


@app.get("/godot/bench")
def godot_bench_list():
    """The saved benchmark reports, newest first: {"reports": [{"id", "model", "created", "overall": {condition:
    rate}, "tasks", "conditions", "path"}], "dir"}. A file there that can't be read as a report comes last with
    "error"."""
    from .packs import godot_bench as GB
    return {"reports": PJ.bench_reports(), "dir": str(GB.reports_dir())}


@app.get("/godot/bench/compare")
def godot_bench_compare(a: str, b: str):
    """?a=ID&b=ID: what changed from report a to report b: per task and condition the rates and delta, fixed_checks
    and new_failures (or "checks_note" when no script ran on one side, so checks weren't compared), the overall
    rates, the tasks that got better or worse, and notes on settings that differ."""
    with _NotFoundAs404():
        return PJ.bench_compare(a, b)


@app.get("/godot/bench/{report_id}")
def godot_bench_get(report_id: str):
    """A saved benchmark report (godot-bench/1) with every try's script, by its id from GET /godot/bench."""
    with _NotFoundAs404():
        return PJ.bench_report(report_id)


@app.post("/godot/run")
async def godot_run_route(req: Request):
    """{"task": a task id (GET /godot/tasks), "code": the candidate script, "timeout": seconds, at most 120,
    "allow_risky": false}: run the task's behaviour test on it in Godot. godot.run_task's result ("ok", "checks",
    "failed", "summary"...) plus "feedback" (the failed checks in words).

    Risky calls (files, network, programs) need two things: the task's task.json must allow them (a save/load task
    allows FileAccess), and the body must say "allow_risky": true. Godot doesn't keep a script's files to its
    sandboxed user:// folder: a script allowed FileAccess or DirAccess can read, write and delete any file your
    account can. So without "allow_risky" such a script isn't run (403, naming the calls); send it only for code you
    have read. A risky call the task doesn't allow keeps the script from running either way (the result says why,
    with "stage": "refused")."""
    b = await _body(req)
    task = _text(b, "task", 'Name the behaviour test: "task": "move3d_camera_relative" (see GET /godot/tasks)')
    code = b.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError('Send the script as "code"')
    timeout = _number(b, "timeout", None, float, 1, 120)
    allow_risky = _flag(b, "allow_risky", False)
    with _NotFoundAs404():
        PJ.godot_task(task)
    _require_godot()
    try:
        return await run_in_threadpool(PJ.godot_run_task, task, code, timeout=timeout, allow_risky=allow_risky)
    except PermissionError as e:
        raise Refused(str(e)) from None


# ---------------------------------------------------------------------------------------------- private LoRA
# Training exports, LoRA recipes and adapter evaluations (packs/train_export.py, lora_recipe.py, adapter_eval.py
# through jobs.py). Nothing here uploads anything: exports, recipes and evaluation reports are folders on this machine
# (never inside a pack's folder; an export never into a folder of other files), and an evaluation sends a pack's test
# questions only to the model servers named, which must be on the person's machines when the pack holds personal
# copies of books unless "allow_hosted". An evaluation switches a server's adapter and runs the Godot benchmark twice,
# so it takes the one-at-a-time lock.


def _folder(b: dict, key: str, missing: str | None = None) -> str | None:
    """A folder a body names: absolute or ~/... (a relative path would land wherever the engine was started)."""
    v = _text(b, key, missing)
    if v is None:
        return None
    if not Path(v).expanduser().is_absolute():
        raise ValueError(f'"{key}" must be an absolute folder path (or start with ~/), got {v!r}')
    return v


@app.post("/packs/training-export")
async def packs_training_export(req: Request):
    """Job. {"packs": [keys] or "a,b", "out": the folder to write (absolute; default <periscope
    data>/training-exports/<packs>), "prefs": true, "facts": true, "replay": a JSONL of general chats to mix in,
    "system": a system prompt, "seed": 0, "holdout": true, "max_examples", "format": messages | sharegpt | alpaca}.
    Writes train.jsonl, prefs.jsonl, heldout.json, dropped.jsonl and manifest.json for an outside LoRA trainer. Nothing
    is sent anywhere; packs built from personal copies of books are exported for your private training only (the
    manifest's "private"). "out" may not be inside a pack's folder, and must be a new or empty folder or an earlier
    training export (its manifest.json is training-export/1), which is brought up to date: a folder holding other
    files is a 400, so no file of yours is overwritten. The result is the manifest plus "summary"."""
    from .packs import train_export as TE
    b = await _body(req)
    packs = _pack_keys(b)
    if not packs:
        raise ValueError('Name the packs to export: "packs": ["godot-4"]')
    out = _folder(b, "out") or str(E.data_dir / "training-exports" / "+".join(packs))
    replay = _folder(b, "replay")
    if replay is not None and not Path(replay).expanduser().is_file():
        raise PackNotFound(f"No such replay file: {replay}")
    fmt = _text(b, "format") or "messages"
    if fmt not in TE.FORMATS:
        raise ValueError(f'"format" must be one of {", ".join(TE.FORMATS)} (got {fmt!r})')
    prefs, facts, holdout = _flag(b, "prefs", True), _flag(b, "facts", True), _flag(b, "holdout", True)
    seed = _number(b, "seed", 0, int)
    max_examples = _number(b, "max_examples", None, int, 0)
    system = _text(b, "system")
    store = _pack_store()
    holder = PJ.inside_a_pack(store, Path(out))
    if holder is not None:
        raise ValueError(f"{out} is inside the pack {holder.name!r}: a training set written there would travel with "
                         f"that pack's export. Choose a folder outside your packs.")
    problem = PJ.export_folder_problem(out)          # the job checks again before it writes
    if problem:
        raise ValueError(problem)
    return PJ.start(E, "pack-training-export", lambda job: PJ.training_export(
        packs, out, store=store, prefs=prefs, facts=facts, replay=replay, system=system, seed=seed, holdout=holdout,
        max_examples=max_examples, fmt=fmt, log=job.line), lock_key="folder:" + str(Path(out).expanduser().resolve()))


@app.post("/lora/recipe")
async def lora_recipe_route(req: Request):
    """Job. {"packs": [keys] or "a,b", "model": auto | qwen4 | glm, "base_gguf": the GGUF you serve (a path; one
    that lives on the Spark is recorded as given), "base_hf": the Hugging Face id or folder of the 16-bit checkpoint,
    "route": auto | gguf | lora16 | merge (Qwen4) | cloud (GLM), "out": a new or empty folder (absolute; default
    <first pack's root>/_lora/<slug>/), "cfg": {hyperparameters, export options, paths}}. Writes a recipe folder to
    copy to the Spark or a rented GPU box: data/, train_lora.py, convert_and_serve.sh, README.md, recipe.json.
    Nothing is uploaded. The result is recipe.json with "path", "notes" and "warnings"."""
    from .packs import lora_recipe as LR
    b = await _body(req)
    packs = _pack_keys(b)
    if not packs:
        raise ValueError('Name the packs to train on: "packs": ["godot-4"]')
    model = _text(b, "model") or "auto"
    if model not in ("auto",) + LR.MODELS:
        raise ValueError(f'"model" must be auto, {", ".join(LR.MODELS)} (got {model!r})')
    route = _text(b, "route") or "auto"
    routes = sorted({r for rs in LR.ROUTES.values() for r in rs})
    if route != "auto" and route not in routes:
        raise ValueError(f'"route" must be auto, {", ".join(routes)} (got {route!r})')
    cfg = b.get("cfg")
    if cfg is not None and not isinstance(cfg, dict):
        raise ValueError('"cfg" must be an object such as {"r": 16, "epochs": 2}')
    out = _folder(b, "out")
    base_gguf, base_hf = _text(b, "base_gguf"), _text(b, "base_hf")
    store = _pack_store()
    key = "folder:" + (str(Path(out).expanduser().resolve()) if out else "lora-recipes")
    return PJ.start(E, "lora-recipe", lambda job: PJ.lora_recipe(
        packs, out, store=store, model=model, base_gguf=base_gguf, base_hf=base_hf, route=route, cfg=cfg,
        log=job.line), lock_key=key)


@app.get("/lora/recipes")
def lora_recipes():
    """Every LoRA recipe under the pack roots' _lora/ folders, newest first: {"recipes": [{slug, name, model, route,
    packs, private, personal_copies, base_arch, created, updated, path, adapter}]}."""
    from .packs import lora_recipe as LR
    return {"recipes": LR.list_recipes(_pack_store())}


@app.get("/lora/recipes/{slug}")
def lora_recipe_get(slug: str):
    """One recipe's recipe.json with "path", "present" (the files in its folder outside data/) and "adapter" (its
    training summary once trained)."""
    from .packs import lora_recipe as LR
    try:
        return LR.get_recipe(_pack_store(), slug)
    except KeyError as e:
        raise PackNotFound(e.args[0] if e.args else f"No LoRA recipe {slug!r}") from None


_EVAL_TEXT = ("model", "adapter_model", "kind", "adapter_kind", "api_key_env", "adapter_api_key_env", "lora_url",
              "against_report")


@app.post("/lora/eval")
async def lora_eval_route(req: Request):
    """Job. {"url": the base model's OpenAI-compatible URL (…/v1), "model", and one of: "adapter_url" /
    "adapter_model" (a second endpoint with the adapter), "toggle_lora": true (one llama-server started with --lora;
    "lora_id", "lora_url"), "save_base_report": true (score url/model alone and save it as a base report to compare
    later), "against_report": a saved base report's id, path or "latest" (url/model are the one endpoint serving your
    model now). Also "packs": [keys], "recipe": a recipe slug or folder (its data/heldout.json decides what is held
    out; the report is saved beside recipe.json), "godot": true, "n": 3, "conditions", "godot_conditions",
    "godot_tasks", "limit", "thinking", "regression", "kind", "adapter_kind", "api_key_env", "adapter_api_key_env",
    "cache_prompt", "extra_body", "out_dir" (where reports go without a recipe; absolute; default <periscope
    data>/lora-evals), "allow_hosted": false}. A pack built from personal copies of books goes only to
    model servers on your machines unless "allow_hosted" (403 otherwise). The result is the adapter-eval/1 report
    (verdict: keep or not, with reasons) or the saved base report, plus "summary". One evaluation runs at a time,
    and not beside a benchmark or a compile.

    Checked before a job starts: "kind" and "adapter_kind" (openai, llama-server, tensorfold), "conditions" (closed,
    retrieval), "godot_conditions" (closed, rules, retrieval, rules+retrieval) and "lora_url" (http:// or https://)
    are 400s; an "against_report" that can't be found, a "recipe" that doesn't exist and "packs" that don't are
    404s. "out_dir" and a recipe folder may not be inside a pack's folder (400): a report holds the model's answers
    to the pack's questions, and would travel with that pack's export."""
    from .packs import adapter_eval as AE
    from .packs import evaluate as EV
    from .packs import godot_bench as GB
    b = await _body(req)
    d: dict = {"url": _text(b, "url", 'Name the base model\'s endpoint: "url": "http://127.0.0.1:8080/v1"')}
    if not d["url"].startswith(("http://", "https://")):
        raise ValueError('"url" must start with http:// or https://')      # not quoted back: it may be a pasted key
    for k in _EVAL_TEXT:
        if _text(b, k) is not None:
            d[k] = _text(b, k)
    if _text(b, "adapter_url") is not None:
        d["adapter_url"] = _text(b, "adapter_url")
    for k in ("adapter_url", "lora_url"):
        if d.get(k) and not d[k].startswith(("http://", "https://")):
            raise ValueError(f'"{k}" must start with http:// or https://')
    for k in ("kind", "adapter_kind"):
        if d.get(k) and d[k] not in EV.KINDS:
            raise ValueError(f'"{k}" must be one of {", ".join(EV.KINDS)} (got {d[k]!r})')
    for k in ("api_key_env", "adapter_api_key_env"):
        if d.get(k) and not _ENV_NAME.fullmatch(d[k]):
            raise ValueError(f'"{k}" must be an environment variable name (got {d[k]!r})')
    if "api_key" in b or "adapter_api_key" in b:
        raise ValueError('An API key is never sent in a body: name the environment variable that holds it '
                         '("api_key_env")')
    d["toggle_lora"] = _flag(b, "toggle_lora", False)
    d["save_base_report"] = _flag(b, "save_base_report", False)
    modes = [m for m, on in (("adapter_url/adapter_model", bool(d.get("adapter_url") or d.get("adapter_model"))),
                             ("toggle_lora", d["toggle_lora"]), ("save_base_report", d["save_base_report"]),
                             ("against_report", bool(d.get("against_report")))) if on]
    if len(modes) != 1:
        raise ValueError('Give exactly one of "adapter_url"/"adapter_model" (a second endpoint), "toggle_lora": true, '
                         '"save_base_report": true or "against_report"' + (f" (got {', '.join(modes)})" if modes else ""))
    packs = _pack_keys(b)
    if packs:                    # left out, against_report takes the saved report's packs
        d["packs"] = packs
    store = _pack_store()
    out_dir = _folder(b, "out_dir")
    if out_dir:
        d["out_dir"] = out_dir
    if b.get("recipe") not in (None, "") or b.get("recipe_dir") not in (None, ""):
        with _NotFoundAs404():
            d["recipe_dir"] = str(PJ.recipe_folder(store, _text(b, "recipe") or _text(b, "recipe_dir")))
    for k, what in (("out_dir", "a report written there"), ("recipe_dir", "the report saved beside its recipe.json")):
        holder = PJ.inside_a_pack(store, Path(d[k])) if d.get(k) else None
        if holder is not None:
            raise ValueError(f"{d[k]} is inside the pack {holder.name!r}: {what} would hold the model's answers to "
                             f"your packs' questions and travel with that pack's export. Choose a folder outside your "
                             f"packs.")
    if d.get("against_report"):
        try:
            AE.load_base_report(d["against_report"], recipe_dir=d.get("recipe_dir"), out_dir=d.get("out_dir"))
        except AE.AdapterEvalError as e:
            if not str(e).startswith("no "):     # found, but not a base report: 400 with its message
                raise
            raise PackNotFound(str(e)) from None   # "no base report ... in <folders>"
    if b.get("godot") is not None:
        d["godot"] = _flag(b, "godot", True)
    if b.get("regression") is not None:
        d["regression"] = _flag(b, "regression", True)
    if b.get("thinking") is not None:
        d["thinking"] = _flag(b, "thinking", False)
    if b.get("cache_prompt") is not None:
        d["cache_prompt"] = _flag(b, "cache_prompt", False)
    for k, lo, hi in (("n", 1, 50), ("limit", 1, 100000), ("lora_id", 0, 1000)):
        v = _number(b, k, None, int, lo, hi)
        if v is not None:
            d[k] = v
    for k, known in (("conditions", EV.CONDITIONS), ("godot_conditions", GB.CONDITIONS)):
        v = PJ.name_list(b.get(k), k)
        bad = [c for c in v or [] if c not in known]
        if bad:
            raise ValueError(f'"{k}" must be some of {", ".join(known)} (got {", ".join(bad)})')
        if v:
            d[k] = v
    tasks = _task_ids(b, "godot_tasks")
    if tasks:
        d["godot_tasks"] = tasks
    if b.get("extra_body") is not None:
        if not isinstance(b["extra_body"], dict):
            raise ValueError('"extra_body" must be an object of extra request fields')
        d["extra_body"] = b["extra_body"]
    allow_hosted = _flag(b, "allow_hosted", False)
    targets = [("base model", {"base_url": d["url"], "model": d.get("model")})]
    if d.get("adapter_url") or d.get("adapter_model"):
        targets.append(("adapter model", {"base_url": d.get("adapter_url") or d["url"],
                                          "model": d.get("adapter_model") or d.get("model")}))
    _refuse_hosted(packs, targets, allow_hosted, "their test questions and facts")
    return PJ.start(E, "lora-eval", lambda job: PJ.lora_eval(d, store=store, allow_hosted=allow_hosted, log=job.line))


# ---------------------------------------------------------------------------------------------- cloud training
# Train a LoRA recipe on rented GPUs or a hosted service and bring the adapter home (packs/cloud_train.py and
# cloud_providers/). The privacy rules live in cloud_train and are not relaxed here: nothing is uploaded without a
# consent naming the provider (the plan's consent block sent back with "uploads_ok": true, or a bare {"provider",
# "uploads_ok"}), training data holding text from books you own also needs "private_data_ok": true, a consent that no
# longer matches the plan is refused, and actions on a job record this machine didn't submit send no credentials.
# Those refusals are 403. Credentials are saved with mode 0600 and never returned or logged; a body can't change a
# provider's endpoint (base_url) either, so saved keys only ever go where the provider module sends them.
_CLOUD_FORGET_SWITCHES = ("delete_adapter", "forget_model", "forget_job")


def _cloud_provider(b: dict) -> str:
    from .packs import cloud_train as CT
    name = _text(b, "provider", 'Name the provider: "provider": "hf-jobs" (GET /lora/cloud/providers lists them)')
    known = [p["name"] for p in CT.providers()]
    if name not in known:
        raise PackNotFound(f"No cloud provider {name!r}; known: {', '.join(known)}")
    return name


def _cloud_options(b: dict) -> dict:
    o = b.get("options")
    if o is None:
        return {}
    if not isinstance(o, dict):
        raise ValueError('"options" must be an object such as {"flavor": "h100"}')
    bad = [k for k in o if k in ("base_url", "client", "runner", "creds", "consent")]
    if bad:
        raise ValueError(f'"options" can\'t set {", ".join(bad)} over HTTP (a provider\'s endpoint and credentials '
                         f'aren\'t taken from a request)')
    return dict(o)


def _cloud_recipe(b: dict) -> Path:
    with _NotFoundAs404():
        return PJ.recipe_folder(_pack_store(), _text(b, "recipe", 'Name the recipe: "recipe": its slug (GET '
                                                                  '/lora/recipes) or its folder'))


@app.get("/lora/cloud/providers")
def lora_cloud_providers():
    """Every cloud provider this copy knows: {"providers": [{name, title, key_env, docs, configured, available,
    reason, sources ({credential name: "env" | "file" | null}, never a value)}], "credentials_file"}."""
    from .packs import cloud_train as CT
    return {"providers": CT.providers(), "credentials_file": str(CT.credentials_path())}


async def _cloud_check(name: str) -> dict:
    """cloud_train.check_provider's answer ({"ok", "problems", "account"}); a provider that can't be reached (or whose
    package isn't installed) is {"ok": false, "problems": [why], "account": null}, not a failed request: what was
    asked alongside (saving the credentials, the provider's entry) still stands. The message is scrubbed of
    credentials by cloud_train."""
    from .packs import cloud_train as CT
    from .packs.cloud_providers import ProviderUnavailable
    try:
        return await run_in_threadpool(CT.check_provider, name)
    except (CT.CloudError, ProviderUnavailable) as e:
        return {"ok": False, "problems": [str(e)], "account": None}


@app.get("/lora/cloud/providers/{name}")
async def lora_cloud_provider(name: str, check: bool = False, models: bool = False):
    """One provider's entry; ?check=true also asks the provider whether the saved credentials work ({"ok",
    "problems", "account"}; a provider that can't be reached gives "ok": false with the reason in "problems"),
    ?models=true lists the bases it can tune. Both use the network; errors are scrubbed of every credential."""
    from .packs import cloud_train as CT
    entry = next((p for p in CT.providers() if p["name"] == name), None)
    if entry is None:
        raise PackNotFound(f"No cloud provider {name!r}; known: {', '.join(p['name'] for p in CT.providers())}")
    out = dict(entry)
    if check:
        out["check"] = await _cloud_check(name)
    if models:
        out["models"] = await run_in_threadpool(CT.provider_models, name)
    return out


@app.post("/lora/cloud/login")
async def lora_cloud_login(req: Request):
    """{"provider", "values": {"HF_TOKEN": "..."} (a null or empty value removes that name), "check": false}. Saves the
    provider's credentials in <periscope data>/credentials.json (mode 0600) and answers with names only: {"provider",
    "saved", "removed", "path", "configured", "sources"} (+ "check" when asked: does the provider accept them? A
    provider that can't be reached gives "ok": false with the reason in "problems"; the credentials are saved all the
    same). The values are never returned, logged or written anywhere else."""
    from .packs import cloud_train as CT
    b = await _body(req)
    name = _cloud_provider(b)
    values = b.get("values")
    if not isinstance(values, dict) or not values:
        raise ValueError('Send the credentials as "values": {"NAME": "value"} (GET /lora/cloud/providers lists each '
                         'provider\'s key_env)')
    for k, v in values.items():
        if v is not None and not isinstance(v, str):
            raise ValueError(f'The value of {k!r} must be text (or null to remove it)')
    check = _flag(b, "check", False)
    saved = await run_in_threadpool(CT.save_credentials, name, values)
    entry = next((p for p in CT.providers() if p["name"] == name), {})
    out = {**saved, "configured": entry.get("configured"), "sources": entry.get("sources")}
    if check:
        out["check"] = await _cloud_check(name)
    return out


@app.post("/lora/cloud/plan")
async def lora_cloud_plan(req: Request):
    """{"recipe": a recipe slug or folder, "provider", "options": {"flavor", "gpus", "host", "user", "port",
    "ssh_options", ...}}: what training it there would do, and exactly what would leave this machine. Nothing is
    uploaded. The plan has "supported" (and "why"), "base_model_id", "hardware", "estimate", "uploads", "notes" and
    "consent": {"text" (show it as it is), "uploads", "private_data" (the training data holds text from books you
    own: a second yes is needed), "private_books", "kept_home", "warnings", "binding", ...}. To submit, send that
    consent block back with "uploads_ok": true (and "private_data_ok": true for book text) and the same options."""
    from .packs import cloud_train as CT
    b = await _body(req)
    recipe, name, options = _cloud_recipe(b), _cloud_provider(b), _cloud_options(b)
    return await run_in_threadpool(CT.plan_job, recipe, name, options)


@app.post("/lora/cloud/submit")
async def lora_cloud_submit(req: Request):
    """{"recipe", "provider", "options" (the same as the plan's), "consent": the plan's consent block with
    "uploads_ok": true (and "private_data_ok": true when the plan's consent says "private_data"), or a bare
    {"provider", "uploads_ok": true[, "private_data_ok": true]}}. Uploads the recipe and starts training. Refused
    with 403, nothing sent, without a consent naming this provider and saying yes, without the second yes for book
    text, or when the files, destination, settings or endpoint changed since the plan was agreed. The result is the
    job record (<recipe>/cloud/jobs/<provider>-<job id>.json) with "id" for the job routes."""
    from .packs import cloud_train as CT
    b = await _body(req)
    recipe, name, options = _cloud_recipe(b), _cloud_provider(b), _cloud_options(b)
    consent = b.get("consent")
    if not isinstance(consent, dict) or not consent:
        raise Refused(f"Nothing was sent. Uploading to {name} needs your consent: POST /lora/cloud/plan, show its "
                      f"consent text, and send its consent block back as \"consent\" with \"uploads_ok\": true.")
    if consent.get("provider") != name:
        raise Refused(f"Nothing was sent. This consent names {consent.get('provider')!r}, not {name!r}: consent is "
                      f"given to one provider at a time.")
    if consent.get("uploads_ok") is not True:
        raise Refused(f"Nothing was sent. The consent doesn't say yes to uploading to {name} (\"uploads_ok\" must be "
                      f"true).")
    record = await run_in_threadpool(CT.submit_job, recipe, name, options, consent)
    rp = record.get("record_path") or record.get("record")
    return {**record, "id": Path(str(rp)).stem if rp else f"{name}-{CT.safe_id(record.get('job_id') or '')}"}


@app.get("/lora/cloud/jobs")
def lora_cloud_jobs():
    """Every cloud job this machine knows, newest first: {"jobs": [{"id", provider, job_id, state, created,
    recipe_dir, record, base_model_id, fetched, forgotten, trusted, foreign, warning}]}. A record found in a recipe
    folder that this machine didn't submit (it may have come inside someone else's pack) is listed with "foreign":
    true and a warning, and no route sends credentials for it."""
    return {"jobs": PJ.cloud_jobs(_pack_store())}


@app.get("/lora/cloud/jobs/{jid}")
async def lora_cloud_job(jid: str, refresh: bool = True, logs: int = 0):
    """{"id", "job": the record, "trusted", "foreign", "warning", "status": the provider's {"state", "progress",
    "message"} (asked with ?refresh=true, the default, for a job this machine submitted; null otherwise),
    "status_error", "logs": the last ?logs=N lines (0: none)}. A provider that can't be reached gives "status_error",
    not a failed request; every text is scrubbed of credentials."""
    from .packs import cloud_train as CT
    if logs < 0 or logs > 5000:
        raise ValueError('"logs" must be between 0 and 5000 lines')
    with _NotFoundAs404():
        row = PJ.cloud_job(_pack_store(), jid)
    record, _path = CT.load_job(row["record"])
    out = {"id": row["id"], "job": record, "trusted": row["trusted"], "foreign": row["foreign"],
           "warning": row["warning"], "status": None, "status_error": None, "logs": None}
    if row["trusted"] and refresh:
        try:
            out["status"] = await run_in_threadpool(CT.job_status, row["record"])
            out["job"] = CT.load_job(row["record"])[0]
        except CT.CloudError as e:
            out["status_error"] = str(e)
    if row["trusted"] and logs:
        try:
            out["logs"] = await run_in_threadpool(CT.job_logs, row["record"], logs)
        except CT.CloudError as e:
            out["logs_error"] = str(e)
    return out


def _trusted_job(jid: str) -> dict:
    """The cloud_jobs row for `jid`, refused (403) when this machine didn't submit it: no credentials are sent for
    a foreign record (cloud_train.adopt_job takes one in, from the command line)."""
    with _NotFoundAs404():
        row = PJ.cloud_job(_pack_store(), jid)
    if not row["trusted"]:
        raise Refused(f"No credentials are sent for this job: {row['warning']}. If you trust where it points, take it "
                      f"in with `python -m periscope.packs lora cloud adopt {row['record']}`.")
    return row


@app.post("/lora/cloud/jobs/{jid}/fetch")
async def lora_cloud_job_fetch(jid: str, req: Request):
    """Job. Download the trained adapter into <recipe>/cloud/results/<provider>-<job id>/. The result has
    "adapter_dir", "merged_dir", "files", "target_modules", "parts" (does it touch routed experts), "note" and
    "next_steps" ([{what, command}]: exact commands to get it onto the Spark and test it)."""
    from .packs import cloud_train as CT
    await _body(req)
    row = _trusted_job(jid)
    return PJ.start(E, "lora-cloud-fetch", lambda job: CT.fetch_job(row["record"]),
                    lock_key="cloud:" + str(Path(row["record"]).resolve()))


@app.post("/lora/cloud/jobs/{jid}/cancel")
async def lora_cloud_job_cancel(jid: str, req: Request):
    """Ask the provider to stop the job; the record notes it. Returns the provider's answer ({"state", "message"})."""
    from .packs import cloud_train as CT
    await _body(req)
    row = _trusted_job(jid)
    return await run_in_threadpool(CT.cancel_job, row["record"])


@app.post("/lora/cloud/jobs/{jid}/forget")
async def lora_cloud_job_forget(jid: str, req: Request):
    """{"delete_adapter" (hf-jobs: also delete the adapter repository), "forget_model", "forget_job" (fireworks: also
    delete the model / the job)}: delete what this job left at the provider (uploaded data, artifacts) where its API
    allows it. A switch sent (true or false) decides; one left out falls back to the provider's own default, which
    for hf-jobs' delete_adapter is what the job was submitted with. So {"delete_adapter": false} keeps the adapter
    repository even for a job submitted with delete_adapter. Returns {"deleted", "kept", "note"}; what was kept is
    said plainly."""
    from .packs import cloud_train as CT
    b = await _body(req)
    unknown = [k for k in b if k not in _CLOUD_FORGET_SWITCHES]
    if unknown:
        raise ValueError(f'forget takes only {", ".join(_CLOUD_FORGET_SWITCHES)} (got {", ".join(unknown)})')
    cfg = {k: _flag(b, k, False) for k in _CLOUD_FORGET_SWITCHES if b.get(k) is not None}
    row = _trusted_job(jid)
    return await run_in_threadpool(CT.forget_job, row["record"], provider_cfg=cfg or None)


# ---------------------------------------------------------------------------------------------- the engine's own OpenAI-style endpoint
# GET /v1/models and POST /v1/chat/completions on the loaded model ("<model>@compiled" with live strands on), so
# Vision, scorecards and scripts can ask it questions (see openai_api.py).
from . import openai_api  # noqa: E402

app.include_router(openai_api.router)
openai_api.bind(lambda: E)

# Models from the outside, a person's own data, and other kinds of model files: each in a file of its own, which gets the engine
# through bind() as openai_api does.
from . import routes_convert, routes_data, routes_hub  # noqa: E402

for _part in (routes_hub, routes_data, routes_convert):
    app.include_router(_part.router)
    _part.bind(lambda: E)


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
