"""HTTP API for the Periscope desktop app (localhost only)."""
from __future__ import annotations

import argparse
import os
import sys
import traceback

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
    print(f"PERISCOPE_ENGINE_READY port={a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
