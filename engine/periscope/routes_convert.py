"""Other kinds of model files made into GGUF, and GGUF files made smaller (convert.py).

GET  /convert/look?path=     what a published model (or a .gguf) is, and the sizes it can be made in
POST /convert                {"path", "quant": "auto" or a size, "name"} -> a job; its result: {"path": the new .gguf, ...}
GET  /export/sizes           the sizes the open model can be saved in (POST /export {"form": "full", "quant"})
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import convert as C

router = APIRouter()
_engine = lambda: None  # noqa: E731
_one = threading.Lock()          # one after the other: each reads and writes as fast as the drive can


def bind(engine):
    """`engine()` gives the running engine (server.py passes `lambda: E`)."""
    global _engine
    _engine = engine


def folder(E) -> Path:
    """Where new models go: the folder downloads go to as well."""
    from .hub import default_folder
    return Path(E._settings().get("download_folder") or default_folder()).expanduser()


def given(path: str) -> str:
    """What the list of files made before goes by: the folder of a published model, or the first file of a .gguf."""
    p = Path(os.path.abspath(os.path.expanduser(path)))
    return str(C.split_parts(p)[0][0] if p.suffix.lower() == ".gguf" else C.model_folder(p))


@router.get("/convert/look")
def look(path: str):
    from .qwen35 import pick_device
    E = _engine()
    return C.look(path, folder=folder(E), device=pick_device(), made=C.made_of(E.data_dir, given(path)))


class Convert(BaseModel):
    path: str
    quant: str = "auto"
    name: str | None = None


def start(E, path: str, quant: str = "auto", name: str | None = None) -> dict:
    """`convert` as a job. What can be known beforehand is said right away: that it can't be done, or that there is no room."""
    from .engine import wait_for
    from .qwen35 import pick_device
    to, device = folder(E), pick_device()
    facts = C.look(path, folder=to, device=device, made=C.made_of(E.data_dir, given(path)))
    quant, need = C.wanted(facts, quant)
    if not next((c["have"] for c in facts["choices"] if c["quant"] == quant), None):
        C.room(facts, quant, to)

    def work(job):
        wait_for(_one, job, "Waiting until the other model is converted")
        try:
            new = C.convert(path, quant, name, folder=to, device=device, job=job, made=C.made_of(E.data_dir, given(path)))
            C.remember(E.data_dir, given(path), new["path"])
            return new
        finally:
            _one.release()
    job = E.run_job("convert", work, 5 + need / 1e8)
    return {**job, "quant": quant, "size": need, "from": facts["path"]}


@router.post("/convert")
async def convert(b: Convert):
    if not b.path.strip() or not os.path.isabs(os.path.expanduser(b.path)):
        raise C.ConvertError("Say which model: its folder, or its .gguf file, with the whole path.")
    return await run_in_threadpool(start, _engine(), b.path, b.quant, b.name)


@router.get("/export/sizes")
def export_sizes():
    return _engine().export_sizes()
