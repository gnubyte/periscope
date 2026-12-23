"""Getting models: search, sizes, downloads (hub.py knows the sources, downloads.py brings the files).

GET  /hub/search?q=&source=hf|docker&kind=gguf|any     {"models": [{"source", "repo", "title", "by", "downloads", "likes", "updated", "gated",
                                                       "kinds", "link"}], "exact", "choice", "revision"}. A pasted link or full name gives that one model
                                                       ("exact": true), and the size it names ("choice")
GET  /hub/model?source=&repo=&revision=                a model with all its sizes, whether each fits here, and the one to take
POST /hub/download {"source", "repo", "choice", "open", "revision"}     -> {"id", "state"}
GET  /hub/downloads                                    [{"id", "repo", "choice", "state", "done", "size", "speed", "left", "note", "error", "steps", "path", …}]
POST /hub/downloads/{id}/pause | resume | remove       remove: {"files": true} deletes a finished model too
GET  /hub/token, POST /hub/token {"token"}             whether a Hugging Face token is set, and where it is from; never the token
GET  /hub/folder, POST /hub/folder {"folder"}          where downloads go
"""
from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import hub as H
from .downloads import Downloads

_engine = lambda: None  # noqa: E731
_made: dict = {}                 # {data folder: (Hub, Downloads)}


def bind(engine):
    """`engine()` gives the running engine (server.py passes `lambda: E`)."""
    global _engine
    _engine = engine


def folder(E=None) -> Path:
    """Where downloads go: the setting "download_folder", else ~/.periscope/models."""
    E = E or _engine()
    return Path((E._settings().get("download_folder") if E else None) or H.default_folder()).expanduser()


def parts() -> tuple[H.Hub, Downloads]:
    E = _engine()
    if E is None:
        raise RuntimeError("Periscope is still starting.")
    key = str(E.data_dir)
    if key not in _made:
        hub = H.Hub(E.data_dir, lambda: folder(E))
        _made[key] = hub, Downloads(hub, E.data_dir, ready=lambda d: _open(E, d), forbid=lambda paths: _in_use(E, paths))
    return _made[key]


_START = secrets.token_hex(4)


def _now(E) -> str:
    """Changes with every model that is opened, and with every start of Periscope."""
    return f"{_START}:{E.opened}"


def _open(E, d: dict):
    """Open a model that has just arrived, unless another one was opened since it was asked for: nobody wants to lose that one's work."""
    if d["kind"] == "gguf" and E.status.get("state") != "loading" and (d.get("asked") == _now(E) or E.model is None):
        E.load("", d["path"])


def _in_use(E, paths: list) -> str | None:
    now = (E.model_info or {}).get("path") if E.model is not None else None
    if now and any(os.path.realpath(p) == os.path.realpath(now) for p in paths):
        return "This model is open. Open another one first, then delete it."
    return None


@asynccontextmanager
async def _life(app):
    """With the server: what was still coming when Periscope was closed goes on, and is left in good order when it is closed."""
    if _engine() is not None:
        try:
            await run_in_threadpool(parts()[1].start)
        except Exception as e:  # noqa: BLE001 - without downloads everything else still works; the list says what is wrong when it is asked for
            print(f"The downloads could not be started: {e}", flush=True)
    yield
    for _, d in _made.values():
        await run_in_threadpool(d.stop, 3.0)


def coming() -> bool:
    """Whether a download is on its way."""
    return any(d["state"] in ("running", "waiting", "checking") for _, m in list(_made.values()) for d in m.list())


router = APIRouter(lifespan=_life)


class Wanted(BaseModel):
    source: str = "hf"
    repo: str
    choice: str
    open: bool = False
    revision: str | None = None


class Token(BaseModel):
    token: str | None = None


class Where(BaseModel):
    folder: str | None = None


class Remove(BaseModel):
    files: bool = False


@router.get("/hub/search")
def search(q: str = "", source: str = "hf", kind: str = "gguf"):
    return parts()[0].search(q, source, kind)


@router.get("/hub/model")
def model(repo: str, source: str = "hf", revision: str | None = None):
    return parts()[0].model(source, repo, revision or None)


@router.post("/hub/download")
def download(b: Wanted):
    return parts()[1].add(b.source, b.repo, b.choice, b.open, b.revision, asked=_now(_engine()))


@router.get("/hub/downloads")
def listed():
    return parts()[1].list()


@router.post("/hub/downloads/{did}/pause")
def pause(did: str):
    return parts()[1].pause(did)


@router.post("/hub/downloads/{did}/resume")
def resume(did: str):
    return parts()[1].resume(did)


@router.post("/hub/downloads/{did}/remove")
def remove(did: str, b: Remove | None = None):
    return parts()[1].remove(did, bool(b and b.files))


def _token(works: bool | None = None) -> dict:
    t, source = H.token()
    return {"set": bool(t), "from": source, "works": works, "link": H.HuggingFace(lambda: None).home + "/settings/tokens"}


@router.get("/hub/token")
def token():
    return _token()


@router.post("/hub/token")
def set_token(b: Token):
    """Keep a token after asking Hugging Face whether it knows it; {"token": null} forgets the one typed here."""
    new = (b.token or "").strip()
    if not new:
        H.save_token(None)
        return _token()
    works = H.HuggingFace(lambda: H.good_token(new)).token_works()
    if works is False:
        raise H.HubError("Hugging Face doesn’t know this token. Copy it again as a whole, or make a new one of the kind “Read”.", "token")
    H.save_token(new)
    return _token(works)


@router.get("/hub/folder")
def where():
    hub, _ = parts()
    return {"folder": str(folder()), "default": str(H.default_folder()), "free": hub.free()}


@router.post("/hub/folder")
def set_where(b: Where):
    E, old = _engine(), folder()
    st = E._settings()
    if b.folder:
        new = Path(os.path.abspath(Path(b.folder.strip()).expanduser()))
        if not new.is_dir():
            raise ValueError(f"There is no folder {new}. If it is on another drive: is that connected?")
        try:
            H._write(new / ".periscope-test", b"")
            (new / ".periscope-test").unlink()
        except OSError:
            raise ValueError(f"Periscope isn’t allowed to write in {new}. Choose another folder.") from None
        st["download_folder"] = str(new)
        if new != H.default_folder():
            st["model_folders"] = [*st["model_folders"], *([] if str(new) in st["model_folders"] else [str(new)])]     # so that the picker looks there
    else:
        st.pop("download_folder", None)
    E._save_settings(st)
    return {**where(), "before": str(old)}
