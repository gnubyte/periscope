"""Where what a person made of a model is kept: the names, freezes, labels, weight edits and exports of each model have a
folder of their own in the data folder's projects/.

It is called after the model. Two files can have the same name, though (everybody's fine-tune is an "unsloth.Q4_K_M.gguf"),
and one's edits must not land on the other, so each folder says in model.json whose it is, and the second model gets
another folder. (No torch in here: the Workshop's plans ask too, and those also run on the command line.)"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

OWNER = "model.json"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _whose(name: str, path, ollama: bool) -> dict:
    path = os.path.realpath(path)
    return {"name": name, "path": path, "size": os.path.getsize(path) if os.path.isfile(path) else None, "ollama": bool(ollama)}


def _is_its(folder: Path, me: dict, base: bool) -> bool:
    """Whether what is in `folder` belongs to the model `me`."""
    try:
        it = json.loads((folder / OWNER).read_text())
        path, name, size, ollama = str(it["path"]), it.get("name"), it.get("size"), bool(it.get("ollama"))
    except (OSError, ValueError, KeyError, TypeError):
        return base                                       # new, or from before this was written down: whoever comes first
    if path == me["path"]:
        return True
    if name != me["name"]:
        return False
    if ollama and me["ollama"]:                           # `ollama pull` brought another version of the same model
        return True
    return not os.path.exists(path) and size is not None and size == me["size"]                      # it was moved


def folder(data_dir, name: str | None, path=None, ollama: bool = False) -> Path:
    """The folder of the model called `name` in the file `path` (it may not exist yet). `ollama`: it is one of Ollama's, whose
    names are unique and stay the same when the file behind them changes."""
    base = Path(data_dir) / "projects" / (slug(name or "") or "none")
    if not path:
        return base
    me = _whose(name, path, ollama)
    own = base.with_name(f"{base.name}-{hashlib.sha256(me['path'].encode('utf-8', 'surrogateescape')).hexdigest()[:8]}")
    others = [d for d in sorted(base.parent.glob(f"{base.name}-*")) if re.fullmatch(r"[0-9a-f]{8}", d.name[len(base.name) + 1:])
              and (d / OWNER).is_file()]
    for d in ([own] if own in others else []) + [base] + others:
        if _is_its(d, me, d == base):
            return d
    return own


def claim(where: Path, name: str, path, ollama: bool = False):
    """Write down that `where` is this model's folder."""
    me = _whose(name, path, ollama)
    where.mkdir(parents=True, exist_ok=True)
    try:
        if json.loads((where / OWNER).read_text()) == me:
            return
    except (OSError, ValueError):
        pass
    (where / OWNER).write_text(json.dumps(me, indent=1))
