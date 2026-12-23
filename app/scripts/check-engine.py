#!/usr/bin/env python3
"""Checks that a finished download opens a model of an architecture Periscope has no code of its own for: its engine starts,
finds the graph helper that came with it, and answers.

    python app/scripts/check-engine.py app/dist/Periscope-0.2.0-arm64.dmg      # the Mac app as people get it (on a Mac)
    python app/scripts/check-engine.py app/dist/Periscope-0.2.0-win.zip        # the Windows app, on Windows. Its engine is
                                                                               # Python source and runs on this Python, which
                                                                               # needs engine/requirements.txt installed
    python app/scripts/check-engine.py engine/dist/periscope-engine            # only what `npm run build:engine` makes

The download is unpacked into a new folder with spaces and non-English letters in its name, and runs there with an empty
home folder and without anything that says where the helper or this source is. The model is a llama of 0.1 MB with made-up
weights, written here. Needs nothing but Python. release.yml runs it on every build.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from array import array
from pathlib import Path

WIN, MAC = os.name == "nt", sys.platform == "darwin"
EXE = ".exe" if WIN else ""
HELPER, LICENCE = "periscope-graph" + EXE, "LICENSE-llama.cpp.txt"
ODD = "Périscope 模型 žluťoučký"          # a folder name as people have them
SAID, WROTE = "he said", "<V+"            # what the small llama is given, and llama.cpp's answer (each word far ahead of the next best)


class Failed(Exception):
    pass


# ----------------------------------------------------------------------------------------------------- a model to open
def write_llama(path: Path, layers=2, width=32, heads=4, hidden=48):
    """A GGUF of a very small llama. Its words are the 256 bytes, as GPT-2 writes them, one pair, and an end."""
    seen = [*range(33, 127), *range(161, 173), *range(174, 256)]
    odd = [b for b in range(256) if b not in seen]
    words = [chr(b) if b in seen else chr(256 + odd.index(b)) for b in range(256)] + ["he", "<|end|>"]
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()                                    # noqa: E731
    u32, f32, string = (lambda v: (4, struct.pack("<I", v))), (lambda v: (6, struct.pack("<f", v))), (lambda v: (8, text(v)))
    many = lambda kind, items: (9, struct.pack("<IQ", kind, len(items)) + b"".join(items))              # noqa: E731
    meta = {
        "general.architecture": string("llama"), "general.name": string("Check"),
        "llama.block_count": u32(layers), "llama.context_length": u32(512), "llama.embedding_length": u32(width),
        "llama.feed_forward_length": u32(hidden), "llama.attention.head_count": u32(heads),
        "llama.attention.head_count_kv": u32(heads // 2), "llama.attention.layer_norm_rms_epsilon": f32(1e-5),
        "llama.rope.dimension_count": u32(width // heads), "llama.vocab_size": u32(len(words)),
        "tokenizer.ggml.model": string("gpt2"), "tokenizer.ggml.pre": string("gpt-2"),
        "tokenizer.ggml.tokens": many(8, [text(w) for w in words]),
        "tokenizer.ggml.token_type": many(5, [struct.pack("<i", 3 if w == "<|end|>" else 1) for w in words]),
        "tokenizer.ggml.merges": many(8, [text("h e")]), "tokenizer.ggml.eos_token_id": u32(len(words) - 1),
    }
    shapes = {"token_embd.weight": (width, len(words)), "output_norm.weight": (width,), "output.weight": (width, len(words))}
    for i in range(layers):
        shapes.update({f"blk.{i}.{k}.weight": s for k, s in {
            "attn_norm": (width,), "attn_q": (width, width), "attn_k": (width, width // 2), "attn_v": (width, width // 2),
            "attn_output": (width, width), "ffn_norm": (width,), "ffn_gate": (width, hidden), "ffn_up": (width, hidden),
            "ffn_down": (hidden, width)}.items()})
    r, info, data = random.Random(1), b"", b""
    for name, shape in shapes.items():
        info += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", 0, len(data))
        n = shape[0] * (shape[1] if len(shape) > 1 else 1)
        a = array("f", (r.gauss(0, 0.3) if len(shape) > 1 else 1.0 for _ in range(n)))
        if sys.byteorder == "big":
            a.byteswap()
        data += a.tobytes()
        data += b"\0" * (-len(data) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), len(meta)) + b"".join(text(k) + struct.pack("<I", t) + v for k, (t, v) in meta.items()) + info
    path.write_bytes(head + b"\0" * (-len(head) % 32) + data)


# ------------------------------------------------------------------------------------------------------- the download
def copy(source: Path, to: Path):
    """A folder as the Finder or the Explorer copies it."""
    if MAC:
        subprocess.run(["ditto", str(source), str(to)], check=True)          # signatures of some files are in their attributes
    else:
        shutil.copytree(source, to, symlinks=True)


def unpack(what: Path, room: Path) -> Path:
    """Puts the download into `room`, and returns the folder of it that was asked about."""
    to = room / "app"
    if what.suffix == ".dmg":
        if not MAC:
            raise Failed("A .dmg can only be opened on a Mac.")
        disk = room / "disk"
        disk.mkdir()
        subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", str(disk), str(what)], check=True, stdout=subprocess.DEVNULL)
        try:
            app = next(disk.glob("*.app"), None)
            if app is None:
                raise Failed(f"There is no app in {what.name}: {sorted(p.name for p in disk.iterdir())}")
            to = room / app.name
            copy(app, to)
        finally:
            subprocess.run(["hdiutil", "detach", "-force", str(disk)], stdout=subprocess.DEVNULL)
    elif what.suffix == ".zip":
        with zipfile.ZipFile(what) as z:
            z.extractall(to)
            for f in [] if WIN else z.infolist():                            # (Python leaves out what is marked as a program)
                if f.external_attr >> 16 & 0o111 and not f.is_dir():
                    (to / f.filename).chmod(0o755)
    elif what.is_dir():
        to = room / what.name
        copy(what, to)
    else:
        raise Failed(f"{what} is not a .dmg, a .zip or a folder.")
    if to.suffix == ".app" and MAC:
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(to)], check=True)
        print("ok    the app's signature holds after copying it")
    return to


def engine_of(app: Path) -> tuple[list[str], Path, Path]:
    """(the command that starts the engine, the folder it starts in, where its helper belongs), as in app/main.js."""
    for folder in (app / "Contents" / "Resources" / "engine", app / "resources" / "engine", app):
        if (folder / ("periscope-engine" + EXE)).is_file():
            return [str(folder / ("periscope-engine" + EXE))], folder, folder
    for folder in (app / "resources" / "engine-src", app):
        if (folder / "periscope" / "__main__.py").is_file():
            return [sys.executable, "-m", "periscope"], folder, folder / "native" / "build"
    raise Failed(f"There is no engine in {app}.")


# ------------------------------------------------------------------------------------------------------- the engine
class Engine:
    def __init__(self, command: list[str], folder: Path, home: Path):
        home.mkdir()
        # Nothing of this computer's set-up that could help, or get in the way.
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(("PERISCOPE", "LLAMA", "GGML", "PYTHON", "VIRTUAL_ENV", "LD_", "DYLD_"))}
        env.update(HOME=str(home), USERPROFILE=str(home), PYTHONUNBUFFERED="1", PYTHONUTF8="1")      # (the last two as app/main.js)
        if not WIN:
            env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"                    # what an app has that is started from the Dock
        self.said, ready, began = [], threading.Event(), time.time()
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.proc = subprocess.Popen([*command, "--port", str(port), "--data", str(home / "data")], cwd=folder, env=env,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        def listen():
            for line in self.proc.stdout:
                self.said.append(line.decode("utf-8", "replace").rstrip())
                if "PERISCOPE_ENGINE_READY" in self.said[-1]:
                    ready.set()
        threading.Thread(target=listen, daemon=True).start()
        while not ready.wait(0.2):
            if self.proc.poll() is not None:
                raise Failed(f"The engine ended while starting (code {self.proc.returncode}).", self)
            if time.time() - began > 300:
                raise Failed("The engine did not start within 300 s.", self)
        self.seconds = time.time() - began

    def ask(self, path: str, body: dict | None = None):
        """GET, or POST with a body: (its answer, None), or (None, why it refused)."""
        q = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        for again in (True, True, True, False):
            try:
                with DIRECT.open(q, timeout=300) as r:
                    return json.load(r), None
            except urllib.error.HTTPError as e:
                return None, e.read().decode("utf-8", "replace")
            except urllib.error.URLError as e:                               # it says it is ready just before it listens
                if self.proc.poll() is not None or not again:
                    raise Failed(f"The engine gave no answer to {path}: {e.reason}", self) from None
                time.sleep(1)

    def must(self, path: str, body: dict | None = None):
        said, why = self.ask(path, body)
        if why:
            raise Failed(f"The engine refused {path}: {why}", self)
        return said

    def open(self, model: Path) -> str | None:
        """Opens a model as the app does. None, or why it can't be opened."""
        _, why = self.ask("/load", {"name": model.stem, "path": str(model)})
        began = time.time()
        while not why:
            status = self.must("/status")
            if status["state"] == "ready":
                return None
            if status["state"] == "error":
                why = status["msg"]
            elif time.time() - began > 300:
                raise Failed(f"The model wasn't open after 300 s: {status}", self)
            time.sleep(0.2)
        return why

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))         # never through a proxy


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check(what: Path, room: Path):
    app = unpack(what, room)
    command, folder, beside = engine_of(app)
    helper = beside / HELPER
    if not helper.is_file():
        raise Failed(f"The graph helper isn't in the download: {helper.relative_to(room)}")
    if not (beside / LICENCE).is_file():
        raise Failed(f"llama.cpp's licence isn't in the download: {(beside / LICENCE).relative_to(room)}")
    try:
        said = subprocess.run([str(helper), "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Failed(f"{HELPER} doesn't start: {e}") from None
    if said.returncode:
        raise Failed(f"{HELPER} doesn't start (code {said.returncode}): {said.stderr.strip()[-500:]}")
    print(f"ok    {helper.relative_to(room)} is there and starts {('(' + said.stdout.strip() + ')') if said.stdout.strip() else ''}".rstrip())

    model = room / "tiny llama.gguf"
    write_llama(model)
    engine = Engine(command, folder, room / "home")
    try:
        engine.must("/status")
        print(f"ok    the engine started in {engine.seconds:.0f} s and answers")
        why = engine.open(model)
        if why:
            raise Failed(f"The engine doesn't open a small llama: {why}", engine)
        shape = engine.must("/structure")
        if shape.get("engine") != "graph" or shape.get("arch") != "llama" or len(shape["layers"]) != 2:
            raise Failed(f"The engine opened the small llama as something else: engine {shape.get('engine')}, {shape.get('arch')}, {len(shape['layers'])} layers", engine)
        print(f"ok    it opened a small llama through the helper, on {shape['device']}")
        trace = engine.must("/trace", {"prompt": SAID, "max_new": len(WROTE), "raw": True})
        if trace["L"] != 2 or trace["text"] != WROTE:
            raise Failed(f"The small llama goes on after {SAID!r} with {trace['text']!r}. In llama.cpp it is {WROTE!r}.", engine)
        engine.must(f"/trace/{trace['id']}/lens?t=1")
        print("ok    it answers what llama.cpp answers, and shows each layer's guess")
        # With the helper gone, the same model must not open: so it was this one that did the work, not another one somewhere.
        away = helper.with_name("away" + EXE)
        helper.rename(away)
        why = engine.open(model)
        away.rename(helper)
        if not why:
            raise Failed(f"With {HELPER} taken away the llama still opens, so the engine uses another one.", engine)
        print(f"ok    without it the engine says: {why}")
    finally:
        engine.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("download", type=Path, help="a .dmg, a .zip, or the folder of an app or an engine")
    a = ap.parse_args()
    for f in (sys.stdout, sys.stderr):
        f.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    room = Path(tempfile.mkdtemp(prefix="periscope check ")).resolve() / ODD
    room.mkdir()
    try:
        check(a.download.resolve(), room)
        print(f"{a.download.name} works.")
    except Failed as e:
        engine = e.args[1] if len(e.args) > 1 else None
        if engine:
            engine.stop()
            print("The engine said:", *engine.said[-60:], sep="\n    ")
        sys.exit(f"FAILED: {e.args[0]}")
    except (subprocess.CalledProcessError, OSError) as e:                     # hdiutil, codesign, a full disk
        sys.exit(f"FAILED: {e}")
    finally:
        shutil.rmtree(room.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
