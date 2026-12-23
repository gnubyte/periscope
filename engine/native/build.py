#!/usr/bin/env python3
"""Builds periscope-graph, the small program through which Periscope asks llama.cpp what a model computes.

    python engine/native/build.py                  # -> engine/native/build/periscope-graph
    python engine/native/build.py --out FOLDER     # ... and put the program (and llama.cpp's licence) there too
    python engine/native/build.py tests FOLDER     # write llama.cpp's tiny test models (one or two per architecture)

Needs git, CMake 3.18 or newer and a C++ compiler (Xcode's command line tools, Visual Studio 2022, or gcc/clang). The
first run fetches llama.cpp at the one commit this was written for and compiles it, which takes a few minutes; later runs
compile only what changed. --llama FOLDER uses a copy of llama.cpp you already have, if it is at that commit.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

TAG = "b13562"
COMMIT = "d0a75b311e636c2aee571ba7ef0b555a60370523"     # what TAG was when this was written; a tag can be moved
REPO = "https://github.com/ggml-org/llama.cpp"
HERE = Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
LICENCE = "LICENSE-llama.cpp.txt"


def run(*args, **kw):
    print(">", *args, flush=True)
    subprocess.run([str(a) for a in args], check=True, **kw)


def commit_of(folder: Path, ref="HEAD") -> str:
    p = subprocess.run(["git", "-C", str(folder), "rev-parse", "--verify", "-q", ref + "^{commit}"], capture_output=True, text=True)
    return p.stdout.strip()


def llama_source(build: Path, given: str | None) -> Path:
    """llama.cpp's source at COMMIT: the folder given, or fetched into build/llama.cpp."""
    if given:
        src = Path(given).expanduser().resolve()
        if commit_of(src) != COMMIT:
            sys.exit(f"{src} is not llama.cpp at commit {COMMIT} ({TAG}). Leave --llama out, and it is fetched.")
        return src
    src = build / "llama.cpp"
    if commit_of(src) == COMMIT and (src / "include" / "llama.h").is_file():
        return src
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)
    git = ["git", "-c", "advice.detachedHead=false", "-C", src]
    run("git", "init", "-q", src)
    run(*git, "fetch", "-q", "--depth", "1", REPO, COMMIT)
    if commit_of(src, "FETCH_HEAD") != COMMIT:
        sys.exit(f"{REPO} gave another commit than {COMMIT}.")
    run(*git, "checkout", "-q", "FETCH_HEAD")
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", metavar="tests FOLDER", help="write the tiny test models instead")
    ap.add_argument("--build", default=HERE / "build", type=Path, help="folder to build in")
    ap.add_argument("--out", type=Path, help="also copy the program and llama.cpp's licence here")
    ap.add_argument("--llama", help="llama.cpp's source, if you have it")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--cmake", action="append", default=[], metavar="ARGUMENT", help="one more argument for CMake")
    a = ap.parse_args()
    if a.what and (len(a.what) != 2 or a.what[0] != "tests"):
        ap.error("the only other thing to build is: tests FOLDER")
    for tool in ("git", "cmake"):
        if not shutil.which(tool):
            sys.exit(f"Building periscope-graph needs {tool}, which isn't installed.")
    build = a.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    src = llama_source(build, a.llama)
    objects = build / ("cmake-tests" if a.what else "cmake")
    options = ["-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP={src.as_posix()}", f"-DPERISCOPE_TINY_MODELS={'ON' if a.what else 'OFF'}"]
    if shutil.which("ninja") and os.name != "nt":
        options += ["-G", "Ninja"]
    if platform.system() == "Darwin":       # the app is for Apple silicon, and starts on macOS 12
        options += ["-DCMAKE_OSX_ARCHITECTURES=arm64", f"-DCMAKE_OSX_DEPLOYMENT_TARGET={os.environ.get('MACOSX_DEPLOYMENT_TARGET', '12.0')}"]
    run("cmake", "-S", HERE, "-B", objects, *options, *a.cmake)
    target = "tiny-models" if a.what else "periscope-graph"
    run("cmake", "--build", objects, "--config", "Release", "--target", target, "--parallel", a.jobs)
    made = next((p for p in (objects / "bin" / (target + e) for e in (EXE, "", ".exe")) if p.is_file()), None)
    if made is None:
        sys.exit(f"{target} was not built.")
    if a.what:
        folder = Path(a.what[1]).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        run(made, "-s", 1, "-o", folder, stdout=subprocess.DEVNULL)      # (the same numbers every time)
        print(f"{len(list(folder.glob('*.gguf')))} tiny models in {folder}")
        return
    for folder in filter(None, (build, a.out and a.out.resolve())):
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(made, folder / made.name)
        shutil.copyfile(HERE / LICENCE, folder / LICENCE)
        print(f"{folder / made.name}  ({made.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"That didn't work (exit code {e.returncode}): {' '.join(map(str, e.cmd))}")
