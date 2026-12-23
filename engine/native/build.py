#!/usr/bin/env python3
"""Builds periscope-graph, the small program through which Periscope asks llama.cpp what a model computes and has model files
made smaller, and puts llama.cpp's converter for other kinds of model files (Python, nothing to compile) next to it.

    python engine/native/build.py                  # -> engine/native/build/periscope-graph and build/llama-convert/
    python engine/native/build.py --out FOLDER     # ... and put both (and llama.cpp's licence) there too
    python engine/native/build.py tests FOLDER     # write llama.cpp's tiny test models (one or two per architecture)
                                                   # and its llama-quantize there, for Periscope's own tests

Needs git, CMake 3.18 or newer (`python -m pip install cmake` will do) and a C++ compiler (Xcode's command line tools,
Visual Studio 2022, or gcc/clang). The first run fetches llama.cpp at the one commit this was written for and compiles it,
which takes a few minutes; later runs compile only what changed. --llama FOLDER uses a copy of llama.cpp you already have,
if it is at that commit.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

TAG = "b13562"
COMMIT = "d0a75b311e636c2aee571ba7ef0b555a60370523"     # what TAG was when this was written; a tag can be moved
REPO = "https://github.com/ggml-org/llama.cpp"
HERE = Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
LICENCE = "LICENSE-llama.cpp.txt"
CONVERTER = "llama-convert"                            # a folder; engine/periscope/convert.py looks for it by this name


def run(*args, **kw):
    print(">", *args, flush=True)
    subprocess.run([str(a) for a in args], check=True, **kw)


def tool(name: str) -> str | None:
    """A program in the PATH, or one that pip installed for the Python that runs this."""
    return shutil.which(name) or shutil.which(name, path=sysconfig.get_path("scripts"))


def put(made: Path, folder: Path):
    """Puts a built program in a folder. An older one there may be running, and macOS kills a program whose file was written
    over (it remembers the old one's signature), so the new one is a new file that takes the old one's name."""
    folder.mkdir(parents=True, exist_ok=True)
    new = folder / (made.name + ".new")
    shutil.copy2(made, new)
    try:
        os.replace(new, folder / made.name)
    except PermissionError:                             # Windows: a running program's file can't be replaced
        new.unlink()
        sys.exit(f"{folder / made.name} is in use. Close Periscope (its engine too), then run this again.")


def converter(src: Path, folder: Path) -> Path:
    """Puts what turns a Hugging Face model into a GGUF in `folder`: llama.cpp's own convert_hf_to_gguf.py, from the commit
    the program is built from, so that what one writes the other opens. Its tests, its command line tools and the chat
    formats it never asks for are left out."""
    new, to = folder / (CONVERTER + ".new"), folder / CONVERTER
    shutil.rmtree(new, ignore_errors=True)
    files = [src / "convert_hf_to_gguf.py", *sorted((src / "conversion").glob("*.py"))]
    asks = "".join(f.read_text(encoding="utf-8") for f in files)
    files += [f for f in sorted((src / "gguf-py" / "gguf").glob("*.py")) if f.name != "gguf.py"]
    files += [f for f in sorted((src / "models" / "templates").glob("*.jinja")) if f.name in asks]
    for f in files:
        there = new / f.relative_to(src)
        there.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, there)
    shutil.copyfile(src / "LICENSE", new / "LICENSE")
    (new / "VERSION").write_text(f"llama.cpp {TAG} {COMMIT}\n", encoding="utf-8")
    shutil.rmtree(to, ignore_errors=True)
    os.replace(new, to)
    return to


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
    for wait in (5, 20, None):
        try:
            run(*git, "fetch", "-q", "--depth", "1", REPO, COMMIT)
            break
        except subprocess.CalledProcessError:
            if wait is None:
                raise
            print(f"That didn't work. Once more in {wait} seconds.", flush=True)
            time.sleep(wait)
    if commit_of(src, "FETCH_HEAD") != COMMIT:
        sys.exit(f"{REPO} gave another commit than {COMMIT}.")
    run(*git, "checkout", "-q", "FETCH_HEAD")
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", metavar="tests FOLDER", help="write the tiny test models instead")
    ap.add_argument("--build", default=HERE / "build", type=Path, help="folder to build in")
    ap.add_argument("--out", type=Path, help="also copy the program, llama.cpp's converter and its licence here")
    ap.add_argument("--llama", help="llama.cpp's source, if you have it")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--cmake", action="append", default=[], metavar="ARGUMENT", help="one more argument for CMake")
    a = ap.parse_args()
    if a.what and (len(a.what) != 2 or a.what[0] != "tests"):
        ap.error("the only other thing to build is: tests FOLDER")
    if not tool("git"):
        sys.exit("Building periscope-graph needs git, which isn't installed (https://git-scm.com).")
    cmake = tool("cmake")
    if not cmake:
        sys.exit(f"Building periscope-graph needs CMake, which isn't installed. This installs it: \"{sys.executable}\" -m pip install cmake")
    build = a.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    src = llama_source(build, a.llama)
    objects = build / ("cmake-tests" if a.what else "cmake")
    options = ["-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP={src.as_posix()}", f"-DLLAMA_CPP_TAG={TAG}", f"-DLLAMA_CPP_COMMIT={COMMIT}",
               f"-DPERISCOPE_TINY_MODELS={'ON' if a.what else 'OFF'}"]
    if shutil.which("ninja") and os.name != "nt":
        options += ["-G", "Ninja"]
    if platform.system() == "Darwin":       # the app is for Apple silicon, and starts on macOS 12
        options += ["-DCMAKE_OSX_ARCHITECTURES=arm64", f"-DCMAKE_OSX_DEPLOYMENT_TARGET={os.environ.get('MACOSX_DEPLOYMENT_TARGET', '12.0')}"]
    before = (objects / "CMakeCache.txt").exists()
    try:
        try:
            run(cmake, "-S", HERE, "-B", objects, *options, *a.cmake)
        except subprocess.CalledProcessError:
            if not before:
                raise
            print("What an earlier build left behind doesn't fit (this folder was moved, or there is another compiler). Once more, from scratch.", flush=True)
            shutil.rmtree(objects)
            run(cmake, "-S", HERE, "-B", objects, *options, *a.cmake)
    except subprocess.CalledProcessError:
        sys.exit("CMake couldn't get ready to compile (its words are above). If it found no C++ compiler, install one: " +
                 {"Darwin": "xcode-select --install", "Windows": "Visual Studio 2022 or its Build Tools, with 'Desktop development with C++'"}
                 .get(platform.system(), "g++ or clang, from your system's packages") + ". Then run this again.")

    def make(target):
        run(cmake, "--build", objects, "--config", "Release", "--target", target, "--parallel", a.jobs)
        for e in (EXE, "", ".exe"):
            if (objects / "bin" / (target + e)).is_file():
                return objects / "bin" / (target + e)
        sys.exit(f"{target} was not built.")
    if a.what:
        folder = Path(a.what[1]).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        run(make("tiny-models"), "-s", 1, "-o", folder, stdout=subprocess.DEVNULL)      # (the same numbers every time)
        put(make("llama-quantize"), folder)
        print(f"{len(list(folder.glob('*.gguf')))} tiny models and llama-quantize in {folder}")
        return
    made = make("periscope-graph")
    if not any("CMAKE_SYSTEM_NAME" in x for x in a.cmake):      # (one built for another system can't be tried here)
        run(made, stdin=subprocess.DEVNULL)                     # it starts, hears nothing and ends
    for folder in filter(None, (build, a.out and a.out.resolve())):
        put(made, folder)
        shutil.copyfile(HERE / LICENCE, folder / LICENCE)
        print(f"{folder / made.name}  ({made.stat().st_size / 1e6:.1f} MB)")
        there = converter(src, folder)
        print(f"{there}  ({sum(f.stat().st_size for f in there.rglob('*') if f.is_file()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"That didn't work (exit code {e.returncode}): {' '.join(map(str, e.cmd))}")
