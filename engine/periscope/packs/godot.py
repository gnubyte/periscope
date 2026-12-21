"""Godot as the judge: Godot itself decides which Godot answers work.

A model's answer about Godot is right when Godot accepts it, not when it sounds right. This module runs a real Godot
4 binary (4.3 or later), headless, to check GDScript two ways:

- **Does it load?** `check_script(code)` writes the script into a throwaway project and runs
  `godot --headless --check-only`. Godot 3 code fails here with Godot's own words, e.g. 'The "onready" keyword was
  removed in Godot 4. Use the "@onready" annotation instead.' (line 3).
- **Does it do the right thing?** `run_task(task_id, code)` runs the script inside a small scene that Godot builds,
  presses W/A/S/D or moves the mouse, steps physics frames and measures what happened. The 21 tasks (TASK_ORDER)
  cover the usual mistakes: walking relative to the body instead of the camera, 2D "up" as +Y (it is -Y: +Y points
  down the screen), an unclamped mouse-look pitch that flips the view, a character facing +Z (Godot's forward is
  -Z), jumping in mid-air, and not moving at the speed asked for; game feel (coyote time, jump buffering, variable
  jump height, acceleration and an ability cooldown that don't depend on the frame rate); physics setup (slopes,
  collision layers and masks, one-way platforms); cameras (smooth follow, a spring arm that doesn't clip through
  walls, Camera2D limits, screen shake); and architecture (signal up and call down, enemies sharing one stats
  Resource, saving and loading without losing Godot types, an enemy state machine that doesn't flicker).

    from periscope.packs import PackStore, Teacher, godot

    godot.godot_info()                  # {"binary": ".../Godot_v4.8-stable_linux.x86_64", "version": "4.8.stable…", "available": True}
    godot.install_godot()               # if it isn't found: downloads the official 4.8 build for this computer, once

    godot.check_script("extends Node\\nonready var x = 1\\n")["errors"]
    # [{"line": 2, "message": 'The "onready" keyword was removed in Godot 4. Use the "@onready" annotation instead.', …}]

    for t in godot.list_tasks():
        print(t["id"], "—", t["title"])
    result = godot.run_task("move3d_camera_relative", my_script)
    print(result["summary"])            # "Godot 4.8 ran player.gd: 6 of 20 checks passed."
    print(godot.feedback_text("move3d_camera_relative", result))

    pack = PackStore().get("godot-4")
    godot.verify_pack_code(pack)        # every GDScript block in the pack's facts, behaviours and samples.jsonl
    report = godot.verified_behaviours(pack, "move3d_camera_relative", Teacher.vision("claude-opus-5-5"), n=4)
    print(report["passed"], report["failed"], report["most_failed"])

Your own model can write the candidates too (then a passing one is something it can already do, and a failing one
paired with a passing one is exactly what to teach it): `godot.TargetGenerator(evaluate.Target(base_url=…, model=…))`.

Where Godot comes from (`find_godot`): $GODOT_BIN, then Periscope's own copy in ~/.periscope/godot/<version>/
($PERISCOPE_DATA moves it), then `godot` / `godot4` on PATH, then the usual install places (on a Mac
/Applications/Godot.app). Godot 4.3 or later is needed (MIN_VERSION: the behaviour tests use get_gravity() and
InputEventMouseMotion.screen_relative, and an older Godot 4 judges correct code wrong), so older programs are skipped,
and one you name yourself is refused with the reason. The version asked for (4.8-stable) is preferred when several
are found. Before a task judges anyone's candidates, its own good reference is run once on that Godot; if the
reference fails too, the test doesn't work there, and that is reported as a problem with the setup
("environment_error"), never blamed on a candidate.

Nothing is dropped silently: a code block that can't be checked is recorded with the reason, a check a test never
reached is reported as failed with the reason, Godot's output past OUTPUT_LIMIT is cut with the cut marked, and every
function that takes `report={}` fills in counts, errors and notes (the same keys as extract.py's reports).

samples.jsonl is shared with books.py, which writes `{id, book, chapter, section, page, lang, code, godot, status:
"unchecked"}` ("godot" there is "3", "4" or None: which Godot the code's syntax shows). verify_pack_code sets "status"
("ok" or "error"), "errors" and its own verdict under "godot_check", and leaves every other field, books' "godot"
included, as it found it. A sample whose language is "other" (books' label for short snippets it can't place) is
checked when it reads like GDScript; one in another language is skipped, with the reason under "godot_check".

Safety: checking a script runs Godot on it. Loading a script runs its `static var` initialisers and its
`static func _static_init()`, and run_task runs the whole script in a scene. Everything runs in a temporary folder
with Godot's user-data, settings and cache folders pointed inside it (the XDG folders and HOME, or APPDATA and
LOCALAPPDATA on Windows), with a time limit and an output limit. A script that calls things a gameplay script has no
reason to (OS.execute, files, network, code built at run time such as Expression or Engine.get_singleton) is not run
unless you pass allow_risky=True; a task can allow one kind (a save/load task allows file access: "risky_ok" in its
task.json). The screen reads the script Godot will load (with the `extends` line and the fragment wrapping Periscope
adds), finds strings and comments where Godot's own tokenizer does (a string can run over several lines), and
counts any `static` as code that runs as the script loads. A file named in extends/preload/load from outside the
project (a ".." part or an absolute path) is refused too, since Godot would load it unread; an `extends_hint` must
be "auto", a class name or a quoted res:// path without "..". check_many keeps scripts that run code as they load
apart from scripts with risky calls (separate projects), so one can't call the other. Godot keeps no script's files
inside user:// (it only points user:// into the temporary folder; a script can open any path), so for a task that
allows file access run_task screens where the script's file paths can come from (file_path_risks): a string that is
an absolute path (a lone "/" given whole to a call too), a home folder or has a ".." part, and calls that hand a
script an absolute path or characters no string shows (OS.get_user_data_dir, OS.get_environment, globalize_path,
DirAccess.get_current_dir, String.chr…) keep it from running; a path built at run time from innocent pieces (or a "/"
kept in a constant) still gets through. These screens are pattern checks, not a sandbox: they
catch the usual calls, paths and indirections, not every way to reach them, so run code from strangers in a
container or a VM. A candidate that reaches into Periscope's own test is never run, since its result couldn't be
trusted; and the test's verdict lines carry a secret the candidate never sees, so a candidate can't print a verdict
of its own.
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import inspect
import json
import os
import platform as py_platform
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from .extract import _count, _drop, _error, _note, _report
from .pack import Pack, _norm, now_iso

DEFAULT_VERSION = "4.8-stable"
MIN_VERSION = "4.3"           # the oldest Godot the checks are right on (get_gravity(), screen_relative are 4.3)
RELEASES = "https://github.com/godotengine/godot/releases/download"
SUITE = Path(__file__).with_name("godot_suite")
# The order list_tasks() gives (a teaching order): camera, WASD and direction first, then game feel, physics setup,
# cameras and architecture. A task folder that isn't named here is listed after these, by id.
TASK_ORDER = ("move3d_camera_relative", "move2d_topdown", "platformer2d", "mouselook_clamp", "face_movement_3d",
              "coyote_time_2d", "jump_buffer_2d", "variable_jump_2d", "framerate_independent_2d", "cooldown_timer",
              "slope_3d", "collision_layers", "one_way_platform_2d",
              "camera_follow_smooth", "springarm_no_clip", "camera2d_limits", "screen_shake",
              "signal_up_call_down", "resource_duplicate", "save_load_roundtrip", "state_machine_enemy")
DEFAULT_TIMEOUT = 60          # seconds one Godot run may take before it is stopped
DEFAULT_MAX_FRAMES = 5000     # physics frames a task's harness may step when its task.json doesn't say ("max_frames")
BATCH_SECONDS_PER_SCRIPT = 1.0   # check_many: extra time allowed per script in one batch run
BATCH_MAX = 200               # check_many: scripts per Godot run (more are split into several runs; none left out)
OUTPUT_LIMIT = 16 * 1024 * 1024   # bytes of output one Godot run may print; past it Godot is stopped, and it says so
OUTPUT_TAIL = 1024 * 1024     # of a run stopped for printing too much: its last bytes kept (with its first part)
RAW_LIMIT = 20000             # characters of Godot's output kept in a result (the end; the cut is marked)
WATCH_LINE = 64 * 1024        # _run's `watch`: the longest line it looks at (the end of a longer one is kept)
SNIFF_LIMIT = 200_000         # characters of untagged code that looks_like_gdscript reads (the start)
FEEDBACK_DETAILS = 5          # feedback_text spells out this many failed checks in full, then lists the rest by name
BEHAVIOUR_WEIGHT = 1.5        # weight of a behaviour Godot confirmed
PROJECT_NAME = "periscope-godot-check"
NONCE_FILE = "periscope_nonce.txt"   # the secret a harness run's CHECK/RESULT lines carry (read and deleted first)
GD_TAGS = {"gdscript", "gd", "godot", "gdscript2", "gdscript4", "gdscript-4"}

_version_cache: dict[tuple, str | None] = {}


class GodotError(RuntimeError):
    """Godot couldn't be found, installed or run."""


class GodotNotFound(GodotError):
    pass


# ====================================================================================================== finding Godot


def periscope_data() -> Path:
    """Periscope's data folder: $PERISCOPE_DATA, else ~/.periscope."""
    return Path(os.environ.get("PERISCOPE_DATA") or Path.home() / ".periscope").expanduser()


def godot_home(version: str = DEFAULT_VERSION) -> Path:
    """Where install_godot puts Godot `version` by default: ~/.periscope/godot/<version>/."""
    return periscope_data() / "godot" / version


def version_matches(reported: str | None, wanted: str) -> bool:
    """True when Godot's `--version` output (e.g. "4.8.stable.official.6b1d9928d") is release `wanted` ("4.8-stable",
    or just "4.8")."""
    if not reported:
        return False
    want = wanted.strip().replace("-", ".")
    return reported == want or reported.startswith(want + ".")


def _vtuple(v: str | None) -> tuple:
    """(4, 8) for "4.8.stable.official…" or "4.8-stable", (4, 8, 1) for "4.8.1…"; () when it isn't a version."""
    m = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", str(v or ""))
    return tuple(int(x) for x in m.groups() if x is not None) if m else ()


def _usable(v: str | None) -> bool:
    """True for what a Godot 4 at MIN_VERSION or later answers to --version."""
    t = _vtuple(v)
    return bool(t) and t[0] == 4 and t >= _vtuple(MIN_VERSION)


def _why_unusable(binary: str, v: str | None) -> str:
    """Why `binary` (which answered `v` to --version) can't be used, in a sentence."""
    if not v:
        return f"{binary} doesn't run or isn't Godot"
    t = _vtuple(v)
    if not t or t[0] != 4:
        return f"{binary} is Godot {v}; Godot 4 ({MIN_VERSION} or later) is needed"
    return (f"{binary} is Godot {_short_version(v)}, older than {MIN_VERSION}: Periscope's checks need {MIN_VERSION} or "
            f"later (the behaviour tests use get_gravity() and InputEventMouseMotion.screen_relative, and an older "
            f"Godot judges correct Godot 4 code wrong). Run install_godot() to download Godot {DEFAULT_VERSION}")


def _probe(binary: str, fresh: bool = False) -> str | None:
    """What `binary --version` says (the first line that starts with a version number), or None when it isn't a
    program that runs and answers like Godot. Remembered per file (path, size, modification time)."""
    try:
        st = os.stat(binary)
    except OSError:
        return None
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        return None
    key = (os.path.abspath(binary), st.st_size, st.st_mtime_ns)
    if not fresh and key in _version_cache:
        return _version_cache[key]
    version = None
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60,
                             errors="replace").stdout
        for line in out.splitlines():
            if re.match(r"^\d+\.\d+", line.strip()):
                version = line.strip()
                break
    except (OSError, subprocess.SubprocessError):
        version = None
    _version_cache[key] = version
    return version


def _platform_tags(platform: str | None = None, version: str = DEFAULT_VERSION) -> list[str]:
    """The names Godot's releases may use for this computer, likeliest first: linux.x86_64, linux.arm64 (a DGX
    Spark), win64.exe, …; on a Mac macos.arm64 or macos.x86_64 (Godot 4.8 and later ship one zip per processor) and
    macos.universal (what 4.7 and earlier ship), so install_godot can try the other when one isn't there."""
    if platform:
        return [platform]
    mach = py_platform.machine().lower()
    if sys.platform.startswith("linux"):
        if mach in ("x86_64", "amd64"):
            return ["linux.x86_64"]
        if mach in ("aarch64", "arm64"):
            return ["linux.arm64"]
        if mach in ("i386", "i686", "x86"):
            return ["linux.x86_32"]
        if mach.startswith("arm"):
            return ["linux.arm32"]
    elif sys.platform == "darwin":
        own = "macos.arm64" if mach in ("arm64", "aarch64") else "macos.x86_64"
        t = _vtuple(version)
        return [own, "macos.universal"] if (not t or t >= (4, 8)) else ["macos.universal", own]
    elif sys.platform in ("win32", "cygwin"):
        if mach in ("arm64", "aarch64"):
            return ["windows_arm64.exe"]
        return ["win64.exe" if sys.maxsize > 2 ** 32 else "win32.exe"]
    raise GodotError(f"Godot has no official build for {sys.platform}/{mach}. Download one from godotengine.org "
                     f"and set $GODOT_BIN to it.")


def _platform_tag(platform: str | None = None, version: str = DEFAULT_VERSION) -> str:
    """The likeliest name Godot's releases use for this computer (see _platform_tags)."""
    return _platform_tags(platform, version)[0]


def release_url(version: str = DEFAULT_VERSION, platform: str | None = None) -> str:
    """The official zip of Godot `version` for this computer (or `platform`) on GitHub releases."""
    return f"{RELEASES}/{version}/Godot_v{version}_{_platform_tag(platform, version)}.zip"


def _binary_in(folder: Path, version: str, tag: str) -> Path | None:
    """The Godot program inside an unzipped release (the console build on Windows, which prints to the terminal)."""
    if tag.startswith("macos"):
        names = ["Godot.app/Contents/MacOS/Godot"]
    elif tag.endswith(".exe"):
        stem = f"Godot_v{version}_{tag[:-4]}"
        names = [f"{stem}_console.exe", f"{stem}.exe"]
    else:
        names = [f"Godot_v{version}_{tag}"]
    for n in names:
        p = folder / n
        if p.is_file():
            return p
    return None


def _common_places() -> list[str]:
    home = Path.home()
    out: list[str] = []
    if sys.platform == "darwin":
        for apps in (Path("/Applications"), home / "Applications"):
            out.append(str(apps / "Godot.app/Contents/MacOS/Godot"))
            out += sorted(str(p) for p in apps.glob("Godot*.app/Contents/MacOS/Godot"))
    elif sys.platform.startswith("linux"):
        out += ["/usr/bin/godot", "/usr/local/bin/godot", "/usr/bin/godot4", "/usr/local/bin/godot4",
                str(home / ".local/bin/godot"), str(home / ".local/bin/godot4"), "/snap/bin/godot", "/snap/bin/godot-4",
                "/var/lib/flatpak/exports/bin/org.godotengine.Godot",
                str(home / ".local/share/flatpak/exports/bin/org.godotengine.Godot")]
    elif sys.platform in ("win32", "cygwin"):
        for base in filter(None, (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles"))):
            out += sorted(str(p) for p in Path(base).glob("Godot*/Godot*_console.exe"))
            out += sorted(str(p) for p in Path(base).glob("Programs/Godot*/Godot*_console.exe"))
    return out


def _candidates(version: str) -> list[str]:
    out: list[str] = []
    if os.environ.get("GODOT_BIN"):
        out.append(os.path.expanduser(os.environ["GODOT_BIN"]))
    home = godot_home(version)
    if home.is_dir():
        try:
            for tag in _platform_tags(None, version):
                p = _binary_in(home, version, tag)
                if p:
                    out.append(str(p))
                    break
        except GodotError:
            pass
    for name in ("godot", "godot4", "Godot", "godot-4"):
        w = shutil.which(name)
        if w:
            out.append(w)
    out += _common_places()
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def find_godot(version: str = DEFAULT_VERSION) -> str | None:
    """The Godot program to use, or None. Looks at $GODOT_BIN (used whenever it is a working Godot 4.3 or later,
    whatever its exact version: you chose it), Periscope's copy in ~/.periscope/godot/<version>/, `godot`/`godot4` on
    PATH, and the usual install places (/Applications/Godot.app and ~/Applications on a Mac). Among the others,
    release `version` is preferred; otherwise the first usable Godot found is returned. Godot 3 and Godot 4 older
    than MIN_VERSION are skipped."""
    env = os.path.expanduser(os.environ.get("GODOT_BIN", "")) if os.environ.get("GODOT_BIN") else None
    fallback = None
    for cand in _candidates(version):
        v = _probe(cand)
        if not _usable(v):
            continue
        if cand == env or version_matches(v, version):
            return cand
        fallback = fallback or cand
    return fallback


def godot_info(godot: str | None = None, version: str = DEFAULT_VERSION) -> dict:
    """{"binary", "version", "available"} for `godot` (or what find_godot finds), plus "error" saying why when it
    isn't available (not found, not Godot 4, or older than MIN_VERSION)."""
    if godot is None and os.environ.get("GODOT_BIN"):
        env = os.path.expanduser(os.environ["GODOT_BIN"])
        v = _probe(env)
        if not _usable(v):
            found = find_godot(version)
            info = godot_info(found, version) if found else {"binary": None, "version": None, "available": False}
            info["error"] = (f"$GODOT_BIN={env} is not a working Godot {MIN_VERSION}+ program ({_why_unusable(env, v)})" +
                             (f"; using {found} instead" if found else ""))
            return info
    binary = godot or find_godot(version)
    if not binary:
        return {"binary": None, "version": None, "available": False,
                "error": f"No Godot {MIN_VERSION} or later found. Set $GODOT_BIN, put godot on PATH, or run "
                         f"install_godot() to download Godot {version} into {godot_home(version)}."}
    v = _probe(binary)
    if not _usable(v):
        return {"binary": binary, "version": v, "available": False, "error": _why_unusable(binary, v)}
    return {"binary": binary, "version": v, "available": True}


def _godot(godot: str | None) -> str:
    """The Godot program to run: `godot` if given (refused when it isn't Godot MIN_VERSION or later), else
    find_godot(). Raises GodotNotFound saying how to get one."""
    if godot:
        v = _probe(godot)
        if not _usable(v):
            raise GodotNotFound(_why_unusable(godot, v) + ".")
        return godot
    found = find_godot()
    if not found:
        raise GodotNotFound(godot_info()["error"])
    return found


def godot_version(godot: str | None = None) -> str:
    """The version string of `godot` (or the Godot find_godot finds), e.g. "4.8.stable.official.6b1d9928d"."""
    return _probe(_godot(godot)) or "unknown"


def _short_version(v: str) -> str:
    """ "4.8.stable.official.6b1d9928d" -> "4.8" (for messages)."""
    m = re.match(r"^(\d+\.\d+(?:\.\d+)?)", v or "")
    return m.group(1) if m else (v or "?")


# ====================================================================================================== installing Godot


def _download(url: str, path: str, timeout: float = 900):
    req = urllib.request.Request(url, headers={"User-Agent": "periscope-godot-installer"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def _unzip(zpath: Path, folder: Path) -> list[Path]:
    """Unzip into `folder`, skipping any entry that would land outside it. Returns the files written."""
    root = folder.resolve()
    written = []
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            target = (folder / info.filename).resolve()
            if target != root and not str(target).startswith(str(root) + os.sep):
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            written.append(target)
    return written


def install_godot(version: str = DEFAULT_VERSION, dest: str | Path | None = None, platform: str | None = None,
                  downloader=None, force: bool = False) -> str:
    """Download the official Godot `version` for this computer (or `platform`, e.g. "linux.arm64") from GitHub
    releases, unzip it into `dest` (default ~/.periscope/godot/<version>/), make it executable, check that
    `--version` reports `version`, and return the program's path. If a working copy is already there it is returned
    without downloading, unless `force`. On a Mac both release names are tried (macos.arm64 / macos.x86_64 for Godot
    4.8 and later, macos.universal before), the likelier first.

    `downloader(url, path)` replaces the download (tests pass one that copies a local zip). If the program that
    comes out doesn't run or reports another version, what was unzipped is removed again and GodotError is raised."""
    tags = _platform_tags(platform, version)
    folder = Path(dest).expanduser() if dest else godot_home(version)
    folder.mkdir(parents=True, exist_ok=True)
    if not force:
        for t in tags:
            have = _binary_in(folder, version, t)
            if have and version_matches(_probe(str(have)), version):
                return str(have)
    failures: list[str] = []
    tag = zpath = None
    for t in tags:
        url = release_url(version, t)
        zp = folder / url.rsplit("/", 1)[1]
        part = zp.with_name(zp.name + ".part")
        try:
            (downloader or _download)(url, str(part))
            os.replace(part, zp)
            tag, zpath = t, zp
            break
        except Exception as e:  # noqa: BLE001 — every way a download fails; the next release name is tried
            failures.append(f"{url}: {e}")
        finally:
            if part.exists():
                part.unlink()
    if zpath is None:
        raise GodotError(f"Couldn't download Godot {version}: " + "; ".join(failures))
    try:
        written = _unzip(zpath, folder)
    except zipfile.BadZipFile as e:
        zpath.unlink(missing_ok=True)
        raise GodotError(f"{zpath.name} isn't a valid zip: {e}") from e
    binary = _binary_in(folder, version, tag)
    if not binary:
        zpath.unlink(missing_ok=True)
        raise GodotError(f"{zpath.name} doesn't hold the Godot program expected for {tag}; it has "
                         f"{', '.join(sorted(p.name for p in written)[:10]) or 'nothing'}")
    targets = [binary]
    if tag.startswith("macos"):
        targets = [p for p in (folder / "Godot.app/Contents/MacOS").iterdir() if p.is_file()]
    for p in targets:
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    v = _probe(str(binary), fresh=True)
    if not version_matches(v, version):
        for p in written:
            try:
                p.unlink()
            except OSError:
                pass
        zpath.unlink(missing_ok=True)
        raise GodotError(f"The Godot program from {zpath.name} " +
                         (f"reports version {v!r}, not {version}" if v else "doesn't run on this computer") +
                         "; it was removed again.")
    zpath.unlink(missing_ok=True)
    return str(binary)


# ====================================================================================================== running Godot


def _redirected_env(root: Path, base: dict | None = None, windows: bool | None = None) -> dict:
    """`base` (default: this process's environment) with every folder Godot keeps user data, settings and caches in
    pointed inside `root`, so user:// files and Godot's own app_userdata land there and not in your profile: the XDG
    folders (Linux) and HOME (a Mac keeps them under ~/Library/Application Support and ~/Library/Caches; on Linux HOME
    catches anything else that writes to ~), or APPDATA and LOCALAPPDATA on Windows."""
    env = dict(os.environ if base is None else base)
    windows = (os.name == "nt") if windows is None else windows

    def sub(name: str) -> str:
        d = Path(root) / name
        d.mkdir(parents=True, exist_ok=True)
        return str(d)
    if windows:
        env["APPDATA"] = sub("appdata")
        env["LOCALAPPDATA"] = sub("localappdata")
    else:
        for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
            env[k] = sub(k.lower())
        env["HOME"] = sub("home")
    return env


class _Project:
    """A throwaway Godot project in a temporary folder (deleted afterwards), with Godot's user-data, settings and
    cache folders pointed inside it (see _redirected_env) so nothing lands in your home folder."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="periscope-godot-"))
        self.dir = self.root / "project"
        self.dir.mkdir()
        self.write("project.godot", 'config_version=5\n\n[application]\n\nconfig/name="%s"\n'
                                    'run/flush_stdout_on_print=true\n\n[debug]\n\n'
                                    'file_logging/enable_file_logging=false\n' % PROJECT_NAME)

    def write(self, rel: str, text: str):
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def env(self) -> dict:
        return _redirected_env(self.root)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        shutil.rmtree(self.root, ignore_errors=True)


def _kill(p: subprocess.Popen):
    """Stop `p` and anything it started (its process group, outside Windows)."""
    try:
        if os.name == "nt":
            p.kill()
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            p.kill()
        except OSError:
            pass


def _run(cmd: list[str], proj: _Project, timeout: float, limit: int | None = None, watch=None,
         watch_for: tuple[bytes, ...] = (), stall: float | None = None) -> dict:
    """Run Godot; {"code", "output" (stdout and stderr together, in order), "timed_out", "seconds", "cut",
    "dropped_bytes", "bytes", "stalled", "stopped"}. On timeout the process (and anything it started) is killed and
    the output so far kept.

    Output is read as it comes, never held whole: a run that prints more than `limit` bytes (default OUTPUT_LIMIT;
    something printing in an endless loop fills memory at hundreds of MB a second) is stopped there, "cut" says so,
    and "output" keeps the first part and the last OUTPUT_TAIL bytes, whole lines only, with a line in between saying
    how many bytes were dropped ("dropped_bytes").

    `watch(line)` sees, as they come, the lines of output that contain one of the byte strings in `watch_for` (the
    rest aren't even split into lines, so a flood costs nothing extra). It returns True when the line shows progress,
    a string to stop Godot at once ("stopped" is then that string), or None. With `stall`, Godot is also stopped when
    `stall` seconds pass without a progress line ("stalled" and "timed_out" are then True), so one stuck step can't
    hold a long run until its overall `timeout`."""
    limit = OUTPUT_LIMIT if limit is None else int(limit)
    tail_keep = min(OUTPUT_TAIL, limit // 2)
    head_keep = limit - tail_keep
    t0 = time.monotonic()
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen(cmd, cwd=str(proj.dir), env=proj.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, **kw)
    st = {"head": bytearray(), "tail": collections.deque(), "tail_len": 0, "total": 0, "cut": False,
          "partial": b"", "progress": t0, "stopped": None}

    def look(data: bytes):
        """Hand `watch` the whole lines in `data` (with what was left of the line before) that it asked to see."""
        buf = st["partial"] + data
        nl = buf.rfind(b"\n")
        st["partial"] = (buf if nl < 0 else buf[nl + 1:])[-WATCH_LINE:]
        if nl < 0 or not any(m in buf[:nl] for m in watch_for):
            return
        for raw in buf[:nl].split(b"\n"):
            if st["stopped"] or not any(m in raw for m in watch_for):
                continue
            verdict = watch(raw.decode("utf-8", "replace").rstrip("\r"))
            if verdict is True:
                st["progress"] = time.monotonic()
            elif verdict:
                st["stopped"] = str(verdict)
                _kill(p)

    def reader():
        while True:
            try:
                chunk = p.stdout.read1(65536)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            if watch is not None and watch_for:
                look(chunk)
            st["total"] += len(chunk)
            room = head_keep - len(st["head"])
            if room > 0:
                st["head"] += chunk[:room]
                chunk = chunk[room:]
            if chunk:
                st["tail"].append(chunk)
                st["tail_len"] += len(chunk)
                while len(st["tail"]) > 1 and st["tail_len"] - len(st["tail"][0]) >= tail_keep:
                    st["tail_len"] -= len(st["tail"].popleft())
            if st["total"] > limit and not st["cut"]:
                st["cut"] = True
                _kill(p)

    th = threading.Thread(target=reader, daemon=True, name="periscope-godot-output")
    th.start()
    timed_out = stalled = False
    deadline = t0 + timeout
    while True:
        now = time.monotonic()
        left = deadline - now
        if stall is not None:
            left = min(left, st["progress"] + stall - now)
        if left <= 0:
            timed_out = True
            stalled = stall is not None and now < deadline
            _kill(p)
            p.wait()
            break
        try:
            p.wait(timeout=left if stall is None else min(left, 0.25))
            break
        except subprocess.TimeoutExpired:
            continue
    th.join(timeout=2)
    if th.is_alive():          # Godot is gone but something it started still holds the pipe open
        _kill(p)
        th.join(timeout=8)
    try:
        p.stdout.close()
    except OSError:
        pass
    head, tail = bytes(st["head"]), b"".join(st["tail"])
    if len(tail) > tail_keep:      # the ring keeps whole chunks while reading; the result keeps exactly the end
        tail = tail[-tail_keep:]
    dropped = st["total"] - len(head) - len(tail)
    if dropped > 0:
        nl = head.rfind(b"\n")
        if nl >= 0:
            dropped += len(head) - nl - 1
            head = head[:nl + 1]
        nl = tail.find(b"\n")
        if nl >= 0:
            dropped += nl + 1
            tail = tail[nl + 1:]
        data = head + f"[… {dropped} bytes of Godot's output dropped here …]\n".encode() + tail
    else:
        dropped = 0
        data = head + tail
    cut = (f"Godot printed more than {limit // (1024 * 1024) or limit} {'MB' if limit >= 1024 * 1024 else 'bytes'}, "
           f"so it was stopped there") if st["cut"] else None
    stopped = st["stopped"] if not st["cut"] else None
    return {"code": p.returncode, "output": data.decode("utf-8", "replace"),
            "timed_out": timed_out and not st["cut"] and not stopped, "seconds": round(time.monotonic() - t0, 2),
            "cut": cut, "dropped_bytes": dropped, "bytes": st["total"],
            "stalled": stalled and not st["cut"] and not stopped, "stopped": stopped}


def _raw(text: str) -> str:
    """Godot's output for a result: without the banner line, and only the last RAW_LIMIT characters (the cut is
    marked, never silent)."""
    text = "\n".join(ln for ln in text.splitlines() if not ln.startswith("Godot Engine v")).strip("\n")
    if len(text) > RAW_LIMIT:
        cut = len(text) - RAW_LIMIT
        text = f"[… {cut} earlier characters of Godot's output cut …]\n" + text[-RAW_LIMIT:]
    return text


# ====================================================================================================== reading Godot's output

# Godot's output holds whatever the script printed, so these must take time in proportion to a line's length on
# any line: no two neighbouring parts may match the same characters (a run of spaces must have one way to match).
_HEAD = re.compile(r"^[ \t]*(SCRIPT ERROR|USER SCRIPT ERROR|ERROR|USER ERROR):[ \t]?(.*)$")
_AT = re.compile(r"^[ \t]*at:(?P<func>[^(\n]*)\((?P<file>[^()\n]*):(?P<line>\d+)\)[ \t]*$")
_FRAME = re.compile(r"^[ \t]*\[\d+\](?P<func>[^(\n]*)\((?P<file>res://[^()\n]*):(?P<line>\d+)\)[ \t]*$")
_FAILED_LOAD = re.compile(r'Failed to load script "(res://[^"]+)"')


def parse_errors(output: str) -> list[dict]:
    """Every error in Godot's output: [{"kind", "message", "file", "line"}]. `kind` is "parse" (Godot refused the
    script: syntax, types, Godot 3 keywords), "runtime" (a script error while running), "engine" (an engine error
    raised by a script's call, located at the script line that made it), or "load" (Godot's summary that a script
    failed to load). `file` is the res:// script the error belongs to (None when Godot didn't say)."""
    lines = output.splitlines()
    errors: list[dict] = []
    i = 0
    while i < len(lines):
        m = _HEAD.match(lines[i])
        if not m:
            i += 1
            continue
        head, msg = m.group(1), m.group(2).strip()
        kind = "runtime" if "SCRIPT" in head else "engine"
        if msg.startswith("Parse Error:"):
            kind, msg = "parse", msg[len("Parse Error:"):].strip()
        file = line = None
        frames: list[tuple[str, int]] = []
        j = i + 1
        while j < len(lines) and lines[j][:1] in (" ", "\t") and not _HEAD.match(lines[j]):
            a = _AT.match(lines[j])
            if a and file is None:
                file, line = a.group("file").strip(), int(a.group("line"))
            f = _FRAME.match(lines[j])
            if f:
                frames.append((f.group("file"), int(f.group("line"))))
            j += 1
        fl = _FAILED_LOAD.search(msg)
        if fl:
            kind, file, line = "load", fl.group(1), None
        elif not (file or "").startswith("res://"):
            file, line = frames[0] if frames else (None, None)
        errors.append({"kind": kind, "message": msg, "file": file, "line": line})
        i = j
    return errors


def _errors_for(errors: list[dict], path: str) -> list[dict]:
    """The errors that belong to script `path`, without Godot's "failed to load" summary when there is a real
    error to show (it is kept, as the only error, when there isn't)."""
    mine = [e for e in errors if e["file"] == path]
    real = [e for e in mine if e["kind"] != "load"]
    return real if real else mine


def _dedupe(errors: list[dict]) -> list[dict]:
    """Runtime errors repeat every frame; keep each (line, message) once with a `count`."""
    out: dict[tuple, dict] = {}
    for e in errors:
        k = (e.get("line"), e.get("message"))
        if k in out:
            out[k]["count"] = out[k].get("count", 1) + 1
        else:
            out[k] = dict(e)
    return list(out.values())


# ====================================================================================================== Godot 3 → 4

# Names from Godot 3 that Godot 4 doesn't suggest a replacement for itself in every place they can appear (it does
# for most functions and identifiers: 'Did you mean to use "deg_to_rad()"?'; never in a type annotation: 'Could not
# find type "Quat"'). Each was checked against Godot 4.8. Used for hints, and so lenient checking never mistakes one
# for a name defined elsewhere in a book's project. Removed members (rect_size, translation…) are here too: Godot
# reports them as undeclared names, and they are Godot 3, not something the book's project defines.
GODOT3_RENAMES = {
    # classes
    "KinematicBody": "CharacterBody3D", "KinematicBody2D": "CharacterBody2D", "Spatial": "Node3D",
    "Position2D": "Marker2D", "Position3D": "Marker3D", "Sprite": "Sprite2D", "MeshInstance": "MeshInstance3D",
    "Camera": "Camera3D", "Area": "Area3D", "RigidBody": "RigidBody3D", "StaticBody": "StaticBody3D",
    "CollisionShape": "CollisionShape3D", "CollisionPolygon": "CollisionPolygon3D", "RayCast": "RayCast3D",
    "Particles": "GPUParticles3D", "Particles2D": "GPUParticles2D", "CPUParticles": "CPUParticles3D",
    "Light2D": "PointLight2D", "Listener": "AudioListener3D", "Listener2D": "AudioListener2D",
    "VisibilityNotifier": "VisibleOnScreenNotifier3D", "VisibilityNotifier2D": "VisibleOnScreenNotifier2D",
    "VisibilityEnabler": "VisibleOnScreenEnabler3D", "VisibilityEnabler2D": "VisibleOnScreenEnabler2D",
    "YSort": "a Node2D with y_sort_enabled = true", "Navigation": "NavigationRegion3D and NavigationServer3D",
    "Navigation2D": "NavigationRegion2D and NavigationServer2D", "NavigationMeshInstance": "NavigationRegion3D",
    "ARVROrigin": "XROrigin3D", "ARVRCamera": "XRCamera3D", "ARVRController": "XRController3D",
    "ARVRInterface": "XRInterface", "ARVRServer": "XRServer",
    "PoolStringArray": "PackedStringArray", "PoolVector2Array": "PackedVector2Array",
    "PoolVector3Array": "PackedVector3Array", "PoolIntArray": "PackedInt32Array", "PoolRealArray": "PackedFloat32Array",
    "PoolByteArray": "PackedByteArray", "PoolColorArray": "PackedColorArray", "File": "FileAccess",
    "Directory": "DirAccess", "Reference": "RefCounted", "ToolButton": "a Button with flat = true",
    "GIProbe": "VoxelGI", "BakedLightmap": "LightmapGI", "SpatialMaterial": "StandardMaterial3D",
    "SphereShape": "SphereShape3D", "BoxShape": "BoxShape3D", "CapsuleShape": "CapsuleShape3D",
    "CylinderShape": "CylinderShape3D", "PlaneShape": "WorldBoundaryShape3D", "RayShape": "SeparationRayShape3D",
    "ConvexPolygonShape": "ConvexPolygonShape3D", "ConcavePolygonShape": "ConcavePolygonShape3D",
    "LineShape2D": "WorldBoundaryShape2D", "RayShape2D": "SeparationRayShape2D",
    "Joint": "Joint3D", "HingeJoint": "HingeJoint3D", "Generic6DOFJoint": "Generic6DOFJoint3D",
    "KinematicCollision": "KinematicCollision3D", "FuncRef": "Callable", "Quat": "Quaternion", "Transform": "Transform3D",
    "World": "World3D", "VisualServer": "RenderingServer", "PhysicsServer": "PhysicsServer3D",
    "Physics2DServer": "PhysicsServer2D", "Navigation2DServer": "NavigationServer2D",
    "NavigationServer": "NavigationServer3D", "Physics2DDirectSpaceState": "PhysicsDirectSpaceState2D",
    "PhysicsDirectSpaceState": "PhysicsDirectSpaceState3D",
    "Physics2DShapeQueryParameters": "PhysicsShapeQueryParameters2D",
    "PhysicsShapeQueryParameters": "PhysicsShapeQueryParameters3D", "StreamTexture": "CompressedTexture2D",
    "DynamicFont": "FontFile", "DynamicFontData": "FontFile", "BitmapFont": "FontFile",
    "AnimatedSprite": "AnimatedSprite2D", "TextureProgress": "TextureProgressBar", "VideoPlayer": "VideoStreamPlayer",
    "ViewportContainer": "SubViewportContainer", "GradientTexture": "GradientTexture1D",
    "ProceduralSky": "ProceduralSkyMaterial", "PanoramaSky": "PanoramaSkyMaterial",
    "JSONParseResult": "JSON (JSON.parse_string(), or JSON.new().parse() and .data)",
    "GDScriptFunctionState": "await (a coroutine is awaited, not kept)",
    "ClippedCamera": "a Camera3D on a SpringArm3D", "InterpolatedCamera": "Camera3D",
    "CSGPolygon": "CSGPolygon3D", "CSGBox": "CSGBox3D", "CSGSphere": "CSGSphere3D", "CSGCylinder": "CSGCylinder3D",
    "CSGMesh": "CSGMesh3D", "CSGCombiner": "CSGCombiner3D", "CSGTorus": "CSGTorus3D",
    "PathFollow": "PathFollow3D", "Path": "Path3D", "Skeleton": "Skeleton3D", "BoneAttachment": "BoneAttachment3D",
    "EditorSpatialGizmo": "EditorNode3DGizmo", "NavigationAgent": "NavigationAgent3D",
    "NavigationObstacle": "NavigationObstacle3D", "NavigationPolygonInstance": "NavigationRegion2D",
    "RemoteTransform": "RemoteTransform3D", "SoftBody": "SoftBody3D", "SpringArm": "SpringArm3D",
    "VehicleBody": "VehicleBody3D", "VehicleWheel": "VehicleWheel3D", "OmniLight": "OmniLight3D",
    "SpotLight": "SpotLight3D", "DirectionalLight": "DirectionalLight3D", "MultiMeshInstance": "MultiMeshInstance3D",
    "ShortCut": "Shortcut", "ResourceInteractiveLoader": "ResourceLoader.load_threaded_request()",
    "AStar": "AStar3D", "AnimationTreePlayer": "AnimationTree", "SpatialVelocityTracker": "a velocity you track yourself",
    "ProximityGroup": "Area3D overlap checks", "Room": "OccluderInstance3D (rooms and portals were removed)",
    "Portal": "OccluderInstance3D (rooms and portals were removed)",
    "RoomManager": "OccluderInstance3D (rooms and portals were removed)", "Geometry": "Geometry2D or Geometry3D",
    # functions
    "update": "queue_redraw()", "instance": "instantiate()", "get_world": "get_world_3d()",
    "is_network_master": "is_multiplayer_authority()", "change_scene": "change_scene_to_file()",
    "yield": "await some_signal", "parse_json": "JSON.parse_string()", "to_json": "JSON.stringify()",
    "funcref": 'Callable(object, "method") (or the method itself: object.method)', "rand_seed": "rand_from_seed()",
    "decimals": "step_decimals()", "polar2cartesian": "Vector2.from_angle(angle) * length",
    "cartesian2polar": "Vector2(x, y).length() and .angle()", "validate_json": "JSON.new().parse()",
    "ColorN": 'Color("name") or a Color constant such as Color.RED',
    # members (Godot reports them as undeclared names)
    "rect_position": "position", "rect_global_position": "global_position", "rect_size": "size",
    "rect_min_size": "custom_minimum_size", "rect_rotation": "rotation", "rect_scale": "scale",
    "rect_pivot_offset": "pivot_offset", "rect_clip_content": "clip_contents", "margin_left": "offset_left",
    "margin_top": "offset_top", "margin_right": "offset_right", "margin_bottom": "offset_bottom",
    "translation": "position", "global_translation": "global_position",
}

# Godot 3 names that a Godot 4 project also often uses for its own classes (a dungeon's Room, a game's World): a
# snippet that uses one without defining it gets a hint, but lenient checking takes it to be the book's own class.
GODOT3_AMBIGUOUS = {"World", "Room", "Portal", "Path", "Skeleton", "Geometry"}

# (pattern, hint, strong, name). strong: Godot 3 wherever it appears, so lenient checks fail on it even where Godot
# can't see it (a duck-typed `.instance()`, `move_and_slide(velocity, …)` on a base class Godot can't resolve).
# name: the hit is skipped when the script declares that name itself ("*": the word found).
_GODOT3_LINES = [(re.compile(p), h, s, n) for p, h, s, n in [
    (r"^\s*onready\s+var\b", '"onready var" is Godot 3: write "@onready var".', True, None),
    (r"^\s*export\b(\s*\(.*?\))?\s*var\b", '"export var" is Godot 3: write "@export var" (with a type).', True, None),
    (r"\bsetget\b", '"setget" is Godot 3: write "var x: set = _set_x, get = _get_x" or an inline set(value):.', True, None),
    (r"^\s*tool\s*$", '"tool" is Godot 3: write "@tool" as the first line.', True, None),
    (r"\byield\s*\(", '"yield()" is Godot 3: write "await some_signal".', True, "yield"),
    (r"\.instance\s*\(\s*\)", 'PackedScene.instance() is Godot 3: write instantiate().', True, None),
    (r"\bmove_and_slide\s*\(\s*[^)\s]",
     'move_and_slide(velocity, …) is Godot 3: set the velocity property, then call move_and_slide() with no arguments.',
     True, "move_and_slide"),
    (r"\bmove_and_slide_with_snap\s*\(",
     "move_and_slide_with_snap() is Godot 3: set floor_snap_length (e.g. 0.3) and the velocity property, then call "
     "move_and_slide() with no arguments.", True, "move_and_slide_with_snap"),
    (r"\bconnect\s*\(\s*\"[^\"]*\"\s*,\s*self\s*,",
     'connect("signal", self, "method") is Godot 3: write signal_name.connect(method).', True, None),
    (r"^\s*(remote|master|puppet|remotesync|mastersync|puppetsync)\s+func\b",
     'remote/master/puppet functions are Godot 3: use the @rpc annotation.', True, None),
    (r"\.change_scene\s*\(", 'change_scene() is Godot 3: use change_scene_to_file() (or change_scene_to_packed()).',
     True, None),
    (r"(?<![\w.])(?:self\s*\.\s*)?update\s*\(\s*\)", 'CanvasItem.update() is Godot 3: call queue_redraw().', False,
     "update"),
    (r"\b(rect_position|rect_global_position|rect_size|rect_min_size|rect_rotation|rect_scale|rect_pivot_offset|"
     r"margin_left|margin_top|margin_right|margin_bottom)\b",
     'rect_* and margin_* properties are Godot 3: use position, size, custom_minimum_size, rotation, scale, offset_*.',
     True, "*"),
    (r"(?<![\w.$])(?:self\s*\.\s*)?translation\b(?!\s*\()", 'Spatial.translation is Godot 3: use position.', False,
     "translation"),
]]
_NODE_PATHS = re.compile(r"\$[\w/.]+|\$\"\"|(?<![\w)\]\"'])%[A-Za-z_][\w/]*")
_DECLARED = re.compile(r"^[ \t]*(?:static[ \t]+)?(?:var|const|func|signal|class|class_name|enum)[ \t]+([A-Za-z_]\w*)", re.M)
_PARAMS = re.compile(r"^[ \t]*(?:static[ \t]+)?func[ \t]+\w+[ \t]*\(([^)\n]*)\)", re.M)
_FOR_VAR = re.compile(r"^[ \t]*for[ \t]+([A-Za-z_]\w*)[ \t]+in\b", re.M)

# Strings and comments, read the way Godot's GDScript tokenizer reads them (modules/gdscript/gdscript_tokenizer.cpp),
# because the risky-call screen must see code exactly where Godot does: a comment runs from # to the end of the line
# (a lone "\r" doesn't end it); a string opens with " or ' (or three of them) and closes at the next unescaped quote
# of its kind (three in a row for a triple-quoted one). A string written with one quote can run over several lines:
# Godot takes a line break inside it as part of the string, and a backslash before one as an escaped (dropped) line
# break. A backslash takes the next character with it; before a lone "\r" it takes the character after that too
# (Godot's tokenizer does). In a raw string (r"…", r at the start of a token) a backslash takes only a quote of the
# string's kind or another backslash. Whichever of "#" and a quote comes first wins.
_LEX_START = re.compile(r"#|\"\"\"|'''|\"|'")
_LEX_STOP = {'"': re.compile(r'[\\"]'), "'": re.compile(r"[\\']"), '"""': re.compile(r'\\|"""'),
             "'''": re.compile(r"\\|'''")}


def _is_raw(code: str, s: int) -> bool:
    """Whether the string whose quote is at code[s] is a raw string: r"…", with the r starting a token."""
    return s > 0 and code[s - 1] == "r" and not (s > 1 and (code[s - 2].isalnum() or code[s - 2] == "_"))


def _lex(code: str) -> list[tuple[int, int, str, str, bool]]:
    """The strings and comments in `code`, in order: [(start, end, kind ("string" or "comment"), quote (the opening
    quote: one or three double or single quotes; "" for a comment), closed)]. A string's span covers its quotes (not
    a r/&/^ prefix); a comment's stops before the line break. A string that never closes runs to the end (Godot
    refuses such a script)."""
    out: list[tuple[int, int, str, str, bool]] = []
    i, n = 0, len(code)
    while True:
        m = _LEX_START.search(code, i)
        if not m:
            return out
        s, tok = m.start(), m.group(0)
        if tok == "#":
            e = code.find("\n", s)
            e = n if e < 0 else e
            out.append((s, e, "comment", "", True))
            i = e
            continue
        stop, j, closed, raw = _LEX_STOP[tok], m.end(), False, _is_raw(code, s)
        while True:
            sm = stop.search(code, j)
            if not sm:
                j = n
                break
            if sm.group(0) == "\\":
                b = sm.start()
                nxt = code[b + 1:b + 2]
                if raw:
                    j = b + (2 if nxt in (tok[0], "\\") and nxt else 1)
                elif nxt == "\r" and code[b + 2:b + 3] != "\n":
                    j = b + 3               # Godot keeps the backslash and swallows the character after the "\r"
                else:
                    j = b + 2               # the escaped character, whatever it is (a quote, a line break…)
                continue
            j, closed = sm.end(), True
            break
        j = min(j, n)
        out.append((s, j, "string", tok, closed))
        i = j


def _rebuild(code: str, string=None, comment=None) -> str:
    """`code` with each string literal and comment replaced by string(text, quote, closed) / comment(text) (None:
    kept as it is)."""
    parts, last = [], 0
    for s, e, kind, quote, closed in _lex(code):
        fn = string if kind == "string" else comment
        if fn is None:
            continue
        parts.append(code[last:s])
        parts.append(fn(code[s:e], quote, closed) if kind == "string" else fn(code[s:e]))
        last = e
    parts.append(code[last:])
    return "".join(parts)


def _code_only(code: str) -> str:
    """`code` with string literals emptied and comments removed (line numbers kept)."""
    return _rebuild(code or "", string=lambda t, q, c: '"' + "\n" * t.count("\n") + '"', comment=lambda t: "")


def _without_comments(code: str) -> str:
    """`code` with comments removed but string literals kept (line numbers kept)."""
    return _rebuild(code or "", comment=lambda t: "")


def _mask_strings(code: str) -> str:
    """`code` with the inside of every string literal blanked to spaces: the same length and line breaks, so a match
    in it is at the same place in `code`."""
    def blank(t, q, closed):
        k = len(q)
        inner = t[k:len(t) - k] if closed else t[k:]
        return t[:k] + "".join(c if c == "\n" else " " for c in inner) + (t[len(t) - k:] if closed else "")
    return _rebuild(code or "", string=blank)


_ESCAPES = {"a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v", "'": "'", '"': '"',
            "\\": "\\"}


def _string_value(literal: str, raw: bool = False) -> str:
    """The text a GDScript string literal (with its quotes, as _lex finds it) stands for: escapes such as \\u002e
    and escaped line breaks resolved as Godot resolves them. `raw`: an r"…" string, where a backslash stays."""
    k = 3 if literal[:3] in ('"""', "'''") else 1
    body = literal[k:len(literal) - k] if len(literal) >= 2 * k else literal[k:]
    out, i, n = [], 0, len(body)
    while i < n:
        c = body[i]
        if c != "\\" or i + 1 >= n:
            out.append(c)
            i += 1
            continue
        nxt = body[i + 1]
        if raw:
            pair = nxt in (literal[:1], "\\")
            out.append(body[i:i + 2] if pair else "\\")
            i += 2 if pair else 1
        elif nxt in "uU":
            width = 4 if nxt == "u" else 6
            digits = re.match(r"[0-9A-Fa-f]{1,%d}" % width, body[i + 2:i + 2 + width])
            out.append(chr(int(digits.group(0), 16)) if digits and int(digits.group(0), 16) <= 0x10FFFF else "")
            i += 2 + (len(digits.group(0)) if digits else 0)
        elif nxt == "\n":
            i += 2
        elif nxt == "\r" and body[i + 2:i + 3] == "\n":
            i += 2                          # Godot drops the "\r" and keeps the line break
        elif nxt == "\r":
            out.append("\\")                # a lone "\r": Godot keeps the backslash, drops the next character
            i += 3
        else:
            out.append(_ESCAPES.get(nxt, nxt))
            i += 2
    return "".join(out)


def _declared(code_only: str) -> set[str]:
    """Names a script declares itself: its variables, constants, functions (and their parameters), signals, classes,
    enums and for-loop variables."""
    names = set(_DECLARED.findall(code_only)) | set(_FOR_VAR.findall(code_only))
    for params in _PARAMS.findall(code_only):
        for p in params.split(","):
            m = re.match(r"\s*([A-Za-z_]\w*)", p)
            if m:
                names.add(m.group(1))
    return names


def godot3_idioms(code: str) -> list[dict]:
    """Godot 3 habits in `code`, found by pattern, with what Godot 4 wants instead: [{"line", "found", "hint",
    "strong"}]. Godot's parser stops at the first syntax error, so this lists the ones after it too. "strong" hits are
    Godot 3 wherever they appear; the others (a bare update(), `translation`, Godot 3 class names) are hints only. Node
    paths ($Camera, %Sprite) and names the script declares itself (its own func update()) don't count. Informational:
    whether code is right is Godot's call (only lenient checks, which already second-guess Godot, use "strong")."""
    t = _code_only(code or "")
    declared = _declared(t)
    t = _NODE_PATHS.sub(lambda m: " " * len(m.group(0)), t)
    out = []
    for n, ln in enumerate(t.split("\n"), 1):
        for pat, hint, strong, name in _GODOT3_LINES:
            m = pat.search(ln)
            if not m:
                continue
            check = m.group(1) if name == "*" else name
            if check and check in declared:
                continue
            out.append({"line": n, "found": m.group(0).strip(), "hint": hint, "strong": strong})
        for m in re.finditer(r"\b([A-Z][A-Za-z0-9]+)\b", ln):
            w = m.group(1)
            if w in GODOT3_RENAMES and w not in declared:
                out.append({"line": n, "found": w, "hint": f"{w} is Godot 3: use {GODOT3_RENAMES[w]}.", "strong": False})
    return out


# OS functions and properties that Godot 4 moved elsewhere (Godot reports 'Static function "get_ticks_msec()" not
# found in base "GDScriptNativeClass"', without a suggestion).
_MOVED_FROM_OS = {
    "get_ticks_msec": "Time.get_ticks_msec()", "get_ticks_usec": "Time.get_ticks_usec()",
    "get_unix_time": "Time.get_unix_time_from_system()", "get_system_time_msecs": "Time.get_unix_time_from_system()",
    "get_system_time_secs": "Time.get_unix_time_from_system()", "get_datetime": "Time.get_datetime_dict_from_system()",
    "get_date": "Time.get_date_dict_from_system()", "get_time": "Time.get_time_dict_from_system()",
    "get_screen_size": "DisplayServer.screen_get_size()", "window_size": "get_window().size",
    "window_fullscreen": "get_window().mode", "set_window_title": "get_window().title = …",
    "get_window_size": "get_window().size", "set_window_size": "get_window().size = …",
}


def _hint(message: str) -> str | None:
    """A Godot 4 hint for an error message about a Godot 3 name, when Godot didn't give one itself."""
    if "Did you mean" in message:
        return None
    if re.search(r'Too many arguments for "move_and_slide\(\)"', message):
        return "Godot 4: set the velocity property, then call move_and_slide() with no arguments (it returns a bool)."
    m = re.search(r'(?:Static function "(\w+)\(\)" not found in base "GDScriptNativeClass"|'
                  r'Cannot find member "(\w+)" in base "OS")', message)
    if m and (m.group(1) or m.group(2)) in _MOVED_FROM_OS:
        name = m.group(1) or m.group(2)
        return f"OS.{name} is Godot 3: use {_MOVED_FROM_OS[name]}."
    for name in re.findall(r'"([A-Za-z_]\w*)(?:\(\))?"', message):
        if name in GODOT3_RENAMES:
            return f"{name} is Godot 3: use {GODOT3_RENAMES[name]}."
    return None


# ====================================================================================================== preparing code

_DECL = re.compile(r"^(extends|class_name|func|static|var|const|signal|enum|class|@\w+|tool|onready|export|remote|"
                   r"master|puppet|remotesync|mastersync|puppetsync)\b")
_SCRIPT_ANNOT = re.compile(r"^@(tool|icon|static_unload)\b")
_FUNC_START = re.compile(r"^(?:static[ \t]+)?func\b")
_PLAIN_VAR = re.compile(r"^var\b")
_ANNOTATED_DECL = re.compile(r"\b(?:var|func|signal|const|enum|class)\b")
_EXTENDS = re.compile(r"^(?:extends[ \t]|class_name[ \t]+\w+[ \t]+extends[ \t])", re.M)
_RETURNS_VALUE = re.compile(r"^[ \t]*return\b[ \t]*[^ \t#\n]")


def guess_base(code: str) -> str:
    """The class a snippet with no `extends` most likely belongs in: CharacterBody2D/3D when it moves a body
    (velocity, move_and_slide, is_on_floor), Node2D/Node3D when it moves itself in 2D/3D, Control for UI code, else
    Node."""
    t = _code_only(code)
    n3 = len(re.findall(r"\b(Vector3|Basis|Transform3D|Camera3D|Node3D|rotate_y|rotate_x|global_transform\.basis)\b", t))
    n2 = len(re.findall(r"\b(Vector2|Transform2D|Node2D|Sprite2D|draw_\w+|queue_redraw)\b", t))
    if re.search(r"\bmove_and_slide[ \t]*\(|\bis_on_floor[ \t]*\(|\bvelocity\b|\bup_direction\b|\bget_gravity[ \t]*\(", t):
        return "CharacterBody3D" if n3 > n2 else "CharacterBody2D"
    if re.search(r"\b(add_theme_\w+|grab_focus|custom_minimum_size|anchor_\w+|mouse_filter|size_flags_\w+)\b", t):
        return "Control"
    moves = re.search(r"\b(position|rotation|global_position|transform|look_at|translate|rotate|scale)\b", t)
    if moves and n3 > n2:
        return "Node3D"
    if (moves or re.search(r"\bdraw_\w+[ \t]*\(", t)) and n2 >= n3 and n2 > 0:
        return "Node2D"
    return "Node"


def _depth_change(line: str) -> int:
    t = _code_only(line)
    return sum(t.count(c) for c in "([{") - sum(t.count(c) for c in ")]}")


def _blocks(lines: list[str]) -> list[list[int]]:
    """Top-level blocks: a line that starts at column 0, with the indented, blank and bracket-continuation lines that
    follow it. Indices into `lines`."""
    blocks: list[list[int]] = []
    depth = 0
    cont = False
    for i, ln in enumerate(lines):
        starts = bool(ln.strip()) and ln[:1] not in (" ", "\t") and depth <= 0 and not cont
        if starts or not blocks:
            blocks.append([i])
        else:
            blocks[-1].append(i)
        depth = max(0, depth + _depth_change(ln))
        cont = _code_only(ln).rstrip().endswith("\\")
    return blocks


# What an `extends` hint may be: "auto", a class name (dotted for an inner class) or a quoted res:// path with no ".."
# part (Godot resolves "res://../x.gd" outside the throwaway project, loads that file from anywhere on disk and runs
# its load-time code while only checking, and the screen never reads it). jobs.godot_extends_hint, which checks
# --extends and a request's "extends" before they get here, should keep the same rule; this one is what counts.
_EXTENDS_HINT = re.compile(r'auto|[A-Za-z_][A-Za-z0-9_.]*|"res://(?!(?:[^"/]*/)*\.\.(?:/|"))[^"\\\x00-\x1f]+"')


def valid_extends_hint(hint) -> str | None:
    """The `extends` hint as check_script, check_many and _prepare use it: None when absent or empty, else "auto", a
    class name such as CharacterBody3D or a quoted res:// path such as '"res://player.gd"', stripped. Raises
    ValueError for anything else. The hint is pasted into the script as `extends <hint>`, so a newline in it would
    add code of its own, and code that runs as the script loads (a `static var` initialiser) runs even when Godot
    only checks the script. A res:// path with a ".." part is refused too: it names a file outside the project,
    which Godot would load (and run the load-time code of) without the screen ever reading it."""
    if hint is None:
        return None
    if not isinstance(hint, str):
        raise ValueError(f"extends_hint must be text (got {type(hint).__name__})")
    h = hint.strip()
    if not h:
        return None
    if not _EXTENDS_HINT.fullmatch(h):
        if re.fullmatch(r'"res://[^"\\\x00-\x1f]+"', h):
            raise ValueError(f'extends_hint may not leave the project: a res:// path with a ".." part names a file '
                             f'Godot would load from outside it (got {hint!r})')
        raise ValueError(f'extends_hint must be "auto", a class name such as CharacterBody3D, or a quoted res:// path '
                         f'such as "res://player.gd" (got {hint!r})')
    return h


def _prepare(code: str, extends_hint: str | None, fragment) -> dict:
    """The script Godot will check: `code` with its line endings made "\\n" and dedented; when `fragment` (True, or
    "auto" and the code has top-level statements, which a script can't have) its top-level statements moved into a
    function at the end (declared `-> void` unless the snippet returns a value, as a function body from a book may;
    with no function of its own the snippet is one function's body, so its plain `var` lines go in there too);
    and, when the code has no `extends` and `extends_hint` is given ("auto" guesses with guess_base), an `extends`
    line added. A hint that isn't "auto", a class name or a quoted res:// path raises ValueError (valid_extends_hint).
    Returns {"text", "map" (checked line -> original line, None for added lines), "extends_added", "fragment"}.

    The text can differ from `code` in more than the added lines (a line ending Godot doesn't take as one, a line
    moved out of a multi-line string), so the risky-call screen reads this text, not `code` (_refuse_risky)."""
    extends_hint = valid_extends_hint(extends_hint)
    text = textwrap.dedent(code.replace("\r\n", "\n").replace("\r", "\n")).rstrip()
    lines = text.split("\n")
    out, mapping = list(lines), list(range(1, len(lines) + 1))
    wrapped = False
    if fragment:
        blocks = _blocks(lines)
        statement = [b for b in blocks
                     if lines[b[0]].strip() and not lines[b[0]].lstrip().startswith("#") and not _DECL.match(lines[b[0]])]
        if statement and not any(_FUNC_START.match(lines[b[0]]) for b in blocks):
            # A snippet with statements and no function is one function's body (a book's `var p = $Player` then
            # `p.take_damage(3)`), so its plain `var` lines are locals and go into the function with the statements;
            # left at the top they would be members, and Godot refuses `$` in a member's default. A `var` under an
            # annotation line (@export, @onready) stays a member.
            under_annotation = False
            for b in blocks:
                first = lines[b[0]]
                if not first.strip() or first.lstrip().startswith("#"):
                    continue
                if _PLAIN_VAR.match(first) and not under_annotation:
                    statement.append(b)
                whole = _code_only("\n".join(lines[i] for i in b))
                under_annotation = first.startswith("@") and not _ANNOTATED_DECL.search(whole)
        if statement and (fragment is True or fragment == "auto"):
            stmt_lines = {i for b in statement for i in b}
            out = [lines[i] for i in range(len(lines)) if i not in stmt_lines]
            mapping = [i + 1 for i in range(len(lines)) if i not in stmt_lines]
            uses_tabs = any(ln.startswith("\t") for ln in lines)
            uses_spaces = any(ln.startswith(" ") for ln in lines)
            ind = "    " if uses_spaces and not uses_tabs else "\t"
            returns_value = any(_RETURNS_VALUE.match(_code_only(lines[i])) for i in stmt_lines)
            out.append("func _periscope_snippet():" if returns_value else "func _periscope_snippet() -> void:")
            mapping.append(None)
            for i in sorted(stmt_lines):
                out.append(ind + lines[i] if lines[i].strip() else "")
                mapping.append(i + 1)
            out.append(ind + "pass")
            mapping.append(None)
            wrapped = True
    base = None
    if extends_hint and not _EXTENDS.search("\n".join(out)):
        base = guess_base(text) if extends_hint == "auto" else extends_hint
        k = 0
        while k < len(out) and (not out[k].strip() or out[k].lstrip().startswith("#") or _SCRIPT_ANNOT.match(out[k].strip())):
            k += 1
        out.insert(k, f"extends {base}")
        mapping.insert(k, None)
    return {"text": "\n".join(out) + "\n", "map": mapping, "extends_added": base, "fragment": wrapped}


_UNRESOLVED = [
    re.compile(r'^Identifier "(?P<name>\w+)" not declared in the current scope\.'),
    re.compile(r'^Function "(?P<name>\w+)\(\)" not found in base self\.'),
    re.compile(r'^Could not find type "(?P<name>[\w.]+)" in the current scope\.'),
    re.compile(r'^Could not find base class "(?P<name>[\w.]+)"\.'),
    re.compile(r'^Could not resolve super class path "(?P<name>[^"]+)"\.'),
    re.compile(r'^Preload file "(?P<name>[^"]+)" does not exist\.'),
    re.compile(r'^Could not preload resource file "(?P<name>[^"]+)"\.'),
]
_KNOCK_ON = re.compile(r"Cannot infer the type of|doesn't have a set type|because the value doesn't have")
_BASE_UNRESOLVED = re.compile(r'^(?:Could not find base class "[\w.]+"|Could not resolve super class path "[^"]+")\.')
_EXTENDS_TARGET = re.compile(r'(\bextends[ \t]+)("[^"\n]*"|\'[^\'\n]*\'|[A-Za-z_][\w.]*)')


def _is_godot3_name(name: str) -> bool:
    root = name.split(".")[0]
    return root in GODOT3_RENAMES and root not in GODOT3_AMBIGUOUS


def _split_unresolved(errors: list[dict]) -> tuple[list[dict], list[dict]]:
    """Lenient checking: separate errors about names a snippet uses but doesn't define (a constant, a function, an
    autoload, a class or file from the book's project) from real errors. A name Godot suggests a replacement for
    ('Did you mean…') or a known Godot 3 name (GODOT3_RENAMES, except the GODOT3_AMBIGUOUS ones, which get a hint)
    always stays an error. Knock-on errors on the same line ("Cannot infer the type…") go with the unresolved name."""
    real, unresolved = [], []
    for e in errors:
        msg = e["message"]
        name = None
        for pat in _UNRESOLVED:
            m = pat.match(msg)
            if m:
                name = m.group("name")
                break
        if name and "Did you mean" not in msg and not _is_godot3_name(name):
            rec = {**e, "name": name}
            root = name.split(".")[0]
            if root in GODOT3_AMBIGUOUS:
                rec["hint"] = (f"{root} is also a Godot 3 class (Godot 4: {GODOT3_RENAMES[root]}); it was taken to be "
                               f"the book's own {root}.")
            unresolved.append(rec)
        else:
            real.append(e)
    lines = {e["line"] for e in unresolved}
    knock = [e for e in real if e["line"] in lines and _KNOCK_ON.search(e["message"])]
    return [e for e in real if e not in knock], unresolved + knock


def _map_line(line: int | None, mapping: list | None) -> int | None:
    if mapping is None or line is None:
        return line
    if line < 1 or line > len(mapping):
        return None
    return mapping[line - 1]


def _finish_errors(errors: list[dict], prep: dict | None, lenient: bool) -> tuple[list[dict], list[dict]]:
    """Errors as results show them: {"line" (of the code as given), "message", "kind", "hint"?, "count"?}; with
    `lenient`, split into (errors, unresolved). `prep` is _prepare's output (None: the code ran as given)."""
    out = []
    for e in errors:
        rec = {"line": _map_line(e.get("line"), prep["map"] if prep else None), "message": e["message"], "kind": e["kind"]}
        if e.get("line") is not None and rec["line"] is None:
            rec["in_added_code"] = True
        if e.get("count"):
            rec["count"] = e["count"]
        h = _hint(e["message"])
        if h:
            rec["hint"] = h
        out.append(rec)
    if not lenient:
        return out, []
    return _split_unresolved(out)


# ====================================================================================================== risky calls

_TEST_GROUP = "the test itself"
# (group, pattern). Matched on the whole code with strings and comments removed and "\" line continuations joined, so
# a call split over lines (inside brackets, or after a continuation) is still one match; reported at its first line.
_RISKY_RULES = [(g, re.compile(p)) for g, p in [
    ("programs", r"\bOS\s*\.\s*(?:execute|execute_with_pipe|create_process|create_instance|kill|shell_open|"
                 r"shell_show_in_file_manager|open_with_program|move_to_trash|crash|set_environment|unset_environment|"
                 r"set_restart_on_exit)\b"),
    ("programs", r"\.\s*(?:execute_with_pipe|create_process|create_instance|shell_open|shell_show_in_file_manager|"
                 r"open_with_program|move_to_trash)\s*\("),
    ("files", r"\b(?:DirAccess|FileAccess|ResourceSaver|ConfigFile|ZIPPacker|PCKPacker|GDExtensionManager|Crypto|"
              r"CryptoKey|X509Certificate)\b"),
    ("files", r"\bProjectSettings\s*\.\s*save\w*"),
    ("files", r"\bResourceLoader\s*\.\s*list_directory\b"),
    # what else writes a file at a path it is given: Image, AudioStreamWAV, GLTFDocument (FBXDocument), TextServer
    ("files", r"\.\s*(?:save_(?:png|jpg|webp|exr|dds)|save_to_wav|write_to_filesystem|save_support_data)\s*\("),
    ("network", r"\b(?:HTTPRequest|HTTPClient|TCPServer|StreamPeerTCP|StreamPeerTLS|PacketPeerUDP|PacketPeerDTLS|"
                r"DTLSServer|UDPServer|WebSocketPeer|WebSocketMultiplayerPeer|ENetConnection|ENetMultiplayerPeer|"
                r"WebRTCPeerConnection|WebRTCMultiplayerPeer|UPNP|UPNPDevice|JavaScriptBridge|StreamPeerUDS|UDSServer|"
                r"StreamPeerSocket|SocketServer)\b"),     # UDS: local sockets, at a file path (bind() makes one)
    ("network", r"\bIP\s*\.\s*\w+"),
    ("code built at run time", r"\b(?:Expression|GDScript|dict_to_inst|bytes_to_var_with_objects)\b"),
    ("code built at run time", r"\.\s*load_resource_pack\s*\("),     # loads scripts from a .pck/.zip anywhere
    ("code built at run time", r"\bget_singleton\s*\("),
    ("code built at run time", r"\bClassDB\s*\.\s*(?:instantiate|class_call_static)\b"),
    ("code built at run time", r"\bOS\s*\.\s*(?:call|callv|call_deferred|get|set|get_indexed|set_indexed)\b"),
    ("code built at run time", r"\bOS\b(?!\s*\.)"),
    (_TEST_GROUP, r"\bget_main_loop\b"),
    (_TEST_GROUP, r"\bget_property_list\s*\("),
    (_TEST_GROUP, r"\bget_tree\s*\(\s*\)\s*(?:\.\s*(?:get|set|call|callv|get_script|set_script|get_meta|set_meta|"
                  r"get_indexed|set_indexed)\s*\(|\[)"),
]]
RISKY_GROUPS = ("programs", "files", "network", "code built at run time", _TEST_GROUP)
_DYNAMIC_CALL = re.compile(r"\b(call|callv|call_deferred|callv_deferred|Callable)\s*\(")
_RISKY_METHODS = {"execute", "execute_with_pipe", "create_process", "create_instance", "shell_open",
                  "shell_show_in_file_manager", "open_with_program", "move_to_trash", "kill", "crash",
                  "set_environment", "unset_environment", "get_singleton", "instantiate", "class_call_static",
                  "set_script", "open", "remove_absolute", "rename_absolute", "make_dir_absolute",
                  "make_dir_recursive_absolute", "copy_absolute", "request", "connect_to_host", "save",
                  "list_directory", "save_png", "save_jpg", "save_webp", "save_exr", "save_dds", "save_to_wav",
                  "write_to_filesystem", "save_support_data", "load_resource_pack", "bind", "listen"}
_PLAIN_NAME = re.compile(r"""^&?(?:"(\w+)"|'(\w+)')$""")
DYNAMIC_CALLS_READ = 200     # risky_calls reads the arguments of this many call()/Callable() in a script; past it,
                             # the script is flagged as a whole (no gameplay script has that many)
CALL_ARGS_READ = 2000        # characters of a call()/Callable()'s arguments read; a method name not found by then
                             # is flagged, not skipped

# Where a script names another file for Godot to load: `extends "…"` (the script's own or an inner class's) and the
# first argument of preload(), load() (ResourceLoader.load() too) and load_threaded_request(). Matched outside strings
# and comments; a line continuation ("\" at a line's end) can sit between the parts.
_PATH_USE = re.compile(r"\b(extends)(?:[ \t]|\\\r?\n)+|"
                       r"\b(preload|load|load_threaded_request)(?:[ \t]|\\\r?\n)*\((?:\s|\\(?=\r?\n))*")
# A path that leaves the throwaway project Godot runs in: a ".." part (res://../…, ../…, user://../…) or an absolute
# one (/…, C:/…, \\server\…, file:…). Godot resolves both and loads that file from anywhere on disk.
_LEAVES_PROJECT = re.compile(r"(?:^|[/\\])\.\.(?:[/\\]|$)|^(?:[/\\]|[A-Za-z]:|file:)", re.I)


def _line_index(text: str) -> list[int]:
    """Where each line of `text` starts, for _line_at."""
    return [0] + [m.end() for m in re.finditer(r"\n", text)]


def _line_at(index: list[int], pos: int) -> int:
    return bisect.bisect_right(index, pos)


def _call_args(kept: str, masked: str, start: int, limit: int = CALL_ARGS_READ) -> tuple[list[str], bool]:
    """The arguments of the call whose "(" is just before `start`, split at top-level commas: (args, complete).
    `kept` is the code without comments and `masked` the same with the inside of strings blanked (_mask_strings), so
    brackets and commas inside strings don't count; an argument can run over several lines, as Godot allows inside
    brackets. complete is False when `limit` characters were read without reaching the closing bracket (the last
    argument is then partial)."""
    args, depth, i, a0 = [], 0, start, start
    end = min(len(masked), start + limit)
    while i < end:
        c = masked[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                args.append(kept[a0:i].strip())
                return ([] if args == [""] else args), True
            depth -= 1
        elif c == "," and depth == 0:
            args.append(kept[a0:i].strip())
            a0 = i + 1
        i += 1
    args.append(kept[a0:i].strip())
    return args, False


def _path_uses(code: str) -> list[dict]:
    """Every place `code` names a file for Godot to load (_PATH_USE): [{"line", "kind" ("extends", "preload", "load",
    "load_threaded_request"), "path" (the text the string stands for, escapes resolved), "literal" (False when the
    path isn't one plain string: built from constants or at run time)}]. A class name after `extends` isn't a path
    and isn't listed; nor is a script's own `func load(…)`."""
    kept = _without_comments(code or "")
    masked = _mask_strings(kept)
    starts = {s: (e, closed) for s, e, kind, _q, closed in _lex(kept) if kind == "string"}
    index = _line_index(kept)
    out = []
    for m in _PATH_USE.finditer(masked):
        kind = m.group(1) or m.group(2)
        if kind != "extends" and re.search(r"\bfunc[ \t]+$", masked[max(0, m.start() - 40):m.start()]):
            continue                                     # func load(path): the script's own function
        p = m.end()
        q = p + 1 if kept[p:p + 1] in ("&", "^", "r") and (p + 1) in starts else p
        line = _line_at(index, m.start())
        if q not in starts:
            if kind != "extends":                        # extends ClassName: not a path
                out.append({"line": line, "kind": kind, "path": None, "literal": False})
            continue
        e, closed = starts[q]
        path = _string_value(kept[q:e], raw=kept[p:q] == "r")
        after = re.match(r"(?:\s|\\(?=\r?\n))*(.?)", masked[e:e + CALL_ARGS_READ]).group(1)
        literal = closed and (kind == "extends" or after in (")", ","))
        out.append({"line": line, "kind": kind, "path": path, "literal": literal})
    return out


def risky_calls(code: str) -> list[dict]:
    """Calls in `code` that a gameplay script has no reason to make: [{"line", "call", "group"}] (plus "path" for a
    file named to load), once per line and call, in order. Groups: "programs" (OS.execute, OS.open_with_program…),
    "files" (FileAccess, DirAccess, ConfigFile, ResourceSaver, Crypto keys and certificates, what writes a file at a
    path: Image.save_png/jpg/webp/exr/dds, AudioStreamWAV.save_to_wav, GLTFDocument.write_to_filesystem,
    TextServer.save_support_data; ResourceLoader.list_directory…, and extends/preload/load naming a file
    outside the project: a path with a ".." part or an absolute one, or preload of a path built from constants),
    "network" (HTTPRequest, sockets, local StreamPeerUDS/UDSServer sockets…), "code built at run time" (Expression,
    GDScript, Engine.get_singleton, ClassDB.instantiate, ProjectSettings.load_resource_pack, the OS singleton passed
    around, call()/Callable() with a method name built from strings or naming one of those calls) and "the test itself" (reaching into Periscope's test scene: get_main_loop,
    get_tree().get(…), get_property_list, the word "periscope"). Comments and the inside of strings are ignored
    (found where Godot's tokenizer finds them: see _lex), except where a string names the method a call() makes or
    a file to load. A call can run over several lines (inside brackets, or after a "\\" line continuation).

    This is a pattern check that catches the usual calls and the usual indirections, not a sandbox. Calls that only
    read a file at a path they are given (Image.load_from_file, XMLParser.open, ZIPReader, FontFile.load_dynamic_font,
    AudioStreamWAV.load_from_file, load() of a path built at run time…) aren't in any group: a script that is run can
    read a file of yours with them and print it into the test's output."""
    t = re.sub(r"\\(?=\r?\n)", " ", _code_only(code or ""))    # a line continuation joins the lines (same length)
    kept = _without_comments(code or "")
    masked = _mask_strings(kept)
    t_index, k_index = _line_index(t), _line_index(kept)
    out: list[dict] = []
    seen: set[tuple] = set()

    def add(n: int, call: str, group: str, **extra):
        if (n, call) not in seen:
            seen.add((n, call))
            out.append({"line": n, "call": call, "group": group, **extra})
    for group, rx in _RISKY_RULES:
        for m in rx.finditer(t):
            add(_line_at(t_index, m.start()), re.sub(r"\s+", "", m.group(0)).rstrip("(["), group)
    for m in re.finditer(r"periscope", kept, re.I):
        add(_line_at(k_index, m.start()), "periscope", _TEST_GROUP)
    for s, e, kind, _q, _closed in _lex(kept):            # spelled with escapes: "peri\u0073cope"
        if kind == "string" and "\\" in kept[s:e] and "periscope" in _string_value(kept[s:e], _is_raw(kept, s)).lower():
            add(_line_at(k_index, s), "periscope", _TEST_GROUP)
    for use in _path_uses(code):
        if use["literal"] and _LEAVES_PROJECT.search(use["path"]):
            call = (f'extends "{use["path"]}"' if use["kind"] == "extends" else f'{use["kind"]}("{use["path"]}")')
            add(use["line"], call, "files", path=use["path"])
        elif use["kind"] == "preload" and not use["literal"]:
            add(use["line"], "preload(a path built from constants)", "files", path=None)
    read = 0
    for m in _DYNAMIC_CALL.finditer(masked):              # outside strings; the arguments with them
        n = _line_at(k_index, m.start())
        read += 1
        if read > DYNAMIC_CALLS_READ:
            add(n, f"more than {DYNAMIC_CALLS_READ} call()/Callable() (the rest weren't read)", "code built at run time")
            break
        args, complete = _call_args(kept, masked, m.end())
        which = 1 if m.group(1) == "Callable" else 0
        if len(args) <= which or (not complete and len(args) == which + 1):
            if not complete:
                add(n, f"{m.group(1)}(a method name past {CALL_ARGS_READ} characters, not read)",
                    "code built at run time")
            continue
        name = args[which]
        if not name:
            continue
        plain = _PLAIN_NAME.match(name)
        if plain:
            method = plain.group(1) or plain.group(2)
            if method in _RISKY_METHODS:
                add(n, f"{m.group(1)}({method})", "code built at run time")
        elif '"' in name or "'" in name:
            add(n, f"{m.group(1)}(a method name built at run time)", "code built at run time")
    out.sort(key=lambda r: r["line"])
    return out


def has_load_time_code(code: str) -> bool:
    """Whether loading `code` can run any of it: Godot runs `static var` initialisers and `static func
    _static_init()` as it loads a script, even when it only checks it, and those can call any static function (or
    make an object and call anything). Read from the tokens, not from line starts, so an annotation, a ";" or a "\\"
    line continuation in front doesn't hide it: any `static` outside strings and comments counts (a script with
    only a static helper function is counted too; for the screen, refusing that is the safe mistake)."""
    return re.search(r"\bstatic\b", _code_only(code or "")) is not None


def _load_time_only(code: str) -> list[dict]:
    """Risky only when the script runs code as it loads: loading a file by a path built at run time
    (load(path_var), "res://" + name), which may be outside the project, and the ResourceLoader singleton passed
    around (rl.load(…) then can't be read). [{"line", "call", "group": "files"}]."""
    out = [{"line": u["line"], "call": f"{u['kind']}(a path built at run time)", "group": "files"}
           for u in _path_uses(code) if u["kind"] in ("load", "load_threaded_request") and not u["literal"]]
    t = _code_only(code or "")
    index = _line_index(t)
    out += [{"line": _line_at(index, m.start()), "call": "ResourceLoader", "group": "files"}
            for m in re.finditer(r"\bResourceLoader\b(?!(?:\s|\\(?=\r?\n))*\.)", t)]
    return out


def screen_for_check(code: str) -> list[dict]:
    """What checking `code` (loading it in Godot without running it) would run that a gameplay script has no reason
    to: [{"line", "call", "group", "path"?}]. A file named to load from outside the project (or by a preload()
    path built from constants) counts always, since Godot loads it as it compiles the script; every other risky
    call (risky_calls), and loading by a path built at run time, counts when the script has code that runs as it
    loads (has_load_time_code). Calls that reach into Periscope's own test don't matter for a check."""
    risky = [r for r in risky_calls(code) if r["group"] != _TEST_GROUP]
    if not has_load_time_code(code):
        return [r for r in risky if "path" in r]
    return sorted(risky + _load_time_only(code), key=lambda r: r["line"])


def _refuse_risky(code: str, prep: dict | None = None) -> list[dict]:
    """For checking (not running): what to refuse (screen_for_check) in the script Godot will load. Lines are lines
    of `code` (None for a line Periscope added).

    What Godot loads is `prep["text"]` (_prepare), and that is what is read: _prepare makes a lone "\\r" a line end
    (in `code` it hides the rest of a comment line) and a fragment's statements move into a function, which can move
    a line out of a multi-line string. Without `prep` (a caller that prepares the script itself), both the code with
    its line endings made "\\n" and the code as a fragment would be wrapped are read, so either way it is checked."""
    if prep is not None:
        views = [(prep["text"], prep["map"])]
    else:
        plain = (code or "").replace("\r\n", "\n").replace("\r", "\n")
        wrapped = _prepare(code or "", None, True)
        views = [(plain, None), (wrapped["text"], wrapped["map"])]
    out: list[dict] = []
    seen: set[tuple] = set()
    for text, mapping in views:
        for r in screen_for_check(text):
            line = r["line"] if mapping is None else (mapping[r["line"] - 1] if 0 < r["line"] <= len(mapping) else None)
            if (line, r["call"]) not in seen:
                seen.add((line, r["call"]))
                out.append({**r, "line": line})
    out.sort(key=lambda r: (r["line"] is None, r["line"] or 0))
    return out


def _task_allows(task: dict) -> set[str]:
    """The groups of risky calls a task's candidates may make: task.json "risky_ok" lists calls ("FileAccess") or
    groups ("files"); each allows its whole group (a save/load task that allows FileAccess also allows ConfigFile).
    Reaching into the test itself is never allowed."""
    groups: set[str] = set()
    for x in task.get("risky_ok") or []:
        x = str(x).strip()
        if x in RISKY_GROUPS:
            groups.add(x)
        else:
            groups |= {r["group"] for r in risky_calls(x)}
    groups.discard(_TEST_GROUP)
    return groups


# ====================================================================================================== file paths

# A task that allows the "files" group (the save/load task: FileAccess, DirAccess, ConfigFile, ResourceSaver…) lets
# its script open any path it is handed, and Godot keeps no script's files inside user:// or res://:
# FileAccess.open("/home/me/x", FileAccess.WRITE) writes there. So for such a task file_path_risks screens where a
# path can come from.
#
# A string that is a path out of the throwaway project. Godot runs in the project's folder, so a plain relative path
# ("save.json", "saves/a.cfg") stays inside it; these don't: absolute (/…, \…, \\server\…), a drive (C:/…, C:\…), a
# home folder (~, ~/…, ~name/…; Godot doesn't expand ~, refused anyway), a file:// or pipe:// path, or a ".." part
# anywhere (../…, res://../…, user://../…, saves/../..). "Score: 3/5", "a/b" and "Loading..." aren't paths out.
_OUTSIDE_PATH = re.compile(r"^(?:[/\\]|[A-Za-z]:[/\\]|~[^\s/\\]*(?:[/\\]|$)|(?:file|pipe)://)|"
                           r"(?:^|[/\\:])\.\.(?:[/\\]|$)", re.I)
_DOT_DOT = re.compile(r"(?:^|[/\\:])\.\.(?:[/\\]|$)")
_SEPARATORS_ONLY = re.compile(r"^[/\\]+$")
_DRIVE_ONLY = re.compile(r"^[A-Za-z]:$")                 # "C:": a Windows drive, outside the project (not "x: %d")
_CHAR_FORMAT = re.compile(r"(?<!%)%[-+0-9.*]*c")            # "%c" % 47 is "/"
# Calls that hand a script an absolute path, text from outside it, or characters no string in it shows (so a path
# no string spells), and two that make a file or folder outside the project: name -> what they hand over.
_GIVES_ABSOLUTE = "an absolute path on this computer"
_GIVES_OUTSIDE_TEXT = "text from outside the script (environment variables, the command line)"
_GIVES_SPELLED = "characters made from their codes or decoded at run time (a path no string in the script shows)"
_PATH_SOURCES = {
    **dict.fromkeys(("get_user_data_dir", "get_executable_path", "get_system_dir", "get_data_dir", "get_config_dir",
                     "get_cache_dir", "get_temp_dir", "globalize_path", "get_path_absolute", "get_drive_name",
                     "get_system_font_path", "get_system_font_path_for_text", "get_editor_paths", "EditorPaths",
                     # a DirAccess opened on a plain path ("." or "") is the disk's, not user://'s: its folder is
                     # absolute (DirAccess.open(".").get_current_dir() is the project's folder, to climb from)
                     "get_current_dir", "get_current_path"),
                    _GIVES_ABSOLUTE),
    **dict.fromkeys(("get_environment", "get_cmdline_args", "get_cmdline_user_args"), _GIVES_OUTSIDE_TEXT),
    **dict.fromkeys(("chr", "char", "uri_decode", "uri_file_decode", "c_unescape", "xml_unescape", "base64_to_utf8"),
                    _GIVES_SPELLED),
    "create_temp": "a temporary file or folder in the system's temp folder, outside the project",
    "create_link": "a link that can point anywhere on disk",
}
_PATH_SOURCE = re.compile(r"(?:\b([A-Za-z_]\w*)\s*\.\s*)?\b(get_string_from_\w+|" +
                          "|".join(sorted(_PATH_SOURCES, key=len, reverse=True)) + r")\b")
# DirAccess's static file calls, and how many of their first arguments are paths.
_ABSOLUTE_CALLS = {"remove_absolute": 1, "rename_absolute": 2, "copy_absolute": 2, "make_dir_absolute": 1,
                   "make_dir_recursive_absolute": 1, "dir_exists_absolute": 1}
_ABSOLUTE_CALL = re.compile(r"\b(" + "|".join(_ABSOLUTE_CALLS) + r")\s*\(")
_NODE_PATH_CALL = re.compile(r"(?<![\w$])(get_node|get_node_or_null|has_node|get_node_and_resource|"
                             r"has_node_and_resource)\s*\(\s*$")
_CALLED_NAME = re.compile(r"(?<!\w)([A-Za-z_]\w*)\s*$")            # the name before a call's "("
# String methods whose first argument is only looked for, compared or taken out (never in what they hand back): a
# string given to one ("\\d+" to RegEx.compile, "\\n" to replace) is no path.
_CONSUMED_BY = re.compile(r"\.\s*(?:compile|create_from_string|begins_with|ends_with|find|rfind|findn|rfindn|contains|"
                          r"containsn|count|countn|split|rsplit|split_floats|trim_prefix|trim_suffix|lstrip|rstrip|"
                          r"replace|replacen|match|matchn|get_slice|get_slice_count|get_slicec|has|erase|"
                          r"is_subsequence_of|is_subsequence_ofn)\s*\(\s*$")
# Calls that read a file's own bytes: get_string_from_utf8() on what they hand back reads the file's text.
_FILE_BYTES = {"get_buffer", "get_file_as_bytes", "read_file"}
_PRINTS = {"print", "prints", "printt", "printraw", "printerr", "print_rich", "print_debug", "print_verbose",
           "push_warning", "push_error"}
PATH_SCAN = 4000             # characters file_path_risks looks back for the print() a value goes to; past it, not
                             # taken as printed
PATH_PRINT_CHECKS = 300      # findings file_path_risks checks for going only to print(), and lone "/" (or "C:")
                             # arguments it checks for being only searched for; past it they all count (a save
                             # script has a handful; this keeps a flood of them from taking minutes)


def _gives(name: str) -> str:
    return _GIVES_SPELLED if name.startswith("get_string_from_") else _PATH_SOURCES[name]


def _shown(value: str, limit: int = 60) -> str:
    """A string's value as a quoted literal for a message, cut (marked) past `limit` characters."""
    v = value if len(value) <= limit else value[:limit] + "…"
    return json.dumps(v, ensure_ascii=False)


def _why_outside(v: str) -> str:
    if _DOT_DOT.search(v):
        return 'it has a ".." part, which climbs out of the folder it starts in'
    if re.match(r"(?:file|pipe)://", v, re.I):
        return f"a {v.split(':', 1)[0].lower()}:// path reaches the disk outside the project"
    if v.startswith("~"):
        return "a home-folder path"
    return "an absolute path"


def _open_bracket(masked: str, pos: int, limit: int = PATH_SCAN) -> int | None:
    """Where the innermost bracket around `pos` opens in `masked` (_mask_strings), or None (none within `limit`)."""
    depth, i, stop = 0, pos - 1, max(-1, pos - 1 - limit)
    while i > stop:
        c = masked[i]
        if c in ")]}":
            depth += 1
        elif c in "([{":
            if depth == 0:
                return i
            depth -= 1
        i -= 1
    return None


def _close_bracket(masked: str, q: int, limit: int = PATH_SCAN) -> int | None:
    """Where the bracket opened at `q` closes, or None (not within `limit`)."""
    depth, i, stop = 0, q + 1, min(len(masked), q + 1 + limit)
    while i < stop:
        c = masked[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return i
            depth -= 1
        i += 1
    return None


def _only_printed(masked: str, pos: int, declared: set) -> bool:
    """Whether the value at `pos` goes only to print() (or prints, printerr, push_warning, push_error…): its innermost
    bracket is the print call's, or a str( ) or a [ ] (whose closing bracket ends the argument) inside it. Then it
    reaches no file call: print("Saved to " + ProjectSettings.globalize_path(path)) is fine. Not when a lambda sits
    in between (it could be called there), nor inside [ ] followed by more (["/x"].map(DirAccess.remove_absolute))."""
    i = pos
    for _ in range(8):
        q = _open_bracket(masked, i)
        if q is None:
            return False
        if masked[q] == "[":
            close = _close_bracket(masked, q)
            if close is None or not re.match(r"\s*[,)]", masked[close + 1:close + 1 + PATH_SCAN]):
                return False
            i = q
            continue
        m = _CALLED_NAME.search(masked, max(0, q - 64), q) if masked[q] == "(" else None
        method = m is not None and masked[max(0, m.start(1) - 16):m.start(1)].rstrip().endswith(".")
        name = m.group(1) if m and not method and m.group(1) not in declared else None
        if name in _PRINTS:
            return not re.search(r"\bfunc\b", masked[q:pos])
        if name != "str":
            return False
        i = q
    return False


def _joins(masked: str, start: int) -> bool:
    """Whether the string starting at `start` is added to something before it: after "+", "+=" or path_join(."""
    before = masked[max(0, start - PATH_SCAN):start].rstrip()
    return before.endswith(("+", "+=")) or re.search(r"\.\s*path_join\s*\($", before) is not None


def _starts_a_path(masked: str, start: int, end: int) -> bool:
    """For a string that is only "/" or "\\" (the usual joiner: "user://saves" + "/" + name): whether it starts a
    path instead, which then begins at the top of the disk: not added to anything (_joins) and followed by "+", "."
    or "%" ("/" + "etc", "/".join(…)), or the first argument of str()."""
    if _joins(masked, start):
        return False
    before = masked[max(0, start - PATH_SCAN):start].rstrip()
    after = masked[end:end + PATH_SCAN].lstrip()
    return after[:1] in ("+", ".", "%") or re.search(r"(?<![\w.])str\s*\($", before) is not None


def _sole_arg(masked: str, end: int) -> bool:
    """Whether the string ending at `end` is a whole argument: a "," or ")" comes next."""
    return re.match(r"\s*[,)]", masked[end:end + PATH_SCAN]) is not None


_ARG_AFTER = re.compile(r"\s*[,)]")
_PLUS_STRING = re.compile(r"""\s*\+\s*[&^]?(r?)(?="|')""")
_PATH_JOIN_NEXT = re.compile(r"\s*\.\s*path_join\s*\(")


def _arg_shaped(masked: str, start: int, end: int) -> bool:
    """Whether the string from `start` to `end` stands alone between "(" or "," and "," or ")": an argument (or all
    that is inside brackets), however much blank space is around it."""
    i = start - 1
    while i >= 0 and masked[i].isspace():
        i -= 1
    return i >= 0 and masked[i] in "(," and _ARG_AFTER.match(masked, end) is not None


def _whole_arg(masked: str, start: int, declared: set) -> bool:
    """For an argument-shaped string (_arg_shaped) at `start`: whether it is a whole argument of a call (or all that
    is inside round brackets), so it is used as it is: DirAccess.open("/"), DirAccess.get_files_at("/"),
    dir.change_dir("C:"). Not inside [ ] or { } (an element), nor when the call is a string method that only looks for
    it, compares it or puts it in (path.split("/"), path.replace("\\\\", "/"): _CONSUMED_BY), nor a node path given
    to get_node() and the like. A bracket not found within PATH_SCAN characters counts as a call's."""
    q = _open_bracket(masked, start)
    if q is None:
        return True
    if masked[q] != "(":
        return False
    if _CONSUMED_BY.search(masked, max(0, q - 80), q + 1):
        return False
    node = _NODE_PATH_CALL.search(masked, max(0, q - 80), q + 1)
    return not (node and node.group(1) not in declared)


def _drive_starts_a_path(kept: str, masked: str, end: int, string_at: dict) -> bool:
    """For a string that is only a drive ("C:"): whether a path is built on it right there: .path_join(…) next, or
    "+" and then a string starting with "/" or "\\" ("C:" + "/Users"). ("x:" + str(v) is a label, not a path.)
    `string_at` maps where each string's quote is in `kept` to where it ends (_lex)."""
    if _PATH_JOIN_NEXT.match(masked, end):
        return True
    m = _PLUS_STRING.match(masked, end)
    if not m or m.end() not in string_at:
        return False
    return _string_value(kept[m.end():string_at[m.end()]], m.group(1) == "r")[:1] in ("/", "\\")


def _consumed(masked: str, start: int, end: int) -> bool:
    """Whether the string from `start` to `end` is the whole first argument of a string method that only looks for
    it, compares it or takes it out (_CONSUMED_BY): path.begins_with("/"), RegEx.compile("\\d+")."""
    return _CONSUMED_BY.search(masked, max(0, start - 80), start) is not None and _sole_arg(masked, end)


def _reads_file_bytes(masked: str, name_at: int) -> bool:
    """Whether the method called at `name_at` (after a ".") is called on what a file read hands back:
    file.get_buffer(n).get_string_from_utf8(), FileAccess.get_file_as_bytes(path)…, zip.read_file(name)…"""
    before = masked[max(0, name_at - PATH_SCAN):name_at].rstrip()
    if not before.endswith("."):
        return False
    before = before[:-1].rstrip()
    if not before.endswith(")"):
        return False
    q = _open_bracket(before, len(before) - 1, PATH_SCAN)
    m = _CALLED_NAME.search(before, max(0, q - 64), q) if q is not None and before[q] == "(" else None
    return m is not None and m.group(1) in _FILE_BYTES


def _project_arg(arg: str, declared: set) -> bool:
    """Whether a path argument of a DirAccess *_absolute call is a user:// or res:// string (with whatever is added
    to it), or starts with a plain name (a parameter, variable or constant, or a function of the script's own), whose
    value file_path_risks reads where it is made."""
    a = arg.strip()
    m = re.match(r"[&^]?r?(\"\"\"|'''|\"|')", a)
    if m:
        return a[m.end():].startswith(("user://", "res://"))
    m = re.match(r"([A-Za-z_]\w*)\s*(\(?)", a)
    if not m:
        return False
    return m.group(1) in declared if m.group(2) else m.group(1) not in ("str", "String")


def file_path_risks(code: str) -> list[dict]:
    """Where `code` can get a file path outside the throwaway project Godot runs it in, for a task that allows the
    "files" group (run_task screens a script with it then; Godot keeps no script's files inside user:// or res://):
    [{"line", "call", "group": "files", "what" (for a summary), "outside" (why, as a clause), "path"? (a string's
    value)}], once per line and call, in order. It refuses:

    - a string (read where Godot's tokenizer finds it: _lex; escapes resolved, raw r"…", StringName &"…" and NodePath
      ^"…" too) that is a path out of the project: absolute (/…, \\…, \\\\server\\…, C:/…, C:\\…), a home folder
      (~/…), a file:// or pipe:// path, or with a ".." part (../…, user://../…, res://../…). A string that only
      contains a slash mid-text ("Score: 3/5", "a/b") is fine, and so is one starting with a single "/" that is added
      to something before it (SAVE_DIR + "/slot.save", path += "/x", path_join("/x")): the rest of a path, whose start
      is screened where it is made. A lone "/" or "\\" joining two pieces ("user://saves" + "/" + name) or given to
      a string method (split("/"), replace("\\\\", "/")) is fine too; one that starts a path ("/" + "etc",
      "/".join(…), str("/", …)) or is a whole argument of any other call (DirAccess.open("/"), get_files_at("/"),
      change_dir("/"), String("/"): the top of the disk itself) is refused. So is a string that is only a Windows
      drive ("C:") given whole to a call or with a path built on it ("C:" + "/Users", "C:".path_join(…)); "x:" +
      str(v) is a label and fine;
    - calls that hand the script an absolute path or text from outside it: OS.get_user_data_dir,
      get_executable_path, get_environment, get_system_dir, get_data_dir, get_config_dir, get_cache_dir, get_temp_dir,
      get_cmdline_args, get_cmdline_user_args, get_system_font_path; ProjectSettings.globalize_path; a FileAccess's
      get_path_absolute; DirAccess.get_drive_name; a DirAccess's get_current_dir (one opened on a plain path, "." or
      "", is the disk's: its folder is the project's absolute one, to climb from) and FileDialog's get_current_path;
      EditorPaths;
    - calls that make characters no string shows: String.chr, char(), PackedByteArray.get_string_from_ascii/utf8/
      utf16/utf32/wchar…, uri_decode, uri_file_decode, c_unescape, xml_unescape, Marshalls.base64_to_utf8, and a "%c"
      format;
    - FileAccess/DirAccess.create_temp (in the system's temp folder) and DirAccess.create_link (a link can point
      anywhere);
    - any of those names in a string (the way call() and Callable() reach them: ProjectSettings.call("globalize_path",
      …));
    - a DirAccess *_absolute call (remove_, rename_, copy_, make_dir_, make_dir_recursive_, dir_exists_absolute)
      whose path argument is neither a user:// or res:// string nor starts with a plain name: DirAccess.remove_absolute(
      path) and rename_absolute(path + ".tmp", path) are fine (path's value is screened where it is made), "." + "./x"
      or str(…) there isn't.

    Let through, because the value reaches no file: a string or call whose value goes only to print(), printerr(),
    push_warning()… (_only_printed: print("Saved to ", ProjectSettings.globalize_path(path))); a node path given
    straight to get_node(), has_node() or $"…" (get_node("/root/Main")); a string that is only searched for or taken
    out by a string method (path.begins_with("/"), RegEx.compile("\\d+"), text.replace("\\n", "\n"));
    get_string_from_utf8() and the like on a file read's own bytes (file.get_buffer(n).get_string_from_utf8(),
    FileAccess.get_file_as_bytes(path)…), not on bytes from anywhere else.

    What it doesn't catch: a path put together at run time from pieces that aren't paths themselves ("." + "./x",
    "" + "/etc", a lone "/" or a "C:" kept in a variable or an array and used or joined later (const ROOT := "/" then
    DirAccess.open(ROOT)), "%s%s" % ["/", "etc"], "Xetc".replace("X", "/"), str_to_var(), bytes_to_var(),
    Marshalls.base64_to_variant() or JSON of escaped text, String.reverse(), substr() or trim_prefix() of a longer
    string such as "x/etc"), a Windows drive-relative path ("C:Users", relative to that drive's current folder), or a
    path read from a file; and file calls on such a path (FileAccess.open(path) or DirAccess.open(path) with any `path`
    is let through: the screen reads where paths come from, not where they go). Telling those apart from a correct
    answer's own run-time paths needs the values, which only running the script gives: only a sandbox closes them.
    This is a pattern screen against careless and plain hostile paths, not a sandbox: Godot has none, so run scripts
    from strangers in a container or a VM."""
    kept = _without_comments(code or "")
    masked = re.sub(r"\\(?=\r?\n)", " ", _mask_strings(kept))     # a line continuation joins the lines (same length)
    index = _line_index(kept)
    declared = _declared(_code_only(code or ""))
    out: list[dict] = []
    seen: set[tuple] = set()
    checks = [0, 0]

    def add(pos: int, call: str, what: str, outside: str, **extra):
        n = _line_at(index, pos)
        if (n, call) not in seen:
            seen.add((n, call))
            out.append({"line": n, "call": call, "group": "files", "what": what, "outside": outside, **extra})

    def printed(pos: int) -> bool:
        checks[0] += 1
        return checks[0] <= PATH_PRINT_CHECKS and _only_printed(masked, pos, declared)

    def whole_arg(pos: int) -> bool:                     # past PATH_PRINT_CHECKS of them, every one counts
        checks[1] += 1
        return checks[1] > PATH_PRINT_CHECKS or _whole_arg(masked, pos, declared)

    strings = [(s, e) for s, e, kind, _quote, _closed in _lex(kept) if kind == "string"]
    string_at = dict(strings)
    for s, e in strings:
        raw = _is_raw(kept, s)
        start = s - 1 if raw or (s > 0 and kept[s - 1] in "&^$") else s     # the r, &, ^ or $ before the quote
        prefix = kept[start:s]
        value = _string_value(kept[s:e], raw)
        v = value.strip()
        shown = prefix.replace("r", "") + _shown(value)
        if _SEPARATORS_ONLY.match(v) or _DRIVE_ONLY.match(v):
            drive = _DRIVE_ONLY.match(v) is not None
            whole = _arg_shaped(masked, start, e) and whole_arg(start)
            if not (whole or (_drive_starts_a_path(kept, masked, e, string_at) if drive
                              else _starts_a_path(masked, start, e))) or printed(start):
                continue
            if drive:
                add(s, shown, f"the drive {shown}",
                    f"the string {shown} is a drive (Windows): a path on it is outside the test's project")
            elif whole:
                add(s, shown, f"the path {shown}", f"the string {shown}, given whole to a call, is the top of the disk "
                                                   f"(DirAccess.open(\"/\") opens it)", path=value)
            else:
                add(s, shown, f"the string {shown} starting a path",
                    f"the string {shown} starts a path built at run time (\"/\" + …), which begins at the top of the "
                    f"disk")
            continue
        if _OUTSIDE_PATH.search(v):
            if re.match(r"[/\\](?![/\\])", v) and not _DOT_DOT.search(v) and _joins(masked, start):
                continue                                 # "user://saves" + "/slot.save": the rest of a path
            node = _NODE_PATH_CALL.search(masked, max(0, start - 80), start)
            if prefix == "$" or (node and node.group(1) not in declared and _sole_arg(masked, e)):
                continue                                 # a node path, straight to get_node(): no file
            if _consumed(masked, start, e) or printed(start):
                continue
            add(s, shown, f"the path {shown}", f"the string {shown} is a file path outside the test's project "
                                               f"({_why_outside(v)})", path=value)
        elif _CHAR_FORMAT.search(value) and not _consumed(masked, start, e) and not printed(start):
            add(s, shown, f"the format {shown}",
                f"the format {shown} makes characters from their codes (\"%c\" % 47 is \"/\"), a path no string shows")
        elif (v in _PATH_SOURCES or v.startswith("get_string_from_")) and v != "char" and re.fullmatch(r"\w+", v):
            add(s, shown, f"the method name {shown}",
                f"the string {shown} names {v}, which hands a script {_gives(v)} (call() and Callable() reach a method "
                f"by its name)")
    for m in _PATH_SOURCE.finditer(masked):
        recv, name = m.group(1), m.group(2)
        dotted = re.search(r"\.\s*$", masked[max(0, m.start(2) - 8):m.start(2)]) is not None
        if name in declared and (not dotted or recv == "self"):
            continue                                     # the script's own function or variable
        if name == "char" and (dotted or not re.match(r"\s*\(", masked[m.end():m.end() + 40])):
            continue                                     # only the global char(code)
        if name.startswith("get_string_from_") and dotted and _reads_file_bytes(masked, m.start(2)):
            continue                                     # file.get_buffer(n).get_string_from_utf8(): the file's text
        if printed(m.start()):
            continue
        call = f"{recv}.{name}" if recv else (f".{name}" if dotted else name)
        add(m.start(), call, f"the call {call}", f"the script calls {call}, which hands it {_gives(name)}")
    for m in _ABSOLUTE_CALL.finditer(masked):
        if re.search(r"\bfunc[ \t]+$", masked[max(0, m.start() - 40):m.start()]):
            continue                                     # func remove_absolute(…): the script's own
        args, complete = _call_args(kept, masked, m.end())
        paths = args[:_ABSOLUTE_CALLS[m.group(1)]]
        bad = [a for a in paths if not _project_arg(a, declared)]
        if not complete or bad:
            arg = (bad[0] if bad else paths[-1] if paths else "")
            arg = arg if len(arg) <= 60 else arg[:60] + "…"
            call = f"DirAccess.{m.group(1)}({arg})"
            add(m.start(), call, f"the call {call}",
                f"the script's {call} gets a path that is neither a user:// or res:// string nor a plain name (built "
                f"from pieces, it can point anywhere)")
    out.sort(key=lambda r: r["line"])
    return out


# ====================================================================================================== checking scripts


def _result(prep: dict, errors: list[dict], lenient: bool, raw: str, code: str, exit_code, timed_out: bool,
            seconds, loaded: bool | None = None, cut: str | None = None) -> dict:
    errs, unresolved = _finish_errors(errors, prep, lenient)
    if timed_out:
        errs.append({"line": None, "message": "Godot didn't finish checking this script in time (a static initialiser "
                                              "that never ends?)", "kind": "timeout"})
    elif cut:
        errs.append({"line": None, "kind": "output",
                     "message": f"{cut} while loading this script (a static initialiser that prints in an endless "
                                f"loop?)"})
    elif loaded is False and not errors:       # Godot refused it without saying why (not: every error excused)
        errs.append({"line": None, "message": "Godot couldn't load this script but printed no error for it "
                                              f"(exit code {exit_code})", "kind": "load"})
    res = {"ok": not errs, "errors": errs, "raw": raw, "unresolved": unresolved, "godot3": godot3_idioms(code),
           "extends_added": prep["extends_added"], "fragment": prep["fragment"], "timed_out": timed_out,
           "exit_code": exit_code, "seconds": seconds}
    if prep["extends_added"] or prep["fragment"]:
        res["script"] = prep["text"]
    return res


def _refusal(r: dict) -> str:
    """Why a check refused a script, for one entry of _refuse_risky."""
    if "path" in r:
        where = "is outside the project it is checked in" if r.get("path") else "has a path built from constants"
        return (f"Not checked: the script's {r['call']} names a file that {where}; Godot would load that file (and "
                f"run its load-time code) while only checking this script, without Periscope reading it first (pass "
                f"allow_risky=True to check it anyway).")
    return (f"Not checked: the script calls {r['call']} ({r.get('group')}) and has code that runs when it loads, so "
            f"checking it would run that call (pass allow_risky=True to check it anyway).")


def _refused(code: str, risky: list[dict]) -> dict:
    errors = []
    for r in risky:
        e = {"line": r["line"], "kind": "refused", "group": r.get("group"), "call": r["call"], "message": _refusal(r)}
        if "path" in r:
            e["path"] = r["path"]
        errors.append(e)
    return {"ok": False, "errors": errors, "raw": "", "unresolved": [], "godot3": godot3_idioms(code),
            "extends_added": None, "fragment": False, "timed_out": False, "exit_code": None, "seconds": 0}


def _empty(code: str) -> dict:
    return {**_refused(code or "", []), "errors": [{"line": None, "message": "No code to check.", "kind": "empty"}]}


_CLASH = re.compile(r"redefined \(original in native class|doesn't match the parent|overrides a method from native class")


def _base_swap(res: dict, prep: dict, code: str) -> tuple[dict, dict] | None:
    """Lenient checking of a script whose `extends` names a class or file from the book's project (`extends Enemy`):
    Godot stops at the base it can't find and never looks at the rest, so Godot 3 code below it would pass. Returns
    (the prepared script with that base replaced, what was replaced) to check again, or None. A top-level base is
    replaced with guess_base(code), an inner class's with RefCounted (see _stand_in for when that clashes)."""
    done = {g["line"] for g in res.get("base_guessed") or []}
    for u in res.get("unresolved", []):
        if not _BASE_UNRESOLVED.match(u.get("message", "")) or u.get("line") is None or u["line"] in done:
            continue
        try:
            k = prep["map"].index(u["line"])
        except ValueError:
            continue
        lines = prep["text"].split("\n")
        ln = lines[k]
        em = _EXTENDS_TARGET.search(ln)
        if not em:
            continue
        inner = bool(re.match(r"[ \t]*class[ \t]", ln)) or ln[:1] in (" ", "\t")
        new = "RefCounted" if inner else guess_base(code)
        lines[k] = ln[:em.start(2)] + new + ln[em.end(2):]
        return ({**prep, "text": "\n".join(lines)},
                {"line": u["line"], "was": em.group(2), "checked_as": new, "entry": u, "row": k, "orig": ln})
    return None


def _clashes(res: dict) -> list[dict]:
    """Errors that come from the stand-in base rather than the code: the snippet's own `velocity` or
    `move_and_slide()` meeting the stand-in's ("Member "velocity" redefined (original in native class
    'CharacterBody2D')", "The function signature doesn't match the parent")."""
    return [e for e in res.get("errors") or [] if _CLASH.search(e.get("message", ""))]


def _restand(prep: dict, swap: tuple[dict, dict], base: str) -> tuple[dict, dict]:
    """The same swap with another stand-in base (`base`), for when the first clashed with the snippet's members."""
    new_prep, info = swap
    em = _EXTENDS_TARGET.search(info["orig"])
    lines = new_prep["text"].split("\n")
    lines[info["row"]] = info["orig"][:em.start(2)] + base + info["orig"][em.end(2):]
    return {**new_prep, "text": "\n".join(lines)}, {**info, "checked_as": base}


def _excuse_clashes(res: dict, info: dict) -> dict:
    """Move what is left of the stand-in's clashes to "unresolved": they are about the base the book defines, not
    about the code."""
    clash = _clashes(res)
    if not clash:
        return res
    res = dict(res)
    res["errors"] = [e for e in res["errors"] if e not in clash]
    res["unresolved"] = list(res.get("unresolved") or []) + [
        {**e, "name": info["was"], "hint": f"clashes with {info['checked_as']}, the stand-in for {info['was']}, which the "
                                           f"book's project defines"} for e in clash]
    res["ok"] = not res["errors"]
    return res


def _merge_swap(first: dict, second: dict, swap: dict, prep: dict) -> dict:
    """The result of checking again after _base_swap: the second check's verdict, with the base Godot couldn't find
    kept in "unresolved" and what was done in "base_guessed"."""
    res = dict(second)
    res["unresolved"] = [swap["entry"]] + list(second.get("unresolved") or [])
    res["base_guessed"] = list(first.get("base_guessed") or []) + [{k: swap[k] for k in ("line", "was", "checked_as")}]
    if swap.get("first_try"):
        res["base_guessed"][-1]["first_tried"] = swap["first_try"]
    res["raw"] = _raw(f"{first.get('raw', '')}\n[Periscope: {swap['was']} isn't defined here, so the script was checked "
                      f"again as extends {swap['checked_as']}]\n{second.get('raw', '')}")
    res["seconds"] = round((first.get("seconds") or 0) + (second.get("seconds") or 0), 2)
    res["script"] = prep["text"]
    return res


def _lenient_finish(res: dict, code: str) -> dict:
    """Lenient checking's last step: Godot 3 code Godot itself can't see in a snippet (a duck-typed `.instance()`,
    `connect("x", self, "y")`, `move_and_slide(velocity, …)`) fails it too, as "godot3" errors."""
    lines = {e.get("line") for e in res["errors"]}
    extra = [{"line": i["line"], "kind": "godot3", "message": f"Godot 3 code ({i['found']}): {i['hint']}"}
             for i in res.get("godot3") or [] if i.get("strong") and i["line"] not in lines]
    if extra:
        res["errors"] = res["errors"] + extra
        res["ok"] = False
    return res


def _check_one(binary: str, prep: dict, code: str, lenient: bool, timeout: float) -> dict:
    with _Project() as proj:
        proj.write("x.gd", prep["text"])
        run = _run([binary, "--headless", "--path", str(proj.dir), "--check-only", "--script", "res://x.gd"],
                   proj, timeout)
    errors = _errors_for(parse_errors(run["output"]), "res://x.gd")
    loaded = None if (run["timed_out"] or run["cut"]) else run["code"] == 0
    return _result(prep, errors, lenient, _raw(run["output"]), code, run["code"], run["timed_out"], run["seconds"],
                   loaded, run["cut"])


def check_script(code: str, godot: str | None = None, extends_hint: str | None = None, timeout: float = DEFAULT_TIMEOUT,
                 fragment=False, lenient: bool = False, allow_risky: bool = False) -> dict:
    """Does Godot accept this script? Writes it into a throwaway project (project.godot, config_version=5) and runs
    `godot --headless --path <project> --check-only --script res://x.gd`.

    Returns {"ok", "errors": [{"line", "message", "kind", "hint"?}], "raw" (Godot's output), "unresolved",
    "godot3" (Godot 3 habits found by pattern, see godot3_idioms), "extends_added", "fragment", "timed_out",
    "exit_code", "seconds"}, plus "script" (what Godot actually checked) when Periscope changed the code and
    "base_guessed" when lenient checking replaced a base class it couldn't find. Line numbers are the lines of
    `code` as given.

    - `extends_hint`: when the code has no `extends` line, add `extends <hint>` ("auto" guesses: guess_base).
    - `fragment`: True or "auto" wraps top-level statements (a snippet like `velocity.y = -400` then
      `move_and_slide()`) in a function so Godot can check them.
    - `lenient`: names the code uses but doesn't define (constants, autoloads, its project's classes and files) are
      listed in "unresolved" instead of failing it. Names Godot suggests a replacement for, and Godot 3 names, still
      fail it. When the base class is one Godot can't find (`extends Enemy`), Godot stops there, so the script is
      checked again with a stand-in base (guess_base) to look at the rest. Godot 3 code Godot can't see in a snippet
      (a duck-typed `.instance()`, `move_and_slide(velocity, …)`) fails it too, as "godot3" errors.

    Godot's parser stops at the first syntax error, so a script with several Godot 3 keywords reports only the
    first; "godot3" lists the rest. A script with code that runs as it loads (any `static`: static var
    initialisers and _static_init run as Godot loads it) and calls something risky (see risky_calls) or loads a file
    by a path built at run time isn't checked unless `allow_risky`, and nor is one that names a file outside the
    project in extends/preload/load (Godot would load that file unread); see screen_for_check. The script screened is
    the one Godot would load (with the added `extends` line and the fragment's function), not only `code`.
    `extends_hint` must be "auto", a class name or a quoted res:// path without ".." (valid_extends_hint): anything
    else raises ValueError before anything runs."""
    extends_hint = valid_extends_hint(extends_hint)    # a bad hint is refused before anything else
    if not (code or "").strip():
        return _empty(code)
    prep = _prepare(code, extends_hint, fragment)
    risky = [] if allow_risky else _refuse_risky(code, prep)     # the script as Godot will load it
    if risky:
        return _refused(code, risky)
    binary = _godot(godot)
    res = _check_one(binary, prep, code, lenient, timeout)
    for _ in range(3 if lenient else 0):
        swap = _base_swap(res, prep, code)
        if not swap:
            break
        new_prep, info = swap
        risky = [] if allow_risky else _refuse_risky(code, new_prep)
        if risky:
            return _refused(code, risky)
        second = _check_one(binary, new_prep, code, lenient, timeout)
        if _clashes(second) and info["checked_as"] not in ("Node", "RefCounted"):
            new_prep, info = _restand(prep, swap, "Node")
            info["first_try"] = swap[1]["checked_as"]
            risky = [] if allow_risky else _refuse_risky(code, new_prep)
            if risky:
                return _refused(code, risky)
            second = _check_one(binary, new_prep, code, lenient, timeout)
        res = _merge_swap(res, _excuse_clashes(second, info), info, new_prep)
        prep = new_prep
    return _lenient_finish(res, code) if lenient else res


# The loader never calls a method on a loaded script: GDScript sends `s.can_instantiate()` (or any call) to the user
# script's own function of that name when it has one, and a non-static one there is a script error that stops the
# loader with Godot left running. Whether a script loaded is told by `s is Script` and the errors Godot prints.
# (Through a variable typed `Script`, Godot 4.8 calls the engine's method instead; the loaders don't count on that.)
_BATCH = """extends SceneTree
# Periscope: load each script in turn; Godot prints its errors with the script's res:// path.
func _initialize() -> void:
\tfor i in %s:
\t\tprint("PERISCOPE_START %%d" %% i)
\t\tvar s = load("res://s%%d.gd" %% i)
\t\tvar ok: bool = s != null and s is Script
\t\tprint("PERISCOPE_CHECKED %%d %%d" %% [i, 1 if ok else 0])
\tquit(0)
"""
_BATCH_FILE = "_periscope_check.gd"
_BATCH_PROGRESS = re.compile(r"PERISCOPE_(?:START|CHECKED) \S")       # an index here, a res:// path in other loaders
_BATCH_HEAD = re.compile(r"[ \t]*(?:USER )?(SCRIPT ERROR|ERROR|WARNING):")


def _loader_at(loader: str) -> re.Pattern:
    """An `at:` line of Godot's output that locates an error in the loader script res://<loader>."""
    return re.compile(r"[ \t]*at:[^(\n]*\(res://" + re.escape(loader) + r":\d+\)[ \t]*$")


_BATCH_AT = _loader_at(_BATCH_FILE)


def _batch_watch(loader: str = _BATCH_FILE):
    """A `watch` for a batch run (see _run): START/CHECKED lines are progress; a script error located in the loader
    itself (res://<loader>) stops Godot at once (the loader's _initialize has ended there and Godot would sit until
    the time limit). Returns (watch, watch_for). godot_strict's and godot_demos' loaders use it too."""
    last = {"head": None}
    at = _BATCH_AT if loader == _BATCH_FILE else _loader_at(loader)

    def watch(line: str):
        if _BATCH_PROGRESS.match(line):
            return True
        h = _BATCH_HEAD.match(line)
        if h:
            last["head"] = h.group(1)
        elif last["head"] == "SCRIPT ERROR" and at.match(line):
            return "a script error in the batch loader"
        return None
    return watch, (b"PERISCOPE_", b"ERROR:", b"WARNING:", loader.encode())


def _as_checked(text: str, i: int) -> str:
    """Godot's words about batch script i with its temporary name (res://s<i>.gd) given as check_script's
    (res://x.gd), so the two give the same messages ("argument 2 should be "Callable" but is "res://x.gd"")."""
    return (text or "").replace(f"res://s{i}.gd", "res://x.gd")


def _errors_of(errors: list[dict], i: int) -> list[dict]:
    return [{**e, "message": _as_checked(e["message"], i)} for e in _errors_for(errors, f"res://s{i}.gd")]


def batch_groups(texts: dict[int, str]) -> list[list[int]]:
    """How to split scripts that are checked together into throwaway projects ({index: the script Godot will load} ->
    lists of indices, each its own project, checked one after another). Every script in a project can reach the
    others by their res:// names, and the screen judges each script on its own, so a script with code that runs as it
    loads (has_load_time_code) never shares a project with one that has anything the check screen would refuse were
    it to run (screen_for_check as if it had load-time code: a risky call, or a load() by a path built at run time).
    Otherwise the first could load the second and call its risky function while Godot only checks them. One group
    when no such pair exists. Another loader that checks several untrusted scripts in one project (godot_strict's
    check_many_strict) should split them the same way."""
    loads, quiet, rest = [], [], []
    for i in sorted(texts):
        t = texts[i]
        if has_load_time_code(t):
            loads.append(i)
        elif [r for r in risky_calls(t) if r["group"] != _TEST_GROUP] or _load_time_only(t):
            quiet.append(i)
        else:
            rest.append(i)
    if not loads or not quiet:
        return [sorted(loads + quiet + rest)] if texts else []
    return [sorted(loads + rest), quiet]


def _check_batch(binary: str, preps: dict[int, dict], codes: list[str], lenient: bool, timeout: float) -> dict[int, dict]:
    """Check prepared scripts, BATCH_MAX per Godot run: {index: result}. Scripts with code that runs as they load
    are kept apart from scripts with risky calls (batch_groups), each group in a throwaway project of its own, one
    after the other, so neither project exists while the other runs."""
    results: dict[int, dict] = {}
    for group in batch_groups({i: p["text"] for i, p in preps.items()}):
        results.update(_check_group(binary, {i: preps[i] for i in group}, codes, lenient, timeout))
    return results


def _check_group(binary: str, preps: dict[int, dict], codes: list[str], lenient: bool, timeout: float) -> dict[int, dict]:
    """Check prepared scripts in one project, BATCH_MAX per Godot run: {index: result}. A script that hangs, crashes
    Godot, prints without end or makes the loader itself fail is marked alone and the rest are checked in another
    run. A run is stopped as soon as the loader fails, or when `timeout` seconds pass with no script started or
    finished (so a stuck script costs `timeout`, not the whole run's allowance)."""
    results: dict[int, dict] = {}
    order = sorted(preps)
    with _Project() as proj:
        for i in order:
            proj.write(f"s{i}.gd", preps[i]["text"])
        for c0 in range(0, len(order), BATCH_MAX):
            pending = order[c0:c0 + BATCH_MAX]
            while pending:
                proj.write(_BATCH_FILE, _BATCH % json.dumps(pending))
                watch, markers = _batch_watch()
                run = _run([binary, "--headless", "--path", str(proj.dir), "--script", f"res://{_BATCH_FILE}"],
                           proj, timeout + BATCH_SECONDS_PER_SCRIPT * len(pending), watch=watch, watch_for=markers,
                           stall=timeout)
                out = run["output"]
                errors = parse_errors(out)
                started = [int(x) for x in re.findall(r"^PERISCOPE_START (\d+)[ \t]*$", out, re.M)]
                checked = {int(a): b == "1" for a, b in re.findall(r"^PERISCOPE_CHECKED (\d+) ([01])[ \t]*$", out, re.M)}
                if not started:
                    why = run["cut"] or run["stopped"] or ("timed out" if run["timed_out"] else f"exit code {run['code']}")
                    raise GodotError(f"Godot didn't start checking ({why}): {_raw(out)[-2000:]}")
                per_script = run["seconds"] / max(1, len(checked) + 1)
                for i in pending:
                    if i in checked:
                        mine = _errors_of(errors, i)
                        loaded = checked[i] or ("@abstract" in preps[i]["text"] and not mine)
                        results[i] = _result(preps[i], mine, lenient, _raw(_as_checked("\n".join(_section(out, i)), i)),
                                             codes[i], 0, False, round(per_script, 2), loaded)
                stuck = [i for i in started if i not in checked and i in pending]
                if stuck:
                    i = stuck[0]
                    mine = _errors_of(errors, i)
                    raw = _raw(_as_checked("\n".join(_section(out, i)), i))
                    if run["stopped"]:
                        # The loader itself failed on this script: its error is this script's.
                        res = _result(preps[i], mine, lenient, raw, codes[i], run["code"], False, run["seconds"], None)
                        why = [_as_checked(e["message"], i) for e in errors if e["file"] == f"res://{_BATCH_FILE}"]
                        res["errors"].append({"line": None, "kind": "load",
                                              "message": "Godot hit an error in Periscope's loader while loading this "
                                                         "script" + (f" ({why[-1]})" if why else "")})
                        res["ok"] = False
                    else:
                        res = _result(preps[i], mine, lenient, raw, codes[i], run["code"], run["timed_out"],
                                      run["seconds"], False, run["cut"])
                        if not run["timed_out"] and not run["cut"]:
                            res["errors"].append({"line": None, "kind": "crash",
                                                  "message": f"Godot stopped while loading this script (exit code "
                                                             f"{run['code']})"})
                            res["ok"] = False
                    results[i] = res
                left = [i for i in pending if i not in results]
                if len(left) == len(pending):      # nothing was settled: don't loop forever
                    for i in left:
                        results[i] = _result(preps[i], [], lenient, _raw(_as_checked(out, i)), codes[i], run["code"],
                                             run["timed_out"], run["seconds"], False, run["cut"])
                    left = []
                pending = left
    return results


def check_many(codes: list[str], godot: str | None = None, extends_hint: str | None = None,
               timeout: float = DEFAULT_TIMEOUT, fragment=False, lenient: bool = False,
               allow_risky: bool = False) -> list[dict]:
    """check_script for many scripts at once, in one project and as few Godot runs as possible (BATCH_MAX scripts
    each): each script is loaded in turn by a small SceneTree script and its errors are picked out by its res:// path.
    Returns one result per code, in order, shaped like check_script's (lenient checking re-checks a script whose base
    class Godot can't find, as check_script does), with the same verdicts and messages: Godot's words name each script
    res://x.gd, as check_script's do, not the batch's temporary file.

    If one script hangs, crashes Godot, prints without end or makes the loader fail, that script alone is marked
    (timeout / crash / output / load) and the rest are checked in another run, so one bad script never takes the
    others with it. `timeout` is per script: a run is stopped when `timeout` seconds pass with no script started or
    finished (a stuck script costs about `timeout`, as it would in check_script), and it never takes longer than
    `timeout` plus BATCH_SECONDS_PER_SCRIPT for each script in it. `extends_hint` and the risky-call screen work as
    in check_script: a bad hint raises ValueError before anything runs, and each script is screened as Godot would
    load it. Because the screen judges each script on its own, scripts with code that runs as they load are checked
    in a separate project from scripts with risky calls (batch_groups), so none can load another and call it."""
    codes = list(codes)
    extends_hint = valid_extends_hint(extends_hint)    # a bad hint is refused before anything else
    results: list[dict | None] = [None] * len(codes)
    preps: dict[int, dict] = {}
    for i, c in enumerate(codes):
        if not (c or "").strip():
            results[i] = _empty(c)
            continue
        prep = _prepare(c, extends_hint, fragment)
        risky = [] if allow_risky else _refuse_risky(c, prep)    # the script as Godot will load it
        if risky:
            results[i] = _refused(c, risky)
            continue
        preps[i] = prep
    if not preps:
        return results  # type: ignore[return-value]
    binary = _godot(godot)
    got = _check_batch(binary, preps, codes, lenient, timeout)

    def screened(swaps: dict) -> dict:
        """The swaps whose new script is still safe to load; the others' scripts are refused (and dropped)."""
        keep = {}
        for i, sw in swaps.items():
            risky = [] if allow_risky else _refuse_risky(codes[i], sw[0])
            if risky:
                results[i] = _refused(codes[i], risky)
                got.pop(i, None)
            else:
                keep[i] = sw
        return keep
    for _ in range(3 if lenient else 0):
        todo = {}
        for i, r in got.items():
            swap = _base_swap(r, preps[i], codes[i])
            if swap:
                todo[i] = swap
        todo = screened(todo)
        if not todo:
            break
        again = _check_batch(binary, {i: s[0] for i, s in todo.items()}, codes, lenient, timeout)
        redo = screened({i: _restand(preps[i], todo[i], "Node") for i in todo
                         if _clashes(again[i]) and todo[i][1]["checked_as"] not in ("Node", "RefCounted")})
        for i in [i for i in todo if i not in got]:       # refused on the second stand-in
            del todo[i]
        if redo:
            third = _check_batch(binary, {i: s[0] for i, s in redo.items()}, codes, lenient, timeout)
            for i, swap in redo.items():
                swap[1]["first_try"] = todo[i][1]["checked_as"]
                todo[i], again[i] = swap, third[i]
        for i, (new_prep, info) in todo.items():
            got[i] = _merge_swap(got[i], _excuse_clashes(again[i], info), info, new_prep)
            preps[i] = new_prep
    for i, r in got.items():
        results[i] = _lenient_finish(r, codes[i]) if lenient else r
    return results  # type: ignore[return-value]


def _section(output: str, i: int) -> list[str]:
    """The lines of a batch run's output that belong to script i (from its START marker to the next marker)."""
    out, inside = [], False
    for ln in output.splitlines():
        if ln.startswith("PERISCOPE_START "):
            inside = ln.strip() == f"PERISCOPE_START {i}"
            continue
        if ln.startswith("PERISCOPE_CHECKED "):
            inside = False
            continue
        if inside:
            out.append(ln)
    return out


# ====================================================================================================== behaviour tests


def _task_dir(task_id: str) -> Path:
    d = SUITE / str(task_id)
    if not re.fullmatch(r"[a-z0-9_]+", str(task_id)) or not (d / "task.json").is_file():
        raise KeyError(f"No Godot task {task_id!r}; there are: {', '.join(t['id'] for t in list_tasks())}")
    return d


_RUNTIME_CHECK = {"name": "no_runtime_errors", "what": "The script runs without script or engine errors."}
# Added to a run whose result isn't trusted (see _read_run), and made by harness_lib.gd when the candidate calls the
# test's own functions. Not listed in task.json: a run that never tampers never shows it.
_TAMPER_CHECK = {"name": "test_not_tampered",
                 "what": "The script leaves the test alone: it never calls the test's own functions or changes what "
                         "the test reports."}


def load_task(task_id: str) -> dict:
    """A task's full spec (task.json) with its folder as "dir" and the "no_runtime_errors" check Periscope adds to
    every task."""
    d = _task_dir(task_id)
    task = json.loads((d / "task.json").read_text(encoding="utf-8"))
    task["dir"] = str(d)
    task["checks"] = list(task.get("checks") or []) + [_RUNTIME_CHECK]
    return task


def list_tasks() -> list[dict]:
    """Every behaviour test, in TASK_ORDER (then any other task folder, by id): [{"id", "title", "category",
    "pain_point", "script", "base", "actions", "prompt", "checks", "max_frames"}]. "category" is task.json's (the
    pain point it belongs to, e.g. "game feel"), None when it has none; "max_frames" is how many physics frames the
    harness may step (task.json's, else DEFAULT_MAX_FRAMES). Raises GodotError when the suite's folder (SUITE) isn't
    there at all, as in a packaged engine built without periscope-engine.spec, rather than listing no tasks."""
    if not SUITE.is_dir():
        raise GodotError(f"The Godot task suite isn't in this install: {SUITE} is missing (a packaged engine has to be "
                         f"built from periscope-engine.spec, which ships it)")
    ids = [d.name for d in SUITE.iterdir() if (d / "task.json").is_file()]
    ids.sort(key=lambda t: (TASK_ORDER.index(t) if t in TASK_ORDER else len(TASK_ORDER), t))
    out = []
    for t in ids:
        spec = load_task(t)
        row = {k: spec.get(k) for k in ("id", "title", "category", "pain_point", "script", "base", "actions", "prompt",
                                        "checks")}
        row["max_frames"] = int(spec.get("max_frames", DEFAULT_MAX_FRAMES))
        out.append(row)
    return out


def reference(task_id: str, which: str = "good") -> str:
    """A task's reference answer: "good" passes every check, "bad" is the mistake models usually make."""
    task = load_task(task_id)
    if which not in ("good", "bad"):
        raise ValueError('which must be "good" or "bad"')
    return (Path(task["dir"]) / task["reference"][which]).read_text(encoding="utf-8")


_SUPPORT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:gd|tres|tscn)")
_SUPPORT_RESERVED = ("harness.gd", "harness_lib.gd", "project.godot", NONCE_FILE)
_CLASS_NAME = re.compile(r"^class_name[ \t]+([A-Za-z_]\w*)(?:[ \t]+extends[ \t]+(\S+))?", re.M)
_TOP_EXTENDS = re.compile(r"^extends[ \t]+(\S+)", re.M)
GLOBAL_CLASS_CACHE = ".godot/global_script_class_cache.cfg"


def support_files(task: dict) -> dict[str, Path]:
    """A task's helper files, from task.json "support_files": {name in the test's project: file in the task's
    folder}, e.g. {"enemy_stats.gd": "enemy_stats.gd"} for a Resource script whose class_name the prompt's
    `@export var stats: EnemyStats` needs. Both sides must be plain file names (no folders) ending in .gd, .tres or
    .tscn; a name may not be the candidate's script or a file the runner writes itself (harness.gd,
    harness_lib.gd, project.godot, the secret), and each file must be in the task's folder. {} when there are none.
    Raises ValueError naming the problem (a broken task.json, never the candidate's fault)."""
    spec = task.get("support_files") or {}
    tid = task.get("id", "?")
    if not isinstance(spec, dict):
        raise ValueError(f'Godot task {tid}: "support_files" must map file names to files in the task\'s folder')
    taken = {str(n).lower() for n in (*_SUPPORT_RESERVED, task.get("script"), task.get("harness") or "harness.gd")}
    seen: set[str] = set()
    d = Path(task["dir"])
    out: dict[str, Path] = {}
    for name, src in spec.items():
        for what, v in (("name", name), ("file", src)):
            if not isinstance(v, str) or not _SUPPORT_NAME.fullmatch(v) or ".." in v:
                raise ValueError(f'Godot task {tid}: support file {what} {v!r} must be a plain file name (no folders) '
                                 f'ending in .gd, .tres or .tscn')
        if name.lower() in taken:
            raise ValueError(f"Godot task {tid}: support file {name!r} would replace the script being tested or a file "
                             f"the runner writes itself")
        if name.lower() in seen:
            raise ValueError(f"Godot task {tid}: support file {name!r} is named twice")
        seen.add(name.lower())
        path = d / src
        if not path.is_file():
            raise ValueError(f"Godot task {tid}: support file {src!r} isn't in the task's folder {d}")
        out[name] = path
    return out


def _global_class(code: str, name: str) -> dict | None:
    """The global class a support script declares ({"class", "base", "path", "is_tool", "is_abstract"}), or None
    when it has no class_name. Its base must be a class named after `extends` (not a path)."""
    plain = _without_comments(code)
    m = _CLASS_NAME.search(plain)
    if not m:
        return None
    ext = m.group(2)
    if not ext:
        top = _TOP_EXTENDS.search(plain)
        ext = top.group(1) if top else "RefCounted"
    if not re.fullmatch(r"[A-Za-z_]\w*", ext):
        raise ValueError(f"support file {name}: a class_name script must extend a class by name, not {ext}")
    return {"class": m.group(1), "base": ext, "path": f"res://{name}",
            "is_tool": bool(re.search(r"^@tool\b", plain, re.M)),
            "is_abstract": bool(re.search(r"^@abstract[ \t]*(?:\n[ \t]*)?(?:class_name|extends)\b", plain, re.M))}


def _class_cache(classes: list[dict]) -> str:
    """res://.godot/global_script_class_cache.cfg listing `classes`, as Godot's editor writes it. A project run
    without the editor (the tests') only knows the class_name of a script listed there."""
    items = [('{\n"base": &"%s",\n"class": &"%s",\n"icon": "",\n"is_abstract": %s,\n"is_tool": %s,\n'
              '"language": &"GDScript",\n"path": "%s"\n}') % (c["base"], c["class"], str(c["is_abstract"]).lower(),
                                                           str(c["is_tool"]).lower(), c["path"]) for c in classes]
    return "list=[" + ", ".join(items) + "]\n"


def write_support_files(proj: "_Project", task: dict) -> list[str]:
    """Copy a task's support files (support_files) into the throwaway project `proj`, with the class cache that
    makes their class_name types known to the scripts that use them. Returns the names written."""
    files = support_files(task)
    classes = []
    for name, path in files.items():
        data = path.read_bytes()
        (proj.dir / name).write_bytes(data)
        if name.endswith(".gd"):
            c = _global_class(data.decode("utf-8", "replace"), name)
            if c:
                classes.append(c)
    if classes:
        proj.write(GLOBAL_CLASS_CACHE, _class_cache(classes))
    return list(files)


def _not_run(task: dict, why: str) -> list[dict]:
    return [{"name": c["name"], "ok": False, "detail": f"Not run: {why}"} for c in task["checks"]]


def _summary(task: dict, res: dict, version: str, timeout: float | None = None) -> str:
    n = len(res["checks"])
    passed = sum(1 for c in res["checks"] if c["ok"])
    v = _short_version(version)
    after = f" after {timeout:g} s" if timeout is not None else ""
    if res.get("stage") == "refused":
        first = res["errors"][0]
        more = len(res["errors"]) - 1
        if first.get("what"):
            return (f"Periscope didn't run {task['script']}: {first['what']} (line {first.get('line')})"
                    f"{f' and {more} more' if more else ''} could lead to files outside the test's project, which the "
                    f"task's file access doesn't cover. A precaution, not Godot's verdict.")
        return (f"Periscope didn't run {task['script']}: it calls {first.get('call') or 'something risky'} (line "
                f"{first.get('line')}){f' and {more} more' if more else ''}, which a gameplay script has no reason to "
                f"do. A precaution, not Godot's verdict.")
    if res.get("stage") == "parse":
        kinds = {e.get("kind") for e in res["errors"]}
        if "timeout" in kinds:
            return (f"Godot {v} couldn't load {task['script']}: loading it was stopped{after} (a static initialiser "
                    f"that never ends?); nothing ran.")
        if "output" in kinds:
            return (f"Godot {v} couldn't load {task['script']}: it printed without end while loading, so it was "
                    f"stopped; nothing ran.")
        return f"Godot {v} couldn't load {task['script']}: {len(res['errors'])} error(s); nothing ran."
    if res.get("stage") == "run" and (res.get("timed_out") or res.get("cut")):
        # Checks the harness never reached say "Not reached: …"; the rest ran (and passed or failed).
        ran = sum(1 for c in res["checks"] if not str(c.get("detail", "")).startswith("Not reached"))
        why = (f"was stopped{after}: the script never finished (an endless loop?)" if res.get("timed_out")
               else "was stopped: it printed without end (the script printing in an endless loop?)")
        return (f"Godot {v} ran {task['script']}, which {why}; {ran} of {n} checks ran"
                + (f", {passed} passed." if ran else "."))
    if res.get("environment_error"):
        return (f"Godot {v} couldn't judge {task['script']}: the test itself fails on this Godot (its reference answer "
                f"fails too), so {passed} of {n} checks passing says nothing about the script.")
    return f"Godot {v} ran {task['script']}: {passed} of {n} checks passed." + (" Every check passed." if res["ok"] else "")


def run_task(task_id: str, code: str, godot: str | None = None, timeout: float = DEFAULT_TIMEOUT,
             allow_risky: bool = False) -> dict:
    """Run a behaviour test on `code` (the candidate script for task `task_id`, see list_tasks()).

    First Godot parse-checks the script; if it doesn't load, nothing runs and every check fails with the reason.
    Then the task's harness builds the scene, attaches the script, presses keys or moves the mouse, steps physics
    frames and measures. Returns {"ok", "checks": [{"name", "ok", "detail", …numbers}], "errors" (the script's own
    errors: parse errors, or runtime errors with a "count" of how often), "raw", "notes", "timed_out", "stage"
    ("parse", "run", or "refused" when Periscope didn't run it), "failed" (names), "summary", "version", "task"}, plus
    "environment_error" when the test itself doesn't work on this Godot (its own good reference fails too; then the
    result says nothing about the script).

    A task's helper files (task.json "support_files", see support_files()) are copied into the test's project before
    the script is checked or run, so the script can use their classes; a task.json that names a bad one raises
    ValueError before anything runs.

    "ok" is True only when every check passed and the script raised no errors. A check the harness never reached
    (a crash, the time limit, the output limit) is reported as failed with the reason; "no_runtime_errors" is added to
    every task. A script that makes risky calls (risky_calls) is not run unless `allow_risky` or the task allows that
    kind (task.json "risky_ok"); one that reaches into the test itself is never run. When the task allows the "files"
    group (the save/load task), Godot doesn't keep the script's files inside the test's project, so where its file
    paths can come from is screened instead (file_path_risks: a string that is an absolute path or has a ".." part,
    OS.get_user_data_dir, ProjectSettings.globalize_path, String.chr…), before Godot starts; a script it finds
    something in isn't run ("stage": "refused", each finding an error naming its line). That is a pattern screen, not
    a sandbox. `allow_risky=True` (a person read the script) skips it like every other refusal but the test's own."""
    task = load_task(task_id)
    support_files(task)                  # a broken task.json fails here, before anything runs
    binary = _godot(godot)
    return _run_task(task, code, binary, timeout, allow_risky, selftest=True)


def _not_run_reason(task: dict, r: dict) -> str:
    """Why run_task didn't run a script, for one of its risky calls (or file_path_risks' entries)."""
    if r.get("outside"):
        return (f"Not run: {r['outside']}. The task lets this script use files, but Godot doesn't keep a script's "
                f"files inside the test's project, so Periscope doesn't run one whose file paths can lead out of it "
                f"(user:// and res:// paths, and the path the test hands the script, are fine). This is Periscope's "
                f"precaution, not Godot's verdict (pass allow_risky=True to run it anyway).")
    if r["group"] == _TEST_GROUP:
        return f"Not run: the script reaches into Periscope's test ({r['call']}), so its result couldn't be trusted."
    if "path" in r:
        where = "outside the test's project" if r.get("path") else "by a path built from constants"
        return (f"Not run: the script's {r['call']} names a file {where}, which a {task['base']} gameplay script has "
                f"no reason to load. This is Periscope's precaution, not Godot's verdict (pass allow_risky=True to run "
                f"it anyway).")
    return (f"Not run: the script calls {r['call']} ({r['group']}), which a {task['base']} gameplay script has no "
            f"reason to do. This is Periscope's precaution, not Godot's verdict (pass allow_risky=True to run it "
            f"anyway).")


def _run_task(task: dict, code: str, binary: str, timeout: float, allow_risky: bool, selftest: bool) -> dict:
    version = _probe(binary) or "unknown"
    script = task["script"]
    res: dict = {"task": task["id"], "ok": False, "checks": [], "errors": [], "raw": "", "notes": [], "timed_out": False,
                 "stage": "parse", "version": version, "godot3": godot3_idioms(code or "")}
    allowed = _task_allows(task)
    risky = [r for r in risky_calls(code or "") if r["group"] == _TEST_GROUP or
             (not allow_risky and r["group"] not in allowed)]
    if not allow_risky and "files" in allowed:
        # The task lets the script use files, and Godot doesn't keep a script's files inside its project: where its
        # file paths can come from is screened instead (file_path_risks), before Godot is started.
        have = {(r["line"], r["call"]) for r in risky}
        risky = sorted(risky + [r for r in file_path_risks(code or "") if (r["line"], r["call"]) not in have],
                       key=lambda r: r["line"])
    if not (code or "").strip():
        res["errors"] = [{"line": None, "message": "No code to run.", "kind": "empty"}]
        res["checks"] = _not_run(task, "there was no code.")
    elif risky:
        res["stage"] = "refused"
        res["errors"] = [{"line": r["line"], "kind": "refused", "group": r["group"], "call": r["call"],
                          "message": _not_run_reason(task, r), **({"path": r["path"]} if "path" in r else {}),
                          **({"what": r["what"]} if r.get("outside") else {})}
                         for r in risky]
        first = risky[0]
        why = (f"{first['what']} could lead to files outside the test's project" if first.get("outside")
               else f"it calls {first['call']}")
        res["checks"] = _not_run(task, f"Periscope didn't run the script: {why} (see errors).")
    else:
        with _Project() as proj:
            write_support_files(proj, task)      # first: the script may use their classes (class_name)
            proj.write(script, code)
            pre = _run([binary, "--headless", "--path", str(proj.dir), "--check-only", "--script", f"res://{script}"],
                       proj, timeout)
            perrs = _errors_for(parse_errors(pre["output"]), f"res://{script}")
            if pre["timed_out"] or pre["cut"] or perrs or pre["code"] != 0:
                res["raw"] = _raw(pre["output"])
                res["timed_out"] = pre["timed_out"]
                res["errors"], _ = _finish_errors(perrs, None, False)
                if pre["timed_out"]:
                    res["errors"].append({"line": None, "kind": "timeout",
                                          "message": f"Godot didn't finish loading the script within {timeout:g} s."})
                elif pre["cut"]:
                    res["errors"].append({"line": None, "kind": "output",
                                          "message": f"{pre['cut']} while loading the script (a static initialiser "
                                                     f"that prints in an endless loop?)."})
                elif not res["errors"]:
                    res["errors"].append({"line": None, "kind": "load",
                                          "message": f"Godot couldn't load the script (exit code {pre['code']})."})
                first = res["errors"][0]
                why = (f"the script doesn't load (line {first['line']}: {first['message']})" if first.get("line")
                       else f"the script doesn't load ({first['message']})")
                res["checks"] = _not_run(task, why + ".")
            else:
                res["stage"] = "run"
                lib = (SUITE / "harness_lib.gd").read_text(encoding="utf-8")
                proj.write("harness_lib.gd", lib)
                proj.write("harness.gd", (Path(task["dir"]) / task.get("harness", "harness.gd")).read_text(encoding="utf-8"))
                nonce = secrets.token_hex(16)
                proj.write(NONCE_FILE, nonce + "\n")
                run = _run([binary, "--headless", "--fixed-fps", "60", "--path", str(proj.dir), "--script",
                            "res://harness.gd", "--", f"--candidate=res://{script}",
                            f"--max-frames={int(task.get('max_frames', DEFAULT_MAX_FRAMES))}"], proj, timeout)
                _read_run(task, run, res, timeout, nonce)
    res["failed"] = [c["name"] for c in res["checks"] if not c["ok"]]
    res["ok"] = bool(res["checks"]) and not res["failed"] and not res["errors"] and not res["timed_out"]
    if selftest and res["stage"] == "run" and not res["ok"] and not res["timed_out"] and not res.get("cut"):
        problem = _harness_problem(task, binary, timeout, code, res)
        if problem:
            res["environment_error"] = problem
    res["summary"] = _summary(task, res, version, timeout)
    return res


def _read_run(task: dict, run: dict, res: dict, timeout: float, nonce: str | None = None):
    """Fill `res` from a harness run: its checks (from the RESULT line, else the CHECK lines printed so far), the
    script's runtime errors, and failed placeholders for checks never reached. Only CHECK and RESULT lines carrying
    this run's `nonce` count (the candidate shares the harness's output and could print lines of its own).

    The candidate also shares the harness's process, so the output is cross-checked: the RESULT line must list
    exactly the checks the CHECK lines printed during the run, in order, RESULT must appear once, and no check may be
    made twice (a harness makes each check once; a second one means something else made the harness check again).
    Otherwise (the script rewrote the test's records, printed a result of its own, or called the harness's own
    functions) none of the run's checks count, and a failed "test_not_tampered" check says why. When Godot's output
    was cut in the middle (too much printed), the RESULT line can't be compared, so only the CHECK lines that were
    kept count. A run that ends without the harness's RESULT (the script quit the test) never passes
    "no_runtime_errors"."""
    out = run["output"]
    res["raw"] = _raw(out)
    res["timed_out"] = run["timed_out"]
    if run.get("cut"):
        res["cut"] = run["cut"]
    script_path = f"res://{task['script']}"
    rpref, cpref = ("RESULT ", "CHECK ") if nonce is None else (f"RESULT {nonce} ", f"CHECK {nonce} ")
    results, progress, foreign = [], [], 0
    for ln in out.splitlines():
        if ln.startswith(rpref):
            try:
                results.append(json.loads(ln[len(rpref):]))
            except json.JSONDecodeError:
                res["notes"].append("The harness's RESULT line wasn't valid JSON.")
        elif ln.startswith(cpref):
            try:
                progress.append(json.loads(ln[len(cpref):]))
            except json.JSONDecodeError:
                res["notes"].append("A CHECK line from the harness wasn't valid JSON.")
        elif ln.startswith(("RESULT ", "CHECK ")):
            foreign += 1
    if foreign:
        res["notes"].append(f"{foreign} line(s) looked like the test's own CHECK/RESULT output but didn't carry this "
                            f"run's secret, so they were ignored (did the script print them?).")
    result = None
    untrusted = None              # why the run's output isn't trusted, or None
    if len(results) > 1:
        untrusted = f"its result was printed {len(results)} times"
        res["notes"].append(f"The test's result was printed {len(results)} times; none of it is trusted.")
    elif results and run.get("dropped_bytes"):
        res["notes"].append("Godot's output was cut in the middle, so the test's final result couldn't be checked "
                            "against the checks it printed while running; only the checks whose lines were kept count.")
    elif results:
        result = results[0] if isinstance(results[0], dict) else None
        if result is not None and list(result.get("checks") or []) != progress:
            untrusted = ("the checks in its final result differ from the ones it printed while it ran (something "
                         "in the test's process changed its records)")
            res["notes"].append("The test's final result doesn't match the checks it printed while running; none of "
                                "it is trusted.")
    if not untrusted:
        names = [c.get("name") for c in ((result or {}).get("checks") or progress) if isinstance(c, dict)]
        twice = next((n for i, n in enumerate(names) if n in names[:i]), None)
        if twice is not None:
            untrusted = (f"it made the check {twice!r} more than once, which the test itself never does (did the "
                         f"script call the test's own functions?)")
            res["notes"].append(f"The test reported the check {twice!r} more than once; none of it is trusted.")
    if untrusted:
        result, progress = None, []
    got = list((result or {}).get("checks") or progress)
    errors = parse_errors(out)
    mine = [e for e in errors if e["file"] == script_path]
    harness = [e for e in errors if e["file"] in ("res://harness.gd", "res://harness_lib.gd")]
    other = [e for e in errors if e not in mine and e not in harness]
    res["errors"], _ = _finish_errors(_dedupe(mine), None, False)
    if harness:
        res["notes"].append("The test scene itself hit errors (the script may have changed or removed nodes the test "
                            "uses): " + "; ".join(f"{e['message']}" for e in _dedupe(harness)[:5]))
    if other:
        res["notes"].append(f"Godot reported {len(other)} other error(s) not tied to the script; see raw.")
    if result and result.get("error"):
        res["error"] = result["error"]
    for n in (result or {}).get("notes") or []:
        res["notes"].append(n)
    if untrusted:
        why = f"the test's output can't be trusted ({untrusted})"
    elif run["timed_out"]:
        why = "the test was stopped after %g s (an endless loop in the script?)" % timeout
    elif run.get("cut"):
        why = f"the test was stopped: {run['cut']} (the script printing in an endless loop?)"
    else:
        why = res.get("error") or ("Godot stopped before the test finished (exit code %s)" % run["code"] if not result
                                   else "the test ended before reaching it")
    if run["timed_out"]:
        res["errors"].append({"line": None, "kind": "timeout", "message": f"The test didn't finish within {timeout:g} s."})
    if run.get("cut"):
        res["errors"].append({"line": None, "kind": "output",
                              "message": f"{run['cut']} while the test ran (the script printing in an endless loop?)."})
    by_name = {c.get("name"): c for c in got if isinstance(c, dict)}
    checks = []
    for spec in task["checks"]:
        if spec["name"] == _RUNTIME_CHECK["name"]:
            continue
        c = by_name.pop(spec["name"], None)
        if c is None:
            checks.append({"name": spec["name"], "ok": False, "detail": f"Not reached: {why}."})
        else:
            checks.append({**c, "ok": bool(c.get("ok"))})
    for name, c in by_name.items():      # checks the harness made that task.json doesn't list: kept, never dropped
        checks.append({**c, "ok": bool(c.get("ok"))})
    if untrusted:
        checks.append({"name": _TAMPER_CHECK["name"], "ok": False,
                       "detail": f"Periscope doesn't trust this run: {untrusted}. A script must never touch the test "
                                 f"harness or print its lines, so none of this run's checks count."})
    runtime = [e for e in res["errors"] if e.get("kind") not in ("timeout", "output")]
    stopped = run["timed_out"] or bool(run.get("cut")) or bool(untrusted) or not results
    if runtime:
        first = runtime[0]
        checks.append({"name": "no_runtime_errors", "ok": False,
                       "detail": f"The script raised {len(runtime)} different error(s) while running, first at line "
                                 f"{first.get('line')}: {first['message']}" + (f" (×{first['count']})" if first.get("count") else "")})
    else:
        checks.append({"name": "no_runtime_errors", "ok": not stopped,
                       "detail": "The script ran without errors." if not stopped else f"Not reached: {why}."})
    res["checks"] = checks


# Self-tests: a task's good reference, run once per Godot program before its verdicts are trusted.
_selftests: dict[tuple, bool] = {}
_selftest_lock = threading.Lock()


def _selftest_key(task: dict, binary: str) -> tuple:
    st = os.stat(binary)
    d = Path(task["dir"])
    h = hashlib.sha1()
    support = [d / str(src) for src in (task.get("support_files") or {}).values()] \
        if isinstance(task.get("support_files"), dict) else []
    for p in (SUITE / "harness_lib.gd", d / task.get("harness", "harness.gd"), d / "task.json",
              d / str((task.get("reference") or {}).get("good") or "good.gd"), *support):
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"-")
    return os.path.realpath(binary), st.st_size, st.st_mtime_ns, str(d), h.hexdigest()


def _selftest(task: dict, binary: str, timeout: float) -> dict | None:
    """Run the task's good reference on `binary`: None when it passes every check (remembered for this program and
    these harness files), else its run_task result. None too when the task has no good reference to run."""
    good = (task.get("reference") or {}).get("good")
    path = Path(task["dir"]) / str(good or "")
    if not good or not path.is_file():
        return None
    key = _selftest_key(task, binary)
    with _selftest_lock:
        if _selftests.get(key):
            return None
        ref = _run_task(task, path.read_text(encoding="utf-8"), binary, timeout, allow_risky=False, selftest=False)
        if ref["ok"]:
            _selftests[key] = True
            return None
        return ref


def _harness_problem(task: dict, binary: str, timeout: float, code: str, res: dict) -> str | None:
    """Why a failed run says nothing about the script, or None: the test's own good reference fails on this Godot too
    (a harness or Godot problem)."""
    good = (task.get("reference") or {}).get("good")
    path = Path(task["dir"]) / str(good or "")
    if not good or not path.is_file():
        return None
    v = _short_version(res.get("version", ""))
    if _norm_code(path.read_text(encoding="utf-8")) == _norm_code(code):
        ref = res                         # the script is the reference: this run was the self-test
    else:
        ref = _selftest(task, binary, timeout)
        if ref is None:
            return None
    detail = f"{len(ref['failed'])} check(s) failed: {', '.join(ref['failed'])}"
    if ref.get("error"):
        detail += f"; {ref['error']}"
    if ref.get("notes"):
        detail += f"; {ref['notes'][0]}"
    return (f"the test itself doesn't work on Godot {v} here: its reference answer ({good}), which passes every check "
            f"on a working setup, fails too ({detail}). The script wasn't judged.")


def _worth_teaching(hit: dict) -> bool:
    """Whether a godot3_idioms hit belongs in feedback: a strong one, or a Godot 3 class name that Godot 4 projects
    don't also use for their own classes (not a bare update() or `translation`, which may well be the script's own)."""
    if hit.get("strong", True):
        return True
    found = str(hit.get("found") or "")
    return found[:1].isupper() and found not in GODOT3_AMBIGUOUS


def feedback_text(task, result: dict) -> str:
    """What went wrong, in words, for a rejected answer's `feedback`: Godot's load errors (with Godot 3 hints), or
    each failed check (what it tests and what happened). The first FEEDBACK_DETAILS failed checks are spelled out;
    the rest are listed by what they test, and the text says so. A script Periscope refused to run, or one the test
    couldn't judge on this Godot, says so instead of blaming the script."""
    task = load_task(task) if isinstance(task, str) else task
    v = _short_version(result.get("version", ""))
    if result.get("ok"):
        return f"Godot {v} ran it and every check passed."
    if result.get("stage") == "refused":
        msgs = "; ".join((f"line {e['line']}: " if e.get("line") else "") + e["message"] for e in result.get("errors", []))
        return f"Periscope didn't run the script (a precaution, not Godot's verdict): {msgs}"
    if result.get("environment_error"):
        return f"Godot {v} couldn't judge the script: {result['environment_error']}"
    if result.get("stage") != "run":      # it never ran: it didn't load or was empty
        parts = []
        for e in result.get("errors", []):
            where = f"line {e['line']}: " if e.get("line") else ""
            parts.append(where + e["message"] + (f" ({e['hint']})" if e.get("hint") else ""))
        given = {e.get("hint") for e in result.get("errors", [])}
        hints = sorted({h["hint"] for h in result.get("godot3", []) if _worth_teaching(h)} - given)
        text = f"Godot {v} couldn't load the script: " + "; ".join(parts)
        if hints:
            text += " Godot 3 habits to fix: " + " ".join(hints)
        return text
    what = {c["name"]: c["what"] for c in task["checks"]}
    what.setdefault(_TAMPER_CHECK["name"], _TAMPER_CHECK["what"])
    failed = [c for c in result.get("checks", []) if not c.get("ok")]
    total = len(result.get("checks", []))
    lines = [f"Godot {v} ran the script and {len(failed)} of {total} checks failed."]
    for c in failed[:FEEDBACK_DETAILS]:
        lines.append(f"- Expected: {what.get(c['name'], c['name'])} What happened: {c.get('detail', '')}".rstrip())
    rest = failed[FEEDBACK_DETAILS:]
    if rest:
        lines.append(f"Also failed ({len(rest)} more; details in the Godot report): " +
                     "; ".join(what.get(c["name"], c["name"]).rstrip(".") for c in rest) + ".")
    return "\n".join(lines)


# ====================================================================================================== code in text

_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([\w+#.-]*)")


def code_blocks(text: str) -> list[dict]:
    """Every fenced code block in `text`: [{"lang" (lower case, "" when untagged), "code", "closed"}]. A block left
    open at the end (a reply cut off mid-script) is included with closed=False. A fence may be indented (a code block
    inside a Markdown list item); the code comes back dedented. Read line by line, so any text takes time in
    proportion to its length."""
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[dict] = []
    i = 0
    while i < len(lines):
        m = _FENCE_OPEN.match(lines[i])
        if not m or (m.group(1)[0] == "`" and "`" in lines[i][m.end(1):]):
            i += 1
            continue
        fence = m.group(1)
        close = re.compile(r"^[ \t]*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*$")
        body: list[str] = []
        j = i + 1
        closed = False
        while j < len(lines):
            if close.match(lines[j]):
                closed = True
                break
            body.append(lines[j])
            j += 1
        code = textwrap.dedent("\n".join(body)).rstrip("\n")
        if closed or code.strip():
            out.append({"lang": m.group(2).lower(), "code": code, "closed": closed})
        i = j + 1
    return out


_NOT_GD = re.compile(r"^[ \t]*(?:def \w+\(|import \w|from \w+ import|#include|using System|public (?:partial )?class|"
                     r"fn \w+\(|let \w+ =|function \w+\()")
_SCENE_TEXT = re.compile(r"^[ \t]*\[(?:gd_scene|gd_resource|ext_resource|sub_resource|node|application|input)\b")
_GD_SURE = re.compile(r"^[ \t]*(?:extends[ \t]+[\w\"]|class_name[ \t]+\w+|func[ \t]+\w+[ \t]*\([^\n]*\)[ \t]*"
                      r"(?:->[ \t]*[\w\[\].]+(?:[ \t]+[\w\[\].]+)*[ \t]*)?:[ \t]*(?:#.*)?$)")
_GD_SIGNALS = [re.compile(p) for p in (
    r"^[ \t]*@(?:onready|export\w*|tool)\b", r"^[ \t]*var[ \t]+\w+[ \t]*(?::=|:[ \t]*\w+|=)", r"\$[\w/\"]",
    r"\bmove_and_slide[ \t]*\(", r"\b(?:Vector2|Vector3)[ \t]*\(", r"\b_(?:ready|process|physics_process|input|unhandled_input)\b",
    r"\bget_node[ \t]*\(", r"^[ \t]*signal[ \t]+\w+", r"\bInput\.(?:is_action_\w+|get_vector|get_axis)[ \t]*\(")]
_GD_API = re.compile(r"\b(?:move_and_slide|move_and_collide|is_on_floor|is_on_wall|is_on_ceiling|velocity|up_direction|"
                     r"queue_free|queue_redraw|get_node|get_parent|add_child|emit_signal|get_tree|is_action_pressed|"
                     r"is_action_just_pressed|get_vector|get_axis|preload|instantiate|deg_to_rad|move_toward|"
                     r"global_position|global_rotation|global_transform|position|rotation|delta|look_at|"
                     r"_physics_process|_process|_ready|await)\b|"
                     r"\bInput[ \t]*\.|\$[\w\"/]|:=|@(?:onready|export\w*|tool)\b|"
                     r"\b(?:Vector[234]i?|Basis|Transform[23]D|Node[23]D|CharacterBody[23]D|Color)[ \t]*[.(]")


def _sniff_lines(code: str) -> list[str]:
    return (code or "")[:SNIFF_LIMIT].replace("\r\n", "\n").split("\n")


def looks_like_gdscript(code: str) -> bool:
    """A guess for untagged code: GDScript markers (extends, func …:, @onready, var x :=, $Node, Vector2/3,
    _physics_process) and none of Python's, C#'s or C-like languages'. Reads the first SNIFF_LIMIT characters, a
    line at a time (so any text takes time in proportion to its length)."""
    lines = _sniff_lines(code)
    if any(_NOT_GD.match(ln) or _SCENE_TEXT.match(ln) for ln in lines):
        return False     # another language, or .tscn / project.godot text
    if any(_GD_SURE.match(ln) for ln in lines):
        return True
    seen: set[int] = set()
    for ln in lines:
        for k, rx in enumerate(_GD_SIGNALS):
            if k not in seen and rx.search(ln):
                seen.add(k)
        if len(seen) >= 2:
            return True
    return False


def _looks_like_fragment(code: str) -> bool:
    """A weaker guess for a short snippet with no language (books.py labels these "other"): it uses something Godot
    code does (velocity, position, delta, move_and_slide(), Input., $Node, :=, Vector2(…)) and nothing of another
    language's (no Python, C# or C-like lines, no .tscn or project.godot text)."""
    lines = _sniff_lines(code)
    if any(_NOT_GD.match(ln) or _SCENE_TEXT.match(ln) for ln in lines):
        return False
    real = [ln for ln in lines if ln.strip()]
    if sum(1 for ln in real if ln.rstrip().endswith(";")) > max(1, len(real) // 2):
        return False     # C-like
    return any(_GD_API.search(ln) for ln in lines)


def extract_code(text: str) -> list[str]:
    """The GDScript in `text`: fenced blocks tagged gdscript / gd / godot, and untagged blocks that look like
    GDScript (looks_like_gdscript), dedented. Blocks in other languages are left out."""
    return [b["code"] for b in code_blocks(text)
            if b["lang"] in GD_TAGS or (not b["lang"] and looks_like_gdscript(b["code"]))]


def pick_code(reply: str, task: dict | None = None) -> tuple[str | None, str | None]:
    """The script in a model's reply: the GDScript block that extends the task's base class (else any `extends`,
    else the longest block), or the whole reply when it has no fences but is plainly GDScript. The code comes back
    dedented (a block inside a Markdown list item is indented). Returns (code, how) with how "fenced", "unclosed" or
    "bare"; (None, None) when there is no GDScript."""
    found = code_blocks(reply)
    blocks = [b for b in found if b["lang"] in GD_TAGS or (not b["lang"] and looks_like_gdscript(b["code"]))]
    if blocks:
        base = (task or {}).get("base")
        base_rx = re.compile(rf"^[ \t]*extends[ \t]+{re.escape(str(base))}\b", re.M) if base else None

        def rank(b):
            return (bool(base_rx and base_rx.search(b["code"])), bool(_EXTENDS.search(b["code"])), len(b["code"]))
        best = max(blocks, key=rank)
        return textwrap.dedent(best["code"]).strip("\n") + "\n", ("fenced" if best["closed"] else "unclosed")
    if not found and looks_like_gdscript(reply or ""):
        return textwrap.dedent((reply or "").replace("\r\n", "\n")).strip() + "\n", "bare"
    return None, None


def _fence(code: str) -> str:
    return "```gdscript\n" + code.strip("\n") + "\n```"


def _norm_code(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in (code or "").strip().splitlines())


# ====================================================================================================== packs

_UNLABELLED = {"", "other", "text", "plain", "plaintext", "txt", "none", "unknown", "code"}


def _sample_blocks(rec: dict) -> tuple[list[str], str | None]:
    """The code in one samples.jsonl record and, when there is none to check, why: its `code` field (when its
    language is GDScript, or isn't given or is "other" and the code reads like GDScript), else the GDScript blocks in
    its text fields. Returns (blocks, why-skipped)."""
    lang = str(rec.get("language") or rec.get("lang") or "").strip().lower()
    if lang and lang not in GD_TAGS and lang not in _UNLABELLED:
        return [], f"language {lang!r}"
    code = rec.get("code")
    if isinstance(code, str) and code.strip():
        if "```" in code:
            blocks = extract_code(code)
            if blocks:
                return blocks, None
            langs = sorted({b["lang"] or "untagged" for b in code_blocks(code)})
            return [], "no GDScript in the code field" + (f" (code blocks: {', '.join(langs)})" if langs else "")
        if lang in GD_TAGS or looks_like_gdscript(code) or _looks_like_fragment(code):
            return [code], None
        return [], f"language {lang or 'not given'!r} and the code doesn't read like GDScript"
    blocks: list[str] = []
    for k in ("text", "answer", "content", "statement", "accepted"):
        if isinstance(rec.get(k), str):
            blocks += extract_code(rec[k])
    return blocks, None if blocks else "no code"


def _combine(results: list[dict], version: str, at: str) -> dict:
    """One record's Godot verdict from its blocks' check results: "ok" is True or False for what Godot checked, None
    when no block was checked (each was refused: risky calls in code that runs as the script loads, under
    "refused")."""
    errors, unresolved, refused, guessed = [], [], [], []
    checked = 0
    for b, r in enumerate(results):
        if any(e.get("kind") == "refused" for e in r["errors"]):
            refused += [{**e, "block": b} for e in r["errors"]]
            continue
        checked += 1
        errors += [{**e, "block": b} for e in r["errors"]]
        unresolved += [{"line": e.get("line"), "name": e.get("name") or e["message"], "block": b} for e in r["unresolved"]]
        guessed += [{**g, "block": b} for g in r.get("base_guessed") or []]
    out = {"ok": (not errors) if checked else None, "errors": errors, "checked": at, "version": version,
           "blocks": len(results)}
    if refused:
        out["refused"] = refused
    if unresolved:
        out["unresolved"] = unresolved
    if guessed:
        out["base_guessed"] = guessed
    hints = sorted({h["hint"] for r in results for h in r.get("godot3", [])})
    if hints:
        out["godot3"] = hints
    return out


def _digest(rec: dict, keys: tuple) -> str:
    return hashlib.sha1(json.dumps([rec.get(k) for k in keys], ensure_ascii=False, sort_keys=True,
                                   default=str).encode("utf-8")).hexdigest()


_FACT_KEYS = ("statement", "code")
_BEHAVIOUR_KEYS = ("accepted", "rejected")
_SAMPLE_KEYS = ("code", "language", "lang", "text", "answer", "content", "statement", "accepted")


def _record_keys(records: list[dict]) -> list[tuple]:
    """How each record is found again: by its id when that id is unique in the file, else by its place."""
    ids = Counter(r.get("id") for r in records if r.get("id") is not None)
    return [("id", r["id"]) if r.get("id") is not None and ids[r["id"]] == 1 else ("index", i)
            for i, r in enumerate(records)]


def _merge_into(pack, rel: str, snapshot: list[dict], updates: dict, keys: tuple) -> tuple[int, int]:
    """Write verdicts into `rel` as it is on disk now, not as it was when Godot started (anything added or changed
    meanwhile is kept): `updates` maps an index into `snapshot` to fn(record). A record whose code changed meanwhile,
    or that is gone, gets nothing (it was checked as it was). Returns (written, stale)."""
    snap_keys = _record_keys(snapshot)
    want = {snap_keys[i]: (fn, _digest(snapshot[i], keys)) for i, fn in updates.items()}
    current = pack._read_jsonl(rel)
    written = stale = 0
    for key, rec in zip(_record_keys(current), current):
        if key not in want:
            continue
        fn, d = want.pop(key)
        if _digest(rec, keys) != d:
            stale += 1
            continue
        fn(rec)
        written += 1
    stale += len(want)
    if written:
        pack._write_jsonl(rel, current)
    return written, stale


def verify_pack_code(pack, godot: str | None = None, report: dict | None = None, by: str = "godot",
                     timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Check every piece of GDScript in a pack with Godot and write down the verdicts.

    Code comes from fenced blocks (```gdscript, ```gd, and untagged blocks that look like GDScript) in facts'
    statements and behaviours' accepted and rejected answers, plus every record of samples.jsonl if the pack has one
    (its `code` field when its language is GDScript, or is "other" or missing and the code reads like GDScript; else
    blocks in its text). Snippets are checked leniently (see check_script): top-level statements are wrapped in a
    function, a missing `extends` is guessed, a base class from the book's project is stood in for, and names the
    snippet uses but doesn't define (its project's constants, autoloads, classes, files) are listed as "unresolved"
    rather than failing it; Godot 3 code still fails, including Godot 3 calls Godot can't see in a snippet.

    What is written: samples.jsonl records get "status": "ok" / "error", "errors" and the verdict under
    "godot_check" (books.py's own "godot" field, the Godot version the syntax shows, is left alone; a skipped sample
    gets only "godot_check": {"ok": None, "skipped": why}); facts and behaviours with code get a "godot" field:
    {"ok", "errors" [{line, message, block}], "checked", "version", "blocks", "unresolved"?, "base_guessed"?,
    "godot3"?, "refused"?}; for behaviours "ok" is the accepted answer's verdict and the rejected answer's is under
    "rejected". "ok" is None for code that wasn't checked (risky calls in code that runs as the script loads; the
    sample's status is then left as it was). Records with no code are left as they are and counted. Nothing else
    changes: a confirmed behaviour whose accepted answer fails is listed in the report for you to look at, not
    demoted. Verdicts are merged into the files as they are when Godot is done, so a fact or behaviour added while it
    ran is kept; a record whose code changed meanwhile gets no verdict, and the report says so.

    Returns the report: counts (blocks, blocks_ok, blocks_with_errors, blocks_refused, …), "items" with errors,
    notes, and the dropped (skipped) records with reasons."""
    rep = _report(report)
    binary = _godot(godot)
    version = _probe(binary) or "unknown"
    at = now_iso()
    facts = pack.all_facts()
    behaviours = pack.all_behaviours()
    samples = pack._read_jsonl("samples.jsonl")
    jobs: list[tuple[str, int, str, list[str]]] = []      # (kind, index, part, blocks)
    for i, f in enumerate(facts):
        blocks = extract_code(f.get("statement") or "")
        if isinstance(f.get("code"), str) and f["code"].strip():
            blocks.append(f["code"])
        if blocks:
            jobs.append(("fact", i, "statement", blocks))
        else:
            _count(rep, "facts_without_code")
    for i, b in enumerate(behaviours):
        acc = extract_code(b.get("accepted") or "")
        rej = extract_code(b.get("rejected") or "")
        if acc:
            jobs.append(("behaviour", i, "accepted", acc))
        if rej:
            jobs.append(("behaviour", i, "rejected", rej))
        if not acc and not rej:
            _count(rep, "behaviours_without_code")
    skipped: dict[int, str] = {}
    for i, s in enumerate(samples):
        blocks, why = _sample_blocks(s)
        if blocks:
            jobs.append(("sample", i, "code", blocks))
        else:
            _count(rep, "samples_skipped")
            _drop(rep, f"sample not checked: {why}", "verify_pack_code", {"index": i, "id": s.get("id")})
            skipped[i] = why
    flat = [code for _, _, _, blocks in jobs for code in blocks]
    _count(rep, "blocks", len(flat))
    results = check_many(flat, godot=binary, extends_hint="auto", fragment="auto", lenient=True,
                         timeout=timeout) if flat else []
    k = 0
    items = []
    fact_v: dict[int, dict] = {}
    beh_v: dict[int, dict] = {}
    samp_v: dict[int, dict] = {}
    unchecked = 0
    for kind, i, part, blocks in jobs:
        rs = results[k:k + len(blocks)]
        k += len(blocks)
        verdict = _combine(rs, version, at)
        n_refused = sum(1 for r in rs if any(e.get("kind") == "refused" for e in r["errors"]))
        _count(rep, "blocks_ok", sum(1 for r in rs if r["ok"]))
        _count(rep, "blocks_with_errors", sum(1 for r in rs if not r["ok"]) - n_refused)
        if n_refused:
            _count(rep, "blocks_refused", n_refused)
        if kind == "fact":
            fact_v[i] = verdict
            rid = facts[i].get("id")
        elif kind == "behaviour":
            beh_v.setdefault(i, {})[part] = verdict
            rid = behaviours[i].get("id")
        else:
            samp_v[i] = verdict
            rid = samples[i].get("id", i)
        _count(rep, f"{kind}_{part}_checked")
        if verdict["ok"] is False:
            items.append({"kind": kind, "id": rid, "part": part, "errors": verdict["errors"]})
        elif verdict["ok"] is None:
            unchecked += 1
            calls = sorted({str(e.get("call")) for e in verdict["refused"]})
            _drop(rep, "code not checked: it calls something risky in code that runs when the script loads",
                  "verify_pack_code", {"kind": kind, "id": rid, "part": part, "calls": calls})

    def put_fact(i):
        def fn(rec):
            rec["godot"] = fact_v[i]
        return fn

    def put_behaviour(i):
        def fn(rec):
            g = dict(rec.get("godot") or {})
            parts = beh_v[i]
            if "accepted" in parts:
                g.update(parts["accepted"])
            if "rejected" in parts:
                v = parts["rejected"]
                g["rejected"] = {k2: v[k2] for k2 in ("ok", "errors", "blocks", "refused") if k2 in v}
                if "accepted" not in parts:
                    g.setdefault("ok", None)
                    g.setdefault("errors", [])
                    g["checked"], g["version"] = at, version
            rec["godot"] = g
        return fn

    def put_sample(i):
        def fn(rec):
            if i in samp_v:
                v = samp_v[i]
                if v["ok"] is not None:
                    rec["status"] = "ok" if v["ok"] else "error"
                    rec["errors"] = v["errors"]
                rec["godot_check"] = v
            else:
                rec["godot_check"] = {"ok": None, "skipped": skipped[i], "checked": at, "version": version}
        return fn

    flagged = [it["id"] for it in items if it["kind"] == "behaviour" and it["part"] == "accepted"
               and _status_of(behaviours, it["id"]) == "confirmed"]
    if flagged:
        _note(rep, f"{len(flagged)} confirmed behaviour(s) have an accepted answer Godot rejects: {', '.join(map(str, flagged))}. "
                   f"They were left confirmed; look at them (their godot.errors say what is wrong).")
    rep["items"] = items
    rep["version"] = version
    changed, stale = [], 0
    for rel, name, snapshot, upd, keys in (
            ("facts.jsonl", "facts", facts, {i: put_fact(i) for i in fact_v}, _FACT_KEYS),
            ("behaviours.jsonl", "behaviours", behaviours, {i: put_behaviour(i) for i in beh_v}, _BEHAVIOUR_KEYS),
            ("samples.jsonl", "samples", samples, {i: put_sample(i) for i in list(samp_v) + list(skipped)}, _SAMPLE_KEYS)):
        if not upd:
            continue
        written, st = _merge_into(pack, rel, snapshot, upd, keys)
        stale += st
        if written:
            changed.append(name)
    if stale:
        rep["stale"] = stale
        _note(rep, f"{stale} record(s) changed or were removed while Godot was checking them; their verdicts weren't "
                   f"written (run verify_pack_code again to check them as they are now)")
    if changed:
        pack.meta = Pack(pack.path).meta          # what is on disk now: another change may have touched it meanwhile
        bad = len(items)
        pack.touch(by, f"Godot {_short_version(version)} checked {len(flat)} code block(s) in "
                       f"{', '.join(changed)}: {len(jobs) - bad - unchecked} part(s) ok, {bad} with errors" +
                       (f", {unchecked} not checked (risky calls in code that runs as the script loads)" if unchecked else ""))
    return rep


def _status_of(behaviours: list[dict], bid) -> str | None:
    return next((b.get("status") for b in behaviours if b.get("id") == bid), None)


# ====================================================================================================== generators


class TargetGenerator:
    """Your own model (an evaluate.Target: llama-server, TensorFold, Vision's local server…) as a candidate writer,
    with the same `.chat(messages, temperature=…)` a Teacher has. Thinking is off unless `thinking=True`; a server
    that refuses the thinking switch or `seed` gets requests without them (evaluate's usual fallback)."""

    def __init__(self, target, max_tokens: int = 3000, thinking: bool = False):
        self.target = target
        self.max_tokens = max_tokens
        self.thinking = thinking

    @property
    def model(self) -> str:
        return self.target.model

    def chat(self, messages: list[dict], temperature: float = 0.7, max_tokens: int | None = None,
             extra: dict | None = None) -> str:
        from . import evaluate as ev
        t = self.target
        body = {"model": t.model, "messages": messages, "temperature": temperature, "stream": False,
                "max_tokens": int(max_tokens or self.max_tokens)}
        optional = dict(extra or {})
        if t.thinking_param == "chat_template_kwargs":
            optional["chat_template_kwargs"] = {"enable_thinking": bool(self.thinking)}
        elif t.thinking_param == "reasoning_effort":
            optional["reasoning_effort"] = ev.REASONING_EFFORT[bool(self.thinking)]
        with t._lock:
            optional = {k: v for k, v in optional.items() if k not in t._unsupported}
        payload = ev._post_optional(t, body, optional)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ev.EvalError(f"{ev.public_url(t.base_url)} answered without a usable `choices` list")
        msg = choices[0].get("message") or {}
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        return ev.drop_thinking(str(content or choices[0].get("text") or ""))


def _generator_name(generator) -> str:
    return str(getattr(generator, "model", "") or getattr(getattr(generator, "target", None), "model", "")
               or type(generator).__name__)


def _http_status(err: Exception) -> int | None:
    """The HTTP status an error carries: its .status or .code, else "HTTP 400" in its message (Teacher's errors)."""
    for attr in ("status", "code"):
        v = getattr(err, attr, None)
        if isinstance(v, int) and 100 <= v < 600:
            return v
    m = re.search(r"\bHTTP(?: Error)? (\d{3})\b", str(err))
    return int(m.group(1)) if m else None


def _context_full(err) -> bool:
    """The error says the prompt doesn't fit the server's context window (evaluate.context_full): not the seed's
    fault, so no retry without it."""
    from . import evaluate as ev
    return ev.context_full(err)


def _ask(generator, messages: list[dict], temperature: float, seed: int | None, state: dict) -> str:
    """One reply from `generator`. A per-candidate `seed` is sent (as extra={"seed": …}) when its chat() takes
    `extra`: it makes runs repeatable where the server honours seeds, and keeps a caching Teacher from handing back
    the same cached reply n times. Only a refusal (HTTP 400 or 422, but not one saying the prompt doesn't fit the
    server's context) leads to a retry without the seed, and only when
    that retry works were seeds the problem: then they are no longer sent (state["seed_refused"]). Any other failure
    (a timeout, a server error) is raised as it is, and the next candidate is asked with its seed as usual."""
    try:
        params = inspect.signature(generator.chat).parameters
    except (TypeError, ValueError):
        params = {}
    kw: dict = {"temperature": temperature}
    use_seed = seed is not None and "extra" in params and not state.get("seed_refused")
    if use_seed:
        kw["extra"] = {"seed": seed}
    try:
        out = generator.chat(messages, **kw)
    except Exception as e:
        if not use_seed or _http_status(e) not in (400, 422) or _context_full(e):
            raise
        kw.pop("extra")
        out = generator.chat(messages, **kw)       # a failure here is the request's, not the seed's: raised as is
        state["seed_refused"] = str(e)[:300]
    if isinstance(out, dict):
        out = out.get("text") or out.get("content") or ""
    return str(out or "")


def _judged(result: dict) -> bool:
    """True when Godot's verdict on a script is about the script: it was checked or run (not refused by Periscope,
    and not on a Godot where the test itself doesn't work)."""
    return result.get("stage") in ("parse", "run") and not result.get("environment_error")


def candidates(task_id: str, generator, n: int = 4, temperature: float = 0.7, report: dict | None = None,
               godot: str | None = None, seed: int | None = 0, system: str | None = None,
               timeout: float = DEFAULT_TIMEOUT) -> list[dict]:
    """Ask `generator` (anything with `.chat(messages, temperature=…)`: a Teacher such as Teacher.vision(…), or your
    own model through TargetGenerator) for `n` scripts for the task's prompt, and let Godot judge each with run_task.

    Before anything is asked, the task's own good reference is run on this Godot (once per Godot program); if it
    fails, the test doesn't work here and GodotError says why, so no candidate is blamed for it.

    Returns one entry per request, in order: {"index", "seed", "reply", "code", "code_from", "ok", "result" (run_task's
    result), "failed_checks", "feedback"}; or {"index", "ok": False, "error"} when the generator failed or the reply
    had no GDScript. Identical scripts are run once ("duplicate_of"). Candidate i is asked with seed `seed + i`
    (None sends no seed). If every request fails, the last error is raised: a generator that can't be reached
    doesn't look like n bad answers."""
    rep = _report(report)
    task = load_task(task_id)
    binary = _godot(godot)
    broken = _selftest(task, binary, timeout)
    if broken is not None:
        raise GodotError(f"The behaviour test {task_id} doesn't work on {binary} (Godot "
                         f"{_short_version(broken.get('version', ''))}): its reference answer fails "
                         f"({broken['summary']} Failed: {', '.join(broken['failed'])}). Nothing was asked or judged.")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": task["prompt"]}]
    out: list[dict] = []
    seen: dict[str, int] = {}
    state: dict = {}
    failures, last_err = 0, None
    for i in range(n):
        s = None if seed is None else seed + i
        cand: dict = {"index": i, "seed": s}
        try:
            reply = _ask(generator, messages, temperature, s, state)
        except Exception as e:       # noqa: BLE001 — every generator's own error type
            failures += 1
            last_err = e
            _error(rep, f"candidate {i}", e)
            cand.update(ok=False, error=f"the generator failed: {e}", failed_checks=[])
            out.append(cand)
            continue
        code, how = pick_code(reply, task)
        cand.update(reply=reply, code=code, code_from=how)
        if not code:
            _drop(rep, "no GDScript in the reply", "candidates", {"index": i, "reply": reply})
            _count(rep, "no_code")
            cand.update(ok=False, error="no GDScript code in the reply", failed_checks=[])
            out.append(cand)
            continue
        if how == "unclosed":
            _note(rep, f"candidate {i}: the reply's code block was never closed (cut off?); it was run as it is")
        key = _norm_code(code)
        if key in seen:
            first = out[seen[key]]
            cand.update(duplicate_of=first["index"], result=first["result"])
            _count(rep, "duplicates")
        else:
            seen[key] = len(out)
            cand["result"] = run_task(task_id, code, godot=binary, timeout=timeout)
        r = cand["result"]
        cand.update(ok=r["ok"], failed_checks=list(r["failed"]), feedback=feedback_text(task, r))
        if r.get("stage") == "refused":
            _count(rep, "refused")
        elif r.get("environment_error"):
            _count(rep, "environment_errors")
        else:
            _count(rep, "passed" if r["ok"] else "failed")
        out.append(cand)
    if state.get("seed_refused"):
        _note(rep, f"the generator refused requests with a seed ({state['seed_refused']}); later ones were sent "
                   f"without one (replies may repeat)")
    if n and failures == n and last_err is not None:
        raise last_err
    return out


def verified_behaviours(pack, task_id: str, generator, n: int = 4, by: str = "godot", temperature: float = 0.7,
                        godot: str | None = None, report: dict | None = None, seed: int | None = 0,
                        system: str | None = None, reference_fallback: bool = False,
                        timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Behaviours Godot vouches for: ask `generator` for `n` candidate scripts (see candidates), let Godot run each,
    and add to `pack` one behaviour per passing script — turns [["user", task prompt]], the script as the accepted
    answer, paired with a failing script as the rejected answer when there is one (feedback: the failed checks in
    words), source {"kind": "godot", "task", "version", …}, status "confirmed" (Godot is the judge), weight 1.5,
    and a "godot" field with the verdict. Only scripts Godot judged are paired: one Periscope refused to run (risky
    calls) is never taught as a wrong answer.

    With `reference_fallback=True`, when no candidate passes, the task's reference script (run through Godot again
    first) becomes the accepted answer, paired with the first failing candidate: the model's own mistake and a fix. A
    behaviour holds one rejected answer, so the other failing candidates are listed under "dropped" with the reason
    (and in "candidates"), never silently.

    Returns the report: "passed", "failed", "refused", "no_code", "generator_errors", "duplicates", "failed_checks"
    (how often each check failed, most first), "most_failed" ([name, count, what]), "added" (behaviour ids),
    "already_in_pack" (records that were in the pack before), "pairs", "candidates" (each candidate's outcome), plus
    the usual counts/dropped/errors/notes."""
    rep = _report(report)
    task = load_task(task_id)
    binary = _godot(godot)
    version = _probe(binary) or "unknown"
    cands = candidates(task_id, generator, n=n, temperature=temperature, report=rep, godot=binary, seed=seed,
                       system=system, timeout=timeout)
    unique = [c for c in cands if c.get("code") and "duplicate_of" not in c]
    passing = [c for c in unique if c["ok"]]
    failing = [c for c in unique if not c["ok"] and _judged(c["result"])]
    for c in unique:
        if not c["ok"] and not _judged(c["result"]):
            why = ("Periscope refused to run it (risky calls)" if c["result"].get("stage") == "refused"
                   else "the test doesn't work on this Godot")
            _drop(rep, f"candidate not used as a wrong answer: {why}", "verified_behaviours",
                  {"index": c["index"], "summary": c["result"]["summary"]})
    gen = _generator_name(generator)
    at = now_iso()

    def record(accepted_code, acc_result, rej, src_extra):
        return {"system": system, "turns": [["user", task["prompt"]]], "accepted": _fence(accepted_code),
                "rejected": _fence(rej["code"]) if rej else None, "feedback": rej["feedback"] if rej else None,
                "weight": BEHAVIOUR_WEIGHT,
                "source": {"kind": "godot", "task": task_id, "version": version, "generator": gen,
                           "rejected_candidate": rej["index"] if rej else None, **src_extra},
                "status": "confirmed", "tags": ["godot", task_id],
                "godot": {"ok": True, "errors": [], "checked": at, "version": version, "task": task_id,
                          "checks": len(acc_result["checks"])}}

    records = []
    for k, c in enumerate(passing):
        rej = failing[k % len(failing)] if failing else None
        records.append(record(c["code"], c["result"], rej, {"candidate": c["index"], "seed": c["seed"]}))
    if failing and passing and len(failing) > len(passing):
        for c in failing[len(passing):]:
            _drop(rep, "failing candidate not paired: there were fewer passing candidates than failing ones",
                  "verified_behaviours", {"index": c["index"], "failed_checks": c.get("failed_checks", [])})
        _note(rep, f"{len(failing) - len(passing)} failing candidate(s) weren't paired (fewer passing ones); "
                   f"they are in report['candidates']")
    if not passing:
        if failing and reference_fallback:
            ref = reference(task_id, "good")
            ref_result = run_task(task_id, ref, godot=binary, timeout=timeout)
            if ref_result["ok"]:
                first = failing[0]
                records.append(record(ref, ref_result, first, {"reference": True}))
                for c in failing[1:]:
                    _drop(rep, "the reference script was already paired with another failing candidate (a behaviour "
                               "holds one rejected answer)", "verified_behaviours",
                          {"index": c["index"], "failed_checks": c.get("failed_checks", [])})
                _note(rep, f"no candidate passed; the reference script was paired with failing candidate "
                           f"{first['index']}" + (f" ({len(failing) - 1} other failing candidate(s) are in "
                                                  f"report['dropped'] and report['candidates'])" if len(failing) > 1 else ""))
            else:
                _error(rep, "reference", GodotError(f"the reference script for {task_id} failed on this Godot "
                                                    f"({ref_result['summary']}); nothing was added"))
        else:
            _note(rep, "no candidate passed Godot's checks, so nothing was added" +
                  (" (reference_fallback=True would pair the reference script with a failing one)" if failing else ""))
    existing = {(json.dumps(b.get("turns"), ensure_ascii=False), _norm(b.get("accepted", "")))
                for b in pack.all_behaviours()}
    already = sum(1 for r in records if (json.dumps(r["turns"], ensure_ascii=False), _norm(r["accepted"])) in existing)
    added = pack.add_behaviours(records, by=by) if records else []
    fails = Counter(name for c in cands if c.get("code") and _judged(c.get("result") or {})
                    for name in c.get("failed_checks", []))
    what = {c["name"]: c["what"] for c in task["checks"]}
    rep.update({
        "task": task_id, "godot_version": version, "asked": n,
        "passed": sum(1 for c in cands if c.get("ok")),
        "failed": sum(1 for c in cands if c.get("code") and not c.get("ok") and _judged(c.get("result") or {})),
        "refused": sum(1 for c in cands if (c.get("result") or {}).get("stage") == "refused"),
        "no_code": sum(1 for c in cands if not c.get("code") and c.get("error", "").startswith("no GDScript")),
        "generator_errors": sum(1 for c in cands if c.get("error", "").startswith("the generator failed")),
        "duplicates": sum(1 for c in cands if "duplicate_of" in c),
        "failed_checks": dict(fails.most_common()),
        "most_failed": [[name, cnt, what.get(name, name)] for name, cnt in fails.most_common(5)],
        "added": [b["id"] for b in added], "already_in_pack": already,
        "pairs": sum(1 for b in added if b.get("rejected")),
        "candidates": [{"index": c["index"], "ok": bool(c.get("ok")), "failed_checks": c.get("failed_checks", []),
                        **({"error": c["error"]} if c.get("error") else {}),
                        **({"duplicate_of": c["duplicate_of"]} if "duplicate_of" in c else {}),
                        **({"summary": c["result"]["summary"]} if c.get("result") else {})} for c in cands],
    })
    return rep
