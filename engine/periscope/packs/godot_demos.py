"""A "Godot 4.8 (official demos)" knowledge pack: the code of Godot's official demo projects, checked by Godot.

    from periscope.packs import PackStore
    from periscope.packs.godot_demos import import_demos

    summary = import_demos(PackStore())                 # the curated demos; Godot checks every script in its project
    print(summary["scripts_ok"], "scripts pass;", summary["behaviours_added"], "new behaviours")
    print(summary["missing"])                           # curated demos the chosen ref doesn't have

Run it again any time: records already in the pack (same repository path, same content) are left as they are, and a
script whose content changed upstream replaces the old one (the old fact is superseded, the old sample and behaviour
are marked `superseded_by`).

Where the code comes from: github.com/godotengine/godot-demo-projects. What was checked there (December 2026):

- Licence. `LICENSE.md` is the MIT licence ("Copyright (c) 2014-present Godot Engine contributors. Copyright (c)
  2007-2014 Juan Linietsky, Ariel Manzur."). A few demos carry their own: `2d/dodge_the_creeps/LICENSE` is MIT,
  "Copyright (c) 2017 KidsCanCode"; a few scripts start with their own notice (`audio/rhythm_game/globals/
  one_euro_filter.gd`: "Copyright (c) 2023 Patryk Kalinowski", SPDX MIT). Images, sounds, fonts and models come with
  other licences (`*.LICENSE.md` files next to them, credits in READMEs), so only code is fetched and imported:
  `.gd` scripts, `.gdshader` shaders, `.tscn`/`.tres` scene text (read for structure), `project.godot`, `.uid`
  files (so `uid://` references resolve when Godot checks a script) and README/LICENSE text. Never images, audio,
  fonts or models. The MIT licence asks that its notice travel with copies, so pack.json's `attribution` holds the
  full text of every licence file read, the per-script notices, and the credits lines of each README.
- Versions. The repository has branches `2.1` … `3.5`, `3.x`, `4.0` … `4.3` and `master`, and snapshot tags such as
  `4.2-31d1c0c` and `4.7-6ad6167`; its README says `master` follows Godot's development branch (the next 4.x
  release) and the other branches match stable releases. There is no 4.8 branch or tag yet. `pick_ref` takes an
  exact match when there is one, otherwise the newest version branch or tag at or below the Godot version asked for:
  `4.7-6ad6167` for 4.8-stable (its demos declare `config/features` "4.7"). The ref, its commit and why it was
  chosen are recorded in pack.json, with every earlier ref imported into the same pack. `ref="master"` takes the
  development branch instead; a cached clone of a branch is fetched again when the branch has moved on (checked
  with `git ls-remote`), and `refresh=True` always fetches again. A ref of another major version ('3.5' for a
  Godot 4.8 pack) is refused, and so is any demo whose project.godot says it is for another major version (Godot 3
  projects have `config_version=4` and no `config/features`): Godot 3 code must never pass as Godot 4 code.
- Layout. Each folder holding a `project.godot` is a demo: `2d/`, `3d/`, `audio/`, `compute/`, `gui/`,
  `loading/`, `misc/`, `mobile/`, `mono/` (C#), `networking/`, `plugins/`, `viewport/`, `xr/`.

The steps, each usable on its own:

- `fetch` makes a shallow, blob-less, sparse git clone (`git clone --depth 1 --filter=blob:none --sparse`, then a
  no-cone `sparse-checkout` of each chosen demo's code files only) into a cache under Periscope's data folder
  (`~/.periscope/godot-demos/<ref>/`, `$PERISCOPE_DATA` moves it). `demos` is a list of demo paths or folder names,
  "all", or None for `CURATED`: demos picked for writing gameplay code (2D and 3D character controllers, follow
  cameras, top-down and isometric movement, the "Dodge the Creeps" and "Squash the Creeps" tutorials, physics,
  navigation, state machines, saving and loading, input remapping and joypads, GUI basics, shaders, lights and
  environment). Curated names the ref doesn't have are listed in `missing`.
- `read_demo` reads one demo folder: its title and Godot version (project.godot), README, scripts (base class,
  class_name, leading comment, Input Map actions used), scenes (node tree outlines) and shaders.
- `verify_demo` checks every script with a real Godot 4, inside a temporary copy of its own project, so class_name
  types and preload paths resolve as they do in the editor: `godot --headless --path <copy> --import` once (it
  builds the class_name and uid caches), then `godot --headless --path <copy> --check-only --script
  res://<script>` per script. `--check-only` doesn't register the project's autoloads, so a script whose only
  errors are unknown autoload names is checked again by loading it from a SceneTree script, where they are known.
  Errors that are only about an asset file this module deliberately didn't download (`Preload file
  "res://robot.png" does not exist`, or a preloaded scene whose material needs such a file) are kept apart under
  `asset_errors`; every other error makes the script `error`. Scripts in folders Godot ignores (a `.gdignore`, or a
  hidden folder such as `.broken-gdscripts`) aren't checked and are recorded as ignored. A script Godot refuses
  without printing an error for it (invalid UTF-8, say: the exit code says so) is an `error` too. A check that
  didn't finish (it timed out, or the re-check with the autoloads didn't report back) is no verdict: it is stored
  as `unchecked` with the reason in `godot.unfinished`, and checked again on the next run. On the curated demos at
  4.7-6ad6167, Godot 4.8 passes 161 of 162 scripts; `2d/tween/main.gd` fails ("Unindent doesn't match the previous
  indentation level", fixed on master since), is kept as an `error` sample and makes no behaviour.
- `import_demos` puts it all in a pack (default "Godot 4.8 (official demos)", created if missing):
  `samples.jsonl` gets every script and shader (`{id, demo, path, lang, code, status: ok/error/unchecked, errors,
  godot: {verdict}, source: {url at the commit}}`); the pack's sources get each demo's README, project summary,
  script list and scene outlines (for retrieval); facts (confirmed, `source.kind: "demo"`) are written by rule,
  one per demo quoting its README's first sentence and one per script that opens with a real comment, each with a
  verbatim `span`; and each script Godot passed in its project becomes a confirmed behaviour: a request written
  from its comment, base class, scene role and Input Map actions, answered with the script in a gdscript fence.
  Each script has at most one live behaviour: when only its request changes upstream (a README sentence, the scene,
  the Input Map), that behaviour's request is rewritten in place and the old one kept in `previous_requests`; when
  a later check rejects the script (a newer Godot, `reverify=True`), its behaviour is set to `rejected` with
  `rejected_by_godot` saying why, and confirmed again if a later check passes it.

Nothing is dropped silently: `report={}` gets counts, the behaviours not made and why (a script Godot rejected, one
longer than `MAX_BEHAVIOUR_LINES`, one never checked), demos and curated names missing, demos refused for being
for another Godot version, and Godot's errors per script.

Safety: checking runs Godot on the demo's own files (`--import` loads the project, including any editor plugins it
enables; `--check-only` runs `static var` initialisers; the autoload pass starts the project's autoloads). It all
happens in a temporary copy, with time limits, and with every folder Godot keeps user data, settings and caches in
pointed inside that copy (`godot._redirected_env`: the XDG folders and HOME, or APPDATA and LOCALAPPDATA on
Windows), so a demo's user:// files never land in your profile. The code is Godot's official demo code.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import godot as gd
from .extract import _count, _drop, _note, _report, span_problem
from .godot_docs import _sentences, clean_bbcode, minor
from .pack import Pack, PackStore, fact_key, now_iso, slugify

REPO = "https://github.com/godotengine/godot-demo-projects"
BLOB = REPO + "/blob/{ref}/{path}"
VERSION = "4.8-stable"
LICENSE = "MIT (code); assets not imported"
ATTRIBUTION_TEXT = "Godot demo projects, Godot Engine contributors, MIT"
ADDED_BY = "godot-demos"
MARKER = ".periscope-demos.json"     # written into a cached clone: ref, commit, demos checked out, every file upstream

MAX_BEHAVIOUR_LINES = 250    # a script longer than this is kept as a sample and fact, but makes no behaviour
MAX_COMMENT_CHARS = 600      # a script's comment longer than this is cut at a sentence end in its fact (counted)
MAX_SPAN_CHARS = 400         # a longer comment paragraph is quoted by its first line
MAX_OUTLINE_NODES = 60       # scene outlines list this many nodes, then say how many more there are
MAX_CHILDREN = 12            # a request lists this many of the node's children, then says how many more
MAX_USES = 3                 # a request names this many of the nodes a script is attached to, then how many more
CLONE_TIMEOUT = 600.0        # seconds for one git command
IMPORT_TIMEOUT = 180.0       # seconds for `godot --import` of one demo
CHECK_TIMEOUT = 60.0         # seconds for checking one script

# What is fetched of each demo: code and text, never images, audio, fonts or models.
CODE_PATTERNS = ("project.godot", "**/*.gd", "**/*.gdshader", "**/*.gdshaderinc", "**/*.uid", "**/*.tscn",
                 "**/*.tres", "**/README.md", "**/LICENSE*", "**/.gdignore")
ROOT_PATTERNS = ("/LICENSE.md", "/README.md")
# Files a script may preload that aren't fetched: an error about one of these is an asset error, not a code error.
ASSET_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".bmp", ".tga", ".exr", ".hdr", ".dds", ".ktx", ".ktx2",
              ".ogg", ".oga", ".wav", ".mp3", ".ttf", ".otf", ".woff", ".woff2", ".fnt", ".font", ".glb", ".gltf",
              ".obj", ".fbx", ".blend", ".dae", ".res", ".scn", ".mesh", ".anim", ".bin", ".ctex", ".lmbake",
              ".theora", ".ogv", ".webm", ".json", ".csv", ".txt"}
EXCLUDE_FROM_ALL = ("mono/",)   # C# demos: this pack is about GDScript

# The default demos, with what each is for. Paths exist on master (December 2026); ones a ref lacks are reported.
CURATED = (
    ("2d/platformer", "CharacterBody2D platformer: slopes, variable and double jump, camera limits, moving platforms"),
    ("2d/kinematic_character", "a minimal CharacterBody2D platformer character"),
    ("2d/physics_platformer", "a RigidBody2D platformer character and physics objects"),
    ("3d/platformer", "CharacterBody3D third-person platformer with a follow camera"),
    ("3d/kinematic_character", "CharacterBody3D character with a follow camera"),
    ("3d/rigidbody_character", "RigidBody3D character controller"),
    ("3d/physics_interpolation", "first- and third-person views with physics interpolation (frame-rate independence)"),
    ("3d/truck_town", "vehicles with a chase camera"),
    ("2d/dodge_the_creeps", "the 'Your first 2D game' tutorial: top-down movement, signals, spawning"),
    ("3d/squash_the_creeps", "the 'Your first 3D game' tutorial: CharacterBody3D, signals, spawning"),
    ("2d/isometric", "isometric movement and Y-sorting"),
    ("2d/role_playing_game", "grid-based top-down movement, dialogue"),
    ("2d/hexagonal_map", "hexagonal tile maps"),
    ("2d/navigation", "2D navigation with NavigationAgent2D"),
    ("2d/navigation_astar", "grid pathfinding with AStarGrid2D"),
    ("3d/navigation", "3D navigation with NavigationAgent3D"),
    ("3d/waypoints", "projecting 3D positions to the screen (Camera3D.unproject_position)"),
    ("viewport/dynamic_split_screen", "a camera that splits the screen when players move apart"),
    ("viewport/split_screen_input", "split screen with per-player input"),
    ("misc/2.5d", "2.5D perspective made from 3D positions"),
    ("misc/matrix_transform", "transforms, basis vectors and direction"),
    ("3d/ragdoll_physics", "ragdolls with physical bones"),
    ("2d/finite_state_machine", "a state machine for a player character"),
    ("loading/serialization", "saving and loading with JSON and ConfigFile"),
    ("loading/autoload", "autoloads (singletons) and changing scenes"),
    ("loading/scene_changer", "changing scenes"),
    ("misc/pause", "pausing the game and process modes"),
    ("2d/tween", "tweens"),
    ("2d/instancing", "instancing scenes from code"),
    ("2d/pong", "a complete small game: input, collisions, signals"),
    ("gui/input_mapping", "remapping Input Map actions at runtime and saving them"),
    ("misc/joypads", "joypad input and mapping"),
    ("gui/control_gallery", "the standard Control nodes"),
    ("gui/multiple_resolutions", "stretch modes and aspect ratios for different screens"),
    ("gui/theming_override", "theme overrides from code"),
    ("gui/drag_and_drop", "drag and drop in the GUI"),
    ("2d/sprite_shaders", "2D sprite shaders"),
    ("2d/screen_space_shaders", "screen-space (post-processing) shaders"),
    ("2d/lights_and_shadows", "2D lights and shadows"),
    ("2d/particles", "2D particles"),
    ("2d/glow", "2D glow (HDR) with WorldEnvironment"),
    ("3d/lights_and_shadows", "3D lights and shadows"),
    ("3d/material_testers", "StandardMaterial3D settings"),
    ("3d/procedural_materials", "procedural textures and materials"),
    ("3d/sky_shaders", "sky shaders"),
    ("3d/tonemap_color_correction", "tonemapping and color correction"),
    ("3d/volumetric_fog", "volumetric fog"),
    ("3d/global_illumination", "global illumination"),
    ("3d/particles", "3D particles"),
    ("3d/decals", "decals"),
    ("3d/graphics_settings", "a graphics settings menu (quality, resolution scale, effects)"),
)

# Godot 4 key codes (`OS.get_keycode_string`) for describing an Input Map action's keys.
_SPECIAL_KEYS = {32: "Space", 4194305: "Escape", 4194306: "Tab", 4194308: "Backspace", 4194309: "Enter",
                 4194310: "Kp Enter", 4194312: "Delete", 4194317: "Home", 4194318: "End", 4194319: "Left",
                 4194320: "Up", 4194321: "Right", 4194322: "Down", 4194323: "PageUp", 4194324: "PageDown",
                 4194325: "Shift", 4194326: "Ctrl", 4194327: "Meta", 4194328: "Alt", 4194329: "CapsLock"}
_SPECIAL_KEYS.update({4194332 + i: f"F{i + 1}" for i in range(35)})
_SPECIAL_KEYS.update({4194330: "NumLock", 4194331: "ScrollLock", 4194311: "Insert", 4194313: "Pause", 4194370: "Menu",
                      4194433: "Kp Multiply", 4194434: "Kp Divide", 4194435: "Kp Subtract", 4194436: "Kp Period",
                      4194437: "Kp Add"})
_SPECIAL_KEYS.update({4194438 + i: f"Kp {i}" for i in range(10)})
_MOUSE_BUTTONS = {1: "left mouse button", 2: "right mouse button", 3: "middle mouse button", 4: "mouse wheel up",
                  5: "mouse wheel down"}
# Godot 4 special keys are 1 << 22 plus an offset; Godot 3's were 1 << 24 plus the same offset (for the keys up to
# F16, 0x01-0x2B, and the keypad keys, 0x81-0x8F). A Godot 3 code left in a 4.x Input Map matches no key press.
_GODOT4_SPECIAL, _GODOT3_SPECIAL = 1 << 22, 1 << 24
_GODOT3_SAME_OFFSETS = set(range(0x01, 0x2C)) | set(range(0x81, 0x90))

# project.godot's config_version → the Godot major version that writes it (Godot 2 used engine.cfg instead).
_CONFIG_MAJOR = {"5": "4", "4": "3", "3": "3"}


class DemoError(RuntimeError):
    """The demo projects couldn't be fetched or read."""


# ====================================================================================================== refs


def pack_name(version: str = VERSION) -> str:
    """'Godot 4.8 (official demos)' for '4.8-stable'."""
    return f"Godot {minor(version)} (official demos)"


def parse_ref(name: str) -> tuple[int, int] | None:
    """(major, minor) of a version branch or tag ('4.3' → (4, 3), '4.7-6ad6167' → (4, 7), '2.1.4-stable' → (2, 1));
    None for 'master', '3.x', 'gh-pages' and other names."""
    m = re.match(r"^(\d+)\.(\d+)(?:$|[.-])", name or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def pick_ref(version: str, refs: list[str]) -> tuple[str, str]:
    """The demo repository ref for a Godot version, and why: (ref, reason).

    An exact match first (branch '4.8', or a tag '4.8-…'); otherwise the newest version branch or tag of the same
    major version at or below it (for 4.8-stable with no 4.8 ref: '4.7-6ad6167'). Between a branch and a tag for
    the same version the branch wins (it is kept compatible with that release). Several tags of one version are
    named '<version>-<short commit hash>', so their names don't say which snapshot is newest: the last in name order
    is taken, and the reason says the choice is arbitrary and names the others. 'master' when nothing fits."""
    want = tuple(int(x) for x in minor(version).split("."))
    cands = [(parse_ref(r), r) for r in refs]
    cands = [(v, r) for v, r in cands if v and v[0] == want[0] and v <= want]
    if not cands:
        return "master", (f"no {want[0]}.x branch or tag at or below {minor(version)} in the repository; using "
                          f"master, which follows Godot's development branch")
    best = max(v for v, _ in cands)
    same = sorted(r for v, r in cands if v == best)
    branches = [r for r in same if re.fullmatch(r"\d+\.\d+", r)]
    pick = branches[0] if branches else same[-1]
    label = f"{best[0]}.{best[1]}"
    if best == want:
        reason = f"{pick} matches Godot {label}"
    else:
        reason = (f"no {minor(version)} branch or tag; {pick} is the newest version ref at or below {minor(version)} "
                  f"(master follows Godot's development branch, the next 4.x release)")
    others = [r for r in same if r != pick]
    if others:
        reason += f"; also for {label}: {', '.join(others)}"
        if not branches:
            reason += (" (tags named <version>-<short commit hash> don't say which snapshot is newest, so the choice "
                       "between them is arbitrary: the last in name order)")
    return pick, reason


def ls_remote_refs(repo: str = REPO, timeout: float = 60.0) -> list[str]:
    """Branch and tag names of the demo repository (`git ls-remote --heads --tags`; needs git and the network)."""
    out = subprocess.run(["git", "ls-remote", "--heads", "--tags", repo], capture_output=True, text=True,
                         timeout=timeout, check=True, env=_git_env()).stdout
    names = []
    for ln in out.splitlines():
        ref = ln.split("\t", 1)[-1].strip()
        if ref.endswith("^{}"):
            continue
        for pre in ("refs/heads/", "refs/tags/"):
            if ref.startswith(pre):
                names.append(ref[len(pre):])
    return names


# ====================================================================================================== fetching


def _git_env() -> dict:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"       # never wait for a password
    return env


class GitCloner:
    """The git side of `fetch`. Tests pass their own object with the same two methods.

    - `clone(ref, dest) -> {"commit", "files"}`: a shallow, blob-less, sparse clone of the demo repository at `ref`
      into `dest`, and every file path in the repository at that commit (the trees come with the clone; no file
      contents are downloaded yet).
    - `checkout(dest, patterns)`: check out only the files matching `patterns` (no-cone sparse-checkout patterns,
      gitignore style, see `matches`). Only these files' contents are downloaded.
    - `remote_commit(ref) -> str | None` (optional; `fetch` skips the check when a cloner lacks it): the commit
      `ref` points at in the repository now, so a cached clone of a branch that has moved on is fetched again."""

    def __init__(self, repo: str = REPO, timeout: float = CLONE_TIMEOUT):
        self.repo, self.timeout = repo, timeout

    def _git(self, *args, cwd: Path | None = None, stdin: str | None = None) -> str:
        try:
            r = subprocess.run(["git", *args], cwd=str(cwd) if cwd else None, input=stdin, capture_output=True,
                               text=True, timeout=self.timeout, env=_git_env(), check=False)
        except FileNotFoundError:
            raise DemoError("git isn't installed (it is needed to fetch the demo projects)") from None
        if r.returncode != 0:
            raise DemoError(f"git {args[0]} failed: {(r.stderr or r.stdout).strip()[-1500:]}")
        return r.stdout

    def clone(self, ref: str, dest) -> dict:
        dest = Path(dest)
        self._git("clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", ref, self.repo,
                  str(dest))
        commit = self._git("rev-parse", "HEAD", cwd=dest).strip()
        files = [f for f in self._git("ls-tree", "-r", "-z", "--name-only", "HEAD", cwd=dest).split("\0") if f]
        return {"commit": commit, "files": files}

    def checkout(self, dest, patterns: list[str]):
        self._git("sparse-checkout", "set", "--no-cone", "--stdin", cwd=Path(dest), stdin="\n".join(patterns) + "\n")

    def remote_commit(self, ref: str) -> str | None:
        """The commit branch or tag `ref` points at in the repository now (`git ls-remote`; for an annotated tag,
        the commit it tags), or None when there is no such ref. Raises DemoError when git or the network fails."""
        out = self._git("ls-remote", self.repo, f"refs/heads/{ref}", f"refs/tags/{ref}", f"refs/tags/{ref}^{{}}")
        found = {}
        for ln in out.splitlines():
            sha, _, name = ln.partition("\t")
            found[name.strip()] = sha.strip()
        return (found.get(f"refs/heads/{ref}") or found.get(f"refs/tags/{ref}^{{}}") or found.get(f"refs/tags/{ref}")
                or None)


def _pattern_regex(pattern: str) -> re.Pattern:
    p = pattern.lstrip("/")
    out, i = "", 0
    while i < len(p):
        if p.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif p.startswith("**", i):
            out += ".*"
            i += 2
        elif p[i] == "*":
            out += "[^/]*"
            i += 1
        elif p[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(p[i])
            i += 1
    return re.compile(out + r"\Z")


def matches(pattern: str, path: str) -> bool:
    """Whether a repository path matches one of the anchored sparse-checkout patterns this module writes
    ('/2d/platformer/**/*.gd' matches '2d/platformer/player/player.gd' and '2d/platformer/game.gd'), with git's
    gitignore rules for `*`, `?` and `**/`."""
    return bool(_pattern_regex(pattern).match(path))


def demo_patterns(demos: list[str]) -> list[str]:
    """The sparse-checkout patterns for these demos' code and text files (CODE_PATTERNS), plus the repository's
    LICENSE.md and README.md."""
    pats = list(ROOT_PATTERNS)
    for d in demos:
        pats += [f"/{d}/{p}" for p in CODE_PATTERNS]
    return pats


def available_demos(files: list[str]) -> list[str]:
    """Every demo in a file list: the folders holding a project.godot, sorted."""
    out = set()
    for f in files:
        if f.endswith("/project.godot"):
            d = f[:-len("/project.godot")]
            if not any(part.startswith(".") for part in d.split("/")):
                out.add(d)
    return sorted(out)


def layout(demos: list[str]) -> dict[str, int]:
    """How many demos each top-level folder holds: {'2d': 29, '3d': 34, …}."""
    out: dict[str, int] = {}
    for d in demos:
        top = d.split("/", 1)[0]
        out[top] = out.get(top, 0) + 1
    return dict(sorted(out.items()))


def select_demos(wanted, available: list[str]) -> dict:
    """Which demos to use: {"demos", "missing", "excluded", "curated"}. `wanted` is None (the CURATED list), "all"
    (every demo except EXCLUDE_FROM_ALL, which are listed in "excluded"), or demo paths / folder names (a list, or
    one string with commas): a folder name ('platformer') means every demo of that name ('2d/platformer',
    '3d/platformer'). Names that match nothing are listed in "missing"."""
    avail = set(available)
    if wanted is None:
        names = [p for p, _ in CURATED]
        return {"demos": [p for p in names if p in avail], "missing": [p for p in names if p not in avail],
                "excluded": [], "curated": True}
    if isinstance(wanted, str) and wanted.strip().lower() == "all":
        excluded = [d for d in available if d.startswith(EXCLUDE_FROM_ALL)]
        return {"demos": [d for d in available if d not in excluded], "missing": [], "excluded": excluded,
                "curated": False}
    if isinstance(wanted, str):
        wanted = [w for w in (x.strip() for x in wanted.split(",")) if w]
    chosen, missing = [], []
    for w in wanted:
        w = str(w).strip().strip("/")
        hits = [w] if w in avail else [d for d in available if d.rsplit("/", 1)[-1] == w]
        if not hits:
            missing.append(w)
        chosen += [h for h in hits if h not in chosen]
    return {"demos": chosen, "missing": missing, "excluded": [], "curated": False}


def default_cache_dir() -> Path:
    """Where fetched demos are kept: ~/.periscope/godot-demos ($PERISCOPE_DATA moves it)."""
    return gd.periscope_data() / "godot-demos"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "ref"


def _cached_ref(version: str, cache: Path) -> str | None:
    """The ref of a cached clone made for this Godot version (the newest), for working offline."""
    best = None
    if cache.is_dir():
        for m in cache.glob(f"*/{MARKER}"):
            try:
                st = json.loads(m.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if st.get("version") == minor(version) and (best is None or st.get("fetched", "") > best[0]):
                best = (st.get("fetched", ""), st.get("ref"))
    return best[1] if best else None


def fetch(version: str = VERSION, dest=None, ref: str | None = None, demos=None, cloner=None, *, lister=None,
          refresh: bool = False) -> dict:
    """Fetch (or find in the cache) the code of the chosen demos at the right ref.

    - `ref`: a branch or tag of the demo repository. Default: `pick_ref(version, lister())` (the refs come from
      `git ls-remote`; offline, the newest cached clone made for this version is used, and the reason says so).
    - `dest`: the folder for the clone (default `default_cache_dir()/<ref>`). A folder that exists must be empty or
      a clone this function made (it holds MARKER); anything else is refused rather than overwritten.
    - `demos`: None (CURATED), "all", or demo paths / names, see `select_demos`.
    - `cloner`: does the git work (default `GitCloner()`); `refresh=True` clones again even when the cache has it.

    A cached clone is reused when it is for the same ref, holds every chosen demo, and the ref still points at the
    cached commit (`cloner.remote_commit`: a branch such as 'master' moves on; when the repository can't be reached
    the cached commit is used and the reason says so). Otherwise the repository is cloned again with the chosen
    demos plus the ones already cached, and the cache is replaced.

    Returns {"version", "ref", "ref_reason", "commit", "root", "demos" (paths, relative to root), "missing",
    "excluded", "curated", "license_text" (LICENSE.md), "files" ({demo: [every file upstream, relative to the demo,
    assets included]}), "layout" ({top folder: demo count}), "repository", "from_cache"}."""
    cloner = cloner or GitCloner()
    cache = default_cache_dir()
    reason = "asked for"
    offline = False
    if ref is None:
        try:
            refs = (lister or ls_remote_refs)()
        except Exception as e:                      # offline: fall back to the cache, else say why
            cached = _cached_ref(version, Path(dest).parent if dest else cache)
            if cached is None:
                raise DemoError(f"Couldn't list the demo repository's branches and tags ({type(e).__name__}: {e}), "
                                f"and there is no cached clone for Godot {minor(version)}. Pass ref=… or try again "
                                f"online.") from e
            ref, reason = cached, f"the repository couldn't be reached ({type(e).__name__}); using the cached {cached}"
            offline = True
        else:
            ref, reason = pick_ref(version, refs)
    root = Path(dest).expanduser() if dest else cache / _safe(ref)
    marker = root / MARKER
    state = None
    if marker.is_file():
        try:
            state = json.loads(marker.read_text(encoding="utf-8"))
        except ValueError:
            state = None
    elif root.exists() and any(root.iterdir()):
        raise DemoError(f"{root} exists and isn't a demo clone made by Periscope (no {MARKER}); choose an empty "
                        f"folder or leave dest unset")
    from_cache = False
    if state and state.get("ref") == ref and not refresh:
        files = state.get("files") or []
        chosen = select_demos(demos, available_demos(files))
        from_cache = set(chosen["demos"]) <= set(state.get("demos") or [])
        commit = state.get("commit")
        if from_cache and not offline and hasattr(cloner, "remote_commit"):
            try:
                now = cloner.remote_commit(ref)
            except Exception as e:                  # offline: the cached commit will do, and the reason says so
                reason += (f"; couldn't check whether {ref} has moved on since it was cached "
                           f"({type(e).__name__}), so the cached commit is used")
            else:
                if now and commit and now != commit:
                    from_cache = False
                    reason += (f"; {ref} moved from {commit[:12]} to {now[:12]} since it was cached, so it was "
                               f"fetched again")
    if not from_cache:
        root.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".clone-", dir=str(root.parent)))
        try:
            info = cloner.clone(ref, tmp / "repo")
            files = list(info.get("files") or [])
            commit = info.get("commit")
            avail = available_demos(files)
            chosen = select_demos(demos, avail)
            keep = sorted(set(chosen["demos"]) | (set((state or {}).get("demos") or []) & set(avail)
                                                  if state and state.get("ref") == ref else set()))
            cloner.checkout(tmp / "repo", demo_patterns(keep))
            (tmp / "repo" / MARKER).write_text(json.dumps(
                {"format": 1, "ref": ref, "commit": commit, "version": minor(version), "demos": keep,
                 "fetched": now_iso(), "files": files}), encoding="utf-8")
            if root.exists():
                shutil.rmtree(root)
            os.replace(tmp / "repo", root)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    lic = root / "LICENSE.md"
    per_demo = {}
    for d in chosen["demos"]:
        pre = d + "/"
        per_demo[d] = [f[len(pre):] for f in files if f.startswith(pre)]
    return {"version": version, "ref": ref, "ref_reason": reason, "commit": commit, "root": str(root),
            "demos": chosen["demos"], "missing": chosen["missing"], "excluded": chosen["excluded"],
            "curated": chosen["curated"], "license_text": lic.read_text(encoding="utf-8") if lic.is_file() else "",
            "files": per_demo, "layout": layout(available_demos(files)), "repository": REPO,
            "from_cache": from_cache}


# ====================================================================================================== reading a demo


def _value_done(text: str) -> bool:
    """Whether a project.godot value is complete: quotes closed and brackets balanced."""
    depth, in_str, esc = 0, False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
    return not in_str and depth <= 0


def parse_godot_config(text: str) -> dict[str, dict[str, str]]:
    """project.godot (Godot's ConfigFile text) as {section: {key: raw value}}. Values that span lines (strings with
    newlines, dictionaries) are joined; keys before the first section are under ""."""
    out: dict[str, dict[str, str]] = {"": {}}
    section, key, buf = "", None, []
    for line in (text or "").splitlines():
        if key is not None:
            buf.append(line)
            if _value_done("\n".join(buf)):
                out[section][key] = "\n".join(buf)
                key, buf = None, []
            continue
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        m = re.match(r"^\[([^\]]+)\]$", s)
        if m:
            section = m.group(1)
            out.setdefault(section, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            if _value_done(v):
                out[section][k.strip()] = v.strip()
            else:
                key, buf = k.strip(), [v]
    return out


def _unquote(v: str) -> str:
    v = (v or "").strip()
    if len(v) >= 2 and v[0] == v[-1] == '"':
        v = v[1:-1]
        return re.sub(r'\\(["\\n t])', lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), v)
    return v


def _strings(v: str) -> list[str]:
    return [_unquote(m) for m in re.findall(r'"(?:[^"\\]|\\.)*"', v or "")]


def _objects(raw: str) -> list[str]:
    """The `Object(InputEvent…, …)` bodies in a serialised Input Map entry (brackets inside, e.g. `Vector2(0, 0)`,
    and strings are skipped over)."""
    out, i = [], 0
    while True:
        i = raw.find("Object(", i)
        if i < 0:
            return out
        j, depth, in_str, esc = i + len("Object("), 1, False, False
        while j < len(raw) and depth:
            ch = raw[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        out.append(raw[i + len("Object("):j - 1])
        i = j


def _describe_event(obj: str) -> str | None:
    """A plain-English name for one serialised input event: the key ('A', 'Left', 'Space', ','), the mouse button
    ('left mouse button'), or 'gamepad' for any joypad button or axis (joypad indices in older projects were
    renumbered between Godot 3 and 4, so they aren't spelled out). A Godot 3 key code left in a Godot 4 project
    (1 << 24 plus an offset, which no key press matches in Godot 4) is described as one ('Left (a Godot 3 key code
    that Godot 4 ignores)') rather than printed as a number. None for other events."""
    kind = obj.split(",", 1)[0].strip()

    def num(k):
        m = re.search(rf'"{k}":\s*(-?\d+)', obj)
        return int(m.group(1)) if m else 0
    if kind == "InputEventKey":
        code = num("physical_keycode") or num("keycode")
        if not code:
            return None
        if 33 <= code <= 126:                       # printable keys: their code is the (upper-case) character
            return chr(code)
        if code >= _GODOT3_SPECIAL:
            low = code - _GODOT3_SPECIAL
            name = _SPECIAL_KEYS.get(_GODOT4_SPECIAL + low) if low in _GODOT3_SAME_OFFSETS else None
            return f"{name} (a Godot 3 key code that Godot 4 ignores)" if name else \
                "a Godot 3 key code that Godot 4 ignores"
        return _SPECIAL_KEYS.get(code, f"key code {code}")
    if kind == "InputEventMouseButton":
        b = num("button_index")
        return _MOUSE_BUTTONS.get(b, f"mouse button {b}")
    if kind in ("InputEventJoypadButton", "InputEventJoypadMotion"):
        return "gamepad"
    return None


def read_project(text: str) -> dict:
    """What a demo's project.godot says: {"title", "description", "features", "godot_version", "godot_major",
    "config_version", "main_scene", "autoloads" ({name: res path}), "autoload_globals" (autoloads registered as
    global names: '*' in the file), "actions" ({action: [key names]})}.

    `godot_version` is the version in `config/features` ('4.7'; Godot 4 writes it, Godot 3 never does), else None.
    `godot_major` is its major version, else the one `config_version` belongs to (5: Godot 4; 4: Godot 3.1 to 3.x;
    3: Godot 3.0), else None: a project that says neither is of unknown version, never assumed to be Godot 4."""
    cfg = parse_godot_config(text)
    app = cfg.get("application", {})
    feats = _strings(app.get("config/features", ""))
    ver = next((f for f in feats if re.fullmatch(r"\d+\.\d+(\.\d+)?", f)), None)
    cv = _unquote(cfg.get("", {}).get("config_version", "")) or None
    major = ver.split(".")[0] if ver else _CONFIG_MAJOR.get(cv or "")
    autoloads = {k: _unquote(v).lstrip("*") for k, v in cfg.get("autoload", {}).items()}
    globals_ = [k for k, v in cfg.get("autoload", {}).items() if _unquote(v).startswith("*")]
    actions = {}
    for name, raw in cfg.get("input", {}).items():
        keys = []
        for obj in _objects(raw):
            k = _describe_event(obj)
            if k and k not in keys:
                keys.append(k)
        actions[name] = keys
    return {"title": _unquote(app.get("config/name", "")), "description": _unquote(app.get("config/description", "")),
            "features": feats, "godot_version": ver, "godot_major": major, "config_version": cv,
            "main_scene": _unquote(app.get("run/main_scene", "")), "autoloads": autoloads,
            "autoload_globals": globals_, "actions": actions}


_ATTR = re.compile(r'(\w+)=("(?:[^"\\]|\\.)*"|\w+\([^)]*\)|[^\s\]]+)')


def parse_tscn(text: str) -> dict:
    """A .tscn scene's structure: {"root_type", "nodes": [{name, type, parent, path, script, instance}],
    "ext": {id: {type, path}}}. `script` and `instance` are res:// paths; `path` is the node's path from the root
    ('.' for the root itself)."""
    ext: dict[str, dict] = {}
    nodes: list[dict] = []
    cur = None
    for line in (text or "").splitlines():
        if line.startswith("["):
            cur = None
            head = re.match(r"^\[(\w+)\s*(.*?)\]?\s*$", line)
            if not head:
                continue
            attrs = {k: _unquote(v) for k, v in _ATTR.findall(head.group(2))}
            if head.group(1) == "ext_resource":
                ext[attrs.get("id", "")] = {"type": attrs.get("type"), "path": attrs.get("path")}
            elif head.group(1) == "node":
                inst = re.match(r'ExtResource\(\s*"?([^")]+)"?\s*\)', attrs.get("instance", ""))
                cur = {"name": attrs.get("name", "?"), "type": attrs.get("type"), "parent": attrs.get("parent"),
                       "script": None, "instance": ext.get(inst.group(1), {}).get("path") if inst else None}
                nodes.append(cur)
            continue
        if cur is not None:
            m = re.match(r'^script\s*=\s*ExtResource\(\s*"?([^")]+)"?\s*\)', line)
            if m:
                cur["script"] = ext.get(m.group(1), {}).get("path")
    for n in nodes:
        p = n["parent"]
        n["path"] = "." if p is None else (n["name"] if p == "." else f"{p}/{n['name']}")
    root = next((n for n in nodes if n["parent"] is None), None)
    if root is None:
        root_type = None
    else:
        root_type = root["type"] or (f"instance of {root['instance']}" if root["instance"] else None)
    return {"root_type": root_type, "nodes": nodes, "ext": ext}


def _node_label(n: dict) -> str:
    if n.get("type"):
        return f"{n['name']} ({n['type']})"
    if n.get("instance"):
        return f"{n['name']} (instance of {n['instance'].replace('res://', '')})"
    return n["name"]


def scene_outline(scene: dict, max_nodes: int = MAX_OUTLINE_NODES) -> str:
    """A scene's node tree as indented lines, scripts shown after a dash ('Player (CharacterBody2D) - player.gd').
    After `max_nodes` nodes, one line says how many more there are."""
    lines = []
    for n in scene["nodes"][:max_nodes]:
        depth = 0 if n["path"] == "." else n["path"].count("/") + 1
        lab = _node_label(n) + (f" - {n['script'].replace('res://', '')}" if n.get("script") else "")
        lines.append("  " * depth + lab)
    more = len(scene["nodes"]) - max_nodes
    if more > 0:
        lines.append(f"… and {more} more node{'s' if more != 1 else ''}")
    return "\n".join(lines)


_HEADER_LINE = re.compile(r"^(extends\s|class_name\s|@tool\b|@icon\s*\(|@static_unload\b|@abstract\s*$)")
_COMMENT_PREFIX = re.compile(r"^#+ ?")
_NOTICE = re.compile(r"copyright|spdx-license-identifier|licensed under|\(c\)|\b(?:written|authored|created) by\b|"
                     r"^author\b|<[^<>@\s]+@[^<>\s]+>", re.I)


def _real_text(text: str) -> bool:
    """Words worth quoting: three or more words and 15 or more letters, not just a link, not a SHOUTED header."""
    t = re.sub(r"https?://\S+", "", text or "")
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*", t)
    if len(words) < 3 or sum(len(w) for w in words) < 15:
        return False
    return not (t.upper() == t and len(words) <= 4)


_CONTINUES = re.compile(r"\b(?:a|an|the|and|or|of|to|in|on|at|for|with|from|by|using|that|is|are|as|its|their)$", re.I)


def _join_comment_lines(lines: list[str]) -> str:
    """A comment paragraph's lines as one text. Lines that read as a list (every line but the last ends without
    punctuation and not on a word like 'the' or 'and', and every line after the first starts with a capital:
    "## Set up different Split Screens / ## Provide Input configuration") are joined with '; '; wrapped prose
    with spaces."""
    if len(lines) > 1 and all(ln and not re.search(r"[.!?:;,)\]\-]$", ln) and not _CONTINUES.search(ln)
                              for ln in lines[:-1]) and all(re.match(r"[A-Z]", ln) for ln in lines):
        return "; ".join(lines)
    return " ".join(lines)


def leading_comment(code: str) -> dict | None:
    """The comment that describes a script, if it has one: {"text" (plain, Godot's [b]…[/b] markup cleaned),
    "span" (verbatim from the file, comment marks taken off), "doc" (True for a ## doc comment), "line"}.

    It is a comment block at the top of the file, before any member (only blank lines, `extends`, `class_name` and
    script annotations such as `@tool` may come before it), that isn't directly followed by a member (that comment
    documents the member, e.g. a `## Speed in pixels per second.` above `var speed`). A `##` block is preferred over
    a `#` block; only its first paragraph is used; licence notices and shouted section headers don't count. None
    when there is no such text."""
    lines = (code or "").splitlines()
    blocks, cur, start = [], [], 0
    for i, raw in enumerate(lines + [""]):
        s = raw.rstrip()
        if s.startswith("#") and i < len(lines):
            if not cur:
                start = i
            cur.append(s)
            continue
        if cur:
            if not s.strip() or _HEADER_LINE.match(s) or i == len(lines):
                blocks.append((start, cur))
            cur = []
        if not s.strip() or _HEADER_LINE.match(s):
            continue
        break                                       # the first member: the header region is over
    found = []
    for start, block in blocks:
        para, first = [], None
        for j, ln in enumerate(block):
            body = _COMMENT_PREFIX.sub("", ln).rstrip()
            if body.startswith("!") or re.match(r"^(region|endregion)\b", body):
                continue
            if not body.strip():
                if para:
                    break
                continue
            if _NOTICE.search(body):
                if para:
                    break
                continue
            if first is None:
                first = start + j + 1
            para.append(body)
        if not para:
            continue
        doc = all(ln.startswith("##") for ln in block)
        text = _join_comment_lines([p.strip() for p in para])
        text = clean_bbcode(text) if doc else re.sub(r"\s+", " ", text).strip()
        if _real_text(text):
            raw_span = "\n".join(p.strip() for p in para)
            found.append({"text": text, "span": raw_span if len(raw_span) <= MAX_SPAN_CHARS else para[0].strip(),
                          "doc": doc, "line": first})
    if not found:
        return None
    return next((f for f in found if f["doc"]), found[0])


def notice_lines(code: str) -> list[str]:
    """Copyright / licence lines in a script's opening comment ('Copyright (c) 2023 …', 'SPDX-License-Identifier:
    MIT')."""
    out = []
    for ln in (code or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if not s.startswith("#"):
            if _HEADER_LINE.match(s):
                continue
            break
        body = _COMMENT_PREFIX.sub("", s).strip()
        if _NOTICE.search(body):
            out.append(body)
    return out


def _strip_comments(code: str) -> str:
    """`code` with its # comments removed (string literals kept, so action names in them can still be read)."""
    out = []
    for line in code.splitlines():
        quote, esc = None, False
        for i, ch in enumerate(line):
            if quote:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch == "#":
                line = line[:i]
                break
        out.append(line)
    return "\n".join(out)


_ACTION_CALL = re.compile(r"\b(?:is_action(?:_just)?(?:_pressed|_released)?|is_action|get_action_(?:raw_)?strength|"
                          r"get_axis|get_vector|action_press|action_release)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")


def script_info(code: str) -> dict:
    """What a script declares: {"base" (its `extends`, 'RefCounted' when it has none), "class_name", "functions",
    "signals", "actions" (Input Map action names it reads, in order), "comment" (`leading_comment`), "notices"}."""
    base = cname = None
    for ln in (code or "").splitlines():
        m = re.match(r"^class_name\s+(\w+)(?:\s+extends\s+(.+?))?\s*(?:#.*)?$", ln)
        if m:
            cname = cname or m.group(1)
            base = base or (m.group(2) and m.group(2).strip())
            continue
        m = re.match(r"^extends\s+(.+?)\s*(?:#.*)?$", ln)
        if m and base is None:
            base = m.group(1).strip()
    funcs = re.findall(r"^(?:static\s+)?func\s+(\w+)", code or "", re.M)
    signals = re.findall(r"^signal\s+(\w+)", code or "", re.M)
    actions = []
    for args in _ACTION_CALL.findall(_strip_comments(code or "")):
        for name in re.findall(r'&?"([A-Za-z_][\w.]*)"', args):
            if name not in actions:
                actions.append(name)
    return {"base": base or "RefCounted", "class_name": cname, "functions": funcs, "signals": signals,
            "actions": actions, "comment": leading_comment(code), "notices": notice_lines(code)}


def _ignored_dirs(d: Path) -> set[str]:
    """Folders (relative to the demo) that Godot skips: ones holding a .gdignore."""
    return {p.parent.relative_to(d).as_posix() for p in d.rglob(".gdignore")}


def _ignore_reason(rel: str, gdignore: set[str]) -> str | None:
    """Why Godot skips the file at `rel` (relative to the demo), or None when it doesn't."""
    parts = rel.split("/")
    if any(p.startswith(".") for p in parts):
        return "in a hidden folder, which Godot ignores"
    if "." in gdignore:
        return "the demo folder has a .gdignore, which makes Godot ignore it"
    for i in range(1, len(parts)):
        if "/".join(parts[:i]) in gdignore:
            return "in a folder with a .gdignore, which Godot ignores"
    return None


def _readme_sections(text: str) -> list[dict]:
    """A README split at its Markdown headings: [{"section", "text"}] (the part before the first heading is
    "Introduction" when it has text)."""
    out, title, buf = [], "Introduction", []
    for ln in (text or "").splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", ln)
        if m:
            if "\n".join(buf).strip():
                out.append({"section": title, "text": "\n".join(buf).strip()})
            title, buf = m.group(1), []
        else:
            buf.append(ln)
    if "\n".join(buf).strip():
        out.append({"section": title, "text": "\n".join(buf).strip()})
    return out


_EMPHASIS = re.compile(r"(?<![\w\\])(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1(?!\w)")


def _md_plain(s: str) -> str:
    """Markdown inline text as plain text: images dropped, links and `code` reduced to their text, *emphasis* and
    __strong__ marks taken off. Code spans are set aside first and emphasis only counts at word edges, so
    `move_and_slide()` and snake_case names keep their underscores."""
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    codes: list[str] = []

    def keep(m):
        codes.append(m.group(2))
        return f"\x00{len(codes) - 1}\x00"
    s = re.sub(r"(`+)(.+?)\1", keep, s)
    for _ in range(3):                              # nested marks: **bold _and italic_**
        new = _EMPHASIS.sub(r"\2", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)
    return re.sub(r"\s+", " ", s).strip()


_LIST_ITEM = re.compile(r"^([-*+]|\d+\.)\s+")
_NOT_PROSE = re.compile(r"^(#|!\[|>|\||<|```|~~~|-{3,}\s*$|_{3,}\s*$|\*{3,}\s*$)")
_LABEL = re.compile(r"^\w[\w ]{0,20}:\s")
# Paragraphs that aren't a description: "Check out this demo on the asset library: https://…", a link left alone
# after a colon, and advice that starts with "If you…".
_BOILERPLATE = re.compile(r"^(?:check out\b|see also\b|if you\b)|:\s*<?https?://\S+>?\s*$", re.I)
MAX_LIST_ITEM_CHARS = 80     # a sentence ending in ':' takes the list after it only when every item is this short


def _md_blocks(readme: str) -> list[tuple[str, list[str], str]]:
    """A README as blocks: [(kind, lines, section)], kind "heading", "para" or "list" (one entry per item, its
    continuation lines joined to it with newlines), section the heading above it ("" before the first)."""
    blocks: list[list] = []
    cur, section = None, ""
    for ln in (readme or "").splitlines():
        st = ln.strip()
        if not st:
            cur = None
            continue
        if st.startswith("#"):
            section = re.sub(r"^#+\s*|\s*#*$", "", st)
            blocks.append(["heading", [st], section])
            cur = None
        elif _LIST_ITEM.match(st):
            if cur is None or cur[0] != "list":
                cur = ["list", [], section]
                blocks.append(cur)
            cur[1].append(st)
        elif cur is not None and cur[0] == "list":
            cur[1][-1] += "\n" + st
        elif cur is None:
            cur = ["para", [st], section]
            blocks.append(cur)
        else:
            cur[1].append(st)
    return [(k, lines, sec) for k, lines, sec in blocks]


def readme_sentence(readme: str) -> tuple[str, str]:
    """(plain text, verbatim span) of a README's first sentence: the first paragraph that is prose (not a heading,
    image, list, quote, table, rule, 'Language: GDScript' / '**Note:** …' style label, "Check out this demo on the
    asset library: https://…" or "If you…" advice) in the introduction (under the title, before the next '##'
    heading), its first sentence.

    A first sentence that ends in ':' introduces a list: when it is the paragraph's only sentence and the list right
    after it has short items ('…supported by Godot:' then '- ConfigFile', '- JSON'), the items are added to it
    ('…supported by Godot: ConfigFile, JSON.', and the span runs to the last item); otherwise that paragraph is
    passed over, so a fact never ends on a dangling colon. ('', '') when there is no such sentence."""
    blocks = _md_blocks(readme)
    titled = False
    for i, (kind, lines, _sec) in enumerate(blocks):
        if kind == "heading":
            if titled and lines[0].startswith("##"):
                break                               # only the introduction (under the title) describes the demo
            titled = True
            continue
        if kind != "para":
            continue
        first = lines[0]
        if _NOT_PROSE.match(first) or _LABEL.match(first) or _LABEL.match(_md_plain(first)) \
                or _BOILERPLATE.search(_md_plain(" ".join(lines))):
            continue
        raw = " ".join(lines)
        sents = _sentences(raw)
        if not sents:
            continue
        span = sents[0]
        plain = _md_plain(span)
        if plain.endswith(":"):
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            if len(sents) != 1 or not nxt or nxt[0] != "list":
                continue
            items = [_md_plain(_LIST_ITEM.sub("", it)) for it in nxt[1]]
            if not items or any("\n" in it for it in nxt[1]) or \
                    any(not it or len(it) > MAX_LIST_ITEM_CHARS for it in items):
                continue
            plain = f"{plain} {', '.join(x.rstrip('.;,') for x in items)}."
            span = raw + "\n" + "\n".join(nxt[1])
        if _real_text(plain):
            return plain, span
    return "", ""


_CREDIT_STRONG = re.compile(r"copyright|&copy;|©|\bCC[- ]?(?:BY|0)\b|creative commons|public domain|\blicen[cs]", re.I)
_CREDIT_BY_LINK = re.compile(r"\bby\s+[*_\"'“]*\[")                            # "… by [nyoz](https://…)"
_CREDIT_BY_NAME = re.compile(r"\bby\s+[*_\"'“]*(?!Godot\b|GDScript\b|C#)[A-Z0-9@]")   # "… by Hubert Lamontagne"
_CREDIT_BY_ANY = re.compile(r"\bby\s+[*_\"'“\[]*(?!(?:a|an|the|this|that|its|their|default|Godot|GDScript)\b)"
                            r"(?!C#)(?![a-z]+ing\b)[\w@]")
_CREDIT_SECTION = re.compile(r"credit|licen[cs]|attribution|thank|music|sound|audio|\bart\b|asset|font|model|"
                             r"texture|image", re.I)
MAX_SHORT_CREDIT = 160       # a "… by Name" block this short counts as a credit even outside a credits section
MAX_SHORT_BY = 100           # … and a "… by someone" block (lowercase user names: "Day by pawsound") this short


def readme_credits(readme: str) -> list[str]:
    """The README's paragraphs and list items that credit someone for something ('*Pompy* by Hubert Lamontagne',
    'Copyright © 2012 HorrorPen, CC-BY 3.0'), as plain text. A credit links somewhere and either names a licence
    or copyright ("copyright", "©", "CC0"/"CC-BY", "licensed", "public domain"), or says "by" followed by a link,
    a name ('by Hubert Lamontagne', 'by pawsound'; not 'by Godot', 'by the', 'by default' or 'by using') in a short
    block or under a credits-like heading (Credits, License, Music, Sounds, Assets, Fonts …). 'Affected by moving
    platforms', 'performed by following' and 'frame-by-frame' are not credits."""
    out = []
    for kind, lines, section in _md_blocks(readme):
        if kind == "heading":
            continue
        for b in (lines if kind == "list" else [" ".join(lines)]):
            b = re.sub(r"\s*\n\s*", " ", _LIST_ITEM.sub("", b))
            if b.startswith("!") or not re.search(r"\]\(|https?://", b):
                continue
            plain = html.unescape(_md_plain(b))
            credit_section = bool(_CREDIT_SECTION.search(section))
            if not (_CREDIT_STRONG.search(plain) or _CREDIT_BY_LINK.search(b) or
                    (_CREDIT_BY_NAME.search(plain) and (len(plain) <= MAX_SHORT_CREDIT or credit_section)) or
                    (_CREDIT_BY_ANY.search(plain) and (len(plain) <= MAX_SHORT_BY or credit_section))):
                continue
            if plain not in out:
                out.append(plain)
    return out


def read_demo(path, root=None) -> dict:
    """One demo folder, read: {"name", "path" (relative to `root`, e.g. '2d/platformer'), "dir", "title",
    "description", "godot_version" (project.godot config/features, e.g. '4.7'), "godot_major" ('4', '3' or None:
    see `read_project`), "config_version", "features", "main_scene", "autoloads", "autoload_globals", "actions",
    "readme", "readme_sentence", "scripts", "scenes", "shaders", "licenses", "credits"}.

    - scripts: [{"path" (relative to the demo), "code", "base", "class_name", "lines", "godot" (the project's major
      version: '4' for Godot 4 demos, '3' for a Godot 3 project, None when project.godot doesn't say), "comment",
      "functions", "signals", "actions", "notices", "uses" (the scene nodes it is attached to, and autoloads),
      "autoloads_used", "ignored" (why Godot skips it, or None), "invalid_utf8" (True when the file isn't valid
      UTF-8: Godot refuses such a script, and `code` shows the bad bytes as U+FFFD)}]
    - scenes: [{"path", "root_type", "nodes" (name/type/parent/script), "outline"}]
    - shaders: [{"path", "code", "shader_type", "lines"}]
    - licenses: licence files in the demo folder ({"path", "text", "scope": 'demo' for one at the demo's root,
      'assets' for one in a subfolder}); credits: README lines that credit someone ('… by Hubert Lamontagne')."""
    d = Path(path)
    rel = d.relative_to(Path(root)).as_posix() if root is not None else d.name
    proj_file = d / "project.godot"
    proj = read_project(proj_file.read_text(encoding="utf-8", errors="replace")) if proj_file.is_file() else \
        read_project("")
    readme_file = d / "README.md"
    readme = readme_file.read_text(encoding="utf-8", errors="replace") if readme_file.is_file() else ""
    gdignore = _ignored_dirs(d)
    major = proj["godot_major"]
    scenes = []
    for p in sorted(d.rglob("*.tscn")):
        r = p.relative_to(d).as_posix()
        if _ignore_reason(r, gdignore) or r.startswith(".godot/"):
            continue
        sc = parse_tscn(p.read_text(encoding="utf-8", errors="replace"))
        scenes.append({"path": r, "root_type": sc["root_type"], "nodes": sc["nodes"], "outline": scene_outline(sc)})
    uses: dict[str, list[dict]] = {}
    for sc in scenes:
        by_path = {n["path"]: n for n in sc["nodes"]}
        for n in sc["nodes"]:
            if not n.get("script"):
                continue
            kids = [k for k in sc["nodes"] if k["parent"] == n["path"]]
            parent = None if n["parent"] is None else by_path.get(n["parent"], {"name": n["parent"].rsplit("/", 1)[-1]})
            uses.setdefault(n["script"], []).append({
                "scene": sc["path"], "node": n["name"], "type": n["type"], "instance": n["instance"],
                "parent": parent["name"] if parent else None, "children": [_node_label(k) for k in kids]})
    for name, res in proj["autoloads"].items():
        uses.setdefault(res, []).append({"autoload": name})
    scripts = []
    names = list(proj["autoloads"])
    for p in sorted(d.rglob("*.gd")):
        r = p.relative_to(d).as_posix()
        if r.startswith(".godot/"):
            continue
        data = p.read_bytes()
        try:
            data.decode("utf-8")
            bad_utf8 = False
        except UnicodeDecodeError:
            bad_utf8 = True
        code = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")   # as read_text
        info = script_info(code)
        scripts.append({"path": r, "code": code, "base": info["base"], "class_name": info["class_name"],
                        "lines": len(code.splitlines()), "godot": major, "comment": info["comment"],
                        "functions": info["functions"], "signals": info["signals"], "actions": info["actions"],
                        "notices": info["notices"], "uses": uses.get(f"res://{r}", []),
                        "autoloads_used": [a for a in names if proj["autoloads"][a] != f"res://{r}" and
                                           re.search(rf"(?<![\w.$%]){re.escape(a)}\b", gd._code_only(code))],
                        "ignored": _ignore_reason(r, gdignore), "invalid_utf8": bad_utf8})
    shaders = []
    for p in sorted(list(d.rglob("*.gdshader")) + list(d.rglob("*.gdshaderinc"))):
        r = p.relative_to(d).as_posix()
        if _ignore_reason(r, gdignore) or r.startswith(".godot/"):
            continue
        code = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^\s*shader_type\s+(\w+)\s*;", code, re.M)
        shaders.append({"path": r, "code": code, "shader_type": m.group(1) if m else None,
                        "lines": len(code.splitlines())})
    licenses = []
    for p in sorted(d.rglob("LICENSE*")):
        r = p.relative_to(d).as_posix()
        if p.is_file() and not r.startswith(".godot/"):
            licenses.append({"path": r, "text": p.read_text(encoding="utf-8", errors="replace").strip(),
                             "scope": "demo" if "/" not in r else "assets"})
    credits = readme_credits(readme)
    plain, span = readme_sentence(readme)
    return {"name": d.name, "path": rel, "dir": str(d), "title": proj["title"] or d.name,
            "description": proj["description"], "godot_version": proj["godot_version"],
            "godot_major": proj["godot_major"], "config_version": proj["config_version"], "features": proj["features"],
            "main_scene": proj["main_scene"], "autoloads": proj["autoloads"],
            "autoload_globals": proj["autoload_globals"], "actions": proj["actions"],
            "readme": readme, "readme_sentence": {"text": plain, "span": span} if plain else None,
            "scripts": scripts, "scenes": scenes, "shaders": shaders, "licenses": licenses, "credits": credits}


# ====================================================================================================== verifying


class _DemoProject:
    """A temporary copy of one demo project (deleted afterwards), with every folder Godot keeps user data, settings
    and caches in pointed inside it (`godot._redirected_env`: the XDG folders and HOME, which also covers a Mac's
    ~/Library, or APPDATA and LOCALAPPDATA on Windows), so the user:// files a demo's autoloads write stay in the
    copy. Shaped like godot._Project so godot._run can run Godot in it."""

    def __init__(self, demo_dir: Path):
        self.root = Path(tempfile.mkdtemp(prefix="periscope-demo-"))
        self.dir = self.root / "project"
        shutil.copytree(demo_dir, self.dir, ignore=shutil.ignore_patterns(".godot", MARKER))

    def env(self) -> dict:
        return gd._redirected_env(self.root)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        shutil.rmtree(self.root, ignore_errors=True)


_PRELOAD_MISSING = re.compile(r'(?:Preload file|Could not preload resource file|Resource file not found:?)\s*'
                              r'"?(res://[^"\s]+)"?')
_CONSEQUENCE = re.compile(r"Cannot infer the type|doesn't have a set type")
_UNKNOWN_NAME = re.compile(r'Identifier not found: (\w+)|Identifier "(\w+)" not declared in the current scope')
# A script whose base class (or another script it depends on) names an autoload fails --check-only with this, though
# nothing is wrong with it; the re-check with the autoloads registered settles it.
_DEPENDENCY = re.compile(r"Failed to compile depended scripts|Could not resolve (?:super )?class inheritance")


def missing_assets(project_dir, rel: str, upstream: list[str] | None = None, _seen: set | None = None) -> list[str]:
    """The asset files (ASSET_EXTS) that the scene or resource at `rel` needs, directly or through the scenes and
    resources it uses, that aren't in `project_dir` (and, when `upstream` is given, that the demo has upstream)."""
    seen = _seen if _seen is not None else set()
    if rel in seen:
        return []
    seen.add(rel)
    p = Path(project_dir) / rel
    if not p.is_file() or p.suffix not in (".tscn", ".tres"):
        return []
    have = set(upstream) if upstream is not None else None
    out = []
    text = p.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r'^\[ext_resource\b[^\n]*?\bpath="res://([^"]+)"', text, re.M):
        dep = m.group(1)
        if Path(dep).suffix.lower() in ASSET_EXTS:
            if not (Path(project_dir) / dep).exists() and (have is None or dep in have) and dep not in out:
                out.append(dep)
        else:
            out += [d for d in missing_assets(project_dir, dep, upstream, seen) if d not in out]
    return out


def classify_errors(errors: list[dict], upstream: list[str] | None = None,
                    project_dir=None) -> tuple[list[dict], list[dict]]:
    """(code errors, asset errors). An asset error is Godot not finding a file this module deliberately doesn't
    download (an image, sound, font or model: ASSET_EXTS) that the demo has upstream (`upstream`: every file of the
    demo in the repository, relative to it; when it isn't known, the extension alone decides), or failing to preload
    a scene or resource because of such a file (`missing_assets`, which needs `project_dir`). A type-inference
    error on the same line as an asset error is its consequence and goes with it (`"consequence": true`)."""
    have = set(upstream) if upstream is not None else None
    code, assets = [], []
    for e in errors:
        m = _PRELOAD_MISSING.search(e.get("message") or "")
        if m:
            rel = m.group(1)[len("res://"):]
            if Path(rel).suffix.lower() in ASSET_EXTS and (have is None or rel in have):
                assets.append({**e, "kind": "asset", "asset": rel})
                continue
            needs = missing_assets(project_dir, rel, upstream) if project_dir is not None else []
            if needs:
                assets.append({**e, "kind": "asset", "asset": rel, "needs": needs})
                continue
        code.append(e)
    lines = {a.get("line") for a in assets if a.get("line") is not None}
    for e in list(code):
        if e.get("line") in lines and _CONSEQUENCE.search(e.get("message") or ""):
            code.remove(e)
            assets.append({**e, "kind": "asset", "consequence": True})
    return code, assets


def godot3_hints(code: str) -> list[dict]:
    """`godot.godot3_idioms`, without the hits that are only node names in node paths (`$Camera`, `%Camera`):
    those name a node, not Godot 3's Camera class."""
    lines = gd._code_only(code or "").split("\n")
    out = []
    for h in gd.godot3_idioms(code):
        found = h.get("found") or ""
        if found in gd.GODOT3_RENAMES and 0 < h["line"] <= len(lines):
            rest = re.sub(r"[$%][\w/]+", "", lines[h["line"] - 1])
            if not re.search(rf"\b{re.escape(found)}\b", rest):
                continue
        out.append(h)
    return out


# Loads each script with the project's autoloads registered (--check-only doesn't register them). load() returns a
# script even when it has errors: Godot prints them, and they are read from the output. Like godot.check_many's
# loader, it never calls a method on a loaded script (GDScript sends `s.can_instantiate()` to the script's own
# function of that name: a non-static one is a script error that stops the loader with Godot left running, a static
# one returning false would make a correct script look unloadable), so `s is Script` and the errors decide. An
# @abstract class (GDScript 4.5+) loads like any other.
_LOADER_FILE = "_periscope_loader.gd"
_LOADER = """extends SceneTree
# Periscope: load each script with the project's autoloads registered (--check-only doesn't register them).
func _initialize() -> void:
\tfor path in %s:
\t\tprint("PERISCOPE_START " + path)
\t\tvar s = load(path)
\t\tvar usable: bool = s != null and s is Script
\t\tprint("PERISCOPE_CHECKED %%s %%d" %% [path, 1 if usable else 0])
\tquit(0)
"""


def _clean(errs: list[dict]) -> list[dict]:
    out = []
    for e in gd._dedupe(errs):
        r = {k: e.get(k) for k in ("line", "message", "kind") if e.get(k) is not None}
        if e.get("count"):
            r["count"] = e["count"]
        h = gd._hint(r.get("message", ""))
        if h:
            r["hint"] = h
        out.append(r)
    return out


def verify_demo(demo: dict, godot: str | None = None, timeout: float = CHECK_TIMEOUT,
                import_timeout: float = IMPORT_TIMEOUT, upstream: list[str] | None = None) -> dict:
    """Check every script of a demo (a `read_demo` result) with Godot, inside a temporary copy of its own project.

    Runs `godot --headless --path <copy> --import` once (it builds the project's class_name and uid caches, so a
    script that uses another script's class_name, or preloads a scene by path, is checked as the editor would), then
    `godot --headless --path <copy> --check-only --script res://<script>` for each script.

    `--check-only` doesn't register the project's autoloads, so a script that names one (`global.goto_scene(…)`)
    fails there with "Identifier not found: global", and a script extending such a script fails with "Failed to
    compile depended scripts". Scripts whose only errors are these are checked again by loading them from a small
    SceneTree script, which runs with the autoloads registered (that run also starts the autoloads themselves);
    their verdict says `"checked_with": "scene tree load"`. An @abstract class passes that check when Godot loads it
    without errors (it can never be instantiated, however correct).

    A script counts as `ok` only when Godot printed no error for it and exited cleanly: a script Godot refuses
    without an error tied to its res:// path (invalid UTF-8, for one) is an error, with Godot's message when it named
    the script in it, else "Godot couldn't load this script but printed no error for it (exit code N)". Output cut
    off for being endless is an error too.

    A check that didn't finish gives no verdict: the script is `error` here (with a "timeout" or "note" error) and
    its result has `"unfinished"`, saying why (`--check-only` timed out, the re-check with the autoloads didn't
    report back, or the import step timed out so other scripts' class_name types may not have been known);
    `import_demos` stores such scripts as unchecked and checks them again on the next run.

    Returns {"version", "import": {"ok", "seconds", "timed_out", "exit_code"}, "scripts": {path: {"status": "ok" |
    "error" | "ignored", "ok", "errors", "asset_errors", "godot3", "seconds", "checked_with"?, "unfinished"?}}}.
    `upstream` is the demo's file list in the repository, for telling asset errors from code errors
    (`classify_errors`)."""
    binary = gd._godot(godot)
    version = gd._probe(binary) or "unknown"
    out = {"version": version, "scripts": {}, "import": None}
    todo = [s for s in demo["scripts"] if not s.get("ignored")]
    for s in demo["scripts"]:
        if s.get("ignored"):
            out["scripts"][s["path"]] = {"status": "ignored", "ok": None, "errors": [], "asset_errors": [],
                                         "godot3": godot3_hints(s["code"]), "reason": s["ignored"]}
    if not todo:
        return out
    globals_ = set(demo["autoload_globals"] if "autoload_globals" in demo else demo.get("autoloads") or [])
    with _DemoProject(Path(demo["dir"])) as proj:
        imp = gd._run([binary, "--headless", "--path", str(proj.dir), "--import"], proj, import_timeout)
        imported = (proj.dir / ".godot").is_dir() and not imp["timed_out"]
        out["import"] = {"ok": imported, "seconds": imp["seconds"], "timed_out": imp["timed_out"],
                         "exit_code": imp["code"]}
        again = []
        for s in todo:
            res_path = f"res://{s['path']}"
            run = gd._run([binary, "--headless", "--path", str(proj.dir), "--check-only", "--script", res_path],
                          proj, timeout)
            code_errs, asset_errs = classify_errors(_script_errors(run["output"], res_path), upstream, proj.dir)
            unfinished = None
            if run["timed_out"]:
                unfinished = f"Godot didn't finish checking it within {timeout:g} s"
                code_errs.append({"line": None, "kind": "timeout",
                                  "message": f"Godot didn't finish checking this script within {timeout:g} s"})
            elif run["cut"]:
                code_errs.append({"line": None, "kind": "output", "message": f"{run['cut']} while checking this "
                                                                             f"script"})
            elif run["code"] != 0 and not code_errs and not asset_errs:
                code_errs.append(_silent_refusal(s, run["code"]))
            names = [next(g for g in _UNKNOWN_NAME.search(e["message"]).groups() if g) if
                     _UNKNOWN_NAME.search(e.get("message") or "") else None for e in code_errs]
            if code_errs and globals_ and all(n in globals_ or _DEPENDENCY.search(e.get("message") or "")
                                              for n, e in zip(names, code_errs)):
                again.append(s)
            out["scripts"][s["path"]] = {"status": "error" if code_errs else "ok", "ok": not code_errs,
                                         "errors": code_errs, "asset_errors": asset_errs,
                                         "godot3": godot3_hints(s["code"]), "seconds": run["seconds"]}
            if unfinished:
                out["scripts"][s["path"]]["unfinished"] = unfinished
        if again:
            _recheck_with_autoloads(binary, proj, again, out["scripts"], upstream, timeout)
        if not imported:
            for v in out["scripts"].values():
                if v.get("errors"):
                    v["errors"].append({"line": None, "kind": "note",
                                        "message": "The project's import step failed or timed out, so class_name "
                                                   "types from other scripts may not have been known."})
                    if imp["timed_out"] and v.get("status") == "error":
                        v.setdefault("unfinished", f"the project's import step timed out after {import_timeout:g} s, "
                                                   f"so class_name types from other scripts may not have been known")
    return out


def _recheck_with_autoloads(binary: str, proj, again: list[dict], verdicts: dict, upstream, timeout: float):
    """Check `again` (scripts whose only --check-only errors were the project's autoloads) by loading them from
    `_LOADER`, which runs with the autoloads registered, and update their entries in `verdicts`.

    As in godot.check_many, a run is stopped when `timeout` seconds pass with no script started or finished, or at
    once when the loader itself hits a script error; the script it was on is settled alone (its re-check didn't
    finish, or it fails with the loader's error) and the scripts after it are loaded in another run."""
    pending = [f"res://{s['path']}" for s in again]
    entry = {f"res://{s['path']}": verdicts[s["path"]] for s in again}
    while pending:
        (proj.dir / _LOADER_FILE).write_text(_LOADER % json.dumps(pending), encoding="utf-8")
        watch, markers = gd._batch_watch(_LOADER_FILE)
        run = gd._run([binary, "--headless", "--path", str(proj.dir), "--script", f"res://{_LOADER_FILE}"],
                      proj, timeout + 5 * len(pending), watch=watch, watch_for=markers, stall=timeout)
        output = run["output"]
        started = re.findall(r"^PERISCOPE_START (\S+)[ \t]*$", output, re.M)
        checked = dict(re.findall(r"^PERISCOPE_CHECKED (\S+) ([01])[ \t]*$", output, re.M))
        done = set()
        for path in pending:
            if path not in checked:
                continue
            code_errs, asset_errs = classify_errors(_script_errors(output, path), upstream, proj.dir)
            if checked[path] != "1" and not code_errs:
                code_errs = [{"line": None, "kind": "load", "message": "Godot couldn't load the script."}]
            entry[path].update({"status": "error" if code_errs else "ok", "ok": not code_errs, "errors": code_errs,
                                "asset_errors": asset_errs, "checked_with": "scene tree load"})
            entry[path].pop("unfinished", None)
            done.add(path)
        stuck = [p for p in started if p in pending and p not in checked]
        if stuck and run.get("stopped"):
            # The loader itself failed on this script: its error is this script's.
            path = stuck[0]
            v = entry[path]
            code_errs, asset_errs = classify_errors(_script_errors(output, path), upstream, proj.dir)
            why = [e["message"] for e in gd.parse_errors(output) if e.get("file") == f"res://{_LOADER_FILE}"]
            code_errs.append({"line": None, "kind": "load",
                              "message": "Godot hit an error in Periscope's loader while loading this script"
                                         + (f" ({why[-1]})" if why else "")})
            v.update({"status": "error", "ok": False, "errors": code_errs, "asset_errors": asset_errs,
                      "checked_with": "scene tree load"})
            v.pop("unfinished", None)
            done.add(path)
        # The script a run stalled, timed out, flooded or crashed on (or, when nothing at all was settled, every one
        # left, so this never loops) didn't finish: kept as an error with a note, to be checked again by the next
        # import. The scripts after it go round again.
        give_up = [stuck[0]] if stuck and not run.get("stopped") else [] if done else list(pending)
        if give_up:
            why = ("the re-check with the project's autoloads registered didn't finish"
                   + (" (timed out)" if run["timed_out"] else f" ({run['cut']})" if run["cut"] else
                      f" (Godot stopped, exit code {run['code']})" if stuck else ""))
            for path in give_up:
                v = entry[path]
                v["errors"].append({"line": None, "kind": "note", "message": why[0].upper() + why[1:] + "."})
                v["unfinished"] = why
                done.add(path)
        pending = [p for p in pending if p not in done]


def _script_errors(output: str, res_path: str) -> list[dict]:
    """The errors in Godot's output that belong to the script at `res_path`: those located in it, else (when there
    are none) those whose message names it but that Godot located in its own C++ code ("Script 'res://x.gd'
    contains invalid unicode (UTF-8), so it was not loaded"), counted as load errors."""
    errs = gd.parse_errors(output)
    mine = gd._errors_for(errs, res_path)
    if not mine:
        named = re.compile(rf"['\"]{re.escape(res_path)}['\"]")
        mine = [{**e, "file": res_path, "kind": "load"} for e in errs
                if not (e.get("file") or "").startswith("res://") and named.search(e.get("message") or "")]
    return _clean(mine)


def _silent_refusal(script: dict, exit_code) -> dict:
    """The error for a script Godot refused without printing an error tied to it."""
    msg = f"Godot couldn't load this script but printed no error for it (exit code {exit_code})"
    if script.get("invalid_utf8"):
        msg += "; the file isn't valid UTF-8, which Godot refuses"
    return {"line": None, "kind": "load", "message": msg + "."}


# ====================================================================================================== pack records


def _sha(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def sample_id(repo_path: str, code: str) -> str:
    """The id of a demo sample: its repository path and content, hashed (so a rerun finds it again)."""
    return "demo-" + hashlib.sha1(f"{repo_path}\0{code}".encode("utf-8")).hexdigest()[:12]


def _url(ref: str, commit: str | None, path: str) -> str:
    return BLOB.format(ref=commit or ref, path=path)


def _fence(code: str) -> str:
    return "```gdscript\n" + code.strip("\n") + "\n```"


def _cut(text: str, limit: int) -> tuple[str, bool]:
    """`text` cut at the last sentence end within `limit` characters (or the last word), and whether it was cut."""
    if len(text) <= limit:
        return text, False
    out = ""
    for s in _sentences(text):
        if len(out) + len(s) + 1 > limit:
            break
        out = f"{out} {s}".strip()
    if not out:
        out = text[:limit].rsplit(" ", 1)[0] + " …"
    return out, True


def request_for(demo: dict, script: dict, project_actions: dict | None = None) -> str:
    """The user's request a script answers, written by rule from what the demo says about it: its file and base
    class, its comment (else the demo README's first sentence), the scene nodes it is attached to with their
    children, and the Input Map actions it reads with their keys. Ends like the Godot task prompts: 'Reply with the
    complete script in one gdscript code block.'"""
    acts = project_actions if project_actions is not None else demo.get("actions") or {}
    where = f"for Godot's official \"{demo['title']}\" demo ({demo['path']})"
    major = script.get("godot") or demo.get("godot_major") or "4"
    if re.fullmatch(r"[A-Za-z_]\w*", script["base"]):
        lines = [f"Write a Godot {major} {script['base']} script, res://{script['path']}, {where}."]
        if script.get("class_name"):
            lines.append(f"It declares class_name {script['class_name']}.")
    else:
        lines = [f"Write a Godot {major} GDScript file, res://{script['path']}, {where}.",
                 f"It extends {script['base']}" + (f" and declares class_name {script['class_name']}"
                                                   if script.get("class_name") else "") + "."]
    if script.get("comment"):
        lines.append(f"What it does: {_cut(script['comment']['text'], MAX_COMMENT_CHARS)[0]}")
    elif demo.get("readme_sentence"):
        lines.append(f"About the demo: {demo['readme_sentence']['text']}")
    uses = script.get("uses") or []
    for u in uses[:MAX_USES]:
        if u.get("autoload"):
            lines.append(f"It is the project's autoload (singleton) named {u['autoload']}.")
            continue
        node = _node_label({"name": u["node"], "type": u["type"], "instance": u["instance"]})
        where = f"In {u['scene']} it is attached to {node}"
        where += f", a child of {u['parent']}" if u.get("parent") else ", the scene's root"
        kids = u.get("children") or []
        if kids:
            more = len(kids) - MAX_CHILDREN
            where += "; its children: " + ", ".join(kids[:MAX_CHILDREN]) + (f" and {more} more" if more > 0 else "")
        lines.append(where + ".")
    if len(uses) > MAX_USES:
        lines.append(f"It is attached to {len(uses) - MAX_USES} more node(s) in other scenes.")
    if not uses:
        lines.append("No scene in the demo attaches it directly (it is loaded from code or extended by other "
                     "scripts).")
    used = [a for a in (demo.get("autoload_globals") or []) if a in (script.get("autoloads_used") or [])]
    if used:
        lines.append("It uses the project's autoload" + ("s " if len(used) > 1 else " ")
                     + ", ".join(f"{a} ({demo['autoloads'].get(a, '?')})" for a in used) + ".")
    if script.get("actions"):
        parts = []
        for a in script["actions"]:
            keys = acts.get(a)
            parts.append(f"{a} ({', '.join(keys)})" if keys else a)
        lines.append("Input Map actions it reads: " + "; ".join(parts) + ".")
    lines.append("Reply with the complete script in one gdscript code block.")
    return "\n".join(lines)


def _source(fetched: dict, path: str, span: str | None = None) -> dict:
    src = {"kind": "demo", "ref": f"godot-demo-projects {fetched['ref']}", "repository": REPO,
           "commit": fetched.get("commit"), "path": path, "url": _url(fetched["ref"], fetched.get("commit"), path),
           "license": "MIT"}
    if span is not None:
        src["span"] = span
    return src


def _tags(demo: dict) -> list[str]:
    return ["godot", "godot-4", "demo", demo["path"].split("/", 1)[0], demo["path"]]


def demo_fact(demo: dict, fetched: dict, rep: dict) -> dict | None:
    """The fact about a demo as a whole, quoting its README's first sentence; None (recorded) without one."""
    s = demo.get("readme_sentence")
    if not s:
        _drop(rep, "demo has no README sentence to quote", "demo fact", {"demo": demo["path"]})
        return None
    problem = span_problem(s["span"], demo["readme"])
    if problem:
        _drop(rep, f"demo fact: {problem}", "demo fact", {"demo": demo["path"], "span": s["span"]})
        return None
    return {"subject": f"{demo['title']} demo ({demo['path']})", "relation": "is described as", "object": s["text"],
            "statement": f"Godot's official \"{demo['title']}\" demo ({demo['path']}), in its README: \"{s['text']}\"",
            "aliases": [demo["title"], demo["path"]], "kind": "new",
            "source": _source(fetched, f"{demo['path']}/README.md", s["span"]), "status": "confirmed",
            "confidence": 1.0, "tags": _tags(demo), "demo": {"path": demo["path"], "file": "README.md"}}


def script_fact(demo: dict, script: dict, fetched: dict, rep: dict) -> dict | None:
    """The fact a script's own comment states, with the comment quoted as its span; None (recorded) when the
    script has no comment worth quoting or the quote can't be found in it."""
    c = script.get("comment")
    if not c:
        _count(rep, "scripts without a comment to quote (no fact)")
        return None
    problem = span_problem(c["span"], script["code"])
    if problem:
        _drop(rep, f"script fact: {problem}", "script fact", {"path": f"{demo['path']}/{script['path']}",
                                                               "span": c["span"]})
        return None
    text, cut = _cut(c["text"], MAX_COMMENT_CHARS)
    if cut:
        _count(rep, f"script comments cut to {MAX_COMMENT_CHARS} characters in their fact")
    repo_path = f"{demo['path']}/{script['path']}"
    return {"subject": f"{script['path']} in the {demo['title']} demo ({demo['path']})",
            "relation": "is described by its comment as", "object": text,
            "statement": (f"{script['path']} ({script['base']}) in the \"{demo['title']}\" demo ({demo['path']}): "
                          f"{text}"),
            "aliases": [x for x in (script.get("class_name"), Path(script["path"]).name) if x], "kind": "new",
            "source": {**_source(fetched, repo_path, c["span"]), "line": c["line"]}, "status": "confirmed",
            "confidence": 1.0, "tags": _tags(demo) + [script["base"]],
            "demo": {"path": demo["path"], "file": script["path"], "hash": _sha(script["code"])}}


def demo_sources(demo: dict, fetched: dict) -> list[dict]:
    """The demo's text for retrieval, one record per part: README sections, a project summary (title, Godot
    version, main scene, autoloads, Input Map), the list of scripts and shaders, and each scene's node outline."""
    base = {"demo": demo["path"], "ref": fetched["ref"], "commit": fetched.get("commit"), "license": "MIT"}
    recs = []
    for sec in _readme_sections(demo["readme"]):
        recs.append({**base, "part": "readme", "section": sec["section"], "text": sec["text"],
                     "url": _url(fetched["ref"], fetched.get("commit"), f"{demo['path']}/README.md")})
    ver = demo.get("godot_version") or demo.get("godot_major") or "(version not stated)"
    proj = [f"Godot demo \"{demo['title']}\" ({demo['path']}), Godot {ver}"
            + (f", features: {', '.join(demo['features'])}" if demo.get("features") else "") + "."]
    if demo.get("main_scene"):
        proj.append(f"Main scene: {demo['main_scene']}.")
    if demo.get("autoloads"):
        proj.append("Autoloads: " + ", ".join(f"{k} ({v})" for k, v in demo["autoloads"].items()) + ".")
    if demo.get("actions"):
        proj.append("Input Map: " + "; ".join(f"{a} ({', '.join(k)})" if k else a
                                               for a, k in demo["actions"].items()) + ".")
    recs.append({**base, "part": "project", "section": "Project settings", "text": "\n".join(proj),
                 "url": _url(fetched["ref"], fetched.get("commit"), f"{demo['path']}/project.godot")})
    lst = []
    for s in demo["scripts"]:
        bits = [f"extends {s['base']}"] + ([f"class_name {s['class_name']}"] if s.get("class_name") else [])
        if s.get("signals"):
            bits.append("signals " + ", ".join(s["signals"]))
        if s.get("functions"):
            bits.append("functions " + ", ".join(s["functions"]))
        line = f"{s['path']}: " + "; ".join(bits)
        if s.get("comment"):
            line += f". {s['comment']['text']}"
        lst.append(line)
    for sh in demo["shaders"]:
        lst.append(f"{sh['path']}: shader_type {sh.get('shader_type') or '?'}")
    if lst:
        recs.append({**base, "part": "scripts", "section": "Scripts and shaders", "text": "\n".join(lst)})
    for sc in demo["scenes"]:
        recs.append({**base, "part": "scene", "section": f"Scene {sc['path']}", "path": sc["path"],
                     "root_type": sc["root_type"], "text": sc["outline"],
                     "url": _url(fetched["ref"], fetched.get("commit"), f"{demo['path']}/{sc['path']}")})
    return recs


# ====================================================================================================== importing


def _find_pack(store: PackStore, name: str) -> Pack | None:
    for p in store.list():
        if p.name == name or (p.meta.get("godot_demos") or {}).get("name") == name:
            return p
    return None


def _resolve_pack(pack, store, name: str, version: str) -> Pack:
    if isinstance(pack, Pack):
        return pack
    if isinstance(pack, PackStore):
        store = pack
    store = store or PackStore()
    found = _find_pack(store, name)
    if found is not None:
        return found
    return store.create(name, description=f"Idiomatic Godot {minor(version)} code from Godot's official demo projects, "
                                          f"each script checked by Godot in its own project.", by=ADDED_BY,
                        license=LICENSE)


def _verdict(v: dict | None, at: str) -> dict | None:
    if v is None:
        return None
    out = {"ok": v.get("ok"), "errors": v.get("errors", []), "checked": at, "version": v.get("version"),
           "in_project": True}
    if v.get("asset_errors"):
        out["asset_errors"] = v["asset_errors"]
    if v.get("checked_with"):
        out["checked_with"] = v["checked_with"]
    if v.get("godot3"):
        out["godot3"] = sorted({h["hint"] for h in v["godot3"]})
    if v.get("unfinished"):                 # no verdict: the check didn't finish
        out["ok"] = None
        out["unfinished"] = v["unfinished"]
    return out


def _unfinished(sample: dict | None) -> str | None:
    """Why a stored sample's check didn't finish (so it has no real verdict and is checked again), or None. Also
    reads samples stored before `godot.unfinished` existed: a "timeout" error, or the note that the re-check with
    the autoloads didn't finish."""
    if not sample:
        return None
    g = sample.get("godot") or {}
    if g.get("unfinished"):
        return g["unfinished"]
    for e in g.get("errors") or sample.get("errors") or []:
        if e.get("kind") == "timeout" or (e.get("kind") == "note" and "didn't finish" in (e.get("message") or "")):
            return e.get("message") or "the check didn't finish"
    return None


def _check_ref_major(ref: str | None, version: str):
    """Refuse a demo repository ref of another major version than the pack's Godot ('3.5' for Godot 4.8)."""
    v = parse_ref(ref or "")
    want = minor(version).split(".")[0]
    if v and str(v[0]) != want:
        raise DemoError(f"The demo repository's {ref} is for Godot {v[0]}.{v[1]}, but this pack is for Godot "
                        f"{minor(version)}: Godot {v[0]} code must never pass as Godot {want} code. Use a {want}.x "
                        f"branch or tag (or leave ref unset to pick one), or 'master' for the development branch.")


def _godot_info(b: dict, verdict: dict | None, at: str, ok: bool) -> dict:
    v = verdict or {}
    return {"ok": ok, "checked": v.get("checked", at), "version": v.get("version"), "in_project": True}


def _set_hints(rec: dict, hints: list[str]) -> bool:
    """Store a sample's Godot 3 pattern hints (`godot3_hints`, left out when there are none); True if it changed."""
    if rec.get("godot3_hints") == (hints or None):
        return False
    if hints:
        rec["godot3_hints"] = hints
    else:
        rec.pop("godot3_hints", None)
    return True


def import_demos(pack=None, version: str = VERSION, demos=None, verify: bool = True, report: dict | None = None,
                 fetcher=None, *, store: PackStore | None = None, name: str | None = None, ref: str | None = None,
                 dest=None, cloner=None, godot: str | None = None, jobs: int | None = None,
                 max_behaviour_lines: int = MAX_BEHAVIOUR_LINES, reverify: bool = False, by: str = ADDED_BY,
                 refresh: bool = False) -> dict:
    """Import Godot's official demo projects into a pack and return a summary (the filled-in `report`).

    - `pack`: a Pack, a PackStore (the pack named `name` in it is used, or created), or None (the default store).
      `name` defaults to "Godot <minor> (official demos)".
    - `demos`: None (CURATED), "all", or demo paths / names (`select_demos`). `ref`, `dest`, `cloner` and
      `refresh` go to `fetch`; `fetcher` replaces `fetch` altogether (called with version=, demos= and those of
      ref=, dest=, cloner= that are set, and refresh=True when asked) and must return what `fetch` returns.
    - Godot versions: a `ref` of another major version than `version` ('3.5' for 4.8-stable) is refused with
      DemoError before anything is fetched; a demo whose project.godot is for another major version (or doesn't
      say: no config/features, no config_version) is not imported, and is listed in "refused" with the reason.
    - `verify`: check every script with Godot in its own project (`verify_demo`; Godot is found with
      `godot.find_godot` unless `godot` names it; GodotNotFound is raised, before the pack is touched, when there
      is none: pass verify=False to import without checking, and no behaviours are made). Scripts already in the
      pack with the same content and a verdict from the same Godot version aren't checked again unless
      `reverify=True`; scripts whose earlier check didn't finish (a timeout) are always checked again. `jobs`:
      demos checked at once (default up to 4). With verify=False the Godot 3 pattern check still runs, and its
      hints are stored on each sample (`godot3_hints`) and listed in "godot3_flags".
    - `max_behaviour_lines`: scripts longer than this make no behaviour (recorded).

    Writes samples.jsonl (every script and shader), the pack's sources (README, project summary, script list, scene
    outlines per demo), facts and behaviours (see the module docs), and pack.json's `license`, `attribution` (the
    licence texts, per-script notices, README credits, every asset licence file upstream, and every ref and commit
    imported) and `godot_demos`: "ref", "commit", "ref_reason", "missing", "excluded", "refused", "curated" and
    "layout" describe the latest import; "demos" lists every demo imported at any ref; "refs" keeps each ref
    imported ({ref: {commit, commits, ref_reason, demos, curated, godot, first_imported}}); "godot" is the latest
    Godot that checked (kept when a run doesn't check). Nothing is written when nothing changed.

    The summary: "pack", "ref", "commit", "ref_reason", "demos" (imported), "missing", "excluded", "refused"
    ([{demo, why}]), "scripts", "scripts_ok", "scripts_error", "scripts_unchecked", "scripts_ignored",
    "scripts_asset_only", "scripts_unfinished" (checks that didn't finish this run), "shaders", "samples_added",
    "samples_rechecked", "samples_superseded", "facts_added", "facts_already_there", "behaviours_added",
    "behaviours_skipped" ({reason: count}), "behaviours_requests_rewritten", "behaviours_rejected_by_godot",
    "behaviours_restored", "failing" ([{path, errors}]), "godot" (the version that checked), "godot3_flags",
    "from_cache", plus the usual report keys (counts, dropped, notes, errors)."""
    rep = _report(report)
    want_major = minor(version).split(".")[0]
    _check_ref_major(ref, version)                          # before anything is fetched or written
    binary = gd._godot(godot) if verify else None          # GodotNotFound before anything is fetched or written
    gversion = gd._probe(binary) if binary else None
    kw = {k: v for k, v in (("ref", ref), ("dest", dest), ("cloner", cloner)) if v is not None}
    if refresh:
        kw["refresh"] = True
    fetched = (fetcher or fetch)(version=version, demos=demos, **kw)
    _check_ref_major(fetched.get("ref"), version)
    if not fetched.get("demos"):
        raise DemoError(f"None of the demos asked for are in the repository at {fetched.get('ref')}: "
                        f"{', '.join(fetched.get('missing') or []) or '(none asked for)'}")
    root = Path(fetched["root"])
    read, refused = [], []
    for p in fetched["demos"]:
        dm = read_demo(root / p, root=root)
        if dm.get("godot_major") == want_major:
            read.append(dm)
            continue
        why = (f"its project.godot is for Godot {dm['godot_major']} (config_version={dm.get('config_version')}"
               f"{', features ' + ', '.join(dm['features']) if dm.get('features') else ', no config/features'})"
               if dm.get("godot_major") else
               "its project.godot doesn't say which Godot it is for (no config/features, no config_version)")
        refused.append({"demo": p, "why": f"{why}; this pack is for Godot {minor(version)}"})
        _drop(rep, "demo for another Godot version (not imported)", "demo", refused[-1])
    if not read:
        raise DemoError(f"None of the demos asked for at {fetched.get('ref')} are Godot {want_major} projects: "
                        + "; ".join(f"{r['demo']}: {r['why']}" for r in refused))
    pack = _resolve_pack(pack, store, name or pack_name(version), version)
    at = now_iso()

    # Samples already in the pack, by id (repository path + content).
    samples = pack._read_jsonl("samples.jsonl")
    by_id = {s.get("id"): s for s in samples}

    # Which demos need checking: any script that isn't in the pack with a finished verdict from this Godot.
    verdicts: dict[str, dict] = {}
    if verify:
        need, again = [], []
        for demo in read:
            fresh = False
            for s in demo["scripts"]:
                if s.get("ignored"):
                    continue
                old = by_id.get(sample_id(f"{demo['path']}/{s['path']}", s["code"]))
                unf = _unfinished(old)
                if unf:
                    again.append(f"{demo['path']}/{s['path']}")
                if reverify or old is None or (old.get("godot") or {}).get("version") != gversion \
                        or old.get("status") not in ("ok", "error") or unf:
                    fresh = True
            if fresh:
                need.append(demo)
            elif any(not s.get("ignored") for s in demo["scripts"]):
                _count(rep, "demos already checked by this Godot (not checked again)")
        if again:
            _note(rep, f"godot demos: checking {len(again)} script(s) again whose earlier check didn't finish: "
                       f"{', '.join(again)}")
        workers = max(1, min(jobs or min(4, os.cpu_count() or 1), len(need) or 1))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda dm: verify_demo(dm, godot=binary, upstream=fetched.get("files", {})
                                                         .get(dm["path"])), need))
        for demo, res in zip(need, results):
            if res.get("import") and not res["import"]["ok"]:
                _note(rep, f"godot demos: importing {demo['path']} failed or timed out "
                           f"({res['import']['seconds']} s); its scripts were still checked")
            for path, v in res["scripts"].items():
                verdicts[f"{demo['path']}/{path}"] = {**v, "version": res["version"]}

    summary = {"scripts": 0, "scripts_ok": 0, "scripts_error": 0, "scripts_unchecked": 0, "scripts_ignored": 0,
               "scripts_asset_only": 0, "scripts_unfinished": 0, "shaders": 0, "samples_added": 0,
               "samples_rechecked": 0, "samples_superseded": 0, "failing": [], "behaviours_skipped": {}}
    new_samples, facts, behaviours, godot3 = [], [], [], []
    current_paths: dict[str, str] = {}
    status_by_sid: dict[str, tuple[str, dict | None]] = {}
    unfinished_kept, dirty = [], False
    for demo in read:
        f = demo_fact(demo, fetched, rep)
        if f:
            facts.append(f)
        for s in demo["scripts"]:
            repo_path = f"{demo['path']}/{s['path']}"
            sid = sample_id(repo_path, s["code"])
            current_paths[repo_path] = sid
            summary["scripts"] += 1
            v = verdicts.get(repo_path)
            old = by_id.get(sid)
            if s.get("ignored"):
                summary["scripts_ignored"] += 1
                _drop(rep, "script in a folder Godot ignores (not imported)", "import",
                      {"path": repo_path, "why": s["ignored"]})
                continue
            if v is not None and v.get("unfinished"):
                summary["scripts_unfinished"] += 1
                if old is not None and old.get("status") in ("ok", "error") and not _unfinished(old):
                    # A re-check that didn't finish is no verdict: the earlier, finished one stands.
                    unfinished_kept.append({"path": repo_path, "why": v["unfinished"], "kept": old["status"]})
                    v = None
            if v is not None:
                verdict = _verdict(v, at)
                status = "unchecked" if v.get("unfinished") else v["status"]
            elif old is not None and old.get("status") in ("ok", "error", "unchecked"):
                status, verdict = old["status"], old.get("godot")      # checked before (or not), same content
                if status != "unchecked" and _unfinished(old):
                    status = "unchecked"            # stored as an error by an older Periscope, but never finished
            else:
                status, verdict = "unchecked", None
            status_by_sid[sid] = (status, verdict)
            summary[f"scripts_{status}"] += 1
            errors = (verdict or {}).get("errors", [])
            if status == "ok" and (verdict or {}).get("asset_errors"):
                summary["scripts_asset_only"] += 1
            if status == "error":
                summary["failing"].append({"path": repo_path, "errors": errors})
            hints = sorted({h["hint"] for h in godot3_hints(s["code"])})
            if hints:
                godot3.append({"path": repo_path, "hints": hints})
            rec = {"id": sid, "kind": "demo", "demo": demo["path"], "demo_title": demo["title"], "path": repo_path,
                   "file": s["path"], "lang": "gdscript", "code": s["code"], "lines": s["lines"], "base": s["base"],
                   "class_name": s["class_name"], "godot_version": s["godot"], "status": status, "errors": errors,
                   "godot": verdict, "hash": _sha(s["code"]), "source": _source(fetched, repo_path)}
            _set_hints(rec, hints)
            if s.get("invalid_utf8"):
                rec["invalid_utf8"] = True
            if old is None:
                rec["created"] = at
                new_samples.append(rec)
                summary["samples_added"] += 1
            else:
                was = (old.get("status"), (old.get("godot") or {}).get("version"), old.get("errors"),
                       (old.get("godot") or {}).get("unfinished"))
                now = (status, (verdict or {}).get("version"), errors, (verdict or {}).get("unfinished"))
                if was != now:
                    old.update({"status": status, "errors": errors, "godot": verdict})
                    if v is not None:
                        summary["samples_rechecked"] += 1
                    else:
                        _count(rep, "samples whose unfinished check was stored as an error, now unchecked")
                    dirty = True
                dirty = _set_hints(old, hints) or dirty
            sf = script_fact(demo, s, fetched, rep)
            if sf:
                facts.append(sf)
            # The behaviour, only for a script Godot passed in its own project.
            why = None
            if status == "unchecked":
                if (verdict or {}).get("unfinished"):
                    why = "Godot's check didn't finish (the script is checked again on the next run)"
                else:
                    why = "script not checked by Godot (verify=False)"
            elif status == "error":
                why = "Godot reported errors in the script, in its own project"
            elif s["lines"] > max_behaviour_lines:
                why = f"script longer than {max_behaviour_lines} lines"
            if why:
                summary["behaviours_skipped"][why] = summary["behaviours_skipped"].get(why, 0) + 1
                _drop(rep, f"no behaviour: {why}", "behaviour",
                      {"path": repo_path, "lines": s["lines"],
                       **({"unfinished": verdict["unfinished"]} if (verdict or {}).get("unfinished") else {})})
                continue
            behaviours.append({"turns": [["user", request_for(demo, s)]], "accepted": _fence(s["code"]),
                               "source": _source(fetched, repo_path), "weight": 1.0, "status": "confirmed",
                               "tags": _tags(demo) + [s["base"], "verified-in-project"],
                               "godot": _godot_info({}, verdict, at, True),
                               "demo": {"path": demo["path"], "file": s["path"], "hash": _sha(s["code"]),
                                        "sample": sid}})
        for sh in demo["shaders"]:
            repo_path = f"{demo['path']}/{sh['path']}"
            sid = sample_id(repo_path, sh["code"])
            current_paths[repo_path] = sid
            summary["shaders"] += 1
            if sid in by_id:
                continue
            new_samples.append({"id": sid, "kind": "demo", "demo": demo["path"], "demo_title": demo["title"],
                                "path": repo_path, "file": sh["path"], "lang": "gdshader", "code": sh["code"],
                                "lines": sh["lines"], "shader_type": sh["shader_type"],
                                "godot_version": demo.get("godot_major"),
                                "status": "unchecked", "errors": [],
                                "godot": {"ok": None, "skipped": "shaders aren't checked: Godot compiles a shader "
                                                                 "when a scene renders it, which headless Godot "
                                                                 "doesn't do"},
                                "hash": _sha(sh["code"]), "source": _source(fetched, repo_path), "created": at})
            summary["samples_added"] += 1

    # Older versions of the same files (the demo changed upstream): marked, not deleted.
    superseded = {}
    for s in samples:
        new = current_paths.get(s.get("path"))
        if s.get("kind") == "demo" and new and s.get("id") != new and not s.get("superseded_by"):
            s["superseded_by"] = new
            superseded[s.get("path")] = new
            summary["samples_superseded"] += 1
    if new_samples or summary["samples_rechecked"] or superseded or dirty:
        pack._write_jsonl("samples.jsonl", samples + new_samples)
        pack.touch(by, f"demo samples: {summary['samples_added']} added, {summary['samples_rechecked']} re-checked, "
                       f"{summary['samples_superseded']} superseded")

    # Facts: a fact whose subject and relation match an older demo fact with different text supersedes it.
    existing = pack.all_facts()
    before = {fact_key(x) for x in existing}
    older = {}
    for x in existing:
        if x.get("added_by") == by and x.get("status") == "confirmed":
            older.setdefault((x.get("subject"), x.get("relation")), []).append(x)
    for f in facts:
        f["supersedes"] = [x["id"] for x in older.get((f["subject"], f["relation"]), [])
                           if fact_key(x) != fact_key(f)]
    pack.add_facts(facts, by=by)
    keys = {fact_key(f) for f in facts}
    summary["facts_added"] = len(keys - before)
    summary["facts_already_there"] = len(keys & before)

    # Behaviours. One live behaviour per script and code: when only the request changed (a README sentence, the
    # scene, the Input Map), the behaviour already there is rewritten in place rather than a second one added.
    _behaviours(pack, behaviours, by, at, summary)
    # Older behaviours for a changed file are marked superseded (the newer sample's id in superseded_by).
    if superseded:
        allb = pack.all_behaviours()
        n = 0
        for b in allb:
            d = b.get("demo") or {}
            if b.get("added_by") == by and d.get("sample") and not b.get("superseded_by") and \
                    current_paths.get(f"{d.get('path')}/{d.get('file')}") not in (None, d.get("sample")):
                b["superseded_by"] = current_paths[f"{d['path']}/{d['file']}"]
                b["superseded_reason"] = "a newer version of the script, upstream"
                b["tags"] = list(dict.fromkeys((b.get("tags") or []) + ["superseded"]))
                n += 1
        if n:
            pack._write_jsonl("behaviours.jsonl", allb)
            pack.touch(by, f"marked {n} demo behaviour(s) superseded by newer versions of their scripts")
            summary["behaviours_superseded"] = n
    # A script a later check rejects loses its confirmed behaviour; one a later check passes again gets it back.
    _sync_with_verdicts(pack, status_by_sid, by, at, summary, rep)

    # Sources: one per demo, rewritten only when it changed.
    existing_src = pack.sources()
    written = 0
    for demo in read:
        recs = demo_sources(demo, fetched)
        sname = f"Godot demo: {demo['path']}"
        did = slugify(Path(sname).stem)[:40] + "-" + hashlib.sha1(sname.encode()).hexdigest()[:6]
        if [{k: v for k, v in r.items() if k not in ("doc", "name")} for r in existing_src.get(did, [])] == recs:
            continue
        pack.add_source(sname, recs, by=by)
        written += 1
    summary["sources_written"] = written

    # pack.json: licence, attribution, what was imported (every ref, not just this run's).
    commit = fetched.get("commit")
    prev = pack.meta.get("godot_demos") or {}
    refs = {k: dict(v) for k, v in (prev.get("refs") or {}).items()}
    if not refs and prev.get("ref"):                        # pack.json written before refs were kept
        refs[prev["ref"]] = {"commit": prev.get("commit"), "commits": [c for c in [prev.get("commit")] if c],
                             "ref_reason": prev.get("ref_reason"), "demos": list(prev.get("demos") or []),
                             "curated": bool(prev.get("curated")), "godot": prev.get("godot")}
    imported = [d["path"] for d in read]
    entry = refs.get(fetched["ref"]) or {}
    refs[fetched["ref"]] = {
        "commit": commit, "commits": list(dict.fromkeys((entry.get("commits") or []) + ([commit] if commit else []))),
        "ref_reason": fetched.get("ref_reason"), "demos": sorted(set(entry.get("demos") or []) | set(imported)),
        "curated": bool(entry.get("curated")) or bool(fetched.get("curated")),
        "godot": gversion or entry.get("godot"), "first_imported": entry.get("first_imported") or at}
    att = dict(pack.meta.get("attribution") or {})
    texts = dict(att.get("license texts") or {})
    if fetched.get("license_text"):
        texts["godot-demo-projects/LICENSE.md"] = fetched["license_text"].strip()
    notices = dict(att.get("script notices") or {})
    credits = dict(att.get("readme credits") or {})
    asset_lics = set(att.get("asset licence files (assets not imported)") or [])
    for demo in read:
        demo_scope = set()
        for lic in demo["licenses"]:
            if lic["scope"] == "demo":
                texts[f"{demo['path']}/{lic['path']}"] = lic["text"]
                demo_scope.add(lic["path"])
            else:
                asset_lics.add(f"{demo['path']}/{lic['path']}")
        for f in (fetched.get("files") or {}).get(demo["path"]) or []:     # every licence file upstream, not fetched
            if re.search(r"licen[cs]e", f.rsplit("/", 1)[-1], re.I) and f not in demo_scope:
                asset_lics.add(f"{demo['path']}/{f}")
        for s in demo["scripts"]:
            if s.get("notices") and not s.get("ignored"):
                notices[f"{demo['path']}/{s['path']}"] = " / ".join(s["notices"])
        if demo["credits"]:
            credits[demo["path"]] = demo["credits"]
    att.update({"demo projects": f"{ATTRIBUTION_TEXT}. {REPO}, " + "; ".join(
                    f"{r}" + (f" (commit {', '.join(e.get('commits') or [e['commit']])})" if e.get("commit") else "")
                    for r, e in refs.items()),
                "license texts": dict(sorted(texts.items())), "script notices": dict(sorted(notices.items())),
                "readme credits": dict(sorted(credits.items())),
                "asset licence files (assets not imported)": sorted(asset_lics),
                "assets": "not imported: images, sounds, fonts and models in the demos carry their own licences "
                          "(see the asset licence files listed here, the *.LICENSE.md files and README credits in "
                          "the repository)"})
    info = {"name": prev.get("name") or name or pack_name(version), "version": version,
            "repository": REPO, "ref": fetched["ref"], "ref_reason": fetched.get("ref_reason"), "commit": commit,
            "demos": sorted({d for e in refs.values() for d in e.get("demos") or []}),
            "missing": list(fetched.get("missing") or []), "excluded": list(fetched.get("excluded") or []),
            "refused": refused, "curated": bool(fetched.get("curated")), "layout": fetched.get("layout") or {},
            "imported": ["code (.gd, .gdshader), scene and project text, README and LICENSE text"],
            "godot": gversion or prev.get("godot"), "refs": refs}
    want = {"license": LICENSE, "attribution": att, "godot_demos": info}
    changed = {k: v for k, v in want.items() if pack.meta.get(k) != v}
    if changed:
        pack.set_meta(by=by, **changed)

    if fetched.get("missing"):
        _note(rep, f"godot demos: {len(fetched['missing'])} demo(s) asked for aren't in the repository at "
                   f"{fetched['ref']}: {', '.join(fetched['missing'])}")
    if refused:
        _note(rep, f"godot demos: {len(refused)} demo(s) not imported because they aren't Godot {want_major} "
                   f"projects: " + "; ".join(f"{r['demo']} ({r['why']})" for r in refused))
    if unfinished_kept:
        _note(rep, f"godot demos: {len(unfinished_kept)} re-check(s) didn't finish, so the earlier verdicts stand: "
                   + ", ".join(f"{u['path']} ({u['why']}; kept: {u['kept']})" for u in unfinished_kept))
    if summary["scripts_unfinished"] > len(unfinished_kept):
        _note(rep, f"godot demos: {summary['scripts_unfinished'] - len(unfinished_kept)} script(s) have no verdict "
                   f"because Godot's check didn't finish; they are stored as unchecked and checked again next time")
    if summary["scripts_asset_only"]:
        _note(rep, f"godot demos: {summary['scripts_asset_only']} script(s) passed apart from errors about asset "
                   f"files that aren't downloaded (images, sounds, fonts, models); they count as ok, the asset "
                   f"errors are kept in their verdicts")
    if godot3:
        _note(rep, f"godot demos: the Godot 3 pattern check flagged {len(godot3)} script(s) ("
                   + ("informational; Godot decides" if verify else "these scripts weren't checked by Godot")
                   + f"): {', '.join(g['path'] for g in godot3)}")
    rep.update(summary)
    rep.update({"pack": {"id": pack.id, "slug": pack.slug, "name": pack.name, "path": str(pack.path)},
                "ref": fetched["ref"], "commit": commit, "ref_reason": fetched.get("ref_reason"),
                "demos": imported, "missing": list(fetched.get("missing") or []),
                "excluded": list(fetched.get("excluded") or []), "refused": refused, "godot": gversion,
                "godot3_flags": godot3, "from_cache": fetched.get("from_cache")})
    return rep


def _behaviours(pack: Pack, behaviours: list[dict], by: str, at: str, summary: dict):
    """Add this run's behaviours, keeping one live behaviour per script and code (its sample id).

    When the pack already has a live behaviour from this module for the same sample, nothing is added: if the
    request differs (only the README sentence, the scene or the Input Map changed upstream), that behaviour's
    `turns` and `source` are rewritten in place and the old ones kept in `previous_requests`. Two live behaviours
    for one sample (left by an earlier Periscope) are reduced to one: the other is set to `rejected`, with
    `superseded_by` naming the one kept, so the same script isn't trained twice."""
    allb = pack.all_behaviours()
    live: dict[str, list[dict]] = {}
    for b in allb:
        d = b.get("demo") or {}
        if b.get("added_by") == by and d.get("sample") and not b.get("superseded_by"):
            live.setdefault(d["sample"], []).append(b)
    to_add, rewritten, dupes = [], 0, 0
    for nb in behaviours:
        olds = live.get(nb["demo"]["sample"])
        if not olds:
            to_add.append(nb)
            continue
        keep = next((b for b in olds if b.get("status") == "confirmed"), olds[0])
        for other in olds:
            if other is not keep and not other.get("superseded_by"):
                other.update({"superseded_by": keep.get("id"), "status": "rejected",
                              "superseded_reason": f"the same script and code as behaviour {keep.get('id')}",
                              "tags": list(dict.fromkeys((other.get("tags") or []) + ["superseded"]))})
                dupes += 1
        turns = [[str(r), str(t)] for r, t in nb["turns"]]
        if keep.get("turns") != turns:
            keep.setdefault("previous_requests", []).append({"turns": keep.get("turns"), "source": keep.get("source"),
                                                             "until": at})
            keep["turns"] = turns
            keep["source"] = nb["source"]
            rewritten += 1
    if rewritten or dupes:
        pack._write_jsonl("behaviours.jsonl", allb)
        pack.touch(by, f"demo behaviours: {rewritten} request(s) rewritten in place"
                       + (f", {dupes} duplicate(s) set aside" if dupes else ""))
    summary["behaviours_added"] = len(pack.add_behaviours(to_add, by=by))
    summary["behaviours_requests_rewritten"] = rewritten
    if dupes:
        summary["behaviours_duplicates_set_aside"] = dupes


def _sync_with_verdicts(pack: Pack, status_by_sid: dict, by: str, at: str, summary: dict, rep: dict):
    """Keep this module's behaviours in line with the latest verdict on their script (same sample id): a confirmed
    behaviour whose script a later check rejects is set to `rejected`, with `rejected_by_godot` ({at, version,
    errors, reason}); one rejected that way is confirmed again when a later check passes the script; a confirmed
    one passed by a newer Godot gets that version in its `godot`. Behaviours someone else rejected, or that are
    superseded, are left alone."""
    allb = pack.all_behaviours()
    rejected = restored = refreshed = 0
    for b in allb:
        d = b.get("demo") or {}
        if b.get("added_by") != by or b.get("superseded_by"):
            continue
        status, verdict = status_by_sid.get(d.get("sample"), (None, None))
        verdict = verdict or {}
        tags = list(b.get("tags") or [])
        if status == "error" and b.get("status") == "confirmed":
            b["status"] = "rejected"
            b["rejected_by_godot"] = {"at": at, "version": verdict.get("version"),
                                      "errors": verdict.get("errors") or [],
                                      "reason": "Godot rejected the script when it was checked again in its own "
                                                "project"}
            b["godot"] = _godot_info(b, verdict, at, False)
            b["tags"] = [t for t in tags if t != "verified-in-project"] + ["rejected-by-godot"]
            rejected += 1
            _drop(rep, "behaviour rejected: a later Godot check rejected its script", "behaviour",
                  {"path": f"{d.get('path')}/{d.get('file')}", "errors": verdict.get("errors") or []})
        elif status == "ok" and b.get("status") == "rejected" and b.get("rejected_by_godot"):
            b["status"] = "confirmed"
            b.pop("rejected_by_godot")
            b["godot"] = _godot_info(b, verdict, at, True)
            b["tags"] = [t for t in tags if t != "rejected-by-godot"] + ["verified-in-project"]
            restored += 1
        elif status == "ok" and b.get("status") == "confirmed" and verdict.get("version") and \
                (b.get("godot") or {}).get("version") != verdict.get("version"):
            b["godot"] = _godot_info(b, verdict, at, True)
            refreshed += 1
    if rejected or restored or refreshed:
        pack._write_jsonl("behaviours.jsonl", allb)
        pack.touch(by, f"demo behaviours: {rejected} rejected by a later Godot check, {restored} confirmed again, "
                       f"{refreshed} re-confirmed by a newer Godot")
    summary["behaviours_rejected_by_godot"] = rejected
    summary["behaviours_restored"] = restored
    if refreshed:
        _count(rep, "behaviours re-confirmed by a newer Godot", refreshed)
