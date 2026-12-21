"""The Godot 4.8 manual's best practices, read by rule into the "Godot 4.8 (official docs)" pack: no model needed.

    from periscope.packs import PackStore
    from periscope.packs.godot_manual import seed_manual

    report = {}
    pack = seed_manual(PackStore(), report=report)      # downloads 52 manual pages (cached), checks code with Godot
    print(report["facts_added"], "facts,", report["samples_added"], "code samples,", report["probes"], "probes")
    print(report["fetch"]["missing"])                    # pages that weren't there for this version

Run it again any time: it only adds what isn't in the pack yet, leaves facts you rejected rejected and facts you
edited as you have them, and withdraws its own facts whose text is no longer on the page (see "Reruns" below).

What it reads (godotengine/godot-docs, branch '4.8', CC BY 3.0, attribution recorded in pack.json): every page under
tutorials/best_practices/, the GDScript style guide, static typing and reference (notes only for the reference:
it is huge), CharacterBody2D and the physics introduction (layers and masks), physics interpolation, 2D movement,
3D transforms, vector maths and matrices, input events, optimization, environment and post-processing,
StandardMaterial3D, 2D lights and shadows, multiple resolutions (pixel-art stretch), and the official "Your first
2D game" and "Your first 3D game" tutorials (`DEFAULT_PAGES`, 52 pages). A page that isn't there for a version is
recorded as missing, not raised.

What it writes, all by rule:

- **Facts from admonitions.** Every `.. note::`, `.. tip::`, `.. warning::`, `.. important::`, `.. danger::` (and
  `caution`/`attention`/`hint`/`error`) becomes a confirmed fact: its subject is the section heading it sits under,
  its statement the admonition's prose with the RST markup cleaned (`clean_inline`: :ref:`text <target>` → text,
  :kbd:`Ctrl` → Ctrl, ``code`` → `code`, `\\_` → `_`…), and its `source.span` the admonition's text as the cleaned
  page shows it (the page is stored as a source, below). The code in an admonition goes to the samples, so a
  sentence that only introduces it ("For example, the following code…:") is left out of the statement and a colon
  that introduced it becomes a full stop (the span keeps the text as written). A note that only points to another
  page ("See …", "… has been moved to …", "please read …", "For a detailed overview…, see …") makes no fact
  (recorded). `.. seealso::` blocks are skipped (counted). An admonition longer than `MAX_STATEMENT_CHARS` is split
  at paragraph (then sentence) boundaries into several facts, so nothing is cut.
- **Rule sentences.** On best-practice and style pages (`RULE_PAGES`), bullet items and sentences that state a
  rule ("should", "avoid", "prefer", "don't", "never", "always", "use … instead", or that start with an
  imperative such as "Use" or "Keep") become facts too. Sentences that can't stand alone are dropped with the
  reason (they start with "This"/"It", point at "the following" code, end in a question mark…); near-duplicates
  of a fact already kept are dropped; and at most `MAX_RULES_PER_PAGE` are kept per page, the strongest first,
  with the rest listed in `report["rules_over_cap"]`.
- **Naming conventions.** A table whose second column is "Convention" (the style guide's naming table) gives one
  fact per row: "In GDScript, file names use snake_case (for example `yaml_parser.gd`)."
- **Code samples.** Every GDScript block (`.. code-tab:: gdscript`, `.. code-block:: gdscript`, and `::` literal
  blocks, whose language is GDScript in the manual unless they plainly aren't) goes to `samples.jsonl`, once,
  with its page, section, and whether the style guide marks it as a good or bad example (of style: see below).
  Godot checks each one as a fragment (`godot.check_many`, top-level statements wrapped in a function, a missing
  `extends` guessed, or taken from a leading "# On CharacterBody3D." comment, names the snippet uses but doesn't
  define listed as "unresolved" and not checked, which the sample's "note" says): status "ok" or "error",
  "skipped" when Godot refused to load it (risky calls in code that runs as the script loads; not asked again),
  or "unchecked" when no Godot is found. Lenient checking can't see a Godot 3 call on a name the snippet doesn't
  define (the style guide's `effect.interpolate_property(...)`, a Godot 3 Tween method), so the code is also
  read for Godot 3 calls (`godot.godot3_idioms`' strong hits and `GODOT3_CALLS`): a hit tags the sample "godot3",
  lists the hints under "godot3", and makes a checked sample an "error", whatever the docs' good/bad marking says
  about its style. C#, C++ and other blocks are skipped and counted.
- **Sources.** Every page read (notes-only pages too), cleaned, is stored as a pack source split at its headings
  ("Godot manual 4.8: <path>"), once, so every fact's span can be checked against a source the pack holds.
  `godot_docs.seed_pack` stores the raw RST of the pages it reads under its own name ("Godot docs 4.8: <path>");
  a page both modules read is held in both forms until that seeder skips pages `has_manual_source` finds.
- **Probes.** A handful of safe short-answer questions from the style guide (the naming table, signal tense,
  line length, indentation, the private-name prefix…), made only when the sentence they test is among this run's
  facts, with answers taken from it (`manual_probes`). Each carries reject phrases for wrong answers that still
  name the right one ("Spaces, not tabs.", "80 characters (some teams allow 100)."), while a right answer that
  denies a wrong one ("Tabs, not spaces.") still passes. About `control_frac` of the facts they test are held out
  as controls, picked the way `tests_build` picks them.

Every fact is `status: "confirmed"`, `kind: "new"` (a rule is marked by its relation "rule" and its "rule" tag:
the pack format has no "rule" kind), `added_by: "godot-manual"`, tagged `["godot", "4.8", "manual", <page slug>,
"best-practice" (pages under best_practices/), <note|tip|…|rule|naming>, <topic>]`, with `source = {"kind": "doc",
"ref": "Godot docs: <page title> › <section> (CC BY 3.0)", "url", "file", "path", "section", "span",
"license"}` and the details under `manual` ({"type", "page", "section", "admonition", "from", "best_practice",
"part", "made"}; "made" is a fingerprint of what this module wrote, so an edit of yours is recognised).

Reruns. A fact whose id is already in the pack is never added again. If you edited it, it is left as you have it
(and gets no rule-made probe); if it is this module's and unedited, its wording and source are brought up to date;
its status (rejected, say) stays. When a page is read again and one of this module's unedited, confirmed facts from
it is no longer produced (its text left the page, this module words it differently now, or its rules no longer make
it), the fact is withdrawn: marked rejected, with the reason under `manual.withdrawn`, and listed in
`report["withdrawn_facts"]`; it comes back if a later run makes it again. A rule left out only by the per-page cap
(a smaller `max_rules`) is kept. The pack must be one made from the docs (or by this module): a pack of your own with the same name is only
seeded into when asked (`into_existing=True`), and its licence and attribution are kept (the docs' attribution is
added; a "personal-copy" licence is never replaced, so `PackStore.export` still refuses it). Finding or creating the
pack and every write happen while holding `godot_docs`' lock file, so this and `godot_docs.seed_pack` running at
once make one pack and don't write over each other; checking code with Godot happens before the lock is taken.

A teacher can add more: `propose_more(pack, teacher)` reads each stored section with `extract.facts_from_text`
(each proposed fact backed by a quote that is checked against the section) and adds the facts as proposed, for you
to confirm. Sections already read are remembered, so a rerun only asks about new ones; a section whose call failed,
or whose reply wasn't JSON or was cut off, is not remembered, and is asked again next time.

Nothing is dropped silently: pass `report={}` and it fills in what was fetched and missing, per-page counts, rule
sentences dropped (with reasons) or over the cap, code blocks skipped by language, samples Godot rejected or
refused, facts withdrawn or kept as you edited them, and probes that couldn't be made.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import godot as gd
from . import godot_docs as docs
from .extract import _count, _drop, _error, _Haystack, _note, _report, comparable, facts_from_text, span_problem
from .pack import Pack, fact_key, now_iso, slugify
from .teacher import TeacherError
from .tests_build import default_regression, pick_controls

VERSION = docs.VERSION
PACK_NAME = docs.PACK_NAME
ADDED_BY = "godot-manual"
PROBE_RECIPE = "godot-manual-v1"
LICENSE_MANUAL = "CC BY 3.0"
BLANK = docs.BLANK

MAX_STATEMENT_CHARS = 600    # an admonition longer than this is split into several facts (nothing is cut)
MAX_RULES_PER_PAGE = 60      # rule-sentence facts kept per page, strongest first (the rest are recorded)
MIN_RULE_CHARS = 25          # a rule sentence shorter than this says too little on its own
MIN_RULE_WORDS = 5
MAX_RULE_CHARS = 400         # …and one longer than this is a paragraph, not a rule
NEAR_DUPLICATE = 0.8         # word overlap (Jaccard) at which two rules count as the same rule

# Every page under tutorials/best_practices/ on the godot-docs '4.8' branch (checked against the repository with
# `git ls-tree` on 2026-12-21; `list_best_practices` asks the repository again). index.rst only holds a table of
# contents, so it isn't read.
BEST_PRACTICES = (
    "tutorials/best_practices/introduction_best_practices.rst",
    "tutorials/best_practices/what_are_godot_classes.rst",
    "tutorials/best_practices/scene_organization.rst",
    "tutorials/best_practices/scenes_versus_scripts.rst",
    "tutorials/best_practices/autoloads_versus_regular_nodes.rst",
    "tutorials/best_practices/node_alternatives.rst",
    "tutorials/best_practices/godot_interfaces.rst",
    "tutorials/best_practices/godot_notifications.rst",
    "tutorials/best_practices/data_preferences.rst",
    "tutorials/best_practices/logic_preferences.rst",
    "tutorials/best_practices/project_organization.rst",
    "tutorials/best_practices/version_control_systems.rst",
)

# (path, topic, mode). mode "full": admonition facts, rule sentences (on RULE_PAGES), code samples and the page as
# a source; "notes": admonition facts only (the GDScript reference is huge and mostly reference, not advice).
OTHER_PAGES = (
    ("tutorials/scripting/gdscript/gdscript_styleguide.rst", "style", "full"),
    ("tutorials/scripting/gdscript/static_typing.rst", "typing", "full"),
    ("tutorials/scripting/gdscript/gdscript_basics.rst", "gdscript", "notes"),
    ("tutorials/physics/using_character_body_2d.rst", "physics", "full"),
    ("tutorials/physics/physics_introduction.rst", "physics", "full"),
    ("tutorials/physics/interpolation/physics_interpolation_introduction.rst", "physics-interpolation", "full"),
    ("tutorials/physics/interpolation/physics_interpolation_quick_start_guide.rst", "physics-interpolation", "full"),
    ("tutorials/physics/interpolation/using_physics_interpolation.rst", "physics-interpolation", "full"),
    ("tutorials/physics/interpolation/advanced_physics_interpolation.rst", "physics-interpolation", "full"),
    ("tutorials/physics/interpolation/2d_and_3d_physics_interpolation.rst", "physics-interpolation", "full"),
    ("tutorials/2d/2d_movement.rst", "movement", "full"),
    ("tutorials/3d/using_transforms.rst", "transforms", "full"),
    ("tutorials/math/vector_math.rst", "math", "full"),
    ("tutorials/math/matrices_and_transforms.rst", "math", "full"),
    ("tutorials/inputs/inputevent.rst", "input", "full"),
    ("tutorials/inputs/input_examples.rst", "input", "full"),
    ("tutorials/performance/general_optimization.rst", "performance", "full"),
    ("tutorials/performance/cpu_optimization.rst", "performance", "full"),
    ("tutorials/performance/gpu_optimization.rst", "performance", "full"),
    ("tutorials/3d/environment_and_post_processing.rst", "art", "full"),
    ("tutorials/3d/standard_material_3d.rst", "art", "full"),
    ("tutorials/2d/2d_lights_and_shadows.rst", "art", "full"),
    ("tutorials/rendering/multiple_resolutions.rst", "art", "full"),
    *((f"getting_started/first_2d_game/{p}.rst", "tutorial-2d", "full") for p in (
        "01.project_setup", "02.player_scene", "03.coding_the_player", "04.creating_the_enemy",
        "05.the_main_game_scene", "06.heads_up_display", "07.finishing-up")),
    *((f"getting_started/first_3d_game/{p}.rst", "tutorial-3d", "full") for p in (
        "01.game_setup", "02.player_input", "03.player_movement_code", "04.mob_scene", "05.spawning_mobs",
        "06.jump_and_squash", "07.killing_player", "08.score_and_replay", "09.adding_animations",
        "going_further")),
)
DEFAULT_PAGES = tuple((p, "best-practice", "full") for p in BEST_PRACTICES) + OTHER_PAGES

# Pages whose bullets and "should/avoid/prefer…" sentences are read as rules (besides their admonitions).
RULE_PAGES = BEST_PRACTICES + ("tutorials/scripting/gdscript/gdscript_styleguide.rst",)

MANUAL_SOURCE = "Godot manual {minor}: {path}"     # the name a cleaned page is stored under (pack.sources())

ADMONITIONS = ("note", "tip", "warning", "important", "danger", "caution", "attention", "hint", "error")
SKIPPED_ADMONITIONS = ("seealso",)
_CONTAINERS = {"tabs", "tab", "group-tab", "container", "only", "rst-class", "admonition"}
_CODE_DIRECTIVES = {"code-block", "code", "sourcecode", "code-tab"}
_IGNORED_DIRECTIVES = {"image", "figure", "video", "toctree", "meta", "csv-table", "list-table", "table", "raw",
                       "include", "math", "contents", "index", "youtube", "graphviz", "rubric", "highlight",
                       "literalinclude", "autosummary", "centered"}
_GD_LANGS = {"gdscript", "gd", "godot"}
DEFAULT_LITERAL_LANG = "gdscript"    # godot-docs' conf.py: highlight_language = "gdscript"

_TOPIC_BY_FOLDER = {"best_practices": "best-practice", "gdscript": "gdscript", "physics": "physics", "2d": "2d",
                    "3d": "3d", "math": "math", "inputs": "input", "performance": "performance",
                    "rendering": "art", "interpolation": "physics-interpolation", "first_2d_game": "tutorial-2d",
                    "first_3d_game": "tutorial-3d"}


# ====================================================================================== pages and fetching


def page_info(path: str) -> dict:
    """{"path", "topic", "mode", "rules", "best_practice", "slug"} for a manual page: from `DEFAULT_PAGES` when it is
    listed there, else guessed from its folder (mode "full"; rules for best_practices pages)."""
    for p, topic, mode in DEFAULT_PAGES:
        if p == path:
            break
    else:
        parts = Path(path).parts
        topic = next((_TOPIC_BY_FOLDER[x] for x in reversed(parts[:-1]) if x in _TOPIC_BY_FOLDER), "manual")
        mode = "full"
    best = "/best_practices/" in f"/{path}"
    return {"path": path, "topic": topic, "mode": mode, "rules": best or path in RULE_PAGES,
            "best_practice": best, "slug": page_slug(path)}


def page_slug(path: str) -> str:
    """A short tag for a page: 'scene_organization', 'gdscript_styleguide'; a numbered tutorial step keeps its
    tutorial's name ('first_2d_game-coding_the_player')."""
    p = Path(path)
    stem = p.stem
    if re.match(r"\d+\.", stem) or p.parent.name in ("first_2d_game", "first_3d_game"):
        bare = re.sub(r"^\d+\.", "", stem)
        return f"{p.parent.name}-{bare}"
    return stem


def default_pages() -> list[str]:
    return [p for p, _, _ in DEFAULT_PAGES]


def list_best_practices(branch: str = "4.8", timeout: float = 300.0) -> list[str]:
    """The pages under tutorials/best_practices/ on a godot-docs branch, asked of the repository itself: a blobless
    clone with no checkout, then `git ls-tree` (no file contents are downloaded). index.rst is left out. Needs git
    and the network to GitHub."""
    tmp = Path(tempfile.mkdtemp(prefix="godot-docs-ls-"))
    try:
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout", "--branch",
                        branch, docs.DOCS_REPO, str(tmp / "d")], check=True, capture_output=True, timeout=timeout)
        out = subprocess.run(["git", "-C", str(tmp / "d"), "ls-tree", "-r", "--name-only", "HEAD",
                              "tutorials/best_practices/"], check=True, capture_output=True, text=True,
                             timeout=timeout).stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return sorted(ln.strip() for ln in out.splitlines()
                  if ln.strip().endswith(".rst") and not ln.strip().endswith("/index.rst"))


def fetch_pages(version: str = VERSION, pages=None, fetcher=None, cache_dir: str | Path | None = None,
                branch: str | None = None, discover: bool = False, lister=None, refresh: bool = False) -> dict:
    """Download (or read from the cache) the manual pages `seed_manual` reads.

    - `pages`: page paths (default `DEFAULT_PAGES`). `discover=True` also asks the repository which pages are under
      tutorials/best_practices/ (`lister(branch)`, default `list_best_practices`) and adds any not listed.
    - `fetcher(url) -> bytes | str`, `cache_dir`, `branch`, `refresh`: as `godot_docs.fetch`, which does the
      downloading (so a page either module fetched is read from the same cache).

    Returns {"version", "branch", "pages": {path: rst}, "missing": [pages that aren't there (404)], "failed":
    [pages that couldn't be downloaded, each with an entry in "errors"], "errors", "urls", "discovered": [pages
    found by discover that weren't listed], "cache_dropped", "from_cache", "downloaded"}. Missing and failed pages
    are listed, not raised; if every download fails with an error (no network), the first error is raised."""
    branch = branch or docs.docs_branch(version)
    want = list(pages) if pages is not None else default_pages()
    discovered: list[str] = []
    if discover:
        for p in (lister or list_best_practices)(branch):
            if p not in want:
                want.append(p)
                discovered.append(p)
    extra = {"refresh": True} if refresh else {}
    data = docs.fetch(version, classes=[], cache_dir=cache_dir, fetcher=fetcher, branch=branch,
                      manual_pages=want, tools=False, **extra)
    return {"version": data["version"], "branch": data["branch"], "pages": data["manual"],
            "missing": list(data.get("manual_missing") or []), "failed": list(data.get("manual_failed") or []),
            "errors": data.get("errors") or [],
            "urls": {k.split(":", 1)[1]: v for k, v in data.get("urls", {}).items() if k.startswith("manual:")},
            "discovered": discovered, "cache_dropped": data.get("cache_dropped") or [],
            "from_cache": data.get("from_cache", 0), "downloaded": data.get("downloaded", 0)}


# ====================================================================================== cleaning inline markup


_LITERAL = re.compile(r"``(.+?)``", re.S)
_ROLE_TARGET = re.compile(r":([\w-]+):`([^`<]*?)\s*<([^`>]*)>`")
_ROLE = re.compile(r":([\w-]+):`([^`]*)`")
_MEMBER_REF = re.compile(r"class_(@?\w+?)_(?:private_)?(?:method|property|signal|constant|annotation|"
                         r"theme_\w+?|enum|operator|constructor)_(\w+)$")


def _role(name: str, text: str) -> str:
    text = text.strip()
    if name == "ref":
        m = _MEMBER_REF.match(text)
        if m:
            return f"{m.group(1)}.{m.group(2)}"
        if text.startswith("class_"):
            return text[len("class_"):]
        if text.startswith("doc_"):
            return text[len("doc_"):].replace("_", " ")
        return text.replace("_", " ")
    if name == "abbr":
        return re.sub(r"\s*\([^)]*\)\s*$", "", text)
    if name == "doc":
        return Path(text).name.replace("_", " ")
    return text


def _clean_plain(s: str) -> str:
    """Inline markup outside ``literals``."""
    s = _ROLE_TARGET.sub(lambda m: m.group(2).strip() or _role(m.group(1), m.group(3)), s)
    s = _ROLE.sub(lambda m: _role(m.group(1), m.group(2)), s)
    s = re.sub(r"`([^`<]+?)\s*<[^`>]+>`__?", r"\1", s)        # `text <url>`_
    s = re.sub(r"`([^`]+)`__?(?!\w)", r"\1", s)                # `text`_ (a named link)
    s = re.sub(r"`([^`]+)`", r"\1", s)                         # `interpreted text`
    s = re.sub(r"\[(?:#\w*|\d+|\*)\]_", "", s)                 # footnote references
    s = re.sub(r"\|[\w-]+\|_?", "", s)                         # substitutions (|image0|)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s, flags=re.S)
    s = re.sub(r"(?<![\w*\\])\*(?![\s*])(.+?)(?<![\s\\])\*(?![\w*])", r"\1", s, flags=re.S)
    s = re.sub(r"\\(.)", r"\1", s)                             # escapes: \_ → _, \* → *
    s = s.replace("\\", "")
    return s


def clean_inline(text: str) -> str:
    """Manual (reStructuredText) inline markup as plain text, the way the docs read in a browser:

    - ``code`` → `code` (kept as written inside: no escapes are undone there);
    - :ref:`text <target>` → text, :ref:`class_Node3D` → Node3D, :ref:`class_Node_method_get_node` →
      Node.get_node, :ref:`doc_physics_introduction` → physics introduction;
    - :kbd:`Ctrl + S`, :menu:`Project > Project Settings`, :button:`Add`, :ui:`…`, :code:`…` → their text;
      :abbr:`API (Application Programming Interface)` → API; :doc:`../x/some_page` → some page;
    - `text <url>`_ → text; **bold** and *emphasis* → their text; |substitutions| and footnote references
      removed; backslash escapes undone (snake\\_case → snake_case);
    - runs of whitespace as one space."""
    s = text or ""
    out, pos = [], 0
    for m in _LITERAL.finditer(s):
        out.append(_clean_plain(s[pos:m.start()]))
        out.append("`" + re.sub(r"\s+", " ", m.group(1)) + "`")
        pos = m.end()
    out.append(_clean_plain(s[pos:]))
    return re.sub(r"\s+", " ", "".join(out)).strip()


# ====================================================================================== parsing a page

_UNDERLINE_CHARS = set("=-~^\"'`#*+:._")


def _indent(line: str) -> int:
    return len(line.expandtabs(8)) - len(line.expandtabs(8).lstrip(" "))


def _is_rule_line(s: str) -> bool:
    s = s.rstrip()
    return len(s) >= 3 and len(set(s)) == 1 and s[0] in _UNDERLINE_CHARS


def _underlines(line: str, title: str) -> bool:
    return _is_rule_line(line) and len(line.rstrip()) >= max(3, len(title.rstrip()) - 1)


def _dedent(lines: list[tuple[int, str]], n: int | None = None) -> list[tuple[int, str]]:
    """Lines with `n` columns of indentation removed (default: the smallest indentation of a non-blank line). Only
    spaces are removed, so tabs inside code stay as written."""
    if n is None:
        ind = [_indent(t) for _, t in lines if t.strip()]
        n = min(ind) if ind else 0
    out = []
    for no, t in lines:
        k = 0
        while k < len(t) and k < n and t[k] == " ":
            k += 1
        if k < n and t[k:k + 1] == "\t":     # a tab counts for the rest of the indentation
            k += 1
        out.append((no, t[k:]))
    return out


def _take_block(lines: list[tuple[int, str]], i: int, min_indent: int) -> int:
    """The index just past the block starting at `i`: lines that are blank or indented at least `min_indent`,
    trailing blank lines left out."""
    j, last = i, i
    while j < len(lines):
        t = lines[j][1]
        if t.strip():
            if _indent(t) < min_indent:
                break
            last = j + 1
        j += 1
    return last


_BULLET = re.compile(r"(?:[-*+\u2022]|\d+[.)]|#\.|\(\d+\))(?: +|$)")
_DIRECTIVE = re.compile(r"\.\.\s+([\w:-]+?)\s*::(?:\s+(.*))?$")


def _code_lang(code: str) -> str:
    """The language of a `::` literal block. The manual's default is GDScript (godot-docs' conf.py), but some
    literal blocks are shell commands, program output, lists or scene files; those are told apart by their lines:
    "shell", "other" (C-like code), "text", else "gdscript". A block of comments only is GDScript (the style
    guide's comment-spacing examples)."""
    lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
    if lines and all(ln.startswith("#") for ln in lines):
        return DEFAULT_LITERAL_LANG
    first = [ln for ln in lines if not ln.startswith("#")][:3]
    head = first[0] if first else ""
    if re.match(r"(?:\$ |git |scons|godot(?:\.\w+)? |cd |pip |python |fsutil |Enable-|sudo |apt |brew |"
                r"\./|export |set |npm |dotnet |mkdir |chmod )", head):
        return "shell"
    if re.search(r"^\s*(?:#include|using System|public |private |void \w+\(|int main|for \(int|std::)", code, re.M):
        return "other"
    if re.search(r"^\s*\[(gd_scene|gd_resource|ext_resource|sub_resource|node|application|input)\b", code, re.M):
        return "text"
    if re.match(r"\d+\.\s", head):
        return "text"                                    # a numbered list ("01. @tool, @icon…")
    if not re.search(r"^\s*(?:[\w.$\[\]\"'/%]+\s*(?:[-+*/%]?=|:=)|[\w.$]+\s*\(|(?:extends|func|var|const|signal|"
                     r"enum|class|class_name|if|elif|else|for|while|match|return|await|static|pass|break|"
                     r"continue)\b|@\w+|[\[{\]}(]|\w+\s*:\s*[\w\[]|\$\w|-?(?:0[xb])?[\d_]+(?:\.[\d_]+)?\b)",
                     code, re.M):
        return "text"
    return DEFAULT_LITERAL_LANG


_OPTION = re.compile(r"\s*:[\w-]+:(?:\s|$)")     # a directive option line (":linenos:"), not a role (":ref:`x`")


def _code_body(body: list[tuple[int, str]]) -> str:
    """A code directive's body as code: the option lines right under the directive (`:linenos:`) taken off, then
    dedented, blank edges trimmed, trailing spaces removed."""
    k = 0
    while k < len(body) and body[k][1].strip() and _OPTION.match(body[k][1]):
        k += 1
    text = "\n".join(t for _, t in _dedent(body[k:])).strip("\n")
    return "\n".join(ln.rstrip() for ln in text.split("\n"))


class _State:
    def __init__(self):
        self.title = ""
        self.heading = ""
        self.next_class = None
        self.literal_lang = DEFAULT_LITERAL_LANG
        self.skipped: dict[str, int] = {}

    def skip(self, what: str, n: int = 1):
        self.skipped[what] = self.skipped.get(what, 0) + n


def _example(state: _State) -> str | None:
    cls = state.next_class or ""
    state.next_class = None
    if "code-example-good" in cls:
        return "good"
    if "code-example-bad" in cls:
        return "bad"
    return None


def _parse(lines: list[tuple[int, str]], ctx: tuple, out: list, state: _State, top: bool):
    n = len(lines)
    i = 0
    while i < n:
        no, ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        ind = _indent(ln)
        if ind > 0:                                   # an indented block with no "::" before it: a block quote
            j = _take_block(lines, i, 1)
            _parse(_dedent(lines[i:j]), ctx + ("quote",), out, state, False)
            i = j
            continue
        if top and _is_rule_line(s) and i + 2 < n and lines[i + 1][1].strip() \
                and _is_rule_line(lines[i + 2][1].strip()) and not lines[i + 1][1].startswith(" " * 4):
            _heading(lines[i + 1][1].strip(), no + 1, out, state)          # an over- and underlined title
            i += 3
            continue
        if top and i + 1 < n and not s.startswith(".. ") and not _is_rule_line(s) \
                and _underlines(lines[i + 1][1].strip(), s) and _indent(lines[i + 1][1]) == 0:
            _heading(s, no, out, state)
            i += 2
            continue
        if _is_rule_line(s) and len(s) >= 4 and not re.fullmatch(r"=+", s):   # a transition line
            i += 1
            continue
        if s == ".." or s.startswith(".. "):
            j = _take_block(lines, i + 1, 1)
            m = _DIRECTIVE.match(s)
            if m:
                _directive(m.group(1).lower(), (m.group(2) or "").strip(), lines[i + 1:j], no, ctx, out, state)
            else:
                state.skip("labels and comments")
            i = j
            continue
        if s.startswith("+-") or s.startswith("+="):
            j = i
            while j < n and lines[j][1].strip()[:1] in ("+", "|"):
                j += 1
            _table([t.rstrip() for _, t in lines[i:j]], no, ctx, out, state)
            i = j
            continue
        if re.fullmatch(r"=+(\s+=+)+", s):
            j, rules = i + 1, 1
            while j < n and rules < 3:
                if re.fullmatch(r"=+(\s+=+)+", lines[j][1].strip()):
                    rules += 1
                j += 1
            state.skip("simple tables (kept in the page text only)")
            out.append({"kind": "simple_table", "text": "\n".join(t.rstrip() for _, t in lines[i:j]), "line": no,
                        "heading": state.heading, "ctx": ctx})
            i = j
            continue
        if top and re.match(r":[\w-]+:(\s|$)", s) and not _ROLE.match(s):
            state.skip("page fields")
            i += 1
            continue
        m = _BULLET.match(ln)
        if m:
            col = m.end() if ln[m.end() - 1:m.end()] == " " else m.end() + 1
            j = i + 1
            while j < n:
                t = lines[j][1]
                if t.strip() and _indent(t) < max(1, min(col, 2)):
                    break
                if not t.strip():
                    k = j
                    while k < n and not lines[k][1].strip():
                        k += 1
                    if k >= n or _indent(lines[k][1]) < max(1, min(col, 2)):
                        break
                j += 1
            item = [(no, ln[m.end():])] + _dedent(lines[i + 1:j], col)
            sub: list[dict] = []
            _parse(item, ctx + ("bullet",), sub, state, False)
            first = sub[0] if sub and sub[0]["kind"] == "para" else None
            if first is not None:
                first["kind"] = "bullet"
                first["marker"] = m.group(0).strip()
            out.extend(sub)
            i = j
            continue
        # A paragraph: lines up to a blank line, a directive, a list item or a heading.
        j = i + 1
        while j < n:
            t = lines[j][1]
            ts = t.strip()
            if not ts or _indent(t) > 0 or ts.startswith(".. ") or ts == ".." or _BULLET.match(t) \
                    or ts.startswith(("+-", "+=")) \
                    or (top and j + 1 < n and _underlines(lines[j + 1][1].strip(), ts) and not _is_rule_line(ts)):
                break
            j += 1
        raw = " ".join(t.strip() for _, t in lines[i:j])
        literal = raw.endswith("::")
        if literal:
            raw = raw[:-2].rstrip() if (raw == "::" or raw.endswith(" ::")) else raw[:-1]
        if raw.strip():
            text = clean_inline(raw)
            if text:
                out.append({"kind": "para", "raw": raw, "text": text, "line": no, "heading": state.heading,
                            "ctx": ctx})
            if not literal:
                state.next_class = None
        i = j
        if literal:
            while i < n and not lines[i][1].strip():
                i += 1
            if i < n and _indent(lines[i][1]) > 0:
                j = _take_block(lines, i, 1)
                code = _code_body(lines[i:j])
                lang = _code_lang(code) if state.literal_lang == DEFAULT_LITERAL_LANG else state.literal_lang
                out.append({"kind": "code", "lang": lang, "code": code, "line": lines[i][0], "heading": state.heading,
                            "ctx": ctx, "example": _example(state), "how": "literal"})
                i = j


def _heading(text: str, no: int, out: list, state: _State):
    text = clean_inline(text)
    first = not state.title
    if first:
        state.title = text
    state.heading = text
    state.next_class = None
    out.append({"kind": "heading", "text": text, "line": no, "heading": text, "ctx": (), "title": first})


def _directive(name: str, args: str, body: list[tuple[int, str]], no: int, ctx: tuple, out: list, state: _State):
    if name in ADMONITIONS or name == "admonition":
        k = 0
        while k < len(body) and body[k][1].strip() and _OPTION.match(body[k][1]):
            k += 1                                     # options (":class: …") are not text
        content = ([(no, args)] if args and name != "admonition" else []) + _dedent(body[k:])
        kind = name if name != "admonition" else "note"
        block = {"kind": "admonition", "admonition": kind, "line": no, "heading": state.heading, "ctx": ctx,
                 "title": clean_inline(args) if name == "admonition" else ""}
        out.append(block)
        sub: list[dict] = []
        _parse(content, ctx + (f"admonition:{kind}",), sub, state, False)
        parts, fact_parts = [], []
        for k, b in enumerate(sub):
            if b["kind"] not in ("para", "bullet") or not b["text"]:
                continue
            text = b["text"]
            if b["kind"] == "para" and _BOLD_ONLY.fullmatch(b.get("raw", "").strip()) and text[-1] not in ".!?:;":
                text += "."                    # a bold title paragraph: a sentence of its own, not run into the next
            parts.append(text)
            nxt = sub[k + 1] if k + 1 < len(sub) else None
            if text.endswith(":") and (nxt is None or nxt["kind"] != "bullet"):
                fact_parts.append(_code_intro_fixed(text))     # it introduces code (or a picture) the fact won't carry
            else:
                fact_parts.append(text)
        block["paragraphs"] = parts
        block["text"] = " ".join(parts)
        block["fact_paragraphs"] = fact_parts
        out.extend(sub)
        return
    if name in SKIPPED_ADMONITIONS:
        state.skip(f"{name} blocks")
        return
    if name in _CODE_DIRECTIVES:
        lang = (args.split()[0].lower() if args.split() else DEFAULT_LITERAL_LANG)
        code = _code_body(body)
        if code.strip():
            out.append({"kind": "code", "lang": lang, "code": code, "line": no, "heading": state.heading, "ctx": ctx,
                        "example": _example(state), "how": name})
        return
    if name == "rst-class":
        state.next_class = args
        if any(t.strip() for _, t in body):
            _parse(_dedent(body), ctx, out, state, False)
        return
    if name == "highlight":
        state.literal_lang = (args.split()[0].lower() if args.split() else DEFAULT_LITERAL_LANG)
        return
    if name in _CONTAINERS:
        _parse(_dedent(body), ctx + (name,), out, state, False)
        return
    if name in _IGNORED_DIRECTIVES:
        state.skip(f"{name} directives")
        return
    state.skip(f"directives not understood ({name})")


_BOLD_ONLY = re.compile(r"\*\*[^*]+\*\*")


def _code_intro_fixed(text: str) -> str:
    """An admonition paragraph ending in a colon that introduces code (or a picture) the fact won't carry, as the
    fact says it: its last sentence left out when that sentence only points at what follows ("For example, the
    following code will cause an infinite recursion:", "For example:", "Will print:"), else the colon made a full
    stop ("You can also simplify the code by using the `is not` operator."). '' when nothing is left."""
    sents = docs._sentences(text)
    last = sents[-1] if sents else text
    if _POINTS_AWAY.search(last) or _CLAUSE_END_COLON.search(last) or len(last.split()) < 4:
        return " ".join(sents[:-1]).strip()
    return text[:-1].rstrip() + "."


def _table(lines: list[str], no: int, ctx: tuple, out: list, state: _State):
    try:
        header, rows = docs.parse_grid_table(lines)
    except Exception:                 # noqa: BLE001  (a malformed table: kept as text, counted)
        header, rows = [], []
    out.append({"kind": "table", "header": [clean_inline(h) for h in header],
                "rows": [[clean_inline(c) for c in r["cells"]] for r in rows], "line": no, "heading": state.heading,
                "ctx": ctx, "raw": "\n".join(lines)})


def parse_page(rst: str) -> dict:
    """One manual page, read: {"title", "blocks", "skipped"}.

    `blocks` is the page in reading order, each {"kind", "text"?, "heading" (the section it is in), "line" (1-based,
    in the RST), "ctx" (what it is inside: "bullet", "admonition:note", "tabs", "quote"…)}. Kinds:

    - "heading" (the title is the first), "para", "bullet" (the first paragraph of a list item; "marker" is its
      bullet or number);
    - "admonition": {"admonition" (note, tip, warning…), "paragraphs", "text"}; the blocks inside it follow it,
      with "admonition:<kind>" in their ctx;
    - "code": {"lang", "code", "example" ("good"/"bad" when the style guide marks it, else None), "how"};
    - "table": {"header", "rows"} (grid tables, cells cleaned); "simple_table": {"text"}.

    `skipped` counts what wasn't read: images and figures, `seealso` blocks, labels and comments, directives this
    reader doesn't know."""
    state = _State()
    out: list[dict] = []
    lines = [(i + 1, t.rstrip("\r")) for i, t in enumerate((rst or "").replace("\r\n", "\n").split("\n"))]
    _parse(lines, (), out, state, True)
    return {"title": state.title, "blocks": out, "skipped": dict(state.skipped)}


def _render(b: dict) -> str | None:
    """A block as it appears in the cleaned page text (None: not shown)."""
    inside_adm = any(c.startswith("admonition:") for c in b["ctx"])
    k = b["kind"]
    if k == "heading":
        return None
    if k in ("para", "bullet", "table", "simple_table") and inside_adm:
        return None                       # already in the admonition's own line
    depth = sum(1 for c in b["ctx"] if c == "bullet")
    pad = "  " * max(0, depth - 1)
    if k == "para":
        return pad + b["text"]
    if k == "bullet":
        return pad + "- " + b["text"]
    if k == "admonition":
        if not b["text"]:
            return None
        label = b["admonition"].capitalize() + (f" ({b['title']})" if b.get("title") else "")
        return f"{label}: {b['text']}"
    if k == "code":
        if b["lang"] not in _GD_LANGS:
            return None
        return "```gdscript\n" + b["code"] + "\n```"
    if k == "table":
        rows = ([b["header"]] if b["header"] else []) + b["rows"]
        return "\n".join(" | ".join(r) for r in rows)
    if k == "simple_table":
        return "\n".join(clean_inline(ln) for ln in b["text"].splitlines() if not re.fullmatch(r"[=\s]+", ln))
    return None


def page_sections(parsed: dict) -> list[dict]:
    """The cleaned page split at its headings: [{"part", "heading", "text"}], text as plain as the docs read
    (`clean_inline`), admonitions as "Note: …", GDScript code in ```gdscript fences, other languages left out,
    tables as "cell | cell" rows. A heading with nothing under it makes no section."""
    sections: list[dict] = []
    heading, buf = parsed["title"], []
    for b in parsed["blocks"]:
        if b["kind"] == "heading":
            if buf:
                sections.append({"heading": heading, "text": "\n\n".join(buf)})
            heading, buf = b["text"], []
            continue
        r = _render(b)
        if r:
            buf.append(r)
    if buf:
        sections.append({"heading": heading, "text": "\n\n".join(buf)})
    return [{"part": i, **s} for i, s in enumerate(sections, 1)]


def page_text(parsed: dict) -> str:
    """The whole cleaned page: its title, then each section's heading and text (see `page_sections`)."""
    out = [f"# {parsed['title']}"] if parsed["title"] else []
    for s in page_sections(parsed):
        if s["heading"] and s["heading"] != parsed["title"]:
            out.append(f"## {s['heading']}")
        out.append(s["text"])
    return "\n\n".join(out) + "\n"


# ====================================================================================== facts


# What makes a sentence a rule. "should", "recommended" and "use … instead" anywhere; "never", "always", "avoid"
# and "prefer" only where they prescribe ("You should always…", "Never…", "try to avoid…"), not where they
# describe ("The scene is always an extension of…", "strategies to avoid wasting memory"); "don't" only leading.
_RULE_WORDS = re.compile(r"\b(?:should(?:n't| not)?|recommend(?:s|ed)?)\b|\buse\b[^.;]{0,80}?\binstead\b", re.I)
_RULE_ADVERB = re.compile(r"\b(?:should|you|one|we|please|best to|better to|try to|important to)\s+"
                          r"(?:always|never|avoid|prefer)\b", re.I)
_IMPERATIVE = re.compile(r"(?:Use|Don't|Do not|Never|Always|Avoid|Prefer|Keep|Put|Write|Surround|Indent|Name|"
                         r"Prepend|Place|Declare|Group|Separate|Include|Omit|Store|Favor|Favour|Only use|Be careful|"
                         r"Make sure|Ensure)\b")
_STRONG = re.compile(r"^(?:Never|Always|Don't|Do not|Avoid|Prefer|Use|Only use|Make sure|Ensure|Be careful)\b|"
                     r"\b(?:should(?:n't| not)?|never|always)\b", re.I)
_PRONOUN_START = re.compile(r"(?:This|That|These|Those|It|Its|It's|They|Them|Such|Doing so|Otherwise|Here|Then|"
                            r"Also|Instead|However|But|And|Or|So|Thus|Hence|As such|In this case|In that case|"
                            r"Following that|After that|Next|Finally|First|Second|Third|Again|Likewise|Similarly|"
                            r"If (?:not|so|they|it|this|that|these|those)|You can use (?:that|this|these|it))\b")
_POINTS_AWAY = re.compile(r"\b(?:the following|as follows|below|above|this example|the example|these examples|"
                          r"previous (?:section|example|lesson|part|tutorial)|next (?:section|lesson|part)|"
                          r"this tutorial|this page|this article|this lesson|like this|in this series|here|"
                          r"start by reading|please read|comes? next|these (?:guidelines|rules|conventions|steps|"
                          r"instructions))\b", re.I)
_POINTER_NOTE = re.compile(r"(?:See|Read|Check out|For more (?:information|details)(?: on [^,.]+)?,? (?:see|read|"
                           r"check))\b", re.I)
# A one-sentence note that only sends the reader elsewhere, wherever the pointer sits in it ("Documentation about
# exports has been moved to …", "If this is your first time…, please read …", "For a detailed overview of …, see …",
# "…, you can see an explanation of … at …"). A sentence that says something and then adds ", see X." is kept.
_POINTER_ANY = re.compile(r"\bhas been moved to\b|\bplease (?:read|see|refer to)\b|"
                          r"^(?:For|To learn|To find out|To read)\b[^.]*?,\s*(?:see|read|check out|refer to)\b|"
                          r"\byou can (?:see|read|find) (?:an? |the )?(?:explanation|overview|introduction|tutorial|"
                          r"guide|description)\b", re.I)
_EXCEPTION = re.compile(r"\bexceptions?\b", re.I)
_CLAUSE_END_COLON = re.compile(r"\b(?:following|follows|this|these|example|examples|like|below|code|snippet|"
                               r"script|so|e\.g\.|i\.e\.|such as|instance)\s*:$", re.I)


def _fact_id(f: dict) -> str:
    return "gm-" + hashlib.sha1((fact_key(f) or f.get("statement", "")).encode("utf-8")).hexdigest()[:12]


_MADE_FIELDS = ("subject", "relation", "object", "statement", "aliases", "kind", "source", "tags")


def _made(f: dict) -> str:
    """A fingerprint of the parts of a fact this module writes (subject, relation, object, statement, aliases, kind,
    source, tags), stored as `manual["made"]`: if a stored fact no longer matches its own fingerprint, someone
    edited it."""
    body = {k: (f.get(k) or ([] if k in ("aliases", "tags") else None)) for k in _MADE_FIELDS}
    return hashlib.sha1(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def _history_edits(pack: Pack) -> set[str]:
    """Ids of facts that pack.json's history says someone other than this module changed."""
    out = set()
    for h in pack.meta.get("history") or []:
        m = re.match(r"changed fact (\S+?):", str(h.get("what") or ""))
        if m and h.get("by") != ADDED_BY:
            out.add(m.group(1))
    return out


def _edited(f: dict, history_edits: set[str]) -> bool:
    """Whether a stored manual fact was changed by someone after this module wrote it: its statement (or triple) no
    longer gives its id, its fingerprint (`manual["made"]`) no longer matches, or (facts written before
    fingerprints) the history says it was changed."""
    if _fact_id(f) != f.get("id"):
        return True
    made = (f.get("manual") or {}).get("made")
    if made:
        return _made(f) != made
    return f.get("id") in history_edits


def _words(s: str) -> set[str]:
    return set(comparable(s).split())


def _similar(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def _admonition_pieces(paragraphs: list[str], fact_paragraphs: list[str], limit: int) -> list[tuple[str, str]]:
    """An admonition as (statement, span) pieces of at most `limit` characters of statement, split at paragraph
    boundaries and, for a paragraph longer than the limit, at sentence boundaries (a single sentence longer than
    that stays whole). Each statement is made of `fact_paragraphs` (the paragraphs as a fact says them: see
    `_code_intro_fixed`); its span is the same stretch of `paragraphs`, as the cleaned page shows it, so the span is
    always a quote."""
    units: list[tuple[str, str]] = []          # (as the fact says it, as the page shows it); "" = left out
    for orig, fact in zip(paragraphs, fact_paragraphs):
        if len(fact) <= limit:
            units.append((fact, orig))
            continue
        fs, os_ = docs._sentences(fact), docs._sentences(orig)
        if len(os_) == len(fs):
            units += list(zip(fs, os_))
        elif len(os_) == len(fs) + 1:          # the last sentence was left out of the fact
            units += list(zip(fs, os_)) + [("", os_[-1])]
        else:
            units += [(x, x) for x in fs]
    pieces: list[tuple[str, str]] = []
    cur_f: list[str] = []
    cur_o: list[str] = []
    pending: list[str] = []
    for f, o in units:
        if not f:
            if cur_f:
                pending.append(o)              # inside a piece's span only if more of the piece follows
            continue
        if cur_f and len(" ".join(cur_f)) + 1 + len(f) > limit:
            pieces.append((" ".join(cur_f), " ".join(cur_o)))
            cur_f, cur_o, pending = [f], [o], []
        else:
            cur_f.append(f)
            cur_o += pending + [o]
            pending = []
    if cur_f:
        pieces.append((" ".join(cur_f), " ".join(cur_o)))
    return pieces


def _ref(title: str, section: str) -> str:
    where = title if not section or section == title else f"{title} › {section}"
    return f"Godot docs: {where} ({LICENSE_MANUAL})"


def _anchor(section: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (section or "").lower()).strip("-")


class _PageFacts:
    """Builds the facts for one page (shared bits: source, tags, ids)."""

    def __init__(self, path: str, parsed: dict, version: str, branch: str, file_url: str | None):
        self.path, self.parsed, self.version = path, parsed, version
        self.minor = docs.minor(version)
        self.info = page_info(path)
        self.title = parsed["title"] or Path(path).stem
        self.branch = branch
        self.file_url = file_url or docs.manual_url(path, branch)

    def make(self, section: str, relation: str, statement: str, span: str, tag: str, meta: dict,
             subject: str | None = None, obj: str = "", aliases: list[str] | None = None) -> dict:
        section = section or self.title
        url = docs.manual_page(self.path, self.branch)
        if section != self.title and _anchor(section):
            url += "#" + _anchor(section)
        tags = ["godot", self.minor, "manual", self.info["slug"]]
        if self.info["best_practice"]:
            tags.append("best-practice")
        tags += [tag, self.info["topic"]]
        al = list(aliases or [])
        if self.title != (subject or section) and self.title not in al:
            al.append(self.title)
        f = {"subject": subject or section, "relation": relation, "object": obj, "statement": statement,
             "kind": "new", "aliases": al,
             "source": {"kind": "doc", "ref": _ref(self.title, section), "url": url, "file": self.file_url,
                        "path": self.path, "section": section, "span": span, "license": LICENSE_MANUAL},
             "manual": {"page": self.path, "page_title": self.title, "section": section,
                        "best_practice": self.info["best_practice"], "topic": self.info["topic"], **meta},
             "status": "confirmed", "confidence": 1.0, "added_by": ADDED_BY,
             "tags": list(dict.fromkeys(t for t in tags if t))}
        f["id"] = _fact_id(f)
        f["manual"]["made"] = _made(f)
        return f


def admonition_facts(path: str, parsed: dict, version: str = VERSION, branch: str | None = None,
                     report: dict | None = None, file_url: str | None = None,
                     max_chars: int = MAX_STATEMENT_CHARS) -> list[dict]:
    """A fact per note, tip, warning, important and danger block on a parsed page (`parse_page`): subject the
    section heading, statement the admonition's cleaned prose, span that prose as the cleaned page shows it. A
    sentence that only introduces the admonition's code (now a sample) is left out of the statement, and a colon
    that introduced it becomes a full stop (`_code_intro_fixed`). One longer than `max_chars` is split into parts
    at paragraph (then sentence) boundaries, each its own fact (`manual.part` = "1/2"…), so nothing is cut. An
    admonition with no prose (only code or an image) makes no fact (counted); nor does a one-sentence note that only
    points to another page (recorded under "only points to another page")."""
    rep = _report(report)
    pf = _PageFacts(path, parsed, version, branch or docs.minor(version), file_url)
    out = []
    for b in parsed["blocks"]:
        if b["kind"] != "admonition":
            continue
        fact_paras = b.get("fact_paragraphs", b["paragraphs"])
        if not b["text"] or not any(fact_paras):
            _count(rep, "admonitions with no prose (no fact)")
            if b["text"]:
                _drop(rep, "only introduces code (the code is a sample)", f"admonitions {path}", b["text"])
            continue
        if len(docs._sentences(b["text"])) == 1 and (_POINTER_NOTE.match(b["text"]) or _POINTER_ANY.search(b["text"])):
            _drop(rep, "only points to another page", f"admonitions {path}", b["text"])
            continue
        if fact_paras != b["paragraphs"]:
            _count(rep, "admonition sentences introducing code left out of the fact (or their colon made a full stop)")
        pieces = _admonition_pieces(b["paragraphs"], fact_paras, max_chars)
        if len(pieces) > 1:
            _count(rep, f"admonitions longer than {max_chars} characters split into parts")
        for k, (statement, span) in enumerate(pieces, 1):
            meta = {"type": "manual-note", "admonition": b["admonition"], "line": b["line"]}
            if len(pieces) > 1:
                meta["part"] = f"{k}/{len(pieces)}"
            out.append(pf.make(b["heading"], b["admonition"], statement, span, b["admonition"], meta))
        _count(rep, f"admonition facts: {b['admonition']}", len(pieces))
    return out


def _rule_problem(text: str, from_: str) -> str | None:
    """Why a candidate rule sentence can't be a fact on its own, or None."""
    if text.rstrip("\"')]*_ ").endswith("?"):
        return "a question, not a rule"
    if text.startswith(("...", "…")) or text[:1].islower():
        return "a fragment of a longer sentence"
    if len(text) < MIN_RULE_CHARS or len(text.split()) < MIN_RULE_WORDS:
        return "too short to stand alone"
    if len(text) > MAX_RULE_CHARS:
        return f"longer than {MAX_RULE_CHARS} characters (a paragraph, not a rule)"
    if from_ == "sentence" and _PRONOUN_START.match(text):
        return "starts with a word that needs the sentence before it"
    if _POINTS_AWAY.search(text):
        return "points at text or code around it"
    if text.endswith(":") and _CLAUSE_END_COLON.search(text):
        return "introduces code or a list"
    return None


def is_rule(text: str) -> bool:
    """Whether a sentence or list item states a rule: "should", "recommended" or "use … instead" anywhere;
    "always", "never", "avoid" or "prefer" where they prescribe ("you should always…", "try to avoid…"); or it
    starts with an imperative ("Use…", "Don't…", "Never…", "Keep…", "Prefer…", "Surround…")."""
    return bool(_RULE_WORDS.search(text) or _RULE_ADVERB.search(text) or _IMPERATIVE.match(text))


def rule_facts(path: str, parsed: dict, version: str = VERSION, branch: str | None = None,
               report: dict | None = None, file_url: str | None = None, max_rules: int = MAX_RULES_PER_PAGE,
               existing: list[dict] | None = None) -> list[dict]:
    """Facts from the rules a best-practice or style page states outside its admonitions: list items, and
    sentences of paragraphs, that `is_rule` says state a rule ("should", "avoid", "prefer", "don't", "never",
    "always", "use … instead", "recommended", or a leading imperative such as "Use…" or "Keep…"). A sentence
    right after one that names an exception ("Exceptions to this rule are arrays, dictionaries, and enums.") keeps
    that sentence in front of it.

    Each is checked by `_rule_problem` (dropped with the reason when it can't stand alone), compared with the facts
    already kept (`existing` and earlier rules: a near-duplicate, `NEAR_DUPLICATE` word overlap, is dropped), and
    at most `max_rules` are kept, the strongest first (an imperative or should/never/always before a softer
    sentence; ties in page order). The rest are listed in `report["rules_over_cap"][path]`. A rule ending in a
    colon that is a whole sentence ("Surround functions … with two blank lines:") ends in a full stop instead; the
    span keeps the colon."""
    rep = _report(report)
    pf = _PageFacts(path, parsed, version, branch or docs.minor(version), file_url)
    kept_text = [f["statement"] for f in existing or []]
    cands = []
    order = 0
    for b in parsed["blocks"]:
        if b["kind"] not in ("para", "bullet") or any(c.startswith("admonition:") for c in b["ctx"]):
            continue
        if b["kind"] == "bullet":
            units = [(b["text"], "bullet", "")]
        else:
            sents = docs._sentences(b["text"])
            # "Exceptions to this rule are arrays… Use a single indentation level…": the exception goes with it.
            units = [(st, "sentence", sents[k - 1] if k and _EXCEPTION.search(sents[k - 1]) else "")
                     for k, st in enumerate(sents)]
        for text, from_, before in units:
            text = text.strip()
            if not is_rule(text):
                continue
            order += 1
            why = _rule_problem(text, from_)
            if why:
                _drop(rep, why, f"rules {path}", text)
                continue
            if before and not is_rule(before):
                text = f"{before.strip()} {text}"
            statement = text[:-1].rstrip() + "." if text.endswith(":") else text
            strength = 0 if (_STRONG.search(text) or _IMPERATIVE.match(text)) else 1
            cands.append((strength, order, b, statement, text, from_))
    chosen, over = [], []
    for strength, order, b, statement, span, from_ in sorted(cands, key=lambda c: (c[0], c[1])):
        dup = next((t for t in kept_text if comparable(t) == comparable(statement)
                    or _similar(t, statement) >= NEAR_DUPLICATE), None)
        if dup is not None:
            _drop(rep, "near-duplicate of a fact already kept", f"rules {path}", {"rule": statement, "kept": dup})
            continue
        if len(chosen) >= max_rules:
            over.append(statement)
            continue
        kept_text.append(statement)
        chosen.append((order, b, statement, span, from_))
    if over:
        rep.setdefault("rules_over_cap", {})[path] = over
        _count(rep, f"rule sentences over the cap of {max_rules} per page (listed in rules_over_cap)", len(over))
    out = []
    for order, b, statement, span, from_ in sorted(chosen, key=lambda c: c[0]):
        out.append(pf.make(b["heading"], "rule", statement, span, "rule",
                           {"type": "manual-rule", "from": from_, "line": b["line"]}))
    _count(rep, "rule facts", len(out))
    return out


def table_facts(path: str, parsed: dict, version: str = VERSION, branch: str | None = None,
                report: dict | None = None, file_url: str | None = None) -> list[dict]:
    """A fact per row of a naming-convention table (a grid table whose second column is "Convention", as in the
    style guide): "In GDScript, file names use snake_case (for example `yaml_parser.gd`)." Its span is the row as
    the cleaned page shows it ("File names | snake_case | `yaml_parser.gd`"). Other tables are counted."""
    rep = _report(report)
    pf = _PageFacts(path, parsed, version, branch or docs.minor(version), file_url)
    out = []
    for b in parsed["blocks"]:
        if b["kind"] != "table":
            continue
        head = [h.lower() for h in b["header"]]
        if len(head) < 2 or head[1] != "convention":
            _count(rep, "tables not made into facts")
            continue
        for row in b["rows"]:
            if len(row) < 2 or not row[0] or not row[1]:
                continue
            what, conv = row[0], row[1]
            example = row[2] if len(row) > 2 and row[2] else ""
            statement = f"In GDScript, {what[0].lower() + what[1:]} use {conv}" + \
                        (f" (for example {example})." if example else ".")
            out.append(pf.make(b["heading"], "naming convention", statement, " | ".join(row), "naming",
                               {"type": "manual-naming", "what": what, "convention": conv, "example": example,
                                "line": b["line"]},
                               subject=f"GDScript {what[0].lower() + what[1:]}", obj=conv))
        _count(rep, "naming convention facts", len(b["rows"]))
    return out


def facts_from_page(path: str, rst: str, version: str = VERSION, branch: str | None = None,
                    report: dict | None = None, file_url: str | None = None,
                    max_rules: int = MAX_RULES_PER_PAGE, parsed: dict | None = None) -> list[dict]:
    """Every fact `seed_manual` makes from one page: admonitions, then naming-table rows, then (on `RULE_PAGES`
    and best_practices pages) rule sentences, near-duplicates of the earlier facts left out."""
    rep = _report(report)
    parsed = parsed or parse_page(rst)
    info = page_info(path)
    facts = admonition_facts(path, parsed, version, branch, rep, file_url)
    facts += table_facts(path, parsed, version, branch, rep, file_url)
    if info["rules"] and info["mode"] == "full":
        facts += rule_facts(path, parsed, version, branch, rep, file_url, max_rules=max_rules, existing=facts)
    return facts


# ====================================================================================== code samples


# Godot 3 calls a lenient fragment check can't see: Godot checks a call against its receiver's class, and a receiver
# the snippet doesn't define (`effect.interpolate_property(...)`) is only listed as unresolved, as is a removed global
# function (`rand_range()`). (pattern, hint; "{0}" is the name found.) `godot.godot3_idioms`' strong hits count too.
GODOT3_CALLS = (
    (r"\.((?:interpolate|follow|targeting)_(?:property|method)|interpolate_(?:deferred_)?callback)\s*\(",
     "Tween.{0}() is Godot 3 (Tween was a node): in Godot 4 write create_tween().tween_property() (or "
     "tween_method(), tween_callback())."),
    (r"(?<![\w.])(rand_range)\s*\(", "{0}() is Godot 3: use randf_range()."),
    (r"(?<![\w.])(stepify)\s*\(", "{0}() is Godot 3: use snapped()."),
    (r"(?<![\w.])(deg2rad|rad2deg)\s*\(", "{0}() is Godot 3: use deg_to_rad() / rad_to_deg()."),
    (r"(?<![\w.])(range_lerp)\s*\(", "{0}() is Godot 3: use remap()."),
    (r"(?<![\w.])(funcref)\s*\(", "{0}() is Godot 3: use a Callable (Callable(object, \"method\") or object.method)."),
    (r"\.(linear_interpolate)\s*\(", "{0}() is Godot 3: use lerp()."),
    (r"\.(set_cellv|get_cellv)\s*\(", "TileMap.{0}() is Godot 3: use set_cell() / get_cell_source_id() (with a layer)."),
    (r"\.((?:is|set|get)_network_master)\s*\(",
     "{0}() is Godot 3: use is_multiplayer_authority() / set_multiplayer_authority() / get_multiplayer_authority()."),
    (r"\.(xform(?:_inv)?)\s*\(", "Transform.{0}() is Godot 3: multiply instead (transform * vector)."),
)
_GODOT3_CALLS = [(re.compile(p), h) for p, h in GODOT3_CALLS]


def godot3_calls(code: str) -> list[dict]:
    """Godot 3 calls in `code` that a lenient check can miss (`GODOT3_CALLS`), plus `godot.godot3_idioms`' strong
    hits: [{"line", "found", "hint"}]. Strings and comments are not read, and a name the snippet declares itself
    (its own `func rand_range()`) doesn't count."""
    t = gd._code_only(code or "")
    declared = gd._declared(t)
    out, seen = [], set()
    for n, ln in enumerate(t.split("\n"), 1):
        for pat, hint in _GODOT3_CALLS:
            for m in pat.finditer(ln):
                if m.group(1) in declared:
                    continue
                h = hint.format(m.group(1))
                if (n, h) not in seen:
                    seen.add((n, h))
                    out.append({"line": n, "found": m.group(0).strip(), "hint": h})
    for h in gd.godot3_idioms(code or ""):
        if h.get("strong") and (h["line"], h["hint"]) not in seen:
            seen.add((h["line"], h["hint"]))
            out.append({"line": h["line"], "found": h["found"], "hint": h["hint"]})
    return sorted(out, key=lambda h: h["line"])


def _flag_godot3(sample: dict) -> bool:
    """Mark a sample that uses Godot 3 calls (`godot3_calls`), in place: tag "godot3", the hints under "godot3", and,
    if it was checked "ok", status "error" with each call as an error of kind "godot3" (its verdict too). Returns
    whether anything changed."""
    hits = godot3_calls(sample.get("code") or "")
    if not hits:
        return False
    before = json.dumps(sample, sort_keys=True, default=str)
    hints = sorted({h["hint"] for h in hits})
    sample["godot3"] = hints
    sample["tags"] = list(dict.fromkeys(list(sample.get("tags") or []) + ["godot3"]))
    if sample.get("status") == "ok":
        errs = [{"line": h["line"], "message": h["hint"], "kind": "godot3", "block": 0} for h in hits]
        sample["status"] = "error"
        sample["errors"] = list(sample.get("errors") or []) + errs
        v = sample.get("godot")
        if isinstance(v, dict):
            sample["godot"] = {**v, "ok": False, "errors": list(v.get("errors") or []) + errs,
                               "godot3": sorted(set(v.get("godot3") or []) | set(hints))}
        sample.pop("note", None)
    return json.dumps(sample, sort_keys=True, default=str) != before


def _sample_id(path: str, lang: str, code: str) -> str:
    return "gm-s-" + hashlib.sha1(f"{path}\x00{lang}\x00{code}".encode("utf-8")).hexdigest()[:12]


def samples_from_page(path: str, parsed: dict, version: str = VERSION, branch: str | None = None,
                      report: dict | None = None) -> list[dict]:
    """The page's GDScript code blocks as samples.jsonl records, once each:
    {"id", "origin": "godot-manual", "page", "title", "section", "url", "ref", "lang": "gdscript", "code",
    "example" ("good"/"bad"/None: how the style guide marks its style), "inside" (e.g. ["bullet",
    "admonition:note"]), "status": "unchecked", "license", "tags", "created"}, plus "godot3" (hints) and the tag
    "godot3" when the code uses Godot 3 calls (`godot3_calls`). Blocks in other languages (C#, C++, shell, program
    output) are counted by language and left out."""
    rep = _report(report)
    branch = branch or docs.minor(version)
    title = parsed["title"] or Path(path).stem
    info = page_info(path)
    out, seen = [], set()
    for b in parsed["blocks"]:
        if b["kind"] != "code":
            continue
        if b["lang"] not in _GD_LANGS:
            _count(rep, f"code blocks skipped: {b['lang']}")
            continue
        code = b["code"]
        sid = _sample_id(path, "gdscript", code)
        if sid in seen:
            _count(rep, "code blocks repeated on the same page (kept once)")
            continue
        seen.add(sid)
        section = b["heading"] or title
        url = docs.manual_page(path, branch) + (f"#{_anchor(section)}" if section != title and _anchor(section) else "")
        tags = ["godot", docs.minor(version), "manual", info["slug"], info["topic"]]
        if info["best_practice"]:
            tags.append("best-practice")
        if b.get("example"):
            tags.append(f"{b['example']}-example")
        out.append({"id": sid, "origin": ADDED_BY, "page": path, "title": title, "section": section, "url": url,
                    "ref": _ref(title, section), "lang": "gdscript", "code": code, "example": b.get("example"),
                    "inside": [c for c in b["ctx"] if c in ("bullet", "quote") or c.startswith("admonition:")],
                    "line": b["line"], "status": "unchecked", "license": LICENSE_MANUAL,
                    "tags": list(dict.fromkeys(tags)), "created": now_iso()})
        if _flag_godot3(out[-1]):
            _count(rep, "GDScript code blocks using Godot 3 calls (tagged godot3)")
    _count(rep, "GDScript code blocks", len(out))
    return out


_ON_CLASS = re.compile(r"\A\s*#\s*On (?:an? |the )?([A-Z][A-Za-z0-9]*)\b")


def base_hint(code: str) -> str | None:
    """The class a snippet says it is written for, from a leading comment such as "# On CharacterBody3D." (the
    manual's way of saying which node a snippet goes on), or None."""
    m = _ON_CLASS.match(code or "")
    return m.group(1) if m else None


def godot_checker(godot_bin: str | None = None, timeout: float = gd.DEFAULT_TIMEOUT):
    """A checker for `seed_manual`: `checker(codes) -> [check_script-shaped result]`, checking each snippet with the
    real Godot binary as a fragment (`godot.check_many` with fragment=True; lenient: names the snippet uses but
    doesn't define are listed as "unresolved", not errors). A missing `extends` is taken from a leading
    "# On <Class>." comment (`base_hint`), else guessed. Its `.version` is the binary's version. None when no Godot
    is found."""
    binary = godot_bin or gd.find_godot()
    if not binary:
        return None

    def check(codes: list[str]) -> list[dict]:
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(codes):
            groups.setdefault(base_hint(c) or "auto", []).append(i)
        out: list[dict | None] = [None] * len(codes)
        for hint, idx in groups.items():
            res = gd.check_many([codes[i] for i in idx], godot=binary, extends_hint=hint, fragment=True, lenient=True,
                                timeout=timeout)
            for i, r in zip(idx, res):
                out[i] = r
        return out
    check.version = gd._probe(binary) or "unknown"
    check.binary = binary
    return check


def check_samples(samples: list[dict], checker, report: dict | None = None) -> int:
    """Check samples (in place) with `checker`: each gets "status", "errors" and a "godot" verdict ({"ok", "errors",
    "checked", "version", "blocks", "unresolved"?, "refused"?, "godot3"?}, as `godot.verify_pack_code` writes).
    Status: "ok"; "error"; or "skipped" when Godot refused to load it (risky calls in code that runs as the script
    loads: the reason under "skipped"), which is not asked again. An "ok" whose check left names unresolved says so
    in "note" (they weren't checked), and a sample using Godot 3 calls (`godot3_calls`) is an "error" whatever
    Godot said, tagged "godot3". Returns how many were checked."""
    rep = _report(report)
    if not samples:
        return 0
    results = checker([s["code"] for s in samples])
    if len(results) != len(samples):
        raise ValueError(f"checker returned {len(results)} results for {len(samples)} code samples")
    at, version = now_iso(), getattr(checker, "version", "unknown")
    for s, r in zip(samples, results):
        verdict = gd._combine([r], version, at)
        s.pop("note", None)
        s.pop("skipped", None)
        if verdict["ok"] is None:
            s["status"] = "skipped"
            why = sorted({str(e.get("message") or "") for e in verdict.get("refused") or []}) or ["refused"]
            s["skipped"] = "Godot didn't load it (risky calls in code that runs as the script loads): " + "; ".join(why)
        else:
            s["status"] = "ok" if verdict["ok"] else "error"
        s["errors"] = verdict["errors"]
        s["godot"] = verdict
        names = sorted({str(u.get("name")) for u in verdict.get("unresolved") or []})
        if s["status"] == "ok" and names:
            s["note"] = (f"ok as a fragment; {len(names)} name{'s' if len(names) != 1 else ''} it uses but doesn't "
                         f"define weren't checked: {', '.join(names)}")
        if _flag_godot3(s) and s["status"] == "error" and verdict["ok"]:
            _count(rep, "code samples Godot accepted that use Godot 3 calls (made errors)")
        _count(rep, f"code samples checked: {s['status']}")
    return len(samples)


# ====================================================================================== probes

_NEGATORS = ("not", "not in", "never", "instead of", "rather than")


def _rejects(right, wrong=(), also=(), articles=("",)) -> list[str]:
    """Reject phrases for a short-answer probe whose right answer is one of `right`: the wrong answers that still
    name it, which `evaluate.match` would otherwise grade correct.

    - the right answer denied: "not X", "not in X", "never X", "instead of X", "rather than X" (each also with
      each of `articles`: "not the past tense", "not a single underscore"), and "over X" for words ("spaces over
      tabs"; not for numbers, where "over 100" can be right);
    - a hedge between the right answer and a wrong one: "X or W" and "W or X" for each of `wrong`;
    - `also`: wrong answers that contain the right one ("double underscore") or name a wrong number with its unit
      ("80 characters").

    A right answer that denies a wrong one ("Tabs, not spaces.", "100 characters, not 80") still passes. A phrase
    a right answer itself contains is left out (the probe would be ungradable)."""
    from .godot_docs import _in_text
    out = []
    for x in right:
        negs = _NEGATORS + (() if re.fullmatch(r"\d+", x) else ("over",))
        out += [" ".join(w for w in (n, a, x) if w) for n in negs for a in articles]
        out += [f"{x} or {w}" for w in wrong] + [f"{w} or {x}" for w in wrong]
    out += list(also)
    res, seen = [], set()
    for r in out:
        k = comparable(r)
        if not k or k in seen or any(_in_text(x, r) for x in right):
            continue
        seen.add(k)
        res.append(r)
    return res


_NUMBERS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}
_TENSES = ("past", "present", "future")


def _number_forms(word: str) -> list[str]:
    w = word.lower()
    if w in _NUMBERS:
        return [w, _NUMBERS[w]]
    inv = {v: k for k, v in _NUMBERS.items()}
    return [w] + ([inv[w]] if w in inv else [])


def _tense_rejects(m) -> list[str]:
    t = m.group(1).lower()
    return _rejects([f"{t} tense", f"{t}-tense", t], [x for x in _TENSES if x != t], articles=("", "the"))


def _length_rejects(m) -> list[str]:
    n = m.group(1)
    wrong = [x for x in ("79", "80", "100", "120") if x != n]
    return _rejects([n], wrong, [f"{w} {unit}" for w in wrong for unit in ("characters", "character", "chars",
                                                                         "columns")])


def _blank_rejects(m) -> list[str]:
    right = _number_forms(m.group(1))
    digit = next((x for x in right if x.isdigit()), None)
    if digit is None:
        return _rejects(right)
    inv = {v: k for k, v in _NUMBERS.items()}
    wrong = [f for d in (int(digit) - 1, int(digit) + 1) if d >= 1 for f in (inv.get(str(d)), str(d)) if f]
    also = [f"{w} {kind} {line}" for w in wrong for kind in ("blank", "empty")
            for line in ("line", "lines")] + ["a single blank line", "a single empty line"]
    return _rejects(right, wrong, also)


def _opposite(word: str, pairs: dict) -> list[str]:
    w = word.lower()
    return [pairs[w]] if w in pairs else []


# Short-answer questions about the style guide, each made only when its sentence is among this run's facts (the
# regex runs on the facts' statements from that page) and with its answer read from that sentence where it has one.
# (name, regex, question, expect(match) -> list, reject(match) -> list: see `_rejects`)
STYLE_PROBES = (
    ("signal-tense", r"\bUse the (past) tense to name signals\b",
     "According to the official GDScript style guide, which grammatical tense should signal names be written in?",
     lambda m: [f"{m.group(1)} tense", f"{m.group(1)}-tense"], _tense_rejects),
    ("line-length", r"\bKeep individual lines of code under (\d+) characters\b",
     "According to the official GDScript style guide, individual lines of code should be kept under how many "
     "characters?", lambda m: [m.group(1)], _length_rejects),
    ("indent-character", r"\bUse (Tabs?) instead of spaces for indentation\b",
     "According to the official GDScript style guide, which character should GDScript code be indented with?",
     lambda m: ["tab", "tabs"], lambda m: _rejects(["tabs", "tab"], ["spaces"], articles=("", "a", "the"))),
    ("private-prefix", r"\bPrepend a single (underscore) \(_\) to .*private functions, and private variables\b",
     "According to the official GDScript style guide, what goes at the start of the name of a private variable "
     "or private function?", lambda m: ["underscore"],
     lambda m: _rejects(["underscore"], also=["double underscore", "double underscores"],
                        articles=("", "a", "an", "a single", "one"))),
    ("blank-lines", r"\bSurround functions and class definitions with (two|\d+) blank lines\b",
     "According to the official GDScript style guide, how many blank lines should surround functions and class "
     "definitions?", lambda m: _number_forms(m.group(1)), _blank_rejects),
    ("string-quotes", r"\bUse (double) quotes unless single quotes\b",
     "According to the official GDScript style guide, which kind of quotes should strings use unless the other "
     "kind means escaping fewer characters?", lambda m: ["double quotes", "double quote", "double-quoted"],
     lambda m: _rejects(["double quotes", "double quote", "double"], ["single quotes", "single"])),
    ("enum-number", r"\bUse PascalCase for enum names and keep them (singular)\b",
     "According to the official GDScript style guide, enum names are written in PascalCase and kept in which "
     "grammatical number?", lambda m: [m.group(1)],
     lambda m: _rejects([m.group(1)], _opposite(m.group(1), {"singular": "plural", "plural": "singular"}))),
)

# Other names for the conventions the naming table uses (an answer may use any of them).
CASE_NAMES = {"snake_case": ["snake_case", "snake case"],
              "PascalCase": ["PascalCase", "Pascal case", "UpperCamelCase", "upper camel case"],
              "CONSTANT_CASE": ["CONSTANT_CASE", "constant case", "SCREAMING_SNAKE_CASE", "UPPER_SNAKE_CASE",
                                "upper snake case", "all caps"]}
# snake_case is found inside SCREAMING_SNAKE_CASE, so an answer naming that one is rejected for a snake_case row.
CASE_REJECT = {"snake_case": ["SCREAMING_SNAKE_CASE", "UPPER_SNAKE_CASE", "CONSTANT_CASE"]}


def _case_rejects(conv: str) -> list[str]:
    """Reject phrases for a naming-table row: `CASE_REJECT`'s, the row's convention denied ("PascalCase (not
    snake_case)" for file names), and a hedge with either other convention ("snake_case or PascalCase")."""
    right = CASE_NAMES.get(conv, [conv])
    others = [c for c in CASE_NAMES if c != conv]
    return list(dict.fromkeys(CASE_REJECT.get(conv, []) + _rejects(right, others)))


def manual_probes(facts: list[dict], seed: int = 1, control_frac: float = 0.1, version: str = VERSION,
                  report: dict | None = None) -> list[dict]:
    """The few probes `seed_manual` writes, in the `tests/probes.jsonl` format (`{"id", "fact_id", "family",
    "question", "expect", "reject", "control", "recipe", "seed"}`), all from the style guide's own text:

    - a fill-in-the-blank per naming-table row ("in GDScript, file names are written in ____": snake_case; other
      names for a convention, such as "upper snake case" for CONSTANT_CASE, count too);
    - `STYLE_PROBES`: signal names' tense, line length, the indentation character, the private-name prefix, blank
      lines around functions, string quotes, enum names' number. Each is made only when its sentence is among the
      facts, with the answer read from it.

    Every probe rejects the wrong answers that still name the right one (`_rejects`, `_case_rejects`): the right
    answer denied ("Spaces, not tabs.", "PascalCase (not snake_case)"), hedged with a wrong one ("snake_case or
    PascalCase"), or a known wrong answer containing it ("double underscore", "80 characters (some teams allow
    100)", "one blank line"). A right answer that denies a wrong one ("Tabs, not spaces.") still passes; one that
    also names a wrong number with its unit ("two blank lines; one blank line inside functions") does not.

    An answer found in its own question is not used (`godot_docs._usable`, the grader's own rule). A probe rule
    whose sentence isn't on the page is recorded. Controls are picked with `tests_build.pick_controls` among the
    facts that got a probe, so about `control_frac` of them are held out of training."""
    rep = _report(report)
    mnr = docs.minor(version)
    style = [f for f in facts if (f.get("manual") or {}).get("page", "").endswith("gdscript_styleguide.rst")]
    cands: list[tuple[dict, str, str, list[str], list[str]]] = []
    for f in style:
        m = f["manual"]
        if m.get("type") == "manual-naming":
            conv = m["convention"]
            what = m["what"][0].lower() + m["what"][1:]
            q = f"Fill in the blank (GDScript style guide, Godot {mnr}): in GDScript, {what} are written in {BLANK}."
            cands.append((f, "cloze", q, CASE_NAMES.get(conv, [conv]), _case_rejects(conv)))
    for name, pattern, question, expect, reject in STYLE_PROBES:
        hit = next(((f, mm) for f in style if f["manual"].get("type") in ("manual-rule", "manual-note")
                    for mm in [re.search(pattern, f["statement"])] if mm), None)
        if hit is None:
            _drop(rep, "the sentence this probe tests isn't on the page", "probes", {"probe": name})
            continue
        cands.append((hit[0], "direct", question, expect(hit[1]),
                      list(reject(hit[1]) if callable(reject) else reject)))
    controls = pick_controls([c[0] for c in cands], seed, control_frac)
    rep["controls"] = sorted(controls)
    tested = {c[0]["id"] for c in cands}
    if tested and not controls:
        _note(rep, f"godot manual: none of the {len(tested)} facts with probes was picked as a control "
                   f"(control_frac {control_frac}, seed {seed}), so every manual probe measures facts that can be "
                   f"trained on; another seed or a larger control_frac picks some")
    out, seen = [], set()
    for f, family, q, expect, reject in cands:
        exp, why = docs._usable(q, expect, reject)
        if not exp:
            _drop(rep, why, "probes", {"question": q, "fact": f["id"]})
            continue
        if comparable(q) in seen:
            _drop(rep, "duplicate question", "probes", {"question": q})
            continue
        seen.add(comparable(q))
        out.append(docs._probe(f, family, q, exp, reject=reject, control=f["id"] in controls, recipe=PROBE_RECIPE,
                               seed=seed))
    _count(rep, "manual probes", len(out))
    return out


# ====================================================================================== the pack


def _source_doc_id(name: str) -> str:
    """The doc id `Pack.add_source` gives a source called `name`."""
    return slugify(Path(name).stem)[:40] + "-" + hashlib.sha1(name.encode()).hexdigest()[:6]


def manual_source_name(path: str, version: str = VERSION) -> str:
    """The name this module stores a cleaned manual page under ("Godot manual 4.8: <path>")."""
    return MANUAL_SOURCE.format(minor=docs.minor(version), path=path)


def has_manual_source(pack: Pack, path: str, version: str = VERSION) -> bool:
    """Whether the pack already holds this manual page as a source, stored by this module (cleaned) or by
    `godot_docs.seed_pack` (raw RST). For that seeder to skip pages this module stored. This module stores its own
    cleaned copy of every page it reads, even when the raw copy is there, because its facts' spans quote the
    cleaned text."""
    srcs = pack.sources()
    return any(_source_doc_id(n) in srcs for n in (manual_source_name(path, version), docs_source_name(path, version)))


def docs_source_name(path: str, version: str = VERSION) -> str:
    """The name `godot_docs.seed_pack` stores a manual page under."""
    return f"Godot docs {docs.minor(version)}: {path}"


def _not_ours_error(name: str) -> ValueError:
    return ValueError(f"A pack named {name!r} already exists and wasn't made from Godot's docs (it may hold your own "
                      f"material). Seed under another name, or pass into_existing=True to add the manual to it.")


def _get_pack(store, name: str, version: str, into_existing: bool = False) -> Pack:
    """The official-docs pack called `name`, created if there is none. A pack with that name that wasn't made from
    Godot's docs (by `godot_docs` or this module) may hold your own material: ValueError, unless `into_existing`.
    Call it holding `godot_docs._store_lock`."""
    pack = docs._find_pack(store, name)
    if pack is None:
        mnr = docs.minor(version)
        pack = store.create(name, description=f"Godot {mnr} APIs and the Godot 3 → 4 changes, from Godot's own "
                                              f"documentation (class reference and manual).", by=ADDED_BY)
    elif not docs._is_docs_pack(pack) and not into_existing:
        raise _not_ours_error(name)
    return pack


_MANUAL_TYPES = ("manual-note", "manual-rule", "manual-naming")
_REFRESH_FIELDS = ("subject", "relation", "object", "statement", "aliases", "kind", "source", "tags", "manual")


def _apply_facts(pack: Pack, facts: list[dict], page_texts: dict[str, str], branch: str, report: dict) -> None:
    """Bring the pack's manual facts in line with this run's `facts`, in one write.

    - A fact whose id is new and whose subject/relation/object (or statement) isn't in the pack is added.
    - A fact whose id is already there is never added again: if you edited it, it is left as you have it (listed in
      `facts_edited_kept`); if it is this module's and unedited, its wording, source and details are brought up to
      date (its status, such as rejected, stays; one this module withdrew comes back confirmed).
    - On each page read this run (`page_texts`: path → cleaned page text), a confirmed, unedited fact of this
      module that the run no longer produces is withdrawn: status "rejected", `manual.withdrawn` saying why
      (its span is no longer on the page: the docs changed; another fact of this run quotes the same span: this
      module words it differently now; or this module's rules no longer make it, e.g. a note that only points to
      another page, with the reason in `report["dropped"]`), listed in `report["withdrawn_facts"]`. A rule left
      out only by the per-page cap (`report["rules_over_cap"]`, a smaller `max_rules`) is kept."""
    rep = report
    allf = pack.all_facts()
    by_id: dict[str, int] = {}
    for i, f in enumerate(allf):
        by_id.setdefault(f.get("id"), i)
    keys = {fact_key(f) for f in allf if fact_key(f)}
    hist = _history_edits(pack)
    run_ids = {f["id"] for f in facts}
    added, refreshed, restored, there, edited, seen = [], 0, [], set(), [], set()
    for f in facts:
        if f["id"] in seen:
            continue                     # the same fact read from a second place (counted as facts_read_twice)
        seen.add(f["id"])
        i = by_id.get(f["id"])
        if i is not None:
            there.add(f["id"])
            cur = allf[i]
            if cur.get("added_by") != ADDED_BY:
                continue
            if _edited(cur, hist):
                edited.append(f["id"])
                continue
            new = {**cur, **{k: f.get(k) for k in _REFRESH_FIELDS}}
            if (cur.get("manual") or {}).get("withdrawn") and cur.get("status") == "rejected":
                new["status"] = "confirmed"          # this module withdrew it; the page says it again
                restored.append(f["id"])
            elif new != cur:
                refreshed += 1
            allf[i] = new
            continue
        k = fact_key(f)
        if k and k in keys:
            there.add(f["id"])
            continue                     # the same fact under another id (added by hand, or by another source)
        keys.add(k)
        added.append(Pack.normalize_fact(f, ADDED_BY))
    hays = {path: _Haystack(text) for path, text in page_texts.items()}
    run_spans = {}
    for f in facts:
        run_spans.setdefault((f["manual"].get("page"), comparable((f.get("source") or {}).get("span") or "")), f["id"])
    over_cap = {(path, comparable(st)) for path, sts in (rep.get("rules_over_cap") or {}).items() for st in sts}
    withdrawn = []
    day = now_iso()[:10]
    for i, cur in enumerate(allf):
        m = cur.get("manual") if isinstance(cur.get("manual"), dict) else {}
        page = m.get("page")
        if cur.get("added_by") != ADDED_BY or page not in hays or cur.get("id") in run_ids \
                or m.get("type") not in _MANUAL_TYPES or cur.get("status") != "confirmed":
            continue
        if _edited(cur, hist):
            if cur["id"] not in edited:
                edited.append(cur["id"])
            continue
        if (page, comparable(cur.get("statement") or "")) in over_cap:
            continue                     # left out this run by the per-page cap only: still a rule the page states
        span = (cur.get("source") or {}).get("span") or ""
        instead = run_spans.get((page, comparable(span)))
        if instead and instead != cur["id"]:
            reason = f"reworded: the same text now gives fact {instead}"
        elif span_problem(span, hays[page]) is not None:
            reason = f"no longer on the page (godot-docs branch {branch}, read {day})"
        else:
            reason = ("no longer made from the page by this module's rules (the text is still there; why it is left "
                      "out is in the seeding report's 'dropped')")
        allf[i] = {**cur, "status": "rejected", "manual": {**m, "withdrawn": reason}}
        withdrawn.append({"id": cur["id"], "statement": cur.get("statement"), "page": page, "reason": reason})
    if added or refreshed or restored or withdrawn:
        allf += added
        pack._write_jsonl("facts.jsonl", allf)
        what = [f"added {len(added)} manual fact{'s' if len(added) != 1 else ''}"] if added else []
        what += [f"brought {refreshed} manual facts up to date"] if refreshed else []
        what += [f"withdrew {len(withdrawn)} manual facts no longer on their page"] if withdrawn else []
        what += [f"restored {len(restored)} manual facts back on their page"] if restored else []
        pack.touch(ADDED_BY, "; ".join(what))
    rep["facts_added"] = len(added)
    rep["facts_already_there"] = len(there)
    rep["facts_refreshed"] = refreshed
    rep["facts_restored"] = restored
    rep["facts_withdrawn"] = [w["id"] for w in withdrawn]
    rep.setdefault("withdrawn_facts", []).extend(withdrawn)
    rep["facts_edited_kept"] = edited
    if edited:
        _note(rep, f"godot manual: {len(edited)} fact(s) you edited were left as you have them")
    if withdrawn:
        _note(rep, f"godot manual: withdrew {len(withdrawn)} fact(s) whose text is no longer on their page (marked "
                   f"rejected; see report['withdrawn_facts'])")


def _sample_fields(s: dict) -> dict:
    """What checking (and Godot 3 flagging) writes on a sample."""
    return {k: s[k] for k in ("status", "errors", "godot", "tags", "godot3", "note", "skipped") if k in s}


def seed_manual(store, version: str = VERSION, pages=None, fetcher=None, report: dict | None = None,
                checker=None, *, name: str = PACK_NAME, cache_dir: str | Path | None = None,
                data: dict | None = None, seed: int = 1, control_frac: float = 0.1,
                max_rules: int = MAX_RULES_PER_PAGE, store_sources: bool = True, discover: bool = False,
                refresh: bool = False, into_existing: bool = False) -> Pack:
    """Read the manual's best practices into the official-docs pack in `store` (created if it isn't there yet) and
    return the pack.

    1. `fetch_pages` (or use `data`, a `fetch_pages` result): `pages` (default `DEFAULT_PAGES`), `fetcher`,
       `cache_dir`, `discover`, `refresh` (download again even what is cached) as there.
    2. Facts (`facts_from_page`): admonitions, naming-table rows and rule sentences, applied by `_apply_facts`: a
       fact whose id is already in the pack is never added again (one you rejected stays rejected, one you edited is
       left as you have it, this module's unedited ones are brought up to date), and this module's facts that a
       page read this run no longer gives (its text changed, or this module words or filters it differently now)
       are withdrawn (`report["withdrawn_facts"]`); a rule left out only by the per-page cap is kept.
    3. Code samples (`samples_from_page`) appended to samples.jsonl, each once. `checker(codes)` checks them
       (default `godot_checker()`: the real Godot, if found; `checker=False`: don't check). A sample stored
       "unchecked" by an earlier run is checked when a checker is there; a stored sample that uses Godot 3 calls
       is flagged (`godot3_calls`) if an earlier version didn't. Checking happens before the lock below is taken.
    4. Every page read (notes-only pages too), cleaned, as a source split at its headings (`page_sections`), under
       "Godot manual <minor>: <path>", once (`store_sources=False`: not stored, so spans can't be checked against
       the pack). A raw copy `godot_docs.seed_pack` stored is left alone (counted).
    5. pack.json: the docs' attribution added to any already there, the licence (as `godot_docs.seed_pack` sets
       it: never replacing "personal-copy" or a licence you chose), and `godot_manual` (version, branch, pages
       read, missing, counts, and this module's own control picks).
    6. Probes (`manual_probes`) from this run's facts (and stored facts of pages not read this run), unedited,
       to tests/probes.jsonl, keeping every probe this module didn't write; their controls added to pack.json's
       `controls`. Controls recorded for other facts are kept, and so are pack.json's seed and control_frac when
       another seeder recorded different ones (this module's are under `godot_manual.controls`). So reruns of both
       seeders, in either order and with different seeds, leave the pack alone once each has run
       (`godot_docs.seed_pack` keeps this module's controls the same way, re-drawing only its own).

    The pack is found by `name`. If a pack with that name exists that wasn't made from Godot's docs, it may hold
    your own material, so seeding stops with ValueError unless `into_existing=True`. Steps 2-6 run holding
    `godot_docs`' lock file in the store's folder, so this and `godot_docs.seed_pack` running at once make one pack.

    Nothing is written when nothing changed. `report` gets "fetch", "pages" ({path: counts}), "facts_added",
    "facts_already_there", "facts_refreshed", "facts_restored", "facts_withdrawn" (and "withdrawn_facts"),
    "facts_edited_kept", "samples_added", "samples_checked", "samples_flagged_godot3", "sources_stored", "probes",
    and everything the steps record (rule sentences dropped and why, `rules_over_cap`, code blocks skipped by
    language, probes not made)."""
    rep = _report(report)
    if data is None:
        data = fetch_pages(version, pages=pages, fetcher=fetcher, cache_dir=cache_dir, discover=discover,
                           refresh=refresh)
    version = data.get("version") or version
    branch = data.get("branch") or docs.docs_branch(version)
    rep["fetch"] = {k: data.get(k) for k in ("version", "branch", "missing", "failed", "errors", "discovered",
                                             "cache_dropped", "from_cache", "downloaded")}
    rep["fetch"]["found"] = sorted(data.get("pages", {}))
    for e in data.get("errors") or []:
        rep["errors"].append({"stage": f"fetch {e.get('what')}", "error": e.get("error")})
    if data.get("missing"):
        _note(rep, f"godot manual: {len(data['missing'])} page(s) not found on branch {branch}: "
                   f"{', '.join(data['missing'])}")
    if data.get("failed"):
        _note(rep, f"godot manual: {len(data['failed'])} page(s) couldn't be downloaded this time (see errors), so "
                   f"they weren't read: {', '.join(data['failed'])}")
    if not data.get("pages"):
        raise ValueError(f"Nothing to read: no manual pages were fetched for {version} (branch {branch})")

    facts: list[dict] = []
    samples: list[dict] = []
    parsed_pages: dict[str, dict] = {}
    rep.setdefault("pages", {})
    for path in sorted(data["pages"]):
        try:
            parsed = parse_page(data["pages"][path])
        except Exception as e:      # noqa: BLE001  (one unreadable page doesn't stop the others; recorded)
            _error(rep, f"parse {path}", e)
            continue
        parsed_pages[path] = parsed
        info = page_info(path)
        url = (data.get("urls") or {}).get(path)
        page_facts = facts_from_page(path, data["pages"][path], version, branch, rep, url, max_rules, parsed)
        facts += page_facts
        page_samples = samples_from_page(path, parsed, version, branch, rep) if info["mode"] == "full" else []
        if info["mode"] != "full":
            n_code = sum(1 for b in parsed["blocks"] if b["kind"] == "code")
            if n_code:
                _count(rep, "code blocks not read (notes-only pages)", n_code)
        samples += page_samples
        for what, n in parsed["skipped"].items():
            _count(rep, f"not read: {what}", n)
        rep["pages"][path] = {"title": parsed["title"], "mode": info["mode"], "facts": len(page_facts),
                              "admonitions": sum(1 for f in page_facts if f["manual"]["type"] == "manual-note"),
                              "rules": sum(1 for f in page_facts if f["manual"]["type"] == "manual-rule"),
                              "naming": sum(1 for f in page_facts if f["manual"]["type"] == "manual-naming"),
                              "samples": len(page_samples),
                              "rules_over_cap": len((rep.get("rules_over_cap") or {}).get(path, [])),
                              "skipped": parsed["skipped"]}
    keys = {fact_key(f) for f in facts}
    rep["facts_read_twice"] = len(facts) - len(keys)
    page_texts = {path: page_text(parsed) for path, parsed in parsed_pages.items()}

    # Code samples are checked before the lock is taken (Godot can take a while): the ones the pack doesn't hold
    # yet, or holds unchecked, as far as a look at the pack now tells. Under the lock they are merged by id.
    pre = docs._find_pack(store, name)
    if pre is not None and not docs._is_docs_pack(pre) and not into_existing:
        raise _not_ours_error(name)
    pre_status = {s.get("id"): s.get("status") for s in (pre._read_jsonl("samples.jsonl") if pre else [])}
    to_check = [s for s in samples if pre_status.get(s["id"], "unchecked") == "unchecked"]
    if checker is None:
        checker = godot_checker()
        if checker is None and to_check:
            _note(rep, "godot manual: no Godot binary found, so the code samples are stored unchecked (set "
                       "GODOT_BIN, or godot.install_godot(), and run again to check them)")
    rep["samples_checked"] = check_samples(to_check, checker, rep) if checker else 0
    checked = {s["id"]: s for s in to_check} if checker else {}

    with docs._store_lock(store):
        pack = _get_pack(store, name, version, into_existing)

        # Facts.
        _apply_facts(pack, facts, page_texts, branch, rep)
        run_ids = {f["id"] for f in facts}

        # Code samples: new ones appended; stored unchecked ones get this run's check; stored ones an earlier
        # version didn't flag for Godot 3 calls are flagged.
        stored = pack._read_jsonl("samples.jsonl")
        by_id = {s.get("id"): i for i, s in enumerate(stored)}
        new = [checked.get(s["id"], s) for s in samples if s["id"] not in by_id]
        n_there = sum(1 for s in samples if s["id"] in by_id)
        if n_there:
            _count(rep, "code samples already in the pack", n_there)
        rechecked = flagged = 0
        ours = {s["id"] for s in samples}
        for i, cur in enumerate(stored):
            sid = cur.get("id")
            if sid not in ours or cur.get("origin") != ADDED_BY:
                continue
            if cur.get("status") == "unchecked" and sid in checked:
                stored[i] = {**cur, **_sample_fields(checked[sid])}
                rechecked += 1
            elif "godot3" not in (cur.get("tags") or []):
                upd = dict(cur)
                if _flag_godot3(upd):
                    stored[i] = upd
                    flagged += 1
        rep["samples_added"] = len(new)
        rep["samples_flagged_godot3"] = flagged
        if new or rechecked or flagged:
            pack._write_jsonl("samples.jsonl", stored + new)
            what = [f"added {len(new)} code sample{'s' if len(new) != 1 else ''} from the manual"] if new else []
            what += [f"checked {rechecked} stored unchecked"] if rechecked else []
            what += [f"flagged {flagged} stored samples that use Godot 3 calls"] if flagged else []
            pack.touch(ADDED_BY, "; ".join(what))

        # Sources: every page read, cleaned, once.
        rep["sources_stored"] = 0
        if store_sources:
            existing = pack.sources()
            for path, parsed in parsed_pages.items():
                records = [{**s, "url": docs.manual_page(path, branch), "page_path": path, "title": parsed["title"],
                            "license": LICENSE_MANUAL, "ref": _ref(parsed["title"], s["heading"]), "cleaned": True}
                           for s in page_sections(parsed)]
                if not records:
                    continue
                if _source_doc_id(docs_source_name(path, version)) in existing:
                    _count(rep, "pages godot_docs also holds as raw RST (the cleaned copy, which the facts quote, is "
                                "stored too)")
                did = _source_doc_id(manual_source_name(path, version))
                if [{k: v for k, v in r.items() if k not in ("doc", "name")} for r in existing.get(did, [])] == records:
                    continue
                pack.add_source(manual_source_name(path, version), records, by=ADDED_BY)
                rep["sources_stored"] += 1

        # Probes, from the manual facts the pack holds (confirmed and current) that this run produced (or that come
        # from pages not read this run), unedited.
        hist = _history_edits(pack)
        mine_probe: list[dict] = []
        for f in pack.facts():
            m = f.get("manual")
            if f.get("added_by") != ADDED_BY or not isinstance(m, dict):
                continue
            if m.get("page") in parsed_pages and f["id"] not in run_ids:
                continue
            if _edited(f, hist):
                _drop(rep, "fact edited by you: no rule-made question (your edit may change the answer)", "probes",
                      {"id": f["id"], "statement": f.get("statement")})
                continue
            mine_probe.append(f)
        probes = manual_probes(mine_probe, seed=seed, control_frac=control_frac, version=version, report=rep)
        rep["probes"] = len(probes)
        ids = {p["id"] for p in probes}
        kept = [p for p in pack.probes() if p.get("recipe") != PROBE_RECIPE and p.get("id") not in ids]
        # Ours first, then the others as they were: the order godot_docs.seed_pack writes them in too (it appends its
        # own after everything else's), so neither seeder rewrites the file just to reorder it.
        merged = probes + kept
        mine = {f["id"] for f in mine_probe}
        own_controls = sorted(set(rep.get("controls") or []))
        prev = pack.meta.get("controls") or {}
        # Controls recorded for other facts (the class reference's, a teacher's) are kept: holding a fact out of
        # training is safe, letting a control drift into training is not.
        controls = set(own_controls) | ({str(i) for i in prev.get("fact_ids") or []} - mine)
        if prev and (prev.get("seed"), prev.get("control_frac")) != (seed, control_frac):
            _note(rep, f"godot manual: pack.json's controls were picked with seed {prev.get('seed')} / control_frac "
                       f"{prev.get('control_frac')}; the manual's with seed {seed} / {control_frac}. Both sets are "
                       f"kept; pack.json keeps the first seed, the manual's is under godot_manual.controls.")
            new_controls = {"seed": prev.get("seed"), "control_frac": prev.get("control_frac"),
                            "fact_ids": sorted(controls)}
        else:
            new_controls = {"seed": seed, "control_frac": control_frac, "fact_ids": sorted(controls)}

        # pack.json: attribution (added to what's there), licence (never lowered), what was read.
        info = {"version": version, "branch": branch, "pages": sorted(data["pages"]),
                "missing": list(data.get("missing") or []), "facts": len(keys), "samples": len(samples),
                "controls": {"seed": seed, "control_frac": control_frac, "fact_ids": own_controls}}
        meta = pack.meta
        attribution = dict(meta["attribution"]) if isinstance(meta.get("attribution"), dict) else {}
        attribution.update(docs.ATTRIBUTION)
        want = {"attribution": attribution, "godot_manual": info}
        lic_key = "licence" if "licence" in meta and "license" not in meta else "license"
        lic = str(meta.get(lic_key) or "").strip()
        if docs._personal(meta):
            if not meta.get("contains_personal_copies"):
                want["contains_personal_copies"] = True
            _note(rep, f"godot manual: {pack.name!r} holds material from personal copies of books, so its licence "
                       f"({lic or 'personal-copy'}) is kept and it still isn't exported unless forced")
        elif lic.lower() in ("", "private", docs.LICENSE.lower()):
            want[lic_key] = docs.LICENSE
        else:
            _note(rep, f"godot manual: {pack.name!r} keeps the licence you set ({lic}); the docs' attribution is "
                       f"added")
        changed = {k: v for k, v in want.items() if meta.get(k) != v}
        if changed:
            pack.set_meta(by=ADDED_BY, **changed)

        regression = pack.regression() or default_regression()
        by_pid = lambda ps: sorted(ps, key=lambda p: str(p.get("id")))  # noqa: E731
        if by_pid(merged) != by_pid(pack.probes()) or regression != pack.regression() or prev != new_controls:
            pack.meta["controls"] = new_controls
            pack.write_tests(merged, regression, by=ADDED_BY)
    return pack


# ====================================================================================== the teacher pass


def manual_sections(pack: Pack, pages=None, version: str | None = None) -> list[dict]:
    """The manual's text stored in the pack, by section, for a teacher to read: this module's cleaned pages, plus
    pages only `godot_docs.seed_pack` stored (their RST cleaned the same way here). Where both hold a page, the
    cleaned copy is read. `pages`: page paths, or path prefixes ("tutorials/best_practices/"), to keep. `version`:
    only pages stored for that Godot version's docs (default: the version the pack's manual was read for, as
    pack.json's `godot_manual` records it; any version when it records none). Each: {"key", "path", "heading",
    "text", "url", "ref"}; `key` changes when the text does."""
    if version is None:
        version = (pack.meta.get("godot_manual") or {}).get("version")
    want_minor = docs.minor(version) if version else None
    best: dict[str, tuple[int, str, list[dict]]] = {}
    for did, recs in sorted(pack.sources().items()):
        if not recs:
            continue
        name = str(recs[0].get("name") or "")
        m = re.match(r"Godot (manual|docs) ([\d.]+): (.+\.rst)$", name)
        if not m:
            continue
        kind, minor_, path = m.groups()
        if want_minor and minor_ != want_minor:
            continue
        if pages is not None and not any(path == p or path.startswith(p) for p in pages):
            continue
        if "migrating/" in path:          # the upgrade guides are read by godot_docs' rules, not here
            continue
        rank = 0 if kind == "manual" else 1
        if path not in best or (rank, did) < best[path][:2]:
            best[path] = (rank, did, recs)
    out = []
    for path in sorted(best, key=lambda p: best[p][1]):
        for r in best[path][2]:
            text = r.get("text") or ""
            if not r.get("cleaned"):          # godot_docs keeps the RST as written: clean it the same way
                text = "\n\n".join(sec["text"] for sec in page_sections(parse_page(text)))
            if not text.strip():
                continue
            heading = r.get("heading") or ""
            key = hashlib.sha1(f"{path}\x00{heading}\x00{text}".encode("utf-8")).hexdigest()[:16]
            out.append({"key": key, "path": path, "heading": heading, "text": text, "url": r.get("url"),
                        "ref": r.get("ref") if r.get("cleaned") else _ref(r.get("title") or path, heading)})
    return out


_CUT_OFF = "teacher replies cut off (complete items kept)"


def propose_more(pack: Pack, teacher, pages=None, max_facts_per_section: int = 8, report: dict | None = None, *,
                 verify: bool = True, redo: bool = False, by: str = "teacher", version: str = VERSION) -> dict:
    """Ask a teacher for the rules and facts the rule-based reading missed: each stored manual section
    (`manual_sections`, for `version`) is read with `extract.facts_from_text`, which keeps only facts whose quote is
    found in the section (and, with `verify`, that the teacher agrees the quote supports). They are added as
    proposed facts, tagged like the rule-based ones plus "teacher-proposed", for you to confirm.

    Sections already read are remembered in pack.json (`godot_manual_proposed`), so a rerun asks only about new or
    changed sections (`redo=True` asks again). A section is only remembered when its reading went through: one
    whose call failed, whose reply wasn't JSON, or whose reply was cut off (only its complete items kept) is counted
    in "failed", listed in `report["sections_failed"]` with the reason, and asked again next time (the facts it did
    give are still added). If every call failed to reach the teacher, the first error is raised. Returns
    {"sections", "asked", "already_read", "failed", "facts_proposed", "facts_added"}."""
    if teacher is None:
        raise ValueError("propose_more needs a teacher (e.g. Teacher.vision(model=...))")
    rep = _report(report)
    mnr = docs.minor(version)
    sections = manual_sections(pack, pages, version)
    done = set(pack.meta.get("godot_manual_proposed") or [])
    summary = {"sections": len(sections), "asked": 0, "already_read": 0, "failed": 0, "facts_proposed": 0,
               "facts_added": 0}
    proposed: list[dict] = []
    newly_done: list[str] = []
    first_error = None
    for s in sections:
        if s["key"] in done and not redo:
            summary["already_read"] += 1
            continue
        summary["asked"] += 1
        info = page_info(s["path"])
        src = {"kind": "doc", "ref": s["ref"], "url": s["url"], "path": s["path"], "section": s["heading"],
               "license": LICENSE_MANUAL}
        where = f"{s['path']} › {s['heading']}"
        errors_before = len(rep["errors"])
        cut_before = rep["counts"].get(_CUT_OFF, 0)
        try:
            got = facts_from_text(s["text"], teacher, source=src, max_facts=max_facts_per_section, verify=verify,
                                  report=rep)
        except TeacherError as e:
            summary["failed"] += 1
            first_error = first_error or e
            _error(rep, f"propose {where}", e)
            rep.setdefault("sections_failed", []).append({"section": where, "why": f"the teacher couldn't be "
                                                                                     f"reached: {e}"})
            continue
        for f in got:
            tags = ["godot", mnr, "manual", info["slug"], "teacher-proposed", info["topic"]]
            if info["best_practice"]:
                tags.append("best-practice")
            f["tags"] = list(dict.fromkeys(list(f.get("tags") or []) + tags))
            f["manual"] = {"type": "manual-proposed", "page": s["path"], "section": s["heading"],
                           "best_practice": info["best_practice"], "topic": info["topic"]}
        proposed += got
        why = None
        if len(rep["errors"]) > errors_before:
            why = "; ".join(str(e.get("error")) for e in rep["errors"][errors_before:])[:300]
        elif rep["counts"].get(_CUT_OFF, 0) > cut_before:
            why = "the teacher's reply was cut off (only its complete items were kept)"
        if why:
            summary["failed"] += 1
            rep.setdefault("sections_failed", []).append({"section": where, "why": why})
            continue
        newly_done.append(s["key"])
    if summary["failed"]:
        _note(rep, f"godot manual: {summary['failed']} of {summary['asked']} section(s) weren't read through by the "
                   f"teacher (see report['sections_failed']); they will be asked again next time")
    if summary["asked"] and summary["failed"] == summary["asked"] and first_error is not None:
        raise first_error
    summary["facts_proposed"] = len(proposed)
    if proposed:
        before = {fact_key(f) for f in pack.all_facts()}
        pack.add_facts(proposed, by=by)
        summary["facts_added"] = len({fact_key(f) for f in proposed} - before)
    if newly_done:
        pack.set_meta(by=by, godot_manual_proposed=sorted(done | set(newly_done)))
    return summary


def summary_line(pack: Pack) -> str:
    """One line on what the manual put in the pack: facts by type, samples by status, probes."""
    facts = [f for f in pack.facts(status=None) if f.get("added_by") == ADDED_BY
             or (f.get("manual") or {}).get("type") == "manual-proposed"]
    by_type: dict[str, int] = {}
    for f in facts:
        t = (f.get("manual") or {}).get("type", "?").replace("manual-", "")
        by_type[t] = by_type.get(t, 0) + 1
    samples = [s for s in pack._read_jsonl("samples.jsonl") if s.get("origin") == ADDED_BY]
    st: dict[str, int] = {}
    for s in samples:
        st[s.get("status", "?")] = st.get(s.get("status", "?"), 0) + 1
    probes = [p for p in pack.probes() if p.get("recipe") == PROBE_RECIPE]
    return (f"{pack.name} (manual): {len(facts)} facts ({', '.join(f'{v} {k}' for k, v in sorted(by_type.items()))}), "
            f"{len(samples)} code samples ({', '.join(f'{v} {k}' for k, v in sorted(st.items()))}), "
            f"{len(probes)} probes")
