"""Books you own, read privately into a knowledge pack: DRM-free EPUBs, PDFs, and photos or scans of print pages.

    from periscope.packs import PackStore, Teacher
    from periscope.packs.books import read_book, import_book

    reader = Teacher(base_url="http://127.0.0.1:11434/v1", model="qwen2.5vl:7b")   # a vision model on this machine
    book = read_book("~/Books/godot-4-recipes.epub")             # an EPUB needs no model at all
    for s in book.sections[:3]:
        print(s["chapter"], "/", s["section"], len(s["code"]), "code blocks")

    pack = PackStore().get("godot-4")
    summary = import_book(pack, ["~/Books/godot-4-recipes.epub", "~/Photos/godot-book-ch3/"], reader=reader)
    print(summary["facts_proposed"], "facts proposed;", summary["samples_added"], "code samples kept")

What comes out of a book is a list of sections, `{chapter, section, text, code, page, printed_page}`: chapter and
section titles come from the book's headings, `text` is the section as plain text (code kept in fenced blocks,
tables flattened to `a | b | c` rows, images noted as `[Figure: alt text]`), and `code` lists each code block with
its language guessed (gdscript, csharp, gdshader, glsl, python, json or other) and, for Godot code, the Godot
version its syntax belongs to (`godot_version`: "3", "4" or None). Books written for Godot 3 are common, and Godot
3 code is exactly what your models get wrong, so that tag follows every sample and fact.

- EPUB: read with the standard library only (zipfile, html.parser), in the book's reading order (the spine). An
  EPUB with DRM is refused: Periscope never removes or works around DRM.
- PDF: `extract.pages_from_pdf` reads each page with a vision reader when you give one; without one, the text layer
  is read directly, with the fonts it uses: bigger text becomes headings, monospaced text becomes code (its
  indentation rebuilt from where each line starts), page numbers and running headers are recognised and taken out.
  A password-protected PDF, or one whose permissions forbid copying its text, is refused.
- Photos and scans: a folder (or list) of .jpg/.jpeg/.png files, each folder natural-sorted by name (page2 before
  page10), folders in the order given, each page sent to the vision reader to transcribe. HEIC and other formats are
  refused: export them as JPEG or PNG.

Privacy. `read_book`, `import_book` and `propose_book_facts` send book pages only to a reader or teacher on this
computer or your local network, unless you pass `allow_hosted=True`; a hosted one is refused, naming the host that
would receive the pages. `reader_privacy(reader)` judges an endpoint from its URL and model name alone: a hosted
model name (claude…, gpt-5, gemini…) behind a local proxy counts as hosted. Vision's local API server is a gateway
that can forward to any route set up in Vision, so a Vision route counts as local only when Vision itself reports it
as private (`vision_route`: the route's server is on your own hardware); a hosted route, or one Vision can't vouch
for, is refused like any hosted endpoint, and a pack's saved teacher is only used by default under the same rule.
Other local proxies to hosted providers (a LiteLLM or OpenRouter gateway on localhost serving a model under a name
that doesn't look hosted) can't be seen through: point the reader at a model server you run. A pack built from
your personal copies is marked as such (`license: "personal-copy"`), and `PackStore.export` refuses to export it
unless forced: what you read from books you own stays yours.

In the pack, `import_book` keeps each book as a source (one record per section), every code block in
`samples.jsonl` (`{id, book, chapter, section, page, lang, code, godot, status: "unchecked"}`: check them, e.g. with
Godot's own parser, before they're used for training), and the facts it proposes from each section, each with a
`{kind: "book", ref: title, page, chapter}` source, for you to confirm. Proposing facts costs a teacher call or two
per section; `max_sections` caps a run, and `propose_book_facts(pack, doc, teacher)` carries on later.

Safety limits. A book file can come from anywhere, so it's checked before anything is unpacked from it or sent to a
reader, and refused with a BookError naming the limit it breaks (`import_book` then leaves the pack as it was):
- an EPUB that would unpack to more than EPUB_MAX_TOTAL_BYTES (512 MB) in all or EPUB_MAX_MEMBER_BYTES (200 MB) for
  one file; a zip bomb, where a file over EPUB_RATIO_MIN_BYTES (1 MB), or the whole book once it unpacks to more
  than that, packs more than EPUB_MAX_RATIO (100) times smaller (so a bomb cut into small files is caught too); with
  more than EPUB_MAX_MEMBERS (10,000) files, counted from the zip's end record before its directory is parsed
  (found as zipfile finds it, zip64 record included); with another archive inside (by name or by its first bytes);
  or with a file named by an absolute path or with "..". These come from the zip's directory, and every read is
  held to them too (a file whose data runs past the size its directory gives is refused: zipfile's CRC check, or
  a length check behind it). An unzipped EPUB folder is held to the same sizes and file count, and a file in it
  that links outside the folder is refused.
- an EPUB with more than EPUB_MAX_TEXT_BYTES (64 MB) of text to read: its package file, table of contents and
  chapters, checked from their sizes before each is read and before any chapter is. A chapter the spine lists more
  than once is read once, where it first appears (said in the warnings).
- a page photo over SCAN_MAX_IMAGE_BYTES (100 MB, by its size, before its header is looked through), or over
  SCAN_MAX_PIXELS (200 megapixels) by the width and height in its PNG or JPEG header (`image_size`), or whose header
  gives no size; and, when a reader is to see a PDF's pages, a page that would render bigger than
  PDF_MAX_RENDER_PIXELS (40 megapixels) at PDF_READ_DPI.
- at most BOOK_MAX_PAGES pages of a PDF (on every path: layout, plain text and vision) or photos of one book are
  read; the rest are named in the warnings.
The limits are module settings: raise one only for a file you trust.

Nothing is dropped silently: `report={}` collects counts, notes and errors as in `extract`, and `Book.warnings`
says, in plain English, what couldn't be read and why.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import ipaddress
import json
import logging
import posixpath
import re
import struct
import textwrap
import urllib.parse
import urllib.request
import zipfile
import zlib
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field, asdict
from html.parser import HTMLParser
from pathlib import Path

from .extract import _count, _error, _note, _report, facts_from_text, pages_from_pdf
from .pack import Pack, holds_personal_copies as _personal_copy_rule, now_iso
from .teacher import Teacher, TeacherError

log = logging.getLogger("periscope.packs")

BOOK_MAX_PAGES = 5000          # pages read from one PDF, or photos from one book (the rest are named in the warnings)
SCAN_READ_TOKENS = 8000        # reply budget for transcribing one photographed page
READ_GIVE_UP = 3               # stop after this many failures in a row (photos to a reader, sections to a teacher)
LARGE_IMAGE_BYTES = 15_000_000  # photos bigger than this may be refused by a reader (warned, still sent)
PDF_READ_DPI = 110             # PDF pages are rendered at this resolution for a vision reader

# Safety limits, checked before anything is unpacked from a book or sent to a reader. A book breaking one is refused
# with a BookError naming it, and import_book leaves the pack as it was. They're module settings: raise one (e.g.
# books.EPUB_MAX_TOTAL_BYTES = 2_000_000_000) only for a file you trust.
EPUB_MAX_TOTAL_BYTES = 512_000_000   # an EPUB's files unpacked, all together, by its zip directory (or on disk)
EPUB_MAX_MEMBER_BYTES = 200_000_000  # one file in an EPUB, unpacked
EPUB_MAX_MEMBERS = 10_000            # files in one EPUB (zip entries, or files in an unzipped EPUB folder)
EPUB_MAX_RATIO = 100                 # a file over EPUB_RATIO_MIN_BYTES, or the whole book once it unpacks to more
EPUB_RATIO_MIN_BYTES = 1_000_000     # ...than that, unpacking to more than this many times its packed size is a zip
                                     # bomb (book text and images compress 2-20 times)
EPUB_MAX_TEXT_BYTES = 64_000_000     # text read and parsed from one EPUB: its package file, table of contents and
                                     # chapters, each chapter once (a 1,000-page book is 3-5 MB of chapter files)
SCAN_MAX_IMAGE_BYTES = 100_000_000   # one page photo
SCAN_MAX_PIXELS = 200_000_000        # one page photo's width x height, from its PNG or JPEG header (a 200-megapixel
                                     # phone photo fits)
PDF_MAX_RENDER_PIXELS = 40_000_000   # one PDF page rendered for a reader at PDF_READ_DPI (a Letter page is about 1
                                     # megapixel, A0 about 19; rendering takes roughly 12 bytes of memory per pixel)
FACT_BATCH_SECTIONS = 10       # facts are saved, and progress recorded, after every this many sections
HEADING_SIZE_RATIO = 1.15      # PDF text this much bigger than body text is a heading
MONO_LINE_SHARE = 0.6          # a PDF line whose characters are at least this share monospaced is code

DRM_MESSAGE = ("This EPUB is DRM-protected. Periscope won't remove DRM; use a DRM-free copy, or scan/photograph "
               "pages of a print copy you own.")
PDF_LOCKED_MESSAGE = ("This PDF is password-protected or DRM-protected. Periscope won't remove that protection; use "
                      "a DRM-free copy, or scan/photograph pages of a print copy you own.")
PDF_NO_COPY_MESSAGE = ("This PDF's permissions don't allow copying or extracting its text. Periscope won't bypass "
                       "that; use a copy without that restriction, or scan/photograph pages of a print copy you own.")
KINDLE_MESSAGE = ("Kindle and Mobipocket files (.azw, .azw3, .kfx, .mobi, .prc) aren't supported. If your copy is "
                  "DRM-free, save it as EPUB or PDF first; Periscope won't remove DRM.")
EXPORT_IMAGES = "Export the photos as JPEG or PNG (most phones and photo apps can) and try again."

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
OTHER_IMAGE_EXTS = {".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".avif", ".jxl", ".dng", ".cr2",
                    ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".psd", ".svg"}
KINDLE_EXTS = {".azw", ".azw3", ".azw4", ".kfx", ".mobi", ".prc"}


class BookError(ValueError):
    """A book that can't (or mustn't) be read: DRM, an unsupported format, a hosted reader not allowed, …"""


@dataclass
class Book:
    """One book, read into sections. `kind` is "epub", "pdf" or "scans"; `files` the file(s) it was read from."""
    title: str
    author: str | None
    kind: str
    sections: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    language: str | None = None

    def code_samples(self) -> list[dict]:
        """Every code block in reading order, with where it came from: {chapter, section, page, printed_page, lang,
        code, godot}."""
        out = []
        for s in self.sections:
            for c in s.get("code") or []:
                out.append({"chapter": s.get("chapter"), "section": s.get("section"), "page": s.get("page"),
                            "printed_page": s.get("printed_page"), **c})
        return out

    def godot_counts(self) -> dict:
        """How many code blocks are Godot 3, Godot 4, or neither/unclear: {"3": n, "4": n, "unknown": n}."""
        c = Counter(x.get("godot") or "unknown" for x in self.code_samples())
        return {"3": c.get("3", 0), "4": c.get("4", 0), "unknown": c.get("unknown", 0)}

    def chapters(self) -> list[str]:
        """Chapter titles in order (each once)."""
        out = []
        for s in self.sections:
            ch = s.get("chapter")
            if ch and ch not in out:
                out.append(ch)
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def _warn(book_warnings: list, rep: dict, text: str):
    """A plain-English warning, kept on the Book and in the report's notes."""
    book_warnings.append(text)
    _note(rep, text)


# ====================================================================================== languages and Godot versions

LANG_ALIASES = {"gdscript": "gdscript", "gd": "gdscript", "godot": "gdscript", "gdscript2": "gdscript",
                "csharp": "csharp", "cs": "csharp", "c#": "csharp", "c-sharp": "csharp", "dotnet": "csharp",
                "gdshader": "gdshader", "godot-shader": "gdshader", "godotshader": "gdshader", "glsl": "glsl",
                "python": "python", "py": "python", "python3": "python", "py3": "python",
                "json": "json", "jsonc": "json", "json5": "json"}
GENERIC_HINTS = {"", "text", "plain", "plaintext", "txt", "none", "code", "nohighlight", "no-highlight", "default",
                 "source", "sourcecode", "listing", "programlisting", "literal", "pre"}
LANGS = ("gdscript", "csharp", "gdshader", "glsl", "python", "json", "other")

_LANG_SIGNALS = {
    "gdscript": [r"^\s*func\s+\w+\s*\(", r"^\s*extends\s+[A-Z]\w*", r"^\s*@?onready\b", r"^\s*@export\w*",
                 r"^\s*export\s*(\([^)]*\))?\s+var\b", r"^\s*var\s+\w+", r"^\s*signal\s+\w+", r"\$[A-Za-z_\"]",
                 r"^\s*class_name\s+\w+", r":=", r"^\s*@tool\b", r"^\s*match\s+.+:\s*$",
                 r"(?<!new )\bVector[234]i?\(", r"\b_physics_process\b|\b_process\b|\b_ready\b", r"^\s*const\s+[A-Z_]+\s*(:=|=)"],
    "csharp": [r"^\s*using\s+[\w.]+\s*;", r"\b(public|private|protected|internal)\s+(partial\s+)?class\b",
               r"^\s*namespace\s+[\w.]+", r";\s*$", r"\[Export\]", r"\bGD\.Print", r"\bnew\s+Vector[23]\(",
               r"\b(public|private|protected)\s+(override\s+|static\s+)*(void|int|float|bool|string|double)\b",
               r"\bvar\s+\w+\s*=\s*.*;\s*$"],
    "python": [r"^\s*def\s+\w+\s*\(.*\)\s*(->\s*[^:]+)?:\s*$", r"^\s*(import\s+\w|from\s+[\w.]+\s+import\b)",
               r"\bNone\b", r"__\w+__", r"^\s*if\s+__name__\b", r"\bTrue\b|\bFalse\b"],
}
_LANG_SIGNALS = {k: [re.compile(p, re.M) for p in v] for k, v in _LANG_SIGNALS.items()}
_GDSHADER = re.compile(r"^\s*shader_type\s+\w+\s*;|\bvoid\s+(fragment|vertex|light|start|process|sky|fog)\s*\(\s*\)", re.M)
_GLSL = re.compile(r"^\s*#version\s+\d+|\bgl_(FragColor|Position|FragCoord|FragData)\b|"
                   r"^\s*(uniform|varying|attribute|in|out)\s+(vec[234]|float|mat[234]|sampler2D|int)\b", re.M)


def _lang_from_hint(hint: str | None, code: str) -> str | None:
    """A language from a markup hint (class="language-gdscript", ```cs), or None when the hint is generic or absent.
    A specific hint that isn't one of ours (bash, cpp, ini…) is "other": the author said what it is."""
    h = (hint or "").strip().lower()
    if h in GENERIC_HINTS:
        return None
    if h in LANG_ALIASES:
        lang = LANG_ALIASES[h]
        return "gdshader" if lang == "glsl" and _GDSHADER.search(code or "") else lang
    if h in ("shader", "shaders", "godot_shader"):
        return "gdshader" if _GDSHADER.search(code or "") else "glsl"
    return "other"


def guess_language(code: str, hint: str | None = None) -> str:
    """The language of a code block: gdscript, csharp, gdshader, glsl, python, json or other.

    A markup hint wins when it names a language (`hint="cs"` → csharp, `hint="bash"` → other). Otherwise: text that
    parses as a JSON object or array is json; `shader_type …;` (or `void fragment()` and friends) is gdshader;
    `#version`, `gl_…` and `uniform vec4` declarations are glsl; then GDScript, C# and Python are scored by the lines
    that only one of them would write (`func x(`, `extends Node`, `$Sprite`, `:=` / `using Godot;`, `public partial
    class`, lines ending in `;` / `def x():`, `import`, `None`), and the best score wins. No signal at all is other."""
    from_hint = _lang_from_hint(hint, code)
    if from_hint:
        return from_hint
    s = (code or "").strip()
    if not s:
        return "other"
    if s[0] in "[{":
        try:
            json.loads(s)
            return "json"
        except ValueError:
            pass
    if _GDSHADER.search(s):
        return "gdshader"
    if _GLSL.search(s):
        return "glsl"
    scores = {k: sum(len(p.findall(s)) for p in pats) for k, pats in _LANG_SIGNALS.items()}
    best = max(scores.values())
    if best <= 0:
        return "other"
    winners = [k for k in ("gdscript", "csharp", "python") if scores[k] == best]
    return winners[0] if len(winners) == 1 else ("gdscript" if "gdscript" in winners else "other")


# Classes whose scripts have CanvasItem.update() in Godot 3 (CanvasItem, Node2D and Control, and their usual
# subclasses, by Godot 3 and Godot 4 names). Deliberately a list: AStarGrid2D, ImageTexture, HashingContext… have an
# update() of their own in Godot 4, so "any class" or "any …2D" would be wrong.
_CANVAS_ITEM = (r"(?:CanvasItem|Node2D|Sprite(?:2D)?|AnimatedSprite(?:2D)?|(?:Area|KinematicBody|CharacterBody|RigidBody|"
                r"StaticBody|AnimatableBody|Camera|Line|Polygon|Path|PathFollow|Position|Marker|Light|PointLight|"
                r"DirectionalLight|LightOccluder|Particles|GPUParticles|CPUParticles|RayCast|ShapeCast|RemoteTransform|"
                r"Skeleton|Bone|VisibilityNotifier|VisibleOnScreenNotifier|MeshInstance|CollisionShape|"
                r"CollisionPolygon|AudioStreamPlayer|NavigationRegion)2D|TileMap(?:Layer)?|YSort|ParallaxLayer|"
                r"BackBufferCopy|CanvasModulate|Control|\w*Container|Label|RichTextLabel|\w*Button|Panel|Popup\w*|"
                r"\w*Dialog|TextureRect|ColorRect|NinePatchRect|ReferenceRect|LineEdit|TextEdit|CodeEdit|Range|"
                r"ProgressBar|TextureProgress(?:Bar)?|[HV]?Slider|SpinBox|[HV]?ScrollBar|[HV]?Separator|ItemList|Tree|"
                r"Tabs|TabBar|GraphEdit|GraphNode|VideoPlayer|VideoStreamPlayer|ColorPicker)")
# 3D node classes (Godot 3 and Godot 4 names), whose scripts had the `translation` property in Godot 3.
_NODE_3D = (r"(?:Spatial|\w+3D|KinematicBody|RigidBody|StaticBody|Area|MeshInstance|Camera|CollisionShape|"
            r"CollisionPolygon|VehicleBody|Particles|CPUParticles|Skeleton|RayCast|SpringArm|PathFollow|Path|GridMap|"
            r"CSG\w+|DirectionalLight|OmniLight|SpotLight|SoftBody|PhysicalBone)")
# The script's own extends line: the first line that starts with `extends` (an inner class's is further down, or
# written `class X extends Y`).
_FIRST_EXTENDS = r"\A(?:(?![ \t]*extends\b)[^\n]*\n)*[ \t]*extends[ \t]+"


class _AllOf:
    """A marker that needs more than one pattern: `rx` must match, `needs` must match somewhere in the code too (when
    given), and `unless` must not (e.g. the script defines its own function of that name)."""

    def __init__(self, rx: str, needs: str | None = None, unless: str | None = None):
        self.rx, self.needs, self.unless = (re.compile(p, re.M) if p else None for p in (rx, needs, unless))

    def search(self, text: str) -> bool:
        return bool(self.rx.search(text) and (self.needs is None or self.needs.search(text))
                    and not (self.unless and self.unless.search(text)))


def _marker_rx(p):
    return re.compile(p, re.M) if isinstance(p, str) else _AllOf(*p)


# (pattern, what it shows, where it counts): "gd" = GDScript syntax, "cs" = C#, "sh" = shaders, "cls" = a Godot class
# name, which counts in any language (GDExtension C++ code names the same classes) but Python and JSON. A pattern may
# also be (pattern, needs, unless): see _AllOf. books_test.py's GodotBinaryTest has Godot 4.8 itself reject an example
# of each GDScript marker from `update()` on; some Godot 3 code only fails when it runs (`.empty()` on an untyped
# variable, `get_tree().change_scene(`), which is still Godot 3 code.
GODOT3_MARKERS = [
    (r"(?<![@\w])onready\s+var\b", "onready var (Godot 4 writes @onready)", "gd"),
    (r"(?<![@\w])export(\s*\([^)\n]*\))?\s+var\b", "export var (Godot 4 writes @export)", "gd"),
    (r"\byield\s*\(", "yield( (Godot 4 uses await)", "gd"),
    (r"\bKinematicBody(2D)?\b", "KinematicBody (Godot 4: CharacterBody2D/3D)", "cls"),
    (r"\bmove_and_slide\(\s*[A-Za-z_]", "move_and_slide(velocity, …) (Godot 4 takes no arguments)", "gd"),
    (r"\bMoveAndSlide\(\s*[A-Za-z_]", "MoveAndSlide(velocity, …) (Godot 4 takes no arguments)", "cs"),
    (r"\bsetget\b", "setget (Godot 4 uses set/get blocks)", "gd"),
    (r"\A(?:[ \t]*(?:#[^\n]*)?\n)*[ \t]*tool[ \t]*(?:\n|$)", "tool at the top (Godot 4 writes @tool)", "gd"),
    (r"\bconnect\(\s*[\"'][^\"']+[\"']\s*,\s*self\s*,\s*[\"']", 'connect("signal", self, "method")', "gd"),
    (r"\bSpatial(Material)?\b", "Spatial (Godot 4: Node3D / StandardMaterial3D)", "cls"),
    (r"\.instance\(\s*\)", ".instance() (Godot 4: instantiate())", "gd"),
    (r"\brand_range\(", "rand_range( (Godot 4: randf_range)", "gd"),
    (r"\bPool(String|Int|Real|Byte|Vector2|Vector3|Color)Array\b", "Pool…Array (Godot 4: Packed…Array)", "cls"),
    (r"\b(deg2rad|rad2deg)\(", "deg2rad/rad2deg (Godot 4: deg_to_rad/rad_to_deg)", "gd"),
    (r"\b(remote|master|puppet|remotesync|puppetsync)\s+func\b", "remote/master/puppet func (Godot 4: @rpc)", "gd"),
    (r"\bchange_scene\(", "change_scene( (Godot 4: change_scene_to_file)", "gd"),
    (r"\bBUTTON_(LEFT|RIGHT|MIDDLE)\b", "BUTTON_LEFT (Godot 4: MOUSE_BUTTON_LEFT)", "gd"),
    (r"\bhint_albedo\b", "hint_albedo (Godot 4: source_color)", "sh"),
    (r"\b(WORLD|CAMERA)_MATRIX\b", "WORLD_MATRIX/CAMERA_MATRIX (Godot 4: MODEL_MATRIX/INV_VIEW_MATRIX)", "sh"),
    # CanvasItem.update(): a bare update() (or self.update()) with no arguments in a CanvasItem script (one that
    # extends a CanvasItem class, or a fragment with no extends line that draws in _draw()), unless the script has
    # its own func update. update(delta), dict.update() or astar.update() are other functions.
    ((r"(?<![\w.$@])(?:self\s*\.\s*)?update\(\s*\)",
      rf"{_FIRST_EXTENDS}{_CANVAS_ITEM}\b|\A(?![\s\S]*^[ \t]*extends\b)[\s\S]*\bfunc\s+_draw\s*\(",
      r"\bfunc\s+update\s*\("), "update() (Godot 4: queue_redraw())", "gd"),
    ((r"(?<![\w.$@])stepify\(", None, r"\bfunc\s+stepify\s*\("), "stepify( (Godot 4: snapped)", "gd"),
    (r"\bOS\s*\.\s*get_(ticks_msec|ticks_usec|unix_time|system_time_secs|system_time_msecs|datetime|date|time)\s*\(",
     "OS.get_ticks_msec() and other OS time functions (Godot 4: the Time singleton)", "gd"),
    (r"\bOS\s*\.\s*(window_\w+|set_window_title\s*\()", "OS.window_… (Godot 4: DisplayServer or get_window())", "gd"),
    ((r"\.\s*empty\(\s*\)", None, r"\bfunc\s+empty\s*\("), ".empty() (Godot 4: is_empty())", "gd"),
    # Spatial.translation: a bare `translation` (read or assigned) in a 3D node's script that doesn't declare its own
    # (a variable, constant, loop variable or parameter of that name).
    ((r"(?<![\w.$@])translation\b(?!\s*\()", rf"{_FIRST_EXTENDS}{_NODE_3D}\b",
      r"\b(?:var|const|for)\s+translation\b|\bfunc\b[^(\n]*\([^)]*\btranslation\b"),
     "translation (Godot 4: position)", "gd"),
    (r"^[ \t]*extends[ \t]+Reference\b", "extends Reference (Godot 4: RefCounted)", "gd"),
    (r"(?<![\w.$@])funcref\(", "funcref( (Godot 4: Callable)", "gd"),
]
GODOT4_MARKERS = [
    (r"@onready\b", "@onready", "gd"),
    (r"@export(_\w+)?\b", "@export", "gd"),
    (r"(?<![\w.])await\s", "await", "gd"),
    (r"\bCharacterBody(2D|3D)\b", "CharacterBody2D/3D", "cls"),
    (r"(?<![\w.])super\s*[(.]", "super( / super.method(", "gd"),
    (r"@tool\b", "@tool", "gd"),
    (r"\b\w+\.connect\(\s*(?:func\b|Callable\(|(?![\"'\s])[\w.]+\s*[,)])", "signal.connect(callable)", "gd"),
    (r"\bNode3D\b", "Node3D", "cls"),
    (r"\binstantiate\(", "instantiate()", "gd"),
    (r"\bmove_and_slide\(\s*\)", "move_and_slide() with no arguments", "gd"),
    (r"\bMoveAndSlide\(\s*\)", "MoveAndSlide() with no arguments", "cs"),
    (r"\bPacked(String|Int32|Int64|Float32|Float64|Byte|Vector2|Vector3|Color)Array\b", "Packed…Array", "cls"),
    (r"\b(deg_to_rad|rad_to_deg)\(", "deg_to_rad/rad_to_deg", "gd"),
    (r"@rpc\b", "@rpc", "gd"),
    (r"\bchange_scene_to_(file|packed)\(", "change_scene_to_file/packed", "gd"),
    (r"\bMOUSE_BUTTON_(LEFT|RIGHT|MIDDLE)\b", "MOUSE_BUTTON_LEFT", "gd"),
    (r"\bpartial\s+class\b", "partial class (Godot 4 C# scripts)", "cs"),
    (r"\b(StandardMaterial|Camera|Area|RigidBody|StaticBody|CollisionShape|MeshInstance)3D\b", "…3D node names",
     "cls"),
    (r"\bsource_color\b", "source_color", "sh"),
    (r"\b(MODEL|INV_VIEW)_MATRIX\b", "MODEL_MATRIX/INV_VIEW_MATRIX", "sh"),
]
GODOT3_MARKERS = [(_marker_rx(p), what, where) for p, what, where in GODOT3_MARKERS]
GODOT4_MARKERS = [(_marker_rx(p), what, where) for p, what, where in GODOT4_MARKERS]
_GODOT_LANGS = {"gdscript", "csharp", "gdshader", "glsl", "other"}
# C-style blocks and statements: `) {`, a lone `}`, a line ending in `;`. GDScript has none of them.
_C_LIKE = re.compile(r"\)\s*\{|^\s*\}[;,)]*\s*$|;\s*$", re.M)


def _marker_lang(code: str, lang: str | None) -> tuple[str, bool]:
    """(language, foreign) for matching markers. `lang` may be one of LANGS, any language name or markup hint
    ("cs" → csharp, "javascript" → other), or None (guessed). `foreign` is True when it names a language that isn't
    one of ours (the author said the code is JavaScript, C++, Swift…), as opposed to "other" meaning unknown."""
    if lang is None:
        return guess_language(code), False
    low = str(lang).strip().lower()
    if low in LANGS:
        return low, False
    named = _lang_from_hint(low, code)
    if named is None:                     # a generic label ("text", "code"): guess
        return guess_language(code), False
    return named, named == "other"


def _code_only(code: str, lang: str) -> str:
    """`code` with its comments taken out and the text inside its string literals replaced by "x", so markers count
    only where they are real syntax: `# in Godot 4 you'd write @onready` or `print("use await")` says nothing about
    the Godot the code was written for. Comments by language: `#` in GDScript, `//` and `/* */` in C# and shaders,
    all of them in other code. Quotes and line breaks are kept, so `connect("pressed", self, "_on_pressed")` still
    reads as a Godot 3 call and markers anchored to the start of a line still line up. Strings may be "…", '…',
    triple-quoted, or C#'s verbatim @"…"; a quote left open ends at the end of its line."""
    hash_comments = lang in ("gdscript", "python", "other")
    slash_comments = lang in ("csharp", "gdshader", "glsl", "other")
    out: list[str] = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if (hash_comments and c == "#") or (slash_comments and code.startswith("//", i)):
            j = code.find("\n", i)
            i = n if j < 0 else j
            continue
        if slash_comments and code.startswith("/*", i):
            j = code.find("*/", i + 2)
            end = n if j < 0 else j + 2
            out.append("\n" * code.count("\n", i, end))
            i = end
            continue
        if c in "\"'":
            q = c * 3 if code.startswith(c * 3, i) else c
            verbatim = lang == "csharp" and c == '"' and code[max(0, i - 2):i].replace("$", "").endswith("@")
            j, closed = i + len(q), False
            while j < n:
                if verbatim and code.startswith('""', j):
                    j += 2
                    continue
                if code.startswith(q, j):
                    closed = True
                    break
                if code[j] == "\\" and not verbatim:
                    j += 2
                    continue
                if code[j] == "\n" and len(q) == 1 and not verbatim:
                    break
                j += 1
            out.append(q + re.sub(r"[^\n]+", "x", code[i + len(q):j]) + (q if closed else ""))
            i = j + len(q) if closed else j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _marker_counts(where: str, lang: str, foreign: bool, c_like: bool) -> bool:
    """Whether a marker for `where` (see GODOT3_MARKERS) counts in code of this language."""
    if where == "cls":
        return True
    if lang == "other" and not foreign:   # unlabelled code no language could be told from: GDScript unless C-like
        return where != "gd" or not c_like
    return {"gd": lang == "gdscript", "cs": lang == "csharp", "sh": lang in ("gdshader", "glsl")}[where]


def godot_markers(code: str, lang: str | None = None) -> dict:
    """The Godot 3 and Godot 4 markers found in `code`: {"3": [what…], "4": [what…]} (see GODOT3_MARKERS and
    GODOT4_MARKERS).

    Markers are looked for in the code itself, with comments and the text of strings taken out (`_code_only`), and
    only count in the languages they belong to. GDScript syntax (`await`, `super(`, `@onready`, `yield(`…) counts in
    GDScript, and in unlabelled code that guess_language couldn't place, unless that code is C-like (braces,
    semicolons): `await` and `super(` are ordinary JavaScript, Swift, C# and Python. C# and shader markers count in
    C# and in shaders. Godot class names (`Node3D`, `KinematicBody`…) count in any language but Python and JSON,
    including code labelled as another language, since GDExtension C++ names the same classes. Python and JSON
    never have markers. `lang` is one of LANGS, or a language name or markup hint ("cs", "javascript", "cpp"); a
    name that isn't one of ours means the author said the code is in another language. Guessed when not given."""
    lang, foreign = _marker_lang(code or "", lang)
    out = {"3": [], "4": []}
    if lang not in _GODOT_LANGS:
        return out
    plain = _code_only(code or "", lang)
    c_like = bool(_C_LIKE.search(plain))
    for key, markers in (("3", GODOT3_MARKERS), ("4", GODOT4_MARKERS)):
        for rx, what, where in markers:
            if _marker_counts(where, lang, foreign, c_like) and rx.search(plain):
                out[key].append(what)
    return out


def godot_version(code: str, lang: str | None = None) -> str | None:
    """"3" or "4" when the code's syntax shows which Godot it was written for, else None.

    Godot 3 markers include `onready var`, `export var`, `yield(`, `KinematicBody`, `move_and_slide(velocity…)`,
    `setget`, `tool` at the top, `connect("x", self, "y")` and calls Godot 4 renamed (a CanvasItem script's
    `update()`, `stepify(`, `OS.get_ticks_msec()`, `.empty()`…); Godot 4 markers include `@onready`, `@export`,
    `await`, `CharacterBody2D/3D`, `super(`, `@tool` and `signal.connect(callable)` (the full lists are
    GODOT3_MARKERS and GODOT4_MARKERS; where each counts, and that comments and strings don't, is in
    `godot_markers`). Code with markers of one version only is that version; code with both (a migration example,
    say) is the version with more distinct markers, and None on a tie. Code with no markers is None: plenty of
    GDScript reads the same in both."""
    m = godot_markers(code, lang)
    n3, n4 = len(m["3"]), len(m["4"])
    if n3 == n4:
        return None
    return "3" if n3 > n4 else "4"


def _code_item(code: str, hint: str | None = None) -> dict:
    lang = guess_language(code, hint)
    foreign = lang == "other" and _lang_from_hint(hint, code) == "other"     # the markup named another language
    return {"lang": lang, "code": code, "godot": godot_version(code, hint if foreign else lang)}


# ====================================================================================== privacy

_LAN_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal", ".localdomain", ".ts.net")
_TAILNET = ipaddress.ip_network("100.64.0.0/10")
VISION_PORT = 8337
_HOSTED_MODEL = re.compile(
    r"(^|[/:\s])(claude|anthropic|gpt-(?!oss)|chatgpt|openai|o[1345](-|$)|gemini|grok|kimi|moonshot|sonnet|opus|haiku|"
    r"command-r|mistral-(large|medium)|deepseek-(chat|reasoner)|sonar|perplexity)", re.I)


def _number_host(host: str):
    """A dotless host written as one number ("134744072", "0x08080808", "0177"), as the IPv4 address the C library
    resolves it to (8.8.8.8, 8.8.8.8, 0.0.0.127); None if it isn't all digits (or 0x and hex digits); False if it is
    but isn't a valid address."""
    if re.fullmatch(r"0x[0-9a-f]*", host):
        value = int(host[2:] or "0", 16)
    elif re.fullmatch(r"0[0-7]*", host):
        value = int(host, 8)
    elif re.fullmatch(r"[0-9]+", host):
        value = int(host) if host[0] != "0" else -1       # a leading 0 then an 8 or 9: inet_aton refuses it
    else:
        return None
    return ipaddress.IPv4Address(value) if 0 <= value <= 0xFFFFFFFF else False


_WHERE = {"computer": "on this computer", "lan": "on your local network", "own": "on your own network"}


def _ip_where(ip) -> str | None:
    """"computer" (loopback, 0.0.0.0), "own" (your tailnet, 100.64/10), "lan" (a private or link-local address), or
    None (a public address)."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_unspecified:
        return "computer"
    if ip.version == 4 and ip in _TAILNET:
        return "own"
    if ip.is_private or ip.is_link_local:
        return "lan"
    return None


def _url_where(url: str) -> str | None:
    """Where `url` points: "computer", "lan", "own" (see `url_location`) or None when it isn't local."""
    try:
        host = urllib.parse.urlsplit(url if "//" in (url or "") else f"//{url}").hostname or ""
    except ValueError:
        return None
    host = host.strip("[]").lower().rstrip(".")
    if not host:
        return None
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        return "computer"
    if host.endswith(_LAN_SUFFIXES):
        return "own"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if "." in host:
            return None
        number = _number_host(host)
        if number is None:
            return "own"                # a single-label name only resolves on your own network
        return _ip_where(number) if number else None
    return _ip_where(ip)


def url_location(url: str) -> str | None:
    """Where a local `url` points, in words: "on this computer" (loopback: 127.0.0.0/8, ::1, localhost, 0.0.0.0),
    "on your local network" (a private or link-local address: 10/8, 172.16/12, 192.168/16, 169.254/16, fc00::/7,
    fe80::/10), or "on your own network" (your tailnet, 100.64/10, or a name only your own network resolves: *.local,
    *.lan, *.ts.net, a bare name such as `spark`). None when `url` isn't local (`is_local_url`)."""
    return _WHERE.get(_url_where(url))


def is_local_url(url: str) -> bool:
    """Whether `url` points at this computer or your local network: loopback (127.0.0.0/8, ::1, localhost, 0.0.0.0),
    private LAN ranges (10/8, 172.16/12, 192.168/16, IPv6 fc00::/7), link-local (169.254/16, fe80::/10), your own
    tailnet (100.64/10, *.ts.net), and LAN names (*.local, *.lan, *.home.arpa, *.internal, or a bare name with no
    dots such as `spark`). No DNS lookups: a public-looking name counts as not local even if it resolves to your LAN
    (use its IP address instead). A dotless host that is a number ("134744072", "0x08080808") isn't a LAN name: the
    C library reads it as an IPv4 address (both of those are 8.8.8.8), so it is judged as that address. Which of
    these it is, in words: `url_location`."""
    return _url_where(url) is not None


def _shown_url(url: str) -> str:
    """`url` as it may be written down: without user:password@, ?query or #fragment (evaluate.public_url); a URL
    that doesn't parse is shown as "(an address that doesn't parse)", since its parts can't be told apart."""
    from .evaluate import public_url
    return public_url(url) or ("(an address that doesn't parse)" if url else "")


def _endpoint(reader) -> tuple[str, str]:
    """(base_url, model) of a reader given as a Teacher, a dict or a URL string."""
    if isinstance(reader, str):
        return reader, ""
    if isinstance(reader, dict):
        return str(reader.get("base_url") or ""), str(reader.get("model") or "")
    return str(getattr(reader, "base_url", "") or ""), str(getattr(reader, "model", "") or "")


def reader_privacy(reader) -> dict:
    """Whether book pages sent to `reader` (a Teacher, a {"base_url", "model"} dict, a URL, or None) stay on your
    computer or local network: {"local": bool, "warning": str or None, "host", "url", "model"}.

    - No reader: nothing is sent; local.
    - A URL that isn't local (`is_local_url`): not local, and the warning names the host that would get the pages.
    - A local URL serving a model whose name is a hosted one (claude…, gpt-5, gemini, kimi…): not local. That is a
      local gateway forwarding to a provider, like Vision's local API server with a hosted route.
    - Vision's local API server (port 8337) with any other model name: local, with a warning that the pages go
      wherever that Vision route goes (check it runs on your own hardware).
    - Anything else local (Ollama, llama.cpp, LM Studio, your Spark on the LAN): local, no warning.

    This judges the URL and model name alone, with no network call. Before book pages are actually sent,
    `read_book`, `import_book` and `propose_book_facts` also ask Vision about a Vision route (`vision_route`) and
    refuse it, like a hosted endpoint, unless Vision reports it as private.

    "url" (and the warning) give the URL without any user:password@, ?query or #fragment (`_shown_url`): this goes
    into job results, logs and the app, and a key can hide there."""
    if reader is None:
        return {"local": True, "warning": None, "host": None, "url": None, "model": None}
    raw, model = _endpoint(reader)
    url = _shown_url(raw)
    try:
        parts = urllib.parse.urlsplit(raw)
        host, port = parts.hostname or url, parts.port
    except ValueError:
        host, port = url, None
    out = {"local": True, "warning": None, "host": host, "url": url, "model": model}
    if not is_local_url(raw):
        out["local"] = False
        out["warning"] = (f"Book pages would be sent to {host} ({url}), which is not on this computer or your local "
                          f"network.")
        return out
    vision = port == VISION_PORT
    via = "Vision's local API server" if vision else f"the server at {url}"
    if model and _HOSTED_MODEL.search(model):
        out["local"] = False
        out["warning"] = (f"{url} is {url_location(raw)}, but the model {model!r} looks like a hosted model: {via} "
                          f"would forward book pages to its provider. Use a model that runs on your own hardware "
                          f"(your Spark, Ollama…).")
        return out
    if vision:
        out["warning"] = (f"{url} is Vision's local API server: book pages go wherever the route "
                          f"{model or '(Vision main model)'!r} sends them. Make sure that route runs on your own "
                          f"hardware, not a hosted provider.")
    return out


VISION_ASK_TIMEOUT = 5.0       # seconds to wait for Vision's GET /v1/models when checking a route's privacy


def _is_vision(reader) -> bool:
    """Whether `reader` is Vision's local API server (a local URL on port VISION_PORT)."""
    url, _ = _endpoint(reader)
    try:
        port = urllib.parse.urlsplit(url).port
    except ValueError:
        return False
    return port == VISION_PORT and is_local_url(url)


def vision_route(reader, timeout: float = VISION_ASK_TIMEOUT) -> dict | None:
    """The route of Vision's local API server that `reader` (a Teacher, a {"base_url", "model"} dict or a URL)
    reaches, as Vision describes it in GET /v1/models: {"name", "model", "route_id", "main", "private", "error"}.

    Vision picks a request's route by route id, then route name, then model id (case ignored), and sends an empty,
    "default" or unknown model to its main model; this does the same. `private` is Vision's own verdict: True when
    the route's server is on your hardware (or you marked the route private in Vision), False for a hosted provider,
    None when Vision's answer doesn't say. When Vision can't be asked (not running, an error), every field is None
    but `error`, which says why. Returns None when `reader` isn't Vision's local API server (`_is_vision`)."""
    if reader is None or not _is_vision(reader):
        return None
    url, model = _endpoint(reader)
    out = {"name": None, "model": None, "route_id": None, "main": None, "private": None, "error": None}
    headers = reader._headers() if hasattr(reader, "_headers") else {}
    try:
        req = urllib.request.Request(url.rstrip("/") + "/models", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        routes = [m for m in (data.get("data") or []) if isinstance(m, dict)]
    except (OSError, ValueError, AttributeError) as e:
        out["error"] = f"Vision didn't answer GET {url.rstrip('/')}/models ({e})"
        return out
    if not routes:
        out["error"] = "Vision listed no routes"
        return out
    main = next((m for m in routes if m.get("main") is True), routes[0])
    wanted = (model or "").strip().lower()
    route = main
    if wanted and wanted != "default":
        for key in ("route_id", "name", "id"):
            hit = next((m for m in routes if str(m.get(key) or "").lower() == wanted), None)
            if hit is not None:
                route = hit
                break
    out.update(name=route.get("name"), model=route.get("id"), route_id=route.get("route_id"),
               main=route is main, private=route.get("private") if isinstance(route.get("private"), bool) else None)
    return out


def _privacy(who) -> dict:
    """`reader_privacy(who)`, then for a Vision route Vision's own verdict (`vision_route`): a route Vision reports
    as private is local, with no warning; one it reports as hosted, or one it can't vouch for, isn't local."""
    pv = reader_privacy(who)
    if not pv["local"] or not _is_vision(who):
        return pv
    route = vision_route(who)
    pv["vision_route"] = route
    label = repr(pv["model"] or "(Vision main model)")
    if route["private"] is True:
        pv["warning"] = None
    elif route["private"] is False:
        pv["local"] = False
        pv["warning"] = (f"{pv['url']} is Vision's local API server, and Vision says the route {label} "
                         f"({route['name'] or route['model']}) isn't private: it forwards book pages to a hosted "
                         f"provider. Pick a route that runs on your own hardware.")
    else:
        pv["local"] = False
        why = route["error"] or "Vision's answer doesn't say whether the route is private"
        pv["warning"] = (f"{pv['url']} is Vision's local API server, which can forward book pages to a hosted "
                         f"provider, and Periscope couldn't confirm that the route {label} runs on your own hardware "
                         f"({why}).")
    return pv


def _require_private(role: str, who, allow_hosted: bool, warnings: list, rep: dict) -> dict:
    """Refuse (BookError) to send book pages to a non-local `who` (`_privacy`: a Vision route counts as local only
    when Vision says it's private) unless `allow_hosted`; record any warning."""
    pv = _privacy(who)
    if not pv["local"] and not allow_hosted:
        raise BookError(f"Refusing to send book pages to the {role} at {pv['host']}: {pv['warning']} Pass "
                        f"allow_hosted=True to send them anyway.")
    if pv["warning"]:
        text = (f"The {role} at {pv['host']} may be hosted; you allowed book pages to be sent there "
                f"(allow_hosted=True). {pv['warning']}") if not pv["local"] else pv["warning"]
        _warn(warnings, rep, text)
    elif (pv.get("vision_route") or {}).get("private"):
        _note(rep, f"The {role} is Vision's route {pv['vision_route']['name'] or pv['vision_route']['model']!r}, "
                   f"which Vision reports as private (it runs on your own hardware).")
    return pv


def _as_reader(x):
    """A Teacher (or anything with .chat) from a Teacher, a {"base_url", "model", …} dict, a URL string, or None."""
    if x is None:
        return None
    if isinstance(x, dict):
        t = Teacher.from_dict(x)
        if t is None:
            raise BookError("A reader given as a dict needs a base_url, e.g. {'base_url': "
                            "'http://127.0.0.1:11434/v1', 'model': 'qwen2.5vl:7b'}")
        return t
    if isinstance(x, str):
        return Teacher(base_url=x)
    if not hasattr(x, "chat"):
        raise BookError(f"A reader must be a Teacher, a dict with a base_url, or a URL (got {type(x).__name__})")
    return x


# ====================================================================================== blocks → sections
#
# Every reader below turns its pages into a flat list of blocks, and _build_sections turns blocks into sections:
#   {"t": "h", "level": n, "text": …}    a heading
#   {"t": "p", "text": …}                a paragraph (or list items, one per line)
#   {"t": "code", "code": …, "hint": …}  a code block (hint: the markup's language, if any)
#   {"t": "table", "text": …}            a table, flattened
#   {"t": "fig", "text": "[Figure: …]"}  a figure
#   {"t": "page", "page": n, "printed": …, "file": …}   a new page (PDF and scans) or a page-break marker (EPUB)
#   {"t": "doc", "label": …, "file": …}  a new EPUB content document (label: its top-level table-of-contents entry)

CHAPTER_WORD = re.compile(r"^\s*(chapter|appendix|part|lesson|unit)\s+([0-9]+|[ivxlc]+|[a-z]+)\b", re.I)
_FIGURE_LINE = re.compile(r"^\s*\[(figure|fig\.?|image|diagram|illustration|photo|screenshot)\b[^\]]*\]\s*$", re.I)


def _page_no(x):
    """A printed page number as an int when it is one ("37" → 37), else as written ("xii"), or None."""
    if x is None:
        return None
    t = str(x).strip()
    if not t:
        return None
    return int(t) if t.isdigit() else t


def _fence(code: dict) -> str:
    lang = code["lang"] if code["lang"] != "other" else ""
    return f"```{lang}\n{code['code']}\n```"


def _chapter_level(blocks: list[dict], kind: str) -> int:
    """The heading level that starts a chapter. If some headings read "Chapter 3…" (or Part/Appendix/Lesson), their
    most common level; otherwise, for an EPUB, the most common top heading level of its content documents (each
    document is usually a chapter); for PDFs and scans, the top heading level in the book."""
    heads = [b for b in blocks if b["t"] == "h"]
    if not heads:
        return 0
    strong = [b["level"] for b in heads if CHAPTER_WORD.match(b["text"])]
    if strong:
        return Counter(strong).most_common(1)[0][0]
    if kind == "epub":
        tops, cur = [], None
        for b in blocks:
            if b["t"] == "doc":
                if cur is not None:
                    tops.append(cur)
                cur = None
            elif b["t"] == "h":
                cur = b["level"] if cur is None else min(cur, b["level"])
        if cur is not None:
            tops.append(cur)
        if tops:
            counts = Counter(tops)
            return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return min(b["level"] for b in heads)


# The first line of a listing that can only start a script, so a block starting with one never continues the
# listing on the page before: extends / class_name / @tool / tool (GDScript), using …; / namespace (C#), shader_type.
_STARTS_A_SCRIPT = re.compile(r"^\s*(extends\s+[\w.\"']|class_name\s+\w|@tool\b|tool\s*$|using\s+[\w.]+\s*;|"
                              r"namespace\s+[\w.]+|shader_type\s+\w+)")


def _continues(last: dict, last_hint: str | None, code: str, hint: str | None) -> bool:
    """Whether a code block that starts a page continues the listing that ended the page before (`last`, a code
    item, with the markup hint it had): not when the two name different languages (a GDScript listing, then the C#
    version on the next page, as the Godot docs set them), whether named by their markup or, for both, guessed
    with confidence; and not when the new block starts the way only a whole script starts (`extends Node`,
    `using Godot;`, `shader_type spatial;`). A fragment no language can be told from ("}", "return x") continues."""
    first = next((ln for ln in code.split("\n") if ln.strip()), "")
    if _STARTS_A_SCRIPT.match(first):
        return False
    family = {"glsl": "gdshader"}         # a shader's continuation has no shader_type line to tell the two apart
    named = [family.get(x, x) for x in (_lang_from_hint(last_hint, last["code"]), _lang_from_hint(hint, code))]
    if named[0] and named[1] and named[0] != named[1]:
        return False
    a, b = (family.get(x, x) for x in (last["lang"], guess_language(code, hint)))
    return a == b or "other" in (a, b)


def _build_sections(blocks: list[dict], kind: str) -> list[dict]:
    """Sections from blocks (see the comment above). A heading at or above the chapter level starts a chapter, a
    deeper one a section (nested sections are named "Outer › Inner"). For PDFs and scans a section is also cut at
    each page, so every section has one page; a code block that runs over a page break is kept whole, with the page
    it started on (`_continues` says when the code at the top of a page is the rest of the listing before rather
    than a new one). An EPUB document with no chapter heading of its own starts a chapter named by the table of
    contents, if it has an entry there; otherwise it continues the chapter before."""
    split_pages = kind in ("pdf", "scans")
    level = _chapter_level(blocks, kind)
    # Which EPUB documents hold a chapter heading of their own (so their table-of-contents label isn't needed).
    has_chapter, cur_doc = {}, None
    for i, b in enumerate(blocks):
        if b["t"] == "doc":
            cur_doc = i
            has_chapter[i] = False
        elif b["t"] == "h" and b["level"] <= level and cur_doc is not None:
            has_chapter[cur_doc] = True

    sections: list[dict] = []
    st = {"chapter": None, "stack": [], "page": None, "printed": None, "file": None}
    buf = {"items": [], "code": [], "cut": [], "hint": [], "page": None, "printed": None, "file": None}
    pending: dict | None = None

    def flush():
        if buf["items"]:
            sections.append({"chapter": st["chapter"],
                             "section": " › ".join(t for _, t in st["stack"]) or None,
                             "text": "\n\n".join(buf["items"]).strip(), "code": list(buf["code"]),
                             "page": buf["page"], "printed_page": buf["printed"], "file": buf["file"]})
        buf["items"], buf["code"], buf["cut"], buf["hint"] = [], [], [], []

    def turn_page():
        nonlocal pending
        if pending is not None:
            flush()
            st["page"], st["printed"] = pending.get("page"), _page_no(pending.get("printed"))
            st["file"] = pending.get("file") or st["file"]
            pending = None

    def add(text: str, code: dict | None = None, cut: int = 0, hint: str | None = None):
        if not buf["items"]:
            buf["page"], buf["printed"], buf["file"] = st["page"], st["printed"], st["file"]
        buf["items"].append(text)
        if code is not None:
            buf["code"].append(code)
            buf["cut"].append(cut)
            buf["hint"].append(hint)

    for i, b in enumerate(blocks):
        t = b["t"]
        if t == "doc":
            turn_page()
            flush()
            st["file"] = b.get("file")
            if b.get("label") and not has_chapter.get(i):
                st["chapter"], st["stack"] = b["label"], []
            continue
        if t == "page":
            if split_pages:
                if pending is not None:          # a page with nothing on it
                    turn_page()
                pending = b
            else:                                 # an EPUB page-break marker: the next section starts on this page
                st["printed"] = _page_no(b.get("printed")) or st["printed"]
            continue
        if t == "h":
            turn_page()
            flush()
            if b["level"] <= level:
                st["chapter"], st["stack"] = b["text"], []
            else:
                while st["stack"] and st["stack"][-1][0] >= b["level"]:
                    st["stack"].pop()
                st["stack"].append((b["level"], b["text"]))
            continue
        if t == "code":
            code = b["code"]
            if pending is not None and buf["code"] and buf["items"] and buf["items"][-1].startswith("```") \
                    and _continues(buf["code"][-1], buf["hint"][-1], code, b.get("hint")):
                # The page ended with code and the next one starts with its continuation: one listing.
                last, cut = buf["code"][-1], buf["cut"][-1]
                if cut and b.get("dedent"):      # dedent the continuation as much as the listing's first part
                    code = "\n".join(ln[min(cut, len(ln) - len(ln.lstrip(" "))):] for ln in code.split("\n"))
                merged = last["code"].rstrip("\n") + "\n" + code
                hint = buf["hint"][-1] or b.get("hint") or (last["lang"] if last["lang"] != "other" else None)
                buf["code"][-1] = _code_item(merged, hint)
                buf["hint"][-1] = hint
                buf["items"][-1] = _fence(buf["code"][-1])
                continue
            turn_page()
            cut = 0
            if b.get("dedent"):
                lead = [len(ln) - len(ln.lstrip(" ")) for ln in code.split("\n") if ln.strip()]
                cut = min(lead) if lead else 0
                code = textwrap.dedent(code)
            item = _code_item(code, b.get("hint"))
            add(_fence(item), item, cut, b.get("hint"))
            continue
        turn_page()
        add(b["text"])
    turn_page()
    flush()
    return sections


# ====================================================================================== EPUB


def _size(n: float) -> str:
    """A byte count in words: 1.2 GB, 512 MB, 3.4 MB, 40 KB, 900 bytes."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            v = n / scale
            return f"{v:,.1f} {unit}" if v < 10 and unit != "KB" else f"{v:,.0f} {unit}"
    return f"{int(n)} bytes"


class _LimitError(BookError):
    """A book refused by a safety limit (EPUB_MAX_*, SCAN_MAX_*)."""


_UNPACKED, _READ, _KEPT, _SENT = ("Nothing was unpacked from it.", "Nothing was read from it.",
                                  "Nothing read from it was kept.", "Nothing was sent to the reader.")


def _refused(name: str, why: str, setting: str | None = None, done: str = _UNPACKED) -> BookError:
    """The BookError for a book that breaks a safety limit: what it broke, that nothing was taken from it (`done`),
    and, for a size limit, the setting that could be raised."""
    tail = f" {setting} is a setting in periscope.packs.books; raise it only for a file you trust." if setting else ""
    return _LimitError(f"{name} wasn't read: {why}. {done}{tail}")


_EOCD = struct.Struct("<4s4H2LH")            # a zip's end-of-central-directory record
_EOCD64_LOCATOR = struct.Struct("<4sLQL")    # ...the zip64 locator just before it
_EOCD64 = struct.Struct("<4sQ2H2L4Q")        # ...and the zip64 record just before that


def _zip_directory(path: Path) -> tuple[int, int] | None:
    """(entries, central-directory bytes) as zipfile.ZipFile will find them, read from the zip's end records without
    parsing the directory itself (which zipfile does all at once, in memory, for as many bytes as the directory size
    says). The records are found the way zipfile finds them: the end record at the very end of the file when it has
    no comment, else the last one in the final 64 KB; then, whenever a zip64 locator sits just before it, the zip64
    record it points to, which zipfile believes over the plain record. None when zipfile would find no usable end
    record either (then it isn't a zip). Raises BookError for a zip64 record that disagrees with a plain record that
    isn't just a placeholder (0xFFFF...), which only a crafted file has."""
    with open(path, "rb") as fh:
        size = fh.seek(0, 2)
        if size < _EOCD.size:
            return None
        fh.seek(size - _EOCD.size)
        last = fh.read(_EOCD.size)
        if last[:4] == b"PK\x05\x06" and last[-2:] == b"\0\0":     # no comment: the record ends the file
            rec, at = _EOCD.unpack(last), size - _EOCD.size
        else:
            start = max(0, size - _EOCD.size - 0xFFFF)          # the record, then a comment of up to 64 KB
            fh.seek(start)
            tail = fh.read()
            i = tail.rfind(b"PK\x05\x06")
            if i < 0 or len(tail) - i < _EOCD.size:
                return None
            rec, at = _EOCD.unpack_from(tail, i), start + i
        entries, cd_size = rec[4], rec[5]
        locator_at = at - _EOCD64_LOCATOR.size
        if locator_at < 0:
            return entries, cd_size
        fh.seek(locator_at)
        sig, disk, reloff, disks = _EOCD64_LOCATOR.unpack(fh.read(_EOCD64_LOCATOR.size))
        if sig != b"PK\x06\x07":
            return entries, cd_size
        rec_at = locator_at - _EOCD64.size                      # where the zip64 record sits with nothing after it
        if disk != 0 or disks > 1 or reloff > rec_at:
            return None                                         # zipfile refuses these
        fh.seek(reloff)
        data, extra = fh.read(_EOCD64.size), rec_at - reloff
        if not data.startswith(b"PK\x06\x06") and reloff != rec_at:
            fh.seek(rec_at)
            data, extra = fh.read(_EOCD64.size), 0
        if len(data) < _EOCD64.size or not data.startswith(b"PK\x06\x06"):
            return None
        rec64 = _EOCD64.unpack(data)
        if rec64[9] + rec64[8] != reloff or rec64[1] + 12 != _EOCD64.size + extra:
            return None
        entries64, cd_size64 = rec64[7], rec64[8]
        if entries not in (0xFFFF, entries64 & 0xFFFF) or cd_size not in (0xFFFFFFFF, cd_size64 & 0xFFFFFFFF):
            raise _refused(path.name, f"its zip end records disagree (the zip64 one lists {entries64:,} files in a "
                                      f"{_size(cd_size64)} directory, the plain one {entries:,} in {_size(cd_size)}), "
                                      f"as only a crafted file's do")
        return entries64, cd_size64


_DRIVE = re.compile(r"^[A-Za-z]:")
ARCHIVE_EXTS = (".zip", ".epub", ".jar", ".cbz", ".kepub", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".zst",
                ".tar")
_ARCHIVE_MAGIC = re.compile(rb"PK\x03\x04|PK\x05\x06|PK\x07\x08|\x1f\x8b\x08|7z\xbc\xaf\x27\x1c|Rar!\x1a\x07|"
                            rb"\xfd7zXZ\x00|\x28\xb5\x2f\xfd|BZh[1-9](?:1AY&SY|\x17rE8P\x90)")


def _unsafe_name(name: str) -> bool:
    """Whether a zip entry's name points outside the book: an absolute path (/x, \\x, C:x) or one with a .. part."""
    return name.startswith(("/", "\\")) or bool(_DRIVE.match(name)) or ".." in re.split(r"[/\\]", name)


class _Files:
    """An EPUB's files, from the zip or from an unzipped EPUB folder, checked against the safety limits before
    anything is unpacked (`_check_zip`, `_check_folder`); every read is bounded by them too."""

    def __init__(self, path: Path, rep: dict | None = None):
        self.path = path
        self.zip = None
        self.unpacked = 0                   # bytes read so far, all files together (EPUB_MAX_TEXT_BYTES)
        try:
            if path.is_dir():
                self.names = self._check_folder()
            else:
                self._check_zip_directory()
                try:
                    self.zip = zipfile.ZipFile(path)
                except zipfile.BadZipFile:
                    raise BookError(f"{path.name} isn't a valid EPUB (it isn't a zip file).") from None
                self._check_zip()
                self.names = set(self.zip.namelist())
        except BookError as e:
            self.close()
            if rep is not None and isinstance(e, _LimitError):
                _count(rep, "books refused (safety limits)")
            raise
        self._lower = {n.lower(): n for n in self.names}

    def _check_zip_directory(self):
        """Refuse a zip whose end records list more than EPUB_MAX_MEMBERS entries (or a directory too big for that
        many) before zipfile parses the directory, which it does all at once and in memory; and one with no end
        record zipfile could use (it isn't a zip)."""
        d = _zip_directory(self.path)
        if d is None:
            raise BookError(f"{self.path.name} isn't a valid EPUB (it isn't a zip file).")
        entries, cd_size = d
        if entries > EPUB_MAX_MEMBERS:
            raise _refused(self.path.name, f"it holds {entries:,} files, more than EPUB_MAX_MEMBERS "
                                           f"({EPUB_MAX_MEMBERS:,})", "EPUB_MAX_MEMBERS")
        if cd_size > EPUB_MAX_MEMBERS * 1024:
            raise _refused(self.path.name, f"its zip directory is {_size(cd_size)}, more than "
                                           f"EPUB_MAX_MEMBERS ({EPUB_MAX_MEMBERS:,}) files need",
                           "EPUB_MAX_MEMBERS")

    def _check_zip(self):
        """Refuse, from the zip's directory alone, an EPUB that is (or hides) a zip bomb: more than EPUB_MAX_MEMBERS
        files, a file named with an absolute path or "..", a file unpacking to more than EPUB_MAX_MEMBER_BYTES, a
        file over EPUB_RATIO_MIN_BYTES compressed more than EPUB_MAX_RATIO times, more than EPUB_MAX_TOTAL_BYTES
        unpacked in all, the whole book (over EPUB_RATIO_MIN_BYTES unpacked) compressed more than EPUB_MAX_RATIO
        times, so a bomb cut into files under EPUB_RATIO_MIN_BYTES is caught too, or another archive inside (by
        name, then by its first bytes). The whole book's packed size is the smaller of what the directory says and
        the file's size on disk, since a directory can overstate it."""
        name = self.path.name
        infos = self.zip.infolist()
        if len(infos) > EPUB_MAX_MEMBERS:
            raise _refused(name, f"it holds {len(infos):,} files, more than EPUB_MAX_MEMBERS ({EPUB_MAX_MEMBERS:,})",
                           "EPUB_MAX_MEMBERS")
        total = packed = 0
        on_disk = self.path.stat().st_size
        for info in infos:
            n = info.filename
            if _unsafe_name(n):
                raise _refused(name, f"it has a file named {n!r}, a path that points outside the book (absolute, or "
                                     f"with '..'); EPUBs never need one")
            if info.file_size > EPUB_MAX_MEMBER_BYTES:
                raise _refused(name, f"{n} would unpack to {_size(info.file_size)}, more than EPUB_MAX_MEMBER_BYTES "
                                     f"({_size(EPUB_MAX_MEMBER_BYTES)}) for one file", "EPUB_MAX_MEMBER_BYTES")
            if n.lower().endswith(ARCHIVE_EXTS) and not info.is_dir():
                raise _refused(name, f"it holds another archive, {n}; EPUBs don't, and archives inside archives "
                                     f"are how zip bombs are built")
            total += info.file_size
            packed += info.compress_size
        if total > EPUB_MAX_TOTAL_BYTES:
            raise _refused(name, f"its {len(infos):,} files would unpack to {_size(total)}, more than "
                                 f"EPUB_MAX_TOTAL_BYTES ({_size(EPUB_MAX_TOTAL_BYTES)})", "EPUB_MAX_TOTAL_BYTES")
        for info in infos:
            packed_size = min(info.compress_size, on_disk)
            if info.file_size > EPUB_RATIO_MIN_BYTES and info.file_size > EPUB_MAX_RATIO * packed_size:
                ratio = info.file_size / max(packed_size, 1)
                raise _refused(name, f"{info.filename} would unpack to {_size(info.file_size)} from "
                                     f"{_size(packed_size)}, {ratio:,.0f} times its packed size, more than "
                                     f"EPUB_MAX_RATIO ({EPUB_MAX_RATIO}) allows (a zip bomb)", "EPUB_MAX_RATIO")
        packed = min(packed, on_disk)
        if total > EPUB_RATIO_MIN_BYTES and total > EPUB_MAX_RATIO * packed:
            raise _refused(name, f"its {len(infos):,} files would unpack to {_size(total)} from {_size(packed)}, "
                                 f"{total / max(packed, 1):,.0f} times their packed size, more than EPUB_MAX_RATIO "
                                 f"({EPUB_MAX_RATIO}) allows for the whole book (a zip bomb, perhaps cut into files "
                                 f"too small to be checked one by one)", "EPUB_MAX_RATIO")
        for info in infos:
            if info.is_dir() or info.file_size < 4 or info.flag_bits & 0x1:   # encrypted: refused if it's read
                continue
            try:
                with self.zip.open(info) as fh:
                    head = fh.read(16)
            except (RuntimeError, NotImplementedError, zipfile.BadZipFile, zlib.error, EOFError, OSError):
                continue                    # a damaged file is refused when (if) it's read
            if _ARCHIVE_MAGIC.match(head):
                raise _refused(name, f"{info.filename} is another archive (a zip or compressed file) inside it; "
                                     f"EPUBs don't hold one, and archives inside archives are how zip bombs are built")

    def _check_folder(self) -> set[str]:
        """The files of an unzipped EPUB folder (relative paths), refusing one with more than EPUB_MAX_MEMBERS files,
        a file over EPUB_MAX_MEMBER_BYTES or more than EPUB_MAX_TOTAL_BYTES in all, or a file that links outside the
        folder."""
        name, root = self.path.name, self.path.resolve()
        names: set[str] = set()
        total = 0
        for p in self.path.rglob("*"):
            if not p.is_file():
                continue
            if len(names) >= EPUB_MAX_MEMBERS:
                raise _refused(name, f"it holds more than EPUB_MAX_MEMBERS ({EPUB_MAX_MEMBERS:,}) files",
                               "EPUB_MAX_MEMBERS", done=_READ)
            rel = p.relative_to(self.path).as_posix()
            real = p.resolve()
            if not real.is_relative_to(root):
                raise _refused(name, f"{rel} links to {real}, outside the book's folder", done=_READ)
            size = real.stat().st_size
            if size > EPUB_MAX_MEMBER_BYTES:
                raise _refused(name, f"{rel} is {_size(size)}, more than EPUB_MAX_MEMBER_BYTES "
                                     f"({_size(EPUB_MAX_MEMBER_BYTES)}) for one file", "EPUB_MAX_MEMBER_BYTES",
                               done=_READ)
            total += size
            if total > EPUB_MAX_TOTAL_BYTES:
                raise _refused(name, f"its files come to more than EPUB_MAX_TOTAL_BYTES "
                                     f"({_size(EPUB_MAX_TOTAL_BYTES)})", "EPUB_MAX_TOTAL_BYTES", done=_READ)
            names.add(rel)
        return names

    def find(self, name: str) -> str | None:
        name = name.lstrip("/")
        return name if name in self.names else self._lower.get(name.lower())

    def size(self, real: str) -> int:
        """A file's unpacked size as checked (`real` as `find` gives it): from the zip's directory, or on disk."""
        return self.zip.getinfo(real).file_size if self.zip else (self.path / real).stat().st_size

    def read(self, name: str) -> bytes:
        """One file's bytes, read no further than its checked size (a zip entry whose data runs past the size its
        directory gives is refused, as is a folder file that grew past EPUB_MAX_MEMBER_BYTES). Everything read from
        the book is text that gets parsed, so it's held to EPUB_MAX_TEXT_BYTES in all: a file that would take the
        total past it is refused by its size before it's read."""
        real = self.find(name)
        if real is None:
            raise KeyError(name)
        expected = self.size(real)
        if self.unpacked + expected > EPUB_MAX_TEXT_BYTES:
            raise _refused(self.path.name, f"reading {real} ({_size(expected)}) would take the text read from it past "
                                           f"EPUB_MAX_TEXT_BYTES ({_size(EPUB_MAX_TEXT_BYTES)})",
                           "EPUB_MAX_TEXT_BYTES", done=_KEPT)
        if self.zip:
            info = self.zip.getinfo(real)
            limit = info.file_size
            try:
                with self.zip.open(info) as fh:
                    data = fh.read(limit + 1)
            except (RuntimeError, NotImplementedError, zipfile.BadZipFile, zlib.error, EOFError, OSError) as e:
                raise BookError(f"{self.path.name}: {real} couldn't be unpacked ({e}); the file is damaged or "
                                f"not a plain EPUB, so it wasn't read. Nothing was saved from it.") from None
            if len(data) > limit:
                raise _refused(self.path.name, f"{real} unpacks to more than the {_size(limit)} its zip "
                                               f"directory says (a disguised zip bomb)", done=_KEPT)
        else:
            limit = EPUB_MAX_MEMBER_BYTES
            with open(self.path / real, "rb") as fh:
                data = fh.read(limit + 1)
            if len(data) > limit:
                raise _refused(self.path.name, f"{real} is more than EPUB_MAX_MEMBER_BYTES ({_size(limit)}) for "
                                               f"one file", "EPUB_MAX_MEMBER_BYTES", done=_KEPT)
        self.unpacked += len(data)
        if self.unpacked > EPUB_MAX_TEXT_BYTES:               # (a folder file that grew since it was sized)
            raise _refused(self.path.name, f"reading it would take the text read from it past EPUB_MAX_TEXT_BYTES "
                                           f"({_size(EPUB_MAX_TEXT_BYTES)})", "EPUB_MAX_TEXT_BYTES", done=_KEPT)
        return data

    def close(self):
        if self.zip:
            self.zip.close()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _xml(data: bytes, what: str):
    try:
        return ET.fromstring(data)
    except ET.ParseError as e:
        raise BookError(f"This EPUB's {what} is broken XML ({e}).") from None


FONT_OBFUSCATION = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
_FONT_EXTS = (".otf", ".ttf", ".woff", ".woff2", ".pfb", ".pfm", ".afm")


def epub_drm(files: "_Files") -> str | None:
    """Why this EPUB counts as DRM-protected, or None. DRM is: Adobe ADEPT (META-INF/rights.xml), Readium LCP
    (META-INF/license.lcpl), Apple FairPlay (META-INF/sinf.xml), or META-INF/encryption.xml listing any encrypted
    file other than an obfuscated font. (Font obfuscation, the IDPF and Adobe font-mangling algorithms, is how
    DRM-free EPUBs protect embedded fonts; it's not DRM and doesn't touch the text.)"""
    for name, why in (("META-INF/rights.xml", "Adobe DRM (rights.xml)"),
                      ("META-INF/license.lcpl", "Readium LCP DRM (license.lcpl)"),
                      ("META-INF/sinf.xml", "Apple FairPlay DRM (sinf.xml)")):
        if files.find(name):
            return why
    enc = files.find("META-INF/encryption.xml")
    if not enc:
        return None
    try:
        root = ET.fromstring(files.read(enc))
    except ET.ParseError:
        return "an unreadable encryption.xml"
    for data in root.iter():
        if _local(data.tag) != "EncryptedData":
            continue
        algo = next((m.get("Algorithm") for m in data.iter() if _local(m.tag) == "EncryptionMethod"), "")
        uri = next((c.get("URI") for c in data.iter() if _local(c.tag) == "CipherReference"), "") or ""
        if algo in FONT_OBFUSCATION and urllib.parse.unquote(uri).lower().endswith(_FONT_EXTS):
            continue
        return f"encrypted content ({urllib.parse.unquote(uri) or 'unnamed'})"
    return None


# Byte-order marks, and how an XML document starting with "<" looks without one, for the encodings EPUB allows.
_BOMS = [(b"\x00\x00\xfe\xff", "utf-32-be"), (b"\xff\xfe\x00\x00", "utf-32-le"), (b"\xef\xbb\xbf", "utf-8"),
         (b"\xfe\xff", "utf-16-be"), (b"\xff\xfe", "utf-16-le")]
_NO_BOM = [(b"\x00\x00\x00<", "utf-32-be"), (b"<\x00\x00\x00", "utf-32-le"), (b"\x00<", "utf-16-be"),
           (b"<\x00", "utf-16-le")]


def _decode(data: bytes) -> str:
    """An EPUB content document's bytes as text: by its byte-order mark (UTF-8, UTF-16 or UTF-32, as the EPUB spec
    allows), else by the pattern of zero bytes around its first "<" (UTF-16/32 without a mark), else UTF-8, else the
    encoding its XML declaration names, else Windows-1252 (undecodable bytes become U+FFFD, which `_looks_binary`
    then counts: only text that fails every proper decoding can look encrypted)."""
    for bom, enc in _BOMS:
        if data.startswith(bom):
            try:
                return data[len(bom):].decode(enc)
            except UnicodeDecodeError:
                break
    for head, enc in _NO_BOM:
        if data.startswith(head):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                break
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    m = re.match(rb"<\?xml[^>]*encoding=[\"']([\w.-]+)[\"']", data)
    if m:
        try:
            return data.decode(m.group(1).decode())
        except (LookupError, UnicodeDecodeError):
            pass
    return data.decode("cp1252", errors="replace")


def _looks_binary(text: str) -> bool:
    """Text that is mostly control characters or decode failures: an encrypted file in disguise."""
    if not text:
        return False
    sample = text[:4000]
    bad = sum(1 for c in sample if c == "\ufffd" or (ord(c) < 32 and c not in "\t\n\r\f"))
    return bad / len(sample) > 0.1


_HINT_CLASS = re.compile(r"(?:^|\s)(?:language|lang|highlight-source|highlight|brush)([-_:]\s*|\s+)([\w#+.-]+)", re.I)
_CODE_TOKENS = {"code", "programlisting", "program-listing", "listing", "sourcecode", "source-code", "codeblock",
                "code-block", "literal-block", "literallayout", "screen", "codesample", "code-sample", "codeline",
                "code-line", "code-area", "pre"}
_LINENO_TOKENS = {"linenos", "lineno", "linenodiv", "line-numbers", "line-number", "linenumber", "linenumbers"}
_BLOCK_TAGS = {"p", "div", "li", "blockquote", "dt", "dd", "figcaption", "section", "article", "aside", "header",
               "footer", "main", "body", "ul", "ol", "dl", "figure", "hr", "address", "center"}
_CONTAINERS = {"body", "div", "section", "article", "figure", "blockquote", "aside", "main", "header", "footer"}
_SKIP_TAGS = {"script", "style", "head", "nav", "svg", "math", "noscript", "template", "button"}
_SKIP_TOKENS = {"headerlink"}             # Sphinx's ¶ permalinks
_VOID = {"br", "img", "hr", "meta", "link", "input", "col", "area", "base", "wbr", "source", "image"}


def _hint(attrs: dict) -> str | None:
    """The language a code element's markup names: class="language-gdscript", "highlight-gdscript" (Sphinx),
    "sourceCode cs" (pandoc), "brush: csharp", data-lang="py", data-code-language="gdscript"… A separator-joined
    name ("language-bash") counts whatever it is; a name after a space only if it's a language we know, so
    "highlight notranslate" names nothing."""
    for k in ("data-lang", "data-language", "data-code-language", "lang"):
        v = (attrs.get(k) or "").strip().lower()
        if v in LANG_ALIASES:
            return v
    cls = attrs.get("class") or ""
    for m in _HINT_CLASS.finditer(cls):
        sep, tok = m.group(1), m.group(2).lower()
        if (sep.strip() or tok in LANG_ALIASES) and tok not in GENERIC_HINTS:
            return tok
    for tok in cls.lower().split():
        if tok in LANG_ALIASES:
            return tok
    return None


def _tokens(attrs: dict) -> set[str]:
    return set((attrs.get("class") or "").lower().split())


class _XHTML(HTMLParser):
    """One EPUB content document as blocks (see `_build_sections`). Headings, paragraphs, list items (as "- …"),
    <pre> and block-level <code> kept verbatim as code (whitespace and tabs as written, <br> as a line break, &nbsp;
    as a space), consecutive one-line code paragraphs (<p class="code">) joined into one block, tables flattened to
    "a | b | c" rows, images as [Figure: alt text], inline code as `code`, and page-break markers as page blocks.
    Scripts, styles, <nav> (a table of contents), SVG, buttons, permalink anchors and line-number columns are
    skipped; a code block without a language of its own takes one from an enclosing element (Sphinx's
    <div class="highlight-gdscript">)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict] = []
        self.title = ""
        self.stack: list[str] = []
        self.buf: list[str] = []
        self.skip = 0                 # depth inside skipped elements
        self.in_title = False
        self.heading: int | None = None
        self.code: dict | None = None  # {"tag", "depth", "hint", "buf", "line"}
        self.table: dict | None = None
        self.table_depth = 0
        self.suppress: tuple[str, int] | None = None
        self.list_depth = 0
        self.li_open = False
        self.hints: dict[int, str] = {}   # stack depth → language hint of the element open there

    # ---------------------------------------------------------------- helpers
    def _emit(self, b: dict):
        last = self.blocks[-1] if self.blocks else None
        if last and b["t"] == "code" and b.get("line") and last["t"] == "code" and last.get("line"):
            last["code"] += "\n" + b["code"]
            last["hint"] = last["hint"] or b["hint"]
            return
        if last and b["t"] == "p" and b.get("li") and last["t"] == "p" and last.get("li"):
            last["text"] += "\n" + b["text"]          # a list stays one block, one item per line
            return
        self.blocks.append(b)

    def _flush(self):
        raw = "".join(self.buf)
        self.buf = []
        lines = [re.sub(r"[ \t\r\n\f\u00a0]+", " ", ln).strip() for ln in raw.split("\x00BR\x00")]
        text = "\n".join(ln for ln in lines if ln)
        if not text:
            return
        if self.heading is not None:
            self._emit({"t": "h", "level": self.heading, "text": text.replace("\n", " ")})
            return
        if _FIGURE_LINE.match(text):
            self._emit({"t": "fig", "text": text})
            return
        if self.li_open:
            self._emit({"t": "p", "text": "  " * max(0, self.list_depth - 1) + "- " + text, "li": True})
            return
        self._emit({"t": "p", "text": text})

    def _end_code(self):
        c, self.code = self.code, None
        code = "".join(c["buf"]).replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
        if code.startswith("\n"):
            code = code[1:]
        lines = code.split("\n")
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        code = "\n".join(ln.rstrip() for ln in lines)
        if c.get("table"):
            if self.table is not None and code.strip():
                cell = self.table.setdefault("cell", [])
                if c["tag"] == "code" and "\n" not in code:        # inline code in a cell stays in the cell
                    cell.append(f"`{code.strip()}`")
                else:
                    rows = self.table["rows"]
                    codes = self.table.setdefault("codes", [])
                    codes.append({"code": code, "hint": c["hint"], "row": len(rows) - 1,
                                  "col": len(rows[-1]) if rows else 0})
                    cell.append(f" [code {len(codes)}] ")
            return
        if code.strip():
            self._emit({"t": "code", "code": code, "hint": c["hint"], "line": c["line"] and "\n" not in code})

    # ---------------------------------------------------------------- parser callbacks
    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, closed=True)

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs, closed=tag in _VOID)

    def _ancestor_hint(self) -> str | None:
        return self.hints[max(self.hints)] if self.hints else None

    def _push(self, tag: str, a: dict):
        self.stack.append(tag)
        h = _hint(a)
        if h:
            self.hints[len(self.stack)] = h

    def _start(self, tag, attrs, closed: bool):
        a = {k: (v or "") for k, v in attrs}
        if tag == "title" and not closed:
            self.in_title = True
            self.stack.append(tag)
            if self.skip:
                self.skip += 1
            return
        if self.skip:
            if not closed:
                self.stack.append(tag)
                self.skip += 1
            return
        if tag in _SKIP_TAGS or _tokens(a) & _SKIP_TOKENS or (a.get("role") or "") == "tablist" or \
                (_tokens(a) & _LINENO_TOKENS and self.code is None):
            if not closed:                                # (line-number columns beside code are skipped too)
                self.stack.append(tag)
                self.skip = 1
            return
        etype = (a.get("epub:type") or "") + " " + (a.get("role") or "")
        if "pagebreak" in etype:
            printed = a.get("title") or a.get("aria-label") or re.sub(r"^\D+", "", a.get("id", "")) or None
            self._emit({"t": "page", "page": None, "printed": printed})
            if not closed:
                self.stack.append(tag)
                self.suppress = (tag, len(self.stack))
            return
        if self.code is not None:                       # inside a code block: only line breaks matter
            if tag == "br":
                self.code["buf"].append("\n")
            elif tag in _BLOCK_TAGS or tag == "tr":     # <div class="code"><p>line</p><p>line</p></div>
                if self.code["buf"] and not self.code["buf"][-1].endswith("\n"):
                    self.code["buf"].append("\n")
            if tag != "br" and not closed:
                self.stack.append(tag)
                if _tokens(a) & _LINENO_TOKENS and not self.suppress:
                    self.suppress = (tag, len(self.stack))     # an inline line number: not part of the code
            if not self.code["hint"]:
                self.code["hint"] = _hint(a)
            return
        if tag == "table" and "highlighttable" in _tokens(a) and self.table is None:
            if not closed:                                 # Pygments' table of line numbers | code: just a container
                self._push(tag, a)
            return
        if self.table is not None:
            if tag in ("pre", "code") or (tag in ("p", "div") and _tokens(a) & _CODE_TOKENS):
                if not closed:                             # code in a cell: kept whole, set out after the table
                    self.stack.append(tag)
                    self.code = {"tag": tag, "depth": len(self.stack), "hint": _hint(a), "buf": [], "line": False,
                                 "table": True}
                return
            if tag == "table" and not closed:
                self.table_depth += 1
            elif tag == "tr" and self.table_depth == 1:
                self.table["rows"].append([])
            elif tag in ("td", "th") and self.table_depth == 1:
                self.table["cell"] = []
            elif tag == "caption":
                self.table["cell"] = []
            elif tag == "br" or tag in _BLOCK_TAGS:
                self.table.setdefault("cell", []).append(" ")
            elif tag == "img":
                alt = (a.get("alt") or a.get("title") or "").strip()
                self.table.setdefault("cell", []).append(f"[Figure: {alt}]" if alt else "[Figure]")
            if not closed:
                self.stack.append(tag)
            return
        parent = self.stack[-1] if self.stack else "body"
        if tag == "pre" or (tag == "code" and parent in _CONTAINERS and not "".join(self.buf).strip()) or \
                (tag in ("p", "div") and _tokens(a) & _CODE_TOKENS and self.heading is None):
            self._flush()
            if not closed:
                hint = _hint(a) or self._ancestor_hint()
                self.stack.append(tag)
                one_line = tag == "p" or bool(re.search(r"line", a.get("class") or "", re.I))
                self.code = {"tag": tag, "depth": len(self.stack), "hint": hint, "buf": [], "line": one_line}
            return
        if tag == "table":
            self._flush()
            if not closed:
                self.stack.append(tag)
                self.table = {"rows": [], "caption": None}
                self.table_depth = 1
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._flush()
            if not closed:
                self.heading = int(tag[1])
        elif tag in ("ul", "ol"):
            self._flush()
            self.list_depth += 1
        elif tag == "li":
            self._flush()
            self.li_open = True
        elif tag in _BLOCK_TAGS:
            self._flush()
        elif tag == "br":
            self.buf.append("\x00BR\x00")
        elif tag == "img" and self.heading is None:
            alt = (a.get("alt") or a.get("title") or "").strip()
            self.buf.append(f" [Figure: {alt}] " if alt else " [Figure] ")
        elif tag in ("code", "tt", "samp", "kbd"):
            self.buf.append("`")
        if not closed:
            self._push(tag, a)

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if tag not in self.stack:
            return
        depth = len(self.stack) - self.stack[::-1].index(tag) - 1     # the innermost open element with this name
        closing = self.stack[depth:]
        del self.stack[depth:]
        for k in [k for k in self.hints if k > len(self.stack)]:
            del self.hints[k]
        if "title" in closing:
            self.in_title = False
        if self.skip:
            self.skip = max(0, self.skip - len(closing))
            return
        if tag == "title":
            return
        if self.suppress and len(self.stack) < self.suppress[1]:
            self.suppress = None
            return
        if self.code is not None:
            if len(self.stack) < self.code["depth"]:
                self._end_code()
            return
        if self.table is not None:
            if tag == "table":
                self.table_depth -= 1
                if self.table_depth <= 0:
                    self._end_table()
                return
            if tag in ("td", "th") and self.table_depth == 1 and self.table["rows"]:
                cell = re.sub(r"\s+", " ", "".join(self.table.pop("cell", []))).strip()
                self.table["rows"][-1].append(cell)
            elif tag == "caption":
                self.table["caption"] = re.sub(r"\s+", " ", "".join(self.table.pop("cell", []))).strip()
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self.heading = None
        elif tag in ("ul", "ol"):
            self._flush()
            self.list_depth = max(0, self.list_depth - 1)
        elif tag == "li":
            self._flush()
            self.li_open = False
        elif tag in _BLOCK_TAGS:
            self._flush()
        elif tag in ("code", "tt", "samp", "kbd"):
            self.buf.append("`")

    def _end_table(self):
        """The table as one flattened block, then each code listing from its cells (marked "[code k]" in the cell)
        as a code block of its own, introduced by the heading of its column ("Godot 3", "Godot 4"…) when the table
        has one, so side-by-side comparisons keep their code, its language and its Godot version."""
        t, self.table = self.table, None
        self.table_depth = 0
        lines = [f"Table: {t['caption']}"] if t.get("caption") else []
        lines += [" | ".join(c for c in row) for row in t["rows"] if any(c for c in row)]
        if lines:
            self._emit({"t": "table", "text": "\n".join(lines)})
        head = t["rows"][0] if t["rows"] else []
        for k, c in enumerate(t.get("codes") or [], 1):
            label = head[c["col"]] if c["row"] > 0 and c["col"] < len(head) and head[c["col"]] else None
            self._emit({"t": "p", "text": f"[code {k}] from the table" + (f" ({label}):" if label else ":")})
            self._emit({"t": "code", "code": c["code"], "hint": c["hint"]})

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.skip or self.suppress:
            return
        if self.code is not None:
            self.code["buf"].append(data)
        elif self.table is not None:
            self.table.setdefault("cell", []).append(data)
        else:
            self.buf.append(data)

    def close(self):
        super().close()
        if self.code is not None:
            self._end_code()
        if self.table is not None:
            self._end_table()
        self._flush()


def xhtml_blocks(text: str) -> tuple[list[dict], str]:
    """(blocks, <title>) for one XHTML document."""
    p = _XHTML()
    p.feed(text)
    p.close()
    return p.blocks, re.sub(r"\s+", " ", p.title).strip()


class _TocParser(HTMLParser):
    """Entries of an EPUB 3 navigation document's table of contents: [(depth, href, label)]."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.entries: list[tuple[int, str, str]] = []
        self.in_toc = 0
        self.depth = 0
        self.href: str | None = None
        self.text: list[str] = []
        self.nav_depth = 0

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "nav":
            self.nav_depth += 1
            if "toc" in (a.get("epub:type") or "") or "doc-toc" in (a.get("role") or ""):
                self.in_toc = self.nav_depth
        elif self.in_toc and tag == "ol":
            self.depth += 1
        elif self.in_toc and tag == "a":
            self.href, self.text = a.get("href") or "", []

    def handle_endtag(self, tag):
        if tag == "nav":
            if self.in_toc == self.nav_depth:
                self.in_toc = 0
            self.nav_depth -= 1
        elif self.in_toc and tag == "ol":
            self.depth -= 1
        elif self.in_toc and tag == "a" and self.href is not None:
            label = re.sub(r"\s+", " ", "".join(self.text)).strip()
            if label:
                self.entries.append((max(1, self.depth), self.href, label))
            self.href = None

    def handle_data(self, data):
        if self.href is not None:
            self.text.append(data)


def _toc(files: _Files, opf_dir: str, manifest: dict, spine_el) -> dict[str, tuple[int, str]]:
    """{content document path: (depth, label)} from the EPUB 3 nav document, else the EPUB 2 NCX; the shallowest
    (then first) entry pointing into each document wins."""
    entries: list[tuple[int, str, str]] = []
    base = opf_dir
    nav = next((m for m in manifest.values() if "nav" in (m.get("properties") or "").split()), None)
    try:
        if nav:
            base = posixpath.dirname(nav["path"])
            p = _TocParser()
            p.feed(_decode(files.read(nav["path"])))
            entries = p.entries
        else:
            ncx_id = spine_el.get("toc") if spine_el is not None else None
            ncx = manifest.get(ncx_id) if ncx_id else next(
                (m for m in manifest.values() if m.get("media-type") == "application/x-dtbncx+xml"), None)
            if ncx:
                base = posixpath.dirname(ncx["path"])
                root = ET.fromstring(files.read(ncx["path"]))

                def walk(el, depth):
                    for np_ in el:
                        if _local(np_.tag) != "navPoint":
                            continue
                        nav_label = next((x for x in np_ if _local(x.tag) == "navLabel"), None)
                        label = "".join(nav_label.itertext()) if nav_label is not None else ""
                        src = next((c.get("src") for c in np_ if _local(c.tag) == "content"), "")
                        if label.strip() and src:
                            entries.append((depth, src, re.sub(r"\s+", " ", label).strip()))
                        walk(np_, depth + 1)
                nav_map = next((x for x in root.iter() if _local(x.tag) == "navMap"), None)
                if nav_map is not None:
                    walk(nav_map, 1)
    except (KeyError, ET.ParseError):
        return {}
    out: dict[str, tuple[int, str]] = {}
    for depth, href, label in entries:
        path = posixpath.normpath(posixpath.join(base, urllib.parse.unquote(href.split("#", 1)[0])))
        if path not in out or depth < out[path][0]:
            out[path] = (depth, label)
    return out


def read_epub(path: str | Path, report: dict | None = None, title: str | None = None) -> Book:
    """An EPUB (or an unzipped EPUB folder) as a Book, in spine order. Raises BookError for DRM (see `epub_drm`),
    a file that isn't an EPUB, one with no readable chapters, and one breaking a safety limit (`_Files`: too big
    unpacked, a zip bomb, too many files, an archive inside, a path outside the book), checked before anything is
    unpacked, or with more than EPUB_MAX_TEXT_BYTES of text to read, checked from the sizes of its files before
    each is read and of all its chapters before any is. Chapters listed in the spine but missing from the file, and
    chapters that look encrypted, are skipped and named in `warnings`; a chapter the spine lists more than once is
    read once, where it first appears (also named)."""
    rep = _report(report)
    path = Path(path).expanduser()
    files = _Files(path, rep)
    try:
        drm = epub_drm(files)
        if drm:
            _count(rep, "books refused (DRM)")
            raise BookError(DRM_MESSAGE)
        warnings: list[str] = []
        container = files.find("META-INF/container.xml")
        opf_path = named = None
        if container:
            root = _xml(files.read(container), "META-INF/container.xml")
            for rf in root.iter():
                if _local(rf.tag) == "rootfile" and (rf.get("media-type") or "application/oebps-package+xml") \
                        == "application/oebps-package+xml" and rf.get("full-path"):
                    named = urllib.parse.unquote(rf.get("full-path"))
                    opf_path = files.find(named)
                    break
        if not opf_path:
            opf_path = next((n for n in sorted(files.names) if n.lower().endswith(".opf")), None)
            if not opf_path:
                if named:
                    why = (f"its META-INF/container.xml names {named}, which is missing, and there's no other "
                           f"package file")
                elif container:
                    why = "its META-INF/container.xml names no package file, and there's no package (.opf) file"
                else:
                    why = "no META-INF/container.xml and no package (.opf) file"
                raise BookError(f"{path.name} isn't a readable EPUB ({why}).")
            _warn(warnings, rep, f"{path.name}: no usable META-INF/container.xml"
                                 f"{f' ({named} is missing)' if named else ''}; used {opf_path}")
        opf = _xml(files.read(opf_path), opf_path)
        opf_dir = posixpath.dirname(opf_path)
        meta = {"title": [], "creator": [], "language": []}
        manifest: dict[str, dict] = {}
        spine_el, spine = None, []
        for el in opf.iter():
            name = _local(el.tag)
            if name in meta and (el.text or "").strip():
                meta[name].append(re.sub(r"\s+", " ", el.text).strip())
            elif name == "item" and el.get("id") and el.get("href"):
                manifest[el.get("id")] = {
                    "path": posixpath.normpath(posixpath.join(opf_dir, urllib.parse.unquote(el.get("href")))),
                    "media-type": el.get("media-type") or "", "properties": el.get("properties") or ""}
            elif name == "spine":
                spine_el = el
            elif name == "itemref" and el.get("idref"):
                spine.append(el.get("idref"))
        toc = _toc(files, opf_dir, manifest, spine_el)
        book = Book(title=title or (meta["title"][0] if meta["title"] else path.stem),
                    author=", ".join(dict.fromkeys(meta["creator"])) or None, kind="epub",
                    files=[str(path)], language=meta["language"][0] if meta["language"] else None,
                    warnings=warnings)
        # The chapters to read, each once, in reading order. EPUB requires each spine entry to name a different
        # chapter; one listed again (or under another id) is read where it first appears, and said.
        docs: list[dict] = []
        listed: Counter = Counter()
        for idref in spine:
            item = manifest.get(idref)
            if not item:
                _warn(book.warnings, rep, f"{path.name}: the spine names {idref!r}, which isn't in the manifest; skipped")
                continue
            if "nav" in item["properties"].split():
                continue                                    # the table of contents itself
            real = files.find(item["path"])
            if real is None:
                _warn(book.warnings, rep, f"{path.name}: chapter file {item['path']} is listed but missing; skipped")
                continue
            listed[real] += 1
            if listed[real] == 1:
                docs.append(item)
        repeats = {p: n for p, n in listed.items() if n > 1}
        if repeats:
            _count(rep, "spine entries for a chapter already listed (read once)", sum(repeats.values()) - len(repeats))
            shown = ", ".join(f"{p} {n} times" for p, n in list(repeats.items())[:5])
            _warn(book.warnings, rep, f"{path.name}: the spine lists {len(repeats)} chapter file(s) more than once "
                                      f"({shown}{', …' if len(repeats) > 5 else ''}); each is read once, where it "
                                      f"first appears")
        text_bytes = sum(files.size(files.find(d["path"])) for d in docs)
        if files.unpacked + text_bytes > EPUB_MAX_TEXT_BYTES:
            raise _refused(path.name, f"its {len(docs):,} chapter files come to {_size(text_bytes)} of text (with "
                                      f"{_size(files.unpacked)} already read for its package file and table of "
                                      f"contents), more than EPUB_MAX_TEXT_BYTES ({_size(EPUB_MAX_TEXT_BYTES)})",
                           "EPUB_MAX_TEXT_BYTES", done="No chapter was read from it, and nothing was kept.")
        blocks: list[dict] = []
        read_docs = looks_encrypted = 0
        for item in docs:
            data = files.read(item["path"])
            text = _decode(data)
            if _looks_binary(text):
                looks_encrypted += 1
                _warn(book.warnings, rep, f"{path.name}: {item['path']} isn't readable text (it may be encrypted); skipped")
                continue
            doc_blocks, doc_title = xhtml_blocks(text)
            depth_label = toc.get(item["path"])
            label = depth_label[1] if depth_label and depth_label[0] == 1 else None
            blocks.append({"t": "doc", "label": label, "file": item["path"], "title": doc_title})
            blocks.extend(doc_blocks)
            read_docs += 1
        if looks_encrypted and looks_encrypted >= max(1, read_docs):
            _count(rep, "books refused (DRM)")
            raise BookError(DRM_MESSAGE)
        if not read_docs:
            raise BookError(f"{path.name} has no readable chapters.")
        book.sections = _build_sections(blocks, "epub")
        _count(rep, "sections", len(book.sections))
        _count(rep, "code blocks", sum(len(s["code"]) for s in book.sections))
        return book
    except _LimitError:
        _count(rep, "books refused (safety limits)")
        raise
    finally:
        files.close()


# ====================================================================================== text heuristics (PDF text, readings)

_SMALL_WORDS = {"a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "with", "by", "from",
                "as", "into", "vs", "via", "is", "your", "its", "nor", "per", "up"}
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
_ROMAN = r"(?=[ivxlcdm])m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
_PAGE_NUMBER = re.compile(r"^\s*(?:page\s+|p\.\s*)?(\d{1,4}|" + _ROMAN + r")\s*$", re.I)
_CODEY = re.compile(r"[(){}\[\];=]|:=|->|\$\w|_\w")


def _title_case(text: str) -> bool:
    words = re.findall(r"[A-Za-z][\w'’-]*", text)
    if not words or not words[0][0].isupper():
        return False
    big = [w for w in words if w.lower() not in _SMALL_WORDS]
    return bool(big) and sum(1 for w in big if w[0].isupper()) / len(big) >= 0.75


def heading_level(line: str) -> int | None:
    """A heading level for a line of plain text (a PDF text layer with no font information), or None:
    "Chapter 3: Cameras" → 1, "3.2 Moving the Camera" → 2 (one more per extra number), a short title-case line with
    no closing punctuation ("Reading Input") → 2. Code-looking lines are never headings."""
    s = line.strip()
    if not s or len(s) > 80 or _CODEY.search(s):
        return None
    if CHAPTER_WORD.match(s):
        return 1
    m = _NUMBERED.match(s)
    if m and "." in m.group(1) and len(s.split()) <= 12 and m.group(2)[:1].isupper() and not s.endswith("."):
        return 1 + m.group(1).count(".")
    if s[-1] in ".,;:!?" or len(s.split()) > 9 or len(s) < 3:
        return None
    return 2 if _title_case(s) else None


_CODE_START = re.compile(r"^\s*(func|var|const|signal|extends|class_name|enum|static\s+func|return|elif|else|for|"
                         r"while|match|pass|await|yield|using|public|private|protected|void|uniform|varying|"
                         r"shader_type|render_mode|def|import|from|@\w+|onready|export|tool|if)\b")
_CODE_EXACT = re.compile(r"^\s*(extends\s+[A-Z]\w*|class_name\s+\w+|pass|else:|tool|@tool|shader_type\s+\w+;|"
                         r"[{}]|break|continue|return)\s*$")


def code_score(line: str) -> int:
    """How much a line of plain text looks like code (≥ 2: probably code). Keywords at the start (`func`, `var`,
    `extends`…) count only with code punctuation (`(`, `=`, `:` at the end…) since prose lines start with "if" or
    "export" too; prose punctuation (a sentence of lower-case words ending in a full stop) counts against."""
    s = line.rstrip()
    if not s.strip():
        return 0
    if _CODE_EXACT.match(s):
        return 3
    score = 0
    punct = bool(re.search(r"\w\(|\)|:=|[+\-*/!=<>]=|\s=\s|->|[{};]\s*$|:\s*$|\$\w|\[\d*\]", s))
    if _CODE_START.match(s) and punct:
        score += 2
    if re.search(r"\w\([^()]*\)", s):
        score += 1
    if re.search(r"\s=\s|:=|[+\-*/]=", s):
        score += 1
    if re.search(r"[;{}]\s*$", s):
        score += 2
    if re.search(r":\s*$", s) and re.search(r"\(|^\s*(if|for|while|elif|else|func|match|class)\b", s):
        score += 1
    if re.match(r"^(\t| {2,})\S", s):
        score += 1
    words = s.split()
    if s.endswith(".") and len(words) >= 6 and sum(1 for w in words if w.isalpha() and w.islower()) >= len(words) * 0.6:
        score -= 2
    return score


def _code_runs(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Lines grouped into ("code", lines) and ("text", lines) runs: a code run is two or more lines scoring ≥ 2, or
    one line scoring ≥ 3."""
    scores = [code_score(ln) for ln in lines]
    out: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(lines):
        if scores[i] >= 2:
            j = i
            while j < len(lines) and (scores[j] >= 2 or (not lines[j].strip() and j + 1 < len(lines) and scores[j + 1] >= 2)):
                j += 1
            if j - i >= 2 or scores[i] >= 3:
                out.append(("code", lines[i:j]))
                i = j
                continue
        if out and out[-1][0] == "text":
            out[-1][1].append(lines[i])
        else:
            out.append(("text", [lines[i]]))
        i += 1
    return out


def blocks_from_plain_text(text: str) -> list[dict]:
    """Blocks from plain text with no layout information (a PDF text layer pdfium couldn't describe): headings by
    `heading_level`, code by `code_score`, everything else as paragraphs (lines kept as they are)."""
    blocks: list[dict] = []
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    para: list[str] = []

    def flush_para():
        if para:
            t = "\n".join(para).strip()
            if t:
                blocks.append({"t": "fig", "text": t} if _FIGURE_LINE.match(t) else {"t": "p", "text": t})
            para.clear()

    for kind, run in _code_runs(lines):
        if kind == "code":
            flush_para()
            blocks.append({"t": "code", "code": "\n".join(ln.rstrip() for ln in run).strip("\n"), "hint": None})
            continue
        prev_end = True
        for ln in run:
            s = ln.strip()
            if not s:
                flush_para()
                prev_end = True
                continue
            lvl = heading_level(s) if prev_end or CHAPTER_WORD.match(s) else None
            if lvl:
                flush_para()
                blocks.append({"t": "h", "level": lvl, "text": s})
                prev_end = True
                continue
            para.append(s)
            prev_end = s[-1] in ".!?:\"'”)"
        flush_para()
    flush_para()
    return blocks


_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*([\w#+.-]*)")
_ATX = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_PAGE_LINE = re.compile(r"^\s*\**\s*(?:printed\s+)?page(?:\s+number)?\s*[:#]?\s*\**\s*([0-9]{1,4}|[ivxlcdm]{1,7})\s*\**\s*$", re.I)


def blocks_from_markdown(text: str) -> tuple[list[dict], str | None]:
    """(blocks, printed page number) from one page read by a vision model as Markdown: ATX (#) and underlined
    headings, fenced code (its language from the fence), tables (rule rows dropped, rows flattened to
    "a | b | c"), [Figure: …] lines, and paragraphs. A "Page: 41" line (the scan prompt asks for one), or a lone
    number as the first or last line, is the printed page number and is taken out of the text. Unfenced lines that
    all look like code (`code_score`) become a code block too."""
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    printed = None
    for idx in (0, -1):
        nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
        if not nonblank:
            break
        i = nonblank[idx]
        m = _PAGE_LINE.match(lines[i]) or _PAGE_NUMBER.fullmatch(lines[i].strip().strip("*"))
        if m and printed is None:
            printed = m.group(1)
            lines.pop(i)
    blocks: list[dict] = []
    para: list[str] = []
    table: list[str] = []

    def flush_para():
        if not para:
            return
        t = "\n".join(para).strip()
        para.clear()
        if not t:
            return
        if _FIGURE_LINE.match(t):
            blocks.append({"t": "fig", "text": t})
            return
        plines = t.split("\n")
        if len(plines) >= 2 and all(code_score(ln) >= 2 or not ln.strip() for ln in plines):
            blocks.append({"t": "code", "code": t, "hint": None})
            return
        blocks.append({"t": "p", "text": t})

    def flush_table():
        if not table:
            return
        rows = []
        for ln in table:
            if re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", ln) and "-" in ln:
                continue
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if any(cells):
                rows.append(" | ".join(cells))
        table.clear()
        if rows:
            blocks.append({"t": "table", "text": "\n".join(rows)})

    i = 0
    while i < len(lines):
        ln = lines[i]
        fm = _FENCE.match(ln)
        if fm:
            flush_para()
            flush_table()
            fence, hint = fm.group(1), fm.group(2) or None
            j = i + 1
            body = []
            while j < len(lines) and not re.match(r"^\s{0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$",
                                                  lines[j]):
                body.append(lines[j])
                j += 1
            code = "\n".join(body).strip("\n")
            if code.strip():
                blocks.append({"t": "code", "code": code, "hint": hint})
            i = j + 1
            continue
        hm = _ATX.match(ln)
        if hm and hm.group(2):
            flush_para()
            flush_table()
            blocks.append({"t": "h", "level": len(hm.group(1)), "text": hm.group(2).strip("*_ ")})
            i += 1
            continue
        if para and len(para) == 1 and re.fullmatch(r"\s{0,3}(=+|-+)\s*", ln) and len(ln.strip()) >= 3:
            blocks.append({"t": "h", "level": 1 if "=" in ln else 2, "text": para[0].strip()})
            para.clear()
            i += 1
            continue
        if ln.strip().startswith("|"):
            flush_para()
            table.append(ln)
            i += 1
            continue
        flush_table()
        if not ln.strip():
            flush_para()
        elif _FIGURE_LINE.match(ln):
            flush_para()
            blocks.append({"t": "fig", "text": ln.strip()})
        else:
            para.append(ln.rstrip())
        i += 1
    flush_para()
    flush_table()
    return blocks, printed


# ====================================================================================== PDFs

_MONO_FONT = re.compile(r"mono|courier|consol|menlo|monaco|inconsolata|code|typewriter|cmtt|lmmono|fixed|"
                        r"lucidaconsole|lucida console|hack\b|jetbrains|cousine|terminal", re.I)


def _open_pdf(path: Path):
    """The PDF opened with pdfium, after checking it may be read: BookError if it's password- or DRM-protected, or
    if its permissions forbid copying its text."""
    import pypdfium2 as pdfium
    try:
        doc = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as e:
        if re.search(r"password|security", str(e), re.I):
            raise BookError(PDF_LOCKED_MESSAGE) from None
        raise BookError(f"{path.name} couldn't be opened as a PDF ({e}).") from None
    raw = pdfium.raw
    if raw.FPDF_GetSecurityHandlerRevision(doc.raw) != -1:
        perms = raw.FPDF_GetDocPermissions(doc.raw) & 0xFFFFFFFF
        if not perms & 0x10:                        # bit 5: copy or otherwise extract text and graphics
            doc.close()
            raise BookError(PDF_NO_COPY_MESSAGE)
    return doc


def _pdf_layout(doc, max_pages: int) -> list[list[dict]]:
    """Every text line of every page with its layout: [[{"text", "size", "mono", "x", "y", "cw"}…]…]. `text` has
    monospaced runs inside a proportional line wrapped in backticks; `mono` is the share of the line's characters
    in a monospaced font; `x` where its first visible character starts; `y` its baseline; `cw` the width of one
    monospaced character (for rebuilding indentation)."""
    import pypdfium2 as pdfium
    raw = pdfium.raw
    buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int(0)
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    pages = []
    for pi in range(min(len(doc), max_pages)):
        page = doc[pi]
        tp = page.get_textpage()
        try:
            n = raw.FPDFText_CountChars(tp.raw)
            chars: list[tuple] = []
            lines = []
            fonts: dict[str, bool] = {}
            for i in range(n):
                cp = raw.FPDFText_GetUnicode(tp.raw, i)
                ch = chr(cp) if cp else ""
                if ch == "\n":
                    if any(c[0].strip() for c in chars):
                        lines.append(_layout_line(chars))
                    chars = []
                    continue
                if ch in ("\r", "") or ch == "\ufffe":
                    continue
                if raw.FPDFText_IsGenerated(tp.raw, i) == 1:
                    chars.append((ch, None, None, None, None, None))
                    continue
                size = float(raw.FPDFText_GetFontSize(tp.raw, i))
                nlen = raw.FPDFText_GetFontInfo(tp.raw, i, buf, ctypes.sizeof(buf), ctypes.byref(flags))
                name = buf.value.decode("latin-1", "replace") if nlen else ""
                mono = fonts.get(name)
                if mono is None:
                    mono = fonts[name] = bool(flags.value & 1) or bool(_MONO_FONT.search(name))
                raw.FPDFText_GetCharBox(tp.raw, i, ctypes.byref(left), ctypes.byref(right), ctypes.byref(bottom),
                                        ctypes.byref(top))
                chars.append((ch, size, mono, left.value, right.value, bottom.value))
            if any(c[0].strip() for c in chars):
                lines.append(_layout_line(chars))
        finally:
            tp.close()
            page.close()
        pages.append(lines)
    return pages


def _layout_line(chars: list[tuple]) -> dict:
    vis = [c for c in chars if c[1] is not None and c[0].strip()]
    sizes = sorted(c[1] for c in vis)
    size = sizes[len(sizes) // 2] if sizes else 0.0
    mono_n = sum(1 for c in vis if c[2])
    mono = mono_n / len(vis) if vis else 0.0
    # Monospaced runs inside a mostly proportional line become `code`; spaces between two mono characters join a run.
    flags = []
    for idx, c in enumerate(chars):
        if c[0].strip():
            flags.append(bool(c[2]))
        else:
            prev = next((chars[k][2] for k in range(idx - 1, -1, -1) if chars[k][0].strip()), False)
            nxt = next((chars[k][2] for k in range(idx + 1, len(chars)) if chars[k][0].strip()), False)
            flags.append(bool(prev and nxt))
    if 0 < mono < MONO_LINE_SHARE:
        out, in_code = [], False
        for c, f in zip(chars, flags):
            if f != in_code:
                out.append("`")
                in_code = f
            out.append(c[0])
        if in_code:
            out.append("`")
        text = "".join(out)
    else:
        text = "".join(c[0] for c in chars)
    first = vis[0] if vis else None
    mono_chars = [(i, c) for i, c in enumerate(chars) if c[1] is not None and c[2]]
    cw = 0.6 * size if size else 6.0
    if len(mono_chars) >= 2:
        (i0, c0), (i1, c1) = mono_chars[0], mono_chars[-1]
        if i1 > i0 and c1[3] > c0[3]:
            cw = (c1[3] - c0[3]) / (i1 - i0)
    ys = sorted(c[5] for c in vis)
    return {"text": text.rstrip(), "size": round(size * 2) / 2, "mono": mono, "x": first[3] if first else 0.0,
            "y": ys[len(ys) // 2] if ys else 0.0, "cw": cw}


EDGE_GAP_LINES = 2.0           # a running header/footer sits at least this many body-text sizes away from the text
RUNNING_MIN_PAGES = 3          # ...and repeats on at least this many pages (and 30% of them)
_SENTENCE = re.compile(r"[.!?]['\"”’)]*$")


def _numbered_heading(text: str) -> bool:
    """Whether a line in body-size text reads as a numbered heading ("3.2 Moving the Camera"): a dotted number, then
    at most 12 words starting with a capital, no full stop at the end, nothing code-like."""
    text = text.strip()
    m = _NUMBERED.match(text)
    return bool(m and "." in m.group(1) and len(text.split()) <= 12 and m.group(2)[:1].isupper()
                and not text.endswith(".") and not _CODEY.search(text))


def _edge_lines(lines: list[dict], body: float) -> list[int]:
    """Indexes (each once, in order) of the lines on a page that could be a running header or footer: the top one
    or two lines, if a gap of at least EDGE_GAP_LINES body-text sizes parts them from the rest of the page, and the
    bottom one or two under the same rule; of those, only proportional lines no bigger than body text that don't
    read as a sentence. Code (monospaced lines) never counts: a closing "}" or a class declaration at the bottom of
    page after page is part of a listing, not a footer."""
    n, gap = len(lines), EDGE_GAP_LINES * max(body, 1.0)

    def apart(i: int, j: int) -> bool:   # lines i and j (j = i + 1) are far apart, or one of them is off the page
        return not (0 <= i < n and 0 <= j < n) or abs(lines[i]["y"] - lines[j]["y"]) >= gap

    idx: set[int] = set()
    for k in (2, 1):
        if k <= n and apart(k - 1, k):
            idx.update(range(k))
            break
    for k in (2, 1):
        if k <= n and apart(n - k - 1, n - k):
            idx.update(range(n - k, n))
            break
    out = []
    for i in sorted(idx):
        ln = lines[i]
        text = ln["text"].strip()
        if ln["mono"] >= MONO_LINE_SHARE or ln["size"] >= body * HEADING_SIZE_RATIO or not text:
            continue
        if _SENTENCE.search(text) and len(text.split()) >= 6:
            continue
        out.append(i)
    return out


def _clean_layout(pages: list[list[dict]], warnings: list, rep: dict, name: str) -> tuple[list[list[dict]], list, float]:
    """Page numbers and running headers/footers taken out of laid-out pages. Returns (pages, printed page numbers
    (or None) per page, body text size). A lone number (or roman numeral) as the first or last line of a page is its
    printed page number. A line that could be a header or footer (`_edge_lines`: set apart at the top or bottom of
    its page, body-size or smaller, not code, not a sentence) and repeats (digits aside) in that place on at least
    RUNNING_MIN_PAGES (3) pages and 30% of them is a running header or footer, so a 3-page document needs it on every
    page and a 2-page one keeps everything; how many were removed, and examples, are noted. Numbered headings in body
    text that repeat with different numbers ("1.4 Exercises", "2.4 Exercises", "3.4 Exercises" at the top of each
    page) are headings, not a running header: `_blocks_from_layout` makes them sections."""
    sizes = Counter()
    for lines in pages:
        for ln in lines:
            if ln["mono"] < MONO_LINE_SHARE:
                sizes[ln["size"]] += len(ln["text"])
    body = sizes.most_common(1)[0][0] if sizes else 10.0
    printed = []
    for lines in pages:
        num = None
        for idx in (-1, 0):
            if lines and num is None:
                m = _PAGE_NUMBER.fullmatch(lines[idx]["text"].strip())
                if m and lines[idx]["size"] < body * HEADING_SIZE_RATIO and lines[idx]["mono"] < MONO_LINE_SHARE:
                    num = m.group(1)
                    lines.pop(idx)
        printed.append(num)
    removed = 0
    if len(pages) >= RUNNING_MIN_PAGES:
        key = lambda ln: re.sub(r"\d+", "#", re.sub(r"\s+", " ", ln["text"].strip().lower()))  # noqa: E731
        edges = [_edge_lines(lines, body) for lines in pages]
        counts, texts = Counter(), {}
        for lines, idx in zip(pages, edges):
            counts.update({key(lines[i]) for i in idx})
            for i in idx:
                texts.setdefault(key(lines[i]), set()).add(re.sub(r"\s+", " ", lines[i]["text"].strip()))
        need = max(RUNNING_MIN_PAGES, int(0.3 * len(pages) + 0.999))
        running = {k for k, c in counts.items() if c >= need and k
                   and not (len(texts[k]) > 1 and all(_numbered_heading(t) for t in texts[k]))}
        if running:
            for lines, idx in zip(pages, edges):
                for i in reversed([i for i in idx if key(lines[i]) in running]):
                    del lines[i]
                    removed += 1
            examples = ", ".join(repr(k) for k in sorted(running)[:3])
            _warn(warnings, rep, f"{name}: removed {removed} running header/footer lines repeated across pages "
                                 f"({examples})")
            _count(rep, "running header/footer lines removed", removed)
    return pages, printed, body


def _blocks_from_layout(lines: list[dict], body: float, levels: dict[float, int],
                        code_x: float | None = None) -> list[dict]:
    """Blocks from one page's laid-out lines: lines in a size listed in `levels` (bigger than body text, short) are
    headings; lines mostly in a monospaced font are code, indented by where each starts, in characters from the
    book's code margin `code_x` (so a listing continued from the previous page keeps its indentation; a block that
    turns out not to be a continuation is dedented later), and a bigger gap between lines is a blank line; numbered
    headings in body-size text ("3.2 Moving the Camera") are headings one level below the smallest sized one; the
    rest are paragraphs, split where the gap between lines is bigger than usual."""
    blocks: list[dict] = []
    para: list[str] = []
    code: list[dict] = []
    prev = None
    deepest = max(levels.values(), default=1)

    def flush_para():
        if para:
            t = "\n".join(para).strip()
            if t:
                blocks.append({"t": "fig", "text": t} if _FIGURE_LINE.match(t) else {"t": "p", "text": t})
            para.clear()

    def flush_code():
        if not code:
            return
        cw = sorted(c["cw"] for c in code)[len(code) // 2] or 6.0
        x0 = min(c["x"] for c in code)
        if code_x is not None and code_x <= x0 + 0.5:
            x0 = code_x
        out, last = [], None
        for c in code:
            if last is not None and last["y"] - c["y"] > 1.8 * max(c["size"], 1.0):
                out.append("")
            cols = max(0, int(round((c["x"] - x0) / cw)))
            out.append(" " * cols + c["text"].strip())
            last = c
        blocks.append({"t": "code", "code": "\n".join(out), "hint": None, "dedent": True})
        code.clear()

    for ln in lines:
        text = ln["text"].strip()
        if ln["mono"] >= MONO_LINE_SHARE:
            flush_para()
            code.append(ln)
            prev = ln
            continue
        flush_code()
        words = len(text.split())
        lvl = levels.get(ln["size"]) if words <= 14 else None
        if lvl is None and _numbered_heading(text):
            lvl = deepest + 1
        if lvl is not None:
            if blocks and blocks[-1]["t"] == "h" and blocks[-1]["level"] == lvl and not para and prev is not None \
                    and prev["size"] == ln["size"] and prev["y"] - ln["y"] < 1.6 * ln["size"]:
                blocks[-1]["text"] += " " + text            # a heading set on two lines
            else:
                flush_para()
                blocks.append({"t": "h", "level": lvl, "text": text})
            prev = ln
            continue
        if prev is not None and para and prev["y"] - ln["y"] > 1.5 * max(ln["size"], prev["size"], 1.0):
            flush_para()
        para.append(text)
        prev = ln
    flush_code()
    flush_para()
    return blocks


def _code_margin(pages: list[list[dict]]) -> float | None:
    """Where the book's code listings start (the most common left edge of a run of monospaced lines), or None."""
    edges = Counter()
    for lines in pages:
        run: list[float] = []
        for ln in lines + [None]:
            if ln is not None and ln["mono"] >= MONO_LINE_SHARE:
                run.append(ln["x"])
            elif run:
                edges[round(min(run), 1)] += 1
                run = []
    return edges.most_common(1)[0][0] if edges else None


def _heading_levels(pages: list[list[dict]], body: float) -> dict[float, int]:
    """{text size: heading level}: sizes at least HEADING_SIZE_RATIO times body text, used by short proportional
    lines, largest first (at most 4 levels; smaller sizes share level 4)."""
    sizes = sorted({ln["size"] for lines in pages for ln in lines
                    if ln["mono"] < MONO_LINE_SHARE and ln["size"] >= body * HEADING_SIZE_RATIO
                    and len(ln["text"].split()) <= 14}, reverse=True)
    return {s: min(i + 1, 4) for i, s in enumerate(sizes)}


def _check_render_sizes(doc, name: str, n_pages: int, rep: dict):
    """Refuse a PDF whose first `n_pages` pages include one that would render bigger than PDF_MAX_RENDER_PIXELS at
    PDF_READ_DPI, from the page sizes alone (a page can be 200 inches square: a 484-megapixel image, several GB of
    memory to render, for the reader)."""
    import pypdfium2 as pdfium
    raw = pdfium.raw
    w, h = ctypes.c_double(), ctypes.c_double()
    for i in range(n_pages):
        if not raw.FPDF_GetPageSizeByIndex(doc.raw, i, ctypes.byref(w), ctypes.byref(h)):
            continue
        pw, ph = round(abs(w.value) * PDF_READ_DPI / 72), round(abs(h.value) * PDF_READ_DPI / 72)
        if pw * ph > PDF_MAX_RENDER_PIXELS:
            _count(rep, "books refused (safety limits)")
            raise _refused(name, f"page {i + 1} is {w.value / 72:,.0f} x {h.value / 72:,.0f} inches, which "
                                 f"rendered for the reader at {PDF_READ_DPI} dpi is {pw:,} x {ph:,} pixels "
                                 f"({pw * ph / 1e6:,.0f} megapixels), more than PDF_MAX_RENDER_PIXELS "
                                 f"({PDF_MAX_RENDER_PIXELS / 1e6:,.0f} megapixels). Read it from its text layer "
                                 f"instead: use_vision=False in Python, --no-vision on the command line, or "
                                 f"\"use_vision\": false over HTTP", "PDF_MAX_RENDER_PIXELS", done=_SENT)


def read_pdf(path: str | Path, reader=None, use_vision: bool = True, report: dict | None = None,
             title: str | None = None) -> Book:
    """A PDF as a Book. With a vision `reader` (and `use_vision`), pages are read by `extract.pages_from_pdf` and
    structured from the Markdown the reader writes; a page the reader couldn't read falls back to its text layer
    (pages_from_pdf records that), and a page whose reading looks cut off is structured from its text layer, with
    the reader's figure descriptions added. Without one, the text layer is read with its fonts and positions
    (`_blocks_from_layout`); if pdfium can't describe the layout, from its plain text (`blocks_from_plain_text`).
    Raises BookError for a protected PDF (see `_open_pdf`), for a PDF with no text layer and no reader (a scan:
    give a vision reader), and, when a reader is to see the pages, for a page that would render bigger than
    PDF_MAX_RENDER_PIXELS (checked before anything is sent). Only the first BOOK_MAX_PAGES pages are read, on every path
    (layout, plain text, vision); the rest are named in `warnings`."""
    rep = _report(report)
    path = Path(path).expanduser()
    if not path.is_file():
        raise BookError(f"No such PDF: {path}")
    warnings: list[str] = []
    layout: list[list[dict]] | None = None
    plain: list[str] = []
    cap = BOOK_MAX_PAGES
    doc = _open_pdf(path)
    try:
        try:
            meta = doc.get_metadata_dict() or {}
        except Exception:  # noqa: BLE001 — metadata is a nicety
            meta = {}
        total = len(doc)
        if reader is not None and use_vision:
            _check_render_sizes(doc, path.name, min(total, cap), rep)
        if total > cap:
            _warn(warnings, rep, f"{path.name}: read the first {cap} of {total} pages (BOOK_MAX_PAGES)")
            _count(rep, "pages not read (over BOOK_MAX_PAGES)", total - cap)
        try:
            layout = _pdf_layout(doc, cap)
        except Exception as e:  # noqa: BLE001 — structure from plain text instead, and say so
            _warn(warnings, rep, f"{path.name}: couldn't read the page layout ({e}); structured from plain text")
            for i in range(min(total, cap)):
                tp = doc[i].get_textpage()
                plain.append(tp.get_text_range() or "")
                tp.close()
    finally:
        doc.close()
    book = Book(title=title or (meta.get("Title") or "").strip() or path.stem,
                author=(meta.get("Author") or "").strip() or None, kind="pdf", files=[str(path)], warnings=warnings)
    printed: list = []
    body, levels, code_x = 10.0, {}, None
    if layout is not None:
        layout, printed, body = _clean_layout(layout, book.warnings, rep, path.name)
        levels, code_x = _heading_levels(layout, body), _code_margin(layout)
    blocks: list[dict] = []
    if reader is not None and use_vision:
        notes_before = len(rep["notes"])
        pages = pages_from_pdf(path, reader, use_vision=True, report=rep, dpi=PDF_READ_DPI, max_pages=cap)
        if total > cap:
            # pages_from_pdf counts and notes the same pages again, under its own max_pages: take those back out, so
            # the report says once (above, as BOOK_MAX_PAGES) how many pages weren't read.
            key = "pages not read (over max_pages)"
            left = rep["counts"].get(key, 0) - (total - cap)
            if left > 0:
                rep["counts"][key] = left
            else:
                rep["counts"].pop(key, None)
            rep["notes"][notes_before:] = [n for n in rep["notes"][notes_before:]
                                           if not (n.startswith(f"{path.name}: ") and f"(max_pages={cap})" in n)]
        book.warnings.extend(n for n in rep["notes"][notes_before:] if n not in book.warnings)
        for p in pages:
            no = p["page"]
            known = layout is not None and 0 < no <= len(layout)
            layer = plain[no - 1] if layout is None and 0 < no <= len(plain) else None
            if p.get("read") == "text layer":
                page_blocks = _blocks_from_layout(layout[no - 1], body, levels, code_x) if known \
                    else blocks_from_plain_text(p.get("text") or "")
                num = printed[no - 1] if known else None
            elif p.get("read") == "vision + text layer" and (known or layer is not None):
                # The reading was cut off, so the page's text layer, which has all of it, gives the structure
                # (headings, code and its indentation, no running header); the figure descriptions only the reader
                # could write are kept from the reading, at the end of the page but before a listing that ends it
                # (which may run on to the next page).
                page_blocks = _blocks_from_layout(layout[no - 1], body, levels, code_x) if known \
                    else blocks_from_plain_text(layer)
                have = {b["text"] for b in page_blocks if b["t"] == "fig"}
                figs = [b for b in blocks_from_markdown(p.get("text") or "")[0]
                        if b["t"] == "fig" and b["text"] not in have]
                at = len(page_blocks) - (1 if page_blocks and page_blocks[-1]["t"] == "code" else 0)
                page_blocks[at:at] = figs
                num = printed[no - 1] if known else None
                _count(rep, "cut-off readings replaced by the page's text layer")
            else:
                page_blocks, num = blocks_from_markdown(p.get("text") or "")
                num = num or (printed[no - 1] if known else None)
            blocks.append({"t": "page", "page": no, "printed": num, "file": path.name})
            blocks.extend(page_blocks)
    elif layout is not None:
        if layout and not any(layout):
            raise BookError(f"{path.name} has no text layer (it's probably scanned). Give a vision reader, e.g. "
                            f"reader=Teacher(base_url='http://127.0.0.1:11434/v1', model='qwen2.5vl:7b'), to read "
                            f"its pages.")
        for no, lines in enumerate(layout, 1):
            blocks.append({"t": "page", "page": no, "printed": printed[no - 1], "file": path.name})
            blocks.extend(_blocks_from_layout(lines, body, levels, code_x))
        empty = sum(1 for lines in layout if not lines)
        if empty:
            _warn(book.warnings, rep, f"{path.name}: {empty} page(s) have no text layer (images or scans); give a "
                                      f"vision reader to read them")
    else:
        for no, text in enumerate(plain, 1):
            blocks.append({"t": "page", "page": no, "printed": None, "file": path.name})
            blocks.extend(blocks_from_plain_text(text))
    book.sections = _build_sections(blocks, "pdf")
    _count(rep, "sections", len(book.sections))
    _count(rep, "code blocks", sum(len(s["code"]) for s in book.sections))
    return book


# ====================================================================================== photos and scans

READ_SCAN = ("Transcribe this photographed or scanned book page faithfully as Markdown, exactly as printed. Keep "
             "headings (as # headings), paragraphs, lists and tables (as Markdown tables). Put every code listing "
             "in a fenced block with its language (```gdscript, ```csharp, ```gdshader, ```python, ```json, or ``` "
             "if unsure) and copy the code character for character, indentation included. Describe each figure, "
             "diagram or screenshot in one or two sentences as [Figure: …]. If the printed page number is visible, "
             "write it as the first line, as \"Page: N\". Write [unreadable] for any part you can't read; don't "
             "guess and don't add anything that isn't on the page. Output only the page.")


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def _image_kind(data: bytes) -> str | None:
    """"jpeg", "png", "heic", "other" (a known non-JPEG/PNG format) or None (unknown) from a file's first bytes."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[4:8] == b"ftyp":
        return "heic" if data[8:12] in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis") \
            else "other"
    if data[:4] in (b"RIFF",) or data[:4] in (b"II*\x00", b"MM\x00*") or data[:2] == b"BM" or data[:3] == b"GIF":
        return "other"
    return None


_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}   # JPEG frame headers
_JPEG_MAX_SEGMENTS = 10_000     # segments looked through for the frame header (photos have a few dozen at most)
_JPEG_MAX_JUNK = 1 << 16        # stray and fill (0xFF) bytes skipped between segments, as decoders do, in all


def image_size(fh) -> tuple[int, int] | None:
    """(width, height) in pixels of a PNG or JPEG, read from its header alone (no image library, nothing decoded),
    from an open binary file or io.BytesIO; None if the header doesn't say (not a PNG or JPEG, or damaged). A JPEG's
    segments are skipped by their lengths; the bytes it has to read one at a time (stray bytes between segments and
    0xFF fill bytes before a marker) are held to _JPEG_MAX_JUNK for the whole file, so a crafted one can't keep it
    reading."""
    fh.seek(0)
    head = fh.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        if len(head) < 24 or head[12:16] != b"IHDR":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return (w, h) if w and h else None
    if head[:2] != b"\xff\xd8":
        return None
    fh.seek(2)
    junk = 0                                            # bytes read one at a time so far, the whole file through
    for _ in range(_JPEG_MAX_SEGMENTS):
        b = fh.read(1)
        while b and b != b"\xff":                      # stray bytes between segments
            junk += 1
            if junk > _JPEG_MAX_JUNK:
                return None
            b = fh.read(1)
        b = fh.read(1)
        while b == b"\xff":                            # fill bytes before the marker
            junk += 1
            if junk > _JPEG_MAX_JUNK:
                return None
            b = fh.read(1)
        if not b:
            return None
        m = b[0]
        if m in (0x01, 0xD8) or 0xD0 <= m <= 0xD7:      # markers without a length
            continue
        if m in (0xD9, 0xDA):                           # end of image, or image data, before any frame header
            return None
        seg = fh.read(2)
        if len(seg) < 2 or struct.unpack(">H", seg)[0] < 2:
            return None
        if m in _SOF:
            sof = fh.read(5)
            if len(sof) < 5:
                return None
            h, w = struct.unpack(">HH", sof[1:5])
            return (w, h) if w and h else None          # (height 0: set later in the file, which nothing uses)
        fh.seek(struct.unpack(">H", seg)[0] - 2, 1)
    return None


def _image_problem(size: int, dims: tuple[int, int] | None) -> str | None:
    """Why a page photo of `size` bytes and `dims` (width, height) mustn't go to a reader, or None."""
    if size > SCAN_MAX_IMAGE_BYTES:
        return f"{_size(size)}, more than SCAN_MAX_IMAGE_BYTES ({_size(SCAN_MAX_IMAGE_BYTES)})"
    if dims is None:
        return "its width and height can't be read from its header, so it may be damaged"
    w, h = dims
    if w * h > SCAN_MAX_PIXELS:
        return (f"{w:,} x {h:,} pixels ({w * h / 1e6:,.0f} megapixels), more than SCAN_MAX_PIXELS "
                f"({SCAN_MAX_PIXELS / 1e6:,.0f} megapixels)")
    return None


SCAN_TOO_BIG = ("Export them again as JPEG or PNG at a sensible size (a page reads well at 2,000 to 4,000 pixels on "
                "its long side) and try again. The limits are SCAN_MAX_IMAGE_BYTES and SCAN_MAX_PIXELS in "
                "periscope.packs.books; raise them only for photos you trust.")


def scan_files(path_or_paths) -> tuple[list[Path], list[str]]:
    """The page images of a scanned book, in reading order, and warnings. Takes a folder (its .jpg/.jpeg/.png files,
    not sub-folders), or a list of folders and files. Folders come in the order given (ch1/ then ch2/), and the
    pages of each folder, loose files from it included, are natural-sorted by name ("page2.jpg" before
    "page10.jpg"); a file given twice is read once (said in the warnings). Raises BookError for images in other
    formats (HEIC, WebP, TIFF…, including a HEIC photo saved with a .jpg name), naming them, since they need
    exporting as JPEG or PNG first, and for photos too big to send safely (over SCAN_MAX_IMAGE_BYTES, decided by
    the file's size before its header is looked through, or over SCAN_MAX_PIXELS by the width and height in their
    header, or with no readable size: `image_size`), naming them.
    Files that aren't images at all (notes, .DS_Store) are skipped and named in the warnings."""
    items = [path_or_paths] if isinstance(path_or_paths, (str, Path)) else list(path_or_paths)
    groups: dict[Path, list[Path]] = {}      # folder → its pages, folders in the order first met
    warnings: list[str] = []
    for it in items:
        p = Path(it).expanduser()
        if p.is_dir():
            groups.setdefault(p.resolve(), []).extend(
                f for f in p.iterdir() if f.is_file() and not f.name.startswith("."))
        elif p.is_file():
            groups.setdefault(p.resolve().parent, []).append(p)
        else:
            raise BookError(f"No such file or folder: {p}")
    files: list[Path] = []
    seen: set[Path] = set()
    twice: list[str] = []
    for group in groups.values():
        for f in sorted(group, key=_natural_key):
            if f.resolve() in seen:
                twice.append(f.name)
                continue
            seen.add(f.resolve())
            files.append(f)
    if twice:
        warnings.append(f"{len(twice)} file(s) were given more than once and are read once: {', '.join(twice[:10])}"
                        f"{' …' if len(twice) > 10 else ''}")
    pages, unsupported, skipped, too_big = [], [], [], []
    for f in files:
        ext = f.suffix.lower()
        if ext in OTHER_IMAGE_EXTS:
            unsupported.append(f.name)
            continue
        if ext not in IMAGE_EXTS:
            skipped.append(f.name)
            continue
        size = f.stat().st_size
        with open(f, "rb") as fh:
            kind = _image_kind(fh.read(16))
            # Too many bytes is decided by the size alone, before the header is looked through.
            dims = image_size(fh) if kind in ("jpeg", "png") and size <= SCAN_MAX_IMAGE_BYTES else None
        if kind not in ("jpeg", "png"):
            unsupported.append(f"{f.name} ({'really HEIC' if kind == 'heic' else 'not a JPEG or PNG inside'})")
            continue
        problem = _image_problem(size, dims)
        if problem:
            too_big.append(f"{f.name} ({problem})")
            continue
        pages.append(f)
    if unsupported:
        raise BookError(f"Only JPEG and PNG photos can be read; these are in other formats: "
                        f"{', '.join(unsupported[:10])}{' …' if len(unsupported) > 10 else ''}. {EXPORT_IMAGES}")
    if too_big:
        raise _LimitError(f"These page photos can't be sent to a reader safely, so none were sent: "
                          f"{'; '.join(too_big[:10])}{f'; and {len(too_big) - 10} more' if len(too_big) > 10 else ''}"
                          f". {SCAN_TOO_BIG}")
    if skipped:
        warnings.append(f"skipped {len(skipped)} file(s) that aren't page images: {', '.join(skipped[:10])}"
                        f"{' …' if len(skipped) > 10 else ''}")
    if not pages:
        raise BookError("No page images (.jpg, .jpeg or .png) found.")
    return pages, warnings


def read_scans(path_or_paths, reader, report: dict | None = None, title: str | None = None) -> Book:
    """Photos or scans of book pages as a Book, each page transcribed by the vision `reader` (READ_SCAN asks for
    Markdown with fenced, language-tagged code, [Figure: …] notes and the printed page number). A page whose reading
    fails or comes back empty is skipped and named in `warnings`; after READ_GIVE_UP failures in a row the remaining
    pages aren't sent (also named). If no page could be read at all, the first error is raised. Photos too big to
    send safely are refused before any is sent (`scan_files`), and only the first BOOK_MAX_PAGES photos are read
    (the rest are named in `warnings`)."""
    rep = _report(report)
    if reader is None:
        raise BookError("Reading photos or scans needs a vision reader: pass reader=Teacher(base_url="
                        "'http://127.0.0.1:11434/v1', model='qwen2.5vl:7b') or another vision model on your machine.")
    try:
        files, warns = scan_files(path_or_paths)
    except _LimitError:
        _count(rep, "books refused (safety limits)")
        raise
    first = Path(path_or_paths if isinstance(path_or_paths, (str, Path)) else files[0]).expanduser()
    cap = BOOK_MAX_PAGES
    if len(files) > cap:
        rest = files[cap:]
        warns.append(f"read the first {cap} of {len(files)} page photos (BOOK_MAX_PAGES); {len(rest)} not read "
                     f"({rest[0].name} … {rest[-1].name})")
        _count(rep, "pages not read (over BOOK_MAX_PAGES)", len(rest))
        files = files[:cap]
    book = Book(title=title or (first.name if first.is_dir() else first.parent.name or first.stem), author=None,
                kind="scans", files=[str(f) for f in files])
    for w in warns:
        _warn(book.warnings, rep, w)
    blocks: list[dict] = []
    fails = read_ok = 0
    first_error: Exception | None = None
    budget = max(int(getattr(reader, "max_tokens", 0) or 0), SCAN_READ_TOKENS)
    for no, f in enumerate(files, 1):
        if fails >= READ_GIVE_UP:
            rest = files[no - 1:]
            _warn(book.warnings, rep, f"stopped after {fails} failed readings in a row; {len(rest)} page(s) not read "
                                      f"({rest[0].name} … {rest[-1].name})")
            _count(rep, "pages not read (reader kept failing)", len(rest))
            break
        with open(f, "rb") as fh:
            data = fh.read(SCAN_MAX_IMAGE_BYTES + 1)
        problem = _image_problem(len(data), image_size(io.BytesIO(data)))
        if problem:                                     # it changed since scan_files checked it
            _warn(book.warnings, rep, f"{f.name} (page {no}) changed after it was checked and can't be sent safely "
                                      f"now ({problem}); skipped")
            _count(rep, "pages not read (too big to send)")
            continue
        if len(data) > LARGE_IMAGE_BYTES:
            _warn(book.warnings, rep, f"{f.name} is {len(data) / 1e6:.0f} MB; if the reader refuses it, export "
                                      f"smaller JPEGs")
        mime = "image/png" if _image_kind(data[:16]) == "png" else "image/jpeg"
        url = f"data:{mime};base64," + base64.b64encode(data).decode()
        try:
            text = reader.chat([{"role": "user", "content": [
                {"type": "text", "text": READ_SCAN},
                {"type": "image_url", "image_url": {"url": url}}]}], temperature=0.0, max_tokens=budget).strip()
        except TeacherError as e:
            fails += 1
            first_error = first_error or e
            _error(rep, f"read {f.name}", e)
            _warn(book.warnings, rep, f"{f.name} (page {no}) couldn't be read: {e}")
            if read_ok == 0 and fails >= READ_GIVE_UP:
                raise
            continue
        if not text:
            fails += 1
            _warn(book.warnings, rep, f"{f.name} (page {no}): the reader's transcription came back empty; skipped")
            continue
        fails = 0
        read_ok += 1
        _count(rep, "pages read by vision")
        page_blocks, printed = blocks_from_markdown(text)
        unreadable = text.lower().count("[unreadable]")
        if unreadable:
            _warn(book.warnings, rep, f"{f.name} (page {no}): the reader marked {unreadable} part(s) unreadable")
        blocks.append({"t": "page", "page": no, "printed": printed, "file": f.name})
        blocks.extend(page_blocks)
    if read_ok == 0:
        if first_error is not None:
            raise first_error
        raise BookError("None of the pages could be read (every transcription came back empty).")
    book.sections = _build_sections(blocks, "scans")
    _count(rep, "sections", len(book.sections))
    _count(rep, "code blocks", sum(len(s["code"]) for s in book.sections))
    return book


# ====================================================================================== read_book


def book_kind(path_or_paths) -> str:
    """"epub", "pdf" or "scans" for a path (or list of paths), by extension and then by content; BookError for
    Kindle files, other image formats and anything else."""
    if not isinstance(path_or_paths, (str, Path)):
        items = [Path(p).expanduser() for p in path_or_paths]
        if not items:
            raise BookError("No files given.")
        if len(items) == 1:
            return book_kind(items[0])
        kinds = {book_kind(p) for p in items}
        if kinds == {"scans"}:
            return "scans"
        raise BookError("read_book reads one book at a time: one EPUB, one PDF, or one folder/list of page photos. "
                        "Use import_book for several books.")
    p = Path(path_or_paths).expanduser()
    if p.is_dir():
        return "epub" if (p / "META-INF" / "container.xml").is_file() else "scans"
    if not p.is_file():
        raise BookError(f"No such file: {p}")
    ext = p.suffix.lower()
    if ext in KINDLE_EXTS:
        raise BookError(KINDLE_MESSAGE)
    if ext == ".epub":
        return "epub"
    if ext == ".pdf":
        return "pdf"
    if ext in IMAGE_EXTS:
        return "scans"
    if ext in OTHER_IMAGE_EXTS:
        raise BookError(f"{p.name}: only JPEG and PNG photos can be read. {EXPORT_IMAGES}")
    with open(p, "rb") as fh:
        head = fh.read(64)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK") and b"mimetypeapplication/epub+zip" in head:
        return "epub"
    if _image_kind(head) in ("jpeg", "png"):
        return "scans"
    raise BookError(f"{p.name} isn't a format Periscope reads: use a DRM-free EPUB, a PDF, or JPEG/PNG photos of "
                    f"pages.")


def read_book(path_or_paths, reader=None, kind: str = "auto", report: dict | None = None, *,
              use_vision: bool = True, allow_hosted: bool = False, title: str | None = None) -> Book:
    """One book as a Book: an EPUB, a PDF, or page photos (a folder, or a list of .jpg/.png files).

    - `reader`: a vision model (a Teacher, or a {"base_url", "model"} dict) that reads PDF pages (when `use_vision`)
      and photos. EPUBs never need one; PDFs without one use their text layer; photos need one.
    - `kind`: "auto" (by extension and content), "epub", "pdf" or "scans".
    - `allow_hosted`: a reader that isn't on this computer or your network (`reader_privacy`), or a route of
      Vision's local API server that Vision doesn't report as private (`vision_route`), is refused unless this is
      True, since it would receive the book's pages. Allowed, the warning is kept in `Book.warnings`.
    - `title`: overrides the title from the book's metadata (a folder of photos is otherwise titled by its name).

    Raises BookError for DRM-protected EPUBs and PDFs (Periscope never removes DRM), unsupported formats (Kindle
    files, HEIC photos…) and a hosted reader not allowed."""
    rep = _report(report)
    k = _kind(path_or_paths, kind)
    reader = _as_reader(reader)
    warnings: list[str] = []
    if reader is not None and (k == "scans" or (k == "pdf" and use_vision)):
        _require_private("reader", reader, allow_hosted, warnings, rep)
    book = _read(path_or_paths, k, reader, rep, use_vision, title)
    book.warnings[:0] = warnings
    return book


def _kind(path_or_paths, kind: str) -> str:
    k = book_kind(path_or_paths) if kind == "auto" else {"images": "scans", "photos": "scans"}.get(kind, kind)
    if k not in ("epub", "pdf", "scans"):
        raise BookError(f"kind must be auto, epub, pdf or scans (got {kind!r})")
    return k


def _read(path_or_paths, k: str, reader, rep: dict, use_vision: bool, title: str | None) -> Book:
    """`read_book` after its privacy check: read the book, then warn if its code is mostly Godot 3."""
    one = path_or_paths if isinstance(path_or_paths, (str, Path)) else (list(path_or_paths) or [None])[0]
    if k == "epub":
        book = read_epub(one, report=rep, title=title)
    elif k == "pdf":
        book = read_pdf(one, reader=reader, use_vision=use_vision, report=rep, title=title)
    else:
        book = read_scans(path_or_paths, reader, report=rep, title=title)
    g = book.godot_counts()
    if g["3"] and g["3"] >= g["4"]:
        _warn(book.warnings, rep, f"{book.title}: {g['3']} of its code samples are Godot 3 (and {g['4']} Godot 4). "
                                  f"Facts and samples from Godot 3 sections are tagged 'godot-3': review them before "
                                  f"confirming, since Godot 3 habits are what models already get wrong.")
    return book


# ====================================================================================== importing into a pack

FACTS_TODO = ("pending", "failed", "partial")   # source-record fact states that still need a teacher


def holds_personal_copies(pack_or_meta) -> bool:
    """Whether a pack (or its pack.json dict) holds material from personal copies of books: its `license` or its
    `licence` (each checked on its own) is "personal-copy", or it says contains_personal_copies. Such packs are for
    your own use; `PackStore.export` refuses them unless forced. (One rule for both: `pack.holds_personal_copies`.)"""
    meta = pack_or_meta.meta if isinstance(pack_or_meta, Pack) else pack_or_meta
    return _personal_copy_rule(meta)


def mark_personal_copy(pack: Pack, book: Book, doc: str, by: str = "books"):
    """Mark `pack` as holding material from a personal copy of `book`: its licence becomes "personal-copy" (when it
    was unset, "private" or already that; any other licence is kept), contains_personal_copies is set, and the book
    is listed under personal_copies ({title, author, kind, doc, added}; once per source document)."""
    meta = pack.meta
    key = "licence" if "licence" in meta and "license" not in meta else "license"
    lic = str(meta.get(key) or "").strip().lower()
    fields: dict = {"contains_personal_copies": True}
    if lic in ("", "private", "personal-copy"):
        fields[key] = "personal-copy"
    copies = [c for c in (meta.get("personal_copies") or []) if isinstance(c, dict)]
    if not any(c.get("doc") == doc for c in copies):
        copies.append({"title": book.title, "author": book.author, "kind": book.kind, "doc": doc, "added": now_iso()})
    fields["personal_copies"] = copies
    pack.set_meta(by=by, **fields)


def samples(pack: Pack) -> list[dict]:
    """The pack's code samples from books (samples.jsonl)."""
    return pack._read_jsonl("samples.jsonl")


def _sample_id(title: str, lang: str, code: str) -> str:
    return "s-" + hashlib.sha1(f"{title}\x00{lang}\x00{code}".encode()).hexdigest()[:12]


def _default_reader(pack: Pack, warnings: list, rep: dict):
    """The pack's saved reader (pack.json "reader"), or else its teacher, if book pages may go to it without
    allow_hosted: an endpoint on this computer or your network (`reader_privacy`) and, for a route of Vision's
    local API server, one Vision reports as private (`vision_route`; a big hosted model set up in Vision as the
    pack's teacher is common). Else None, with a warning naming what was skipped and why."""
    for key in ("reader", "teacher"):
        t = Teacher.from_dict(pack.meta.get(key)) if isinstance(pack.meta.get(key), dict) else None
        if t is None:
            continue
        pv = _privacy(t)
        if pv["local"]:
            return t
        if pv.get("vision_route") is not None:
            _warn(warnings, rep, f"The pack's {key} is a route of Vision's local API server that isn't known to run "
                                 f"on your own hardware, so it wasn't used for book pages: {pv['warning']} Pass "
                                 f"reader=… (a model on your machine), or pass that route with allow_hosted=True.")
        else:
            _warn(warnings, rep, f"The pack's {key} at {pv['host']} isn't local, so it wasn't used for book pages; "
                                 f"pass reader=… (a model on your machine) or allow_hosted=True with it.")
    return None


def _book_inputs(paths) -> list:
    """`paths` as a list of books: each EPUB, PDF or folder is a book; loose image files together are one book."""
    items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    books, images = [], []
    for it in items:
        p = Path(it).expanduser()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS | OTHER_IMAGE_EXTS:
            images.append(p)
        else:
            books.append(p)
    if images:
        books.append(images)
    return books


def _fingerprint(inp) -> str:
    """A short fingerprint of a book's input: of the file's bytes for an EPUB or PDF file (so the same book is
    found again wherever it has moved, and two different books are told apart whatever they're called), and of the
    full path for a folder (an unzipped EPUB, or page photos: a folder that gains photos keeps its place) or of
    every full path for a list of photos."""
    h = hashlib.sha1()
    if isinstance(inp, list):
        for p in sorted(str(Path(x).expanduser().resolve()) for x in inp):
            h.update(p.encode() + b"\x00")
    else:
        p = Path(inp).expanduser()
        if p.is_file():
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        else:
            h.update(str(p.resolve()).encode())
    return h.hexdigest()[:8]


def _source_name(book: Book, inp) -> str:
    """The name a book is stored under in the pack (Pack.add_source makes its doc id from it): its title and the
    input's fingerprint (`_fingerprint`). Two different books that share a file name (~/A/book.epub and
    ~/B/book.epub, or two photo folders both called "ch3") are two sources, each listed in personal_copies, and
    importing the same book again finds the one stored before, with its fact progress."""
    title = re.sub(r"[\\/]+", "-", book.title or "").strip() or "book"
    return f"{title} #{_fingerprint(inp)}"


def _store_book(pack: Pack, book: Book, inp, existing: list[dict], known: set, rep: dict, by: str):
    """Store one read book in `pack`: as a source (one record per section), marked as a personal copy, its code
    blocks added to samples.jsonl (once per distinct block). Returns (summary entry, doc id, records)."""
    name = _source_name(book, inp)
    # A book imported before keeps the fact progress of every section whose text hasn't changed.
    before = {(r.get("section_no"), r.get("text")): r for recs in pack.sources().values() for r in recs
              if r.get("name") == name and r.get("facts") in ("proposed", "no text")}
    records = []
    for n, s in enumerate(book.sections, 1):
        rec = {"section_no": n, "book": book.title, "kind": book.kind, "chapter": s["chapter"],
               "section": s["section"], "page": s["page"], "printed_page": s["printed_page"],
               "file": s.get("file"), "text": s["text"], "code": s["code"],
               "facts": "pending" if s["text"].strip() else "no text"}
        old = before.get((n, s["text"]))
        if old is not None:
            rec["facts"] = old["facts"]
            if "facts_count" in old:
                rec["facts_count"] = old["facts_count"]
        records.append(rec)
    kept = sum(1 for r in records if (r["section_no"], r["text"]) in before)
    if kept:
        _count(rep, "sections already processed (imported before)", kept)
    did = pack.add_source(name, records, by=by)
    mark_personal_copy(pack, book, did, by=by)
    new = []
    for rec in records:
        for c in rec["code"]:
            sid = _sample_id(book.title, c["lang"], c["code"])
            if sid in known:
                _count(rep, "code samples already in the pack")
                continue
            known.add(sid)
            new.append({"id": sid, "book": book.title, "doc": did, "chapter": rec["chapter"],
                        "section": rec["section"], "page": rec["page"], "printed_page": rec["printed_page"],
                        "lang": c["lang"], "code": c["code"], "godot": c["godot"], "status": "unchecked",
                        "created": now_iso()})
    if new:
        existing.extend(new)
        pack._write_jsonl("samples.jsonl", existing)
        pack.touch(by, f"added {len(new)} code sample{'s' if len(new) != 1 else ''} from {book.title}")
    entry = {"title": book.title, "author": book.author, "kind": book.kind, "doc": did,
             "sections": len(book.sections), "chapters": len(book.chapters()),
             "code_samples": sum(len(r["code"]) for r in records), "samples_added": len(new),
             "godot": book.godot_counts(), "warnings": list(book.warnings)}
    return entry, did, records


_FACT_KEYS = ("facts_proposed", "facts_added", "sections_done", "sections_with_facts", "sections_failed",
              "sections_pending")


def import_book(pack: Pack, paths, reader=None, teacher=None, allow_hosted: bool = False,
                max_sections: int | None = None, report: dict | None = None, *, use_vision: bool = True,
                max_facts: int = 20, verify: bool = True, by: str = "books") -> dict:
    """Read books you own into `pack`: their text as sources, their code as samples, and facts proposed for you to
    confirm. Returns a summary.

    - `paths`: a book (EPUB, PDF, or folder of page photos) or a list of them; loose .jpg/.png files in the list are
      read together as one book.
    - `reader`: the vision model for PDF pages and photos. Default: the pack's saved reader or teacher, if book
      pages may go to it (`_default_reader`: on this computer or your network; a Vision route only when Vision
      reports it as private). `teacher`: the model that proposes facts from each section (default: the reader).
      With neither, sections and samples are still stored, and no facts are proposed (the summary says so).
    - `allow_hosted`: a reader or teacher that isn't local (`reader_privacy`, and Vision's verdict on a Vision
      route) is refused, naming the host that would receive book pages, unless this is True.
    - `max_sections`: propose facts for at most this many sections in this call (they cost a teacher call or two
      each). The rest are stored as pending; `propose_book_facts` carries on where this stopped. Nothing is cut
      silently: the summary and report say how many are pending.

    Every book is read before anything is written, so a refused book (DRM, a format that can't be read) leaves the
    pack as it was. Then every book is stored before any facts are proposed: the pack is marked as holding a
    personal copy (`mark_personal_copy`), the book is stored as a source (one record per section: chapter, section,
    page, text, code) under a name unique to that book (`_source_name`), and each code block is added to
    `samples.jsonl` ({id, book, chapter, section, page, lang, code, godot, status: "unchecked"}, once per distinct
    block). Facts are then proposed per section with source {kind: "book", ref: title, page, chapter}; facts from a
    section whose code is all Godot 3 are tagged "godot-3" (all Godot 4: "godot-4"). If the teacher stops answering
    (READ_GIVE_UP sections in a row fail), proposing stops, every book stays stored with its remaining sections
    pending, and the summary says so in `warnings` and `teacher_error` instead of raising."""
    rep = _report(report)
    warnings: list[str] = []
    reader = _as_reader(reader)
    teacher = _as_reader(teacher)
    if reader is None:
        reader = _default_reader(pack, warnings, rep)
    if teacher is None:
        teacher = reader
    inputs = _book_inputs(paths)
    kinds = [_kind(i, "auto") for i in inputs]
    needs_reader = any(k == "scans" or (k == "pdf" and use_vision) for k in kinds)
    privacy = {}
    if reader is not None and needs_reader:
        privacy["reader"] = _require_private("reader", reader, allow_hosted, warnings, rep)
    if teacher is not None and (teacher is not reader or not needs_reader):
        privacy["teacher"] = _require_private("teacher", teacher, allow_hosted, warnings, rep)
    elif teacher is not None:
        privacy["teacher"] = privacy["reader"]

    books = [_read(i, k, reader, rep, use_vision, None) for i, k in zip(inputs, kinds)]   # privacy checked above

    summary = {"books": [], "sections": 0, "samples_added": 0, "facts_proposed": 0, "facts_added": 0,
               "sections_done": 0, "sections_with_facts": 0, "sections_failed": 0, "sections_pending": 0,
               "privacy": privacy, "warnings": warnings, "license": None, "teacher_error": None}
    existing = samples(pack)
    known = {s.get("id") for s in existing}
    stored = []
    for inp, book in zip(inputs, books):
        entry, did, records = _store_book(pack, book, inp, existing, known, rep, by)
        for w in book.warnings:
            if w not in warnings:
                warnings.append(w)
        summary["sections"] += entry["sections"]
        summary["samples_added"] += entry["samples_added"]
        stored.append((entry, did, records))

    remaining = max_sections
    teacher_error = None
    for entry, did, records in stored:
        res = None
        if teacher is not None and teacher_error is None:
            res = _propose(pack, did, teacher, remaining, max_facts, verify, rep, by)   # privacy checked above
            teacher_error = res.pop("error")
            if remaining is not None:
                remaining = max(0, remaining - res["sections_done"] - res["sections_failed"])
        if res is None:
            res = {k: 0 for k in _FACT_KEYS}
            res["sections_pending"] = sum(1 for r in records if r["facts"] in FACTS_TODO)
        entry.update({k: res[k] for k in _FACT_KEYS})
        for k in _FACT_KEYS:
            summary[k] += entry[k]
        summary["books"].append(entry)
    if teacher is None:
        _warn(warnings, rep, "No teacher (and no local reader), so no facts were proposed. The books' sections and "
                             "code samples are stored; propose facts later with propose_book_facts(pack, doc, "
                             "teacher).")
    elif teacher_error is not None:
        summary["teacher_error"] = str(teacher_error)
        _warn(warnings, rep, f"The teacher stopped answering ({teacher_error}), so proposing facts stopped: "
                             f"{summary['sections_done']} section(s) have facts proposed and "
                             f"{summary['sections_pending']} are pending. Everything read from the books is stored; "
                             f"run propose_book_facts(pack, doc, teacher) when the teacher is back.")
    elif summary["sections_pending"]:
        why = f" (max_sections={max_sections})" if max_sections is not None else ""
        if summary["sections_failed"]:
            why += f"; {summary['sections_failed']} of them because teacher calls failed (see the report's errors)"
        _warn(warnings, rep, f"Facts were proposed for {summary['sections_done']} section(s); "
                             f"{summary['sections_pending']} more are stored as pending{why}. "
                             f"Run propose_book_facts(pack, doc, teacher) to carry on.")
    summary["license"] = pack.meta.get("license") or pack.meta.get("licence")
    summary["contains_personal_copies"] = bool(pack.meta.get("contains_personal_copies"))
    return summary


def _section_tags(rec: dict) -> list[str]:
    tags = ["book"]
    vers = {c.get("godot") for c in rec.get("code") or [] if c.get("godot")}
    if vers == {"3"}:
        tags.append("godot-3")
    elif vers == {"4"}:
        tags.append("godot-4")
    return tags


def propose_book_facts(pack: Pack, doc: str, teacher, max_sections: int | None = None, max_facts: int = 20,
                       verify: bool = True, report: dict | None = None, allow_hosted: bool = False,
                       by: str = "books") -> dict:
    """Propose facts from a stored book's sections that don't have them yet (source records marked "pending", or
    "failed" or "partial" last time), through `extract.facts_from_text`, at most `max_sections` of them. Facts are
    added to the pack as proposed, each with source {kind: "book", ref: title, page, chapter, section, doc};
    progress is saved every FACT_BATCH_SECTIONS sections, so an interrupted run loses little and the next call
    carries on.

    A section whose teacher calls all fail is marked "failed"; one where only some of its ~6,000-character pieces
    failed keeps the facts the others gave and is marked "partial" (with `pieces_failed`). Both are tried again
    next time. If READ_GIVE_UP sections in a row fail, the teacher is unreachable (from the start or since partway
    through): the rest aren't tried, progress is saved and the error raised. Returns {sections_done,
    sections_with_facts, sections_failed (failed or partial), sections_partial, sections_pending, facts_proposed,
    facts_added}."""
    rep = _report(report)
    teacher = _as_reader(teacher)
    if teacher is None:
        raise BookError("propose_book_facts needs a teacher (e.g. Teacher(base_url='http://127.0.0.1:11434/v1', "
                        "model='qwen3:32b')).")
    _require_private("teacher", teacher, allow_hosted, [], rep)
    res = _propose(pack, doc, teacher, max_sections, max_facts, verify, rep, by)
    err = res.pop("error")
    if err is not None:
        raise err
    return res


def _propose(pack: Pack, doc: str, teacher, max_sections: int | None, max_facts: int, verify: bool, rep: dict,
             by: str) -> dict:
    """`propose_book_facts` after its privacy check. Doesn't raise when the teacher gives up: progress is saved
    and the error comes back as out["error"] (None when it didn't)."""
    srcs = pack.sources()
    if doc not in srcs:
        raise KeyError(f"No source {doc!r} in {pack.slug}")
    records = srcs[doc]
    todo = [r for r in records if r.get("facts") in FACTS_TODO]
    if max_sections is not None:
        todo = todo[:max(0, int(max_sections))]
    out = {"sections_done": 0, "sections_with_facts": 0, "sections_failed": 0, "sections_partial": 0,
           "facts_proposed": 0, "facts_added": 0, "error": None}
    batch: list[dict] = []
    failed_in_a_row = since_save = 0

    def save(n_sections: int):
        nonlocal batch
        if batch:
            before = len(pack.all_facts())
            pack.add_facts(batch, by="teacher")
            out["facts_added"] += len(pack.all_facts()) - before
            batch = []
        pack._write_jsonl(f"sources/{doc}.jsonl", records)
        pack.touch(by, f"proposed facts for {n_sections} section{'s' if n_sections != 1 else ''} of {doc}")

    try:
        for i, rec in enumerate(todo):
            src = {"kind": "book", "ref": rec.get("book") or rec.get("name"),
                   "page": rec.get("printed_page") or rec.get("page"),
                   "chapter": rec.get("chapter"), "section": rec.get("section"), "doc": doc}
            if rec.get("printed_page") and rec.get("page") and str(rec["printed_page"]) != str(rec["page"]):
                src["file_page"] = rec["page"]
            errors_before = len(rep["errors"])
            since_save += 1
            try:
                facts = facts_from_text(rec.get("text") or "", teacher, source=src, max_facts=max_facts,
                                        verify=verify, report=rep)
            except TeacherError as e:
                rec["facts"] = "failed"
                out["sections_failed"] += 1
                failed_in_a_row += 1
                _error(rep, f"facts from {src['ref']} §{rec.get('section_no')}", e)
                if failed_in_a_row >= READ_GIVE_UP:
                    left = len(todo) - i - 1
                    _note(rep, f"Stopped proposing facts for {doc}: {failed_in_a_row} sections in a row failed "
                               f"({e}), so the teacher looks unreachable; {left} more section(s) weren't tried. "
                               f"Progress is saved: propose_book_facts carries on.")
                    _count(rep, "sections not tried (teacher unreachable)", left)
                    out["error"] = e
                    break
                continue
            # facts_from_text keeps going when only some pieces of a long section fail: those are recorded in the
            # report, and the section is tried again later rather than counted as done.
            lost = [x for x in rep["errors"][errors_before:] if str(x.get("stage", "")).startswith("extract ")]
            failed_in_a_row = 0
            tags = _section_tags(rec)
            for f in facts:
                f["tags"] = list(dict.fromkeys((f.get("tags") or []) + tags))
            batch.extend(facts)
            rec["facts_count"] = len(facts)
            out["facts_proposed"] += len(facts)
            out["sections_with_facts"] += 1 if facts else 0
            if lost:
                rec["facts"] = "partial"
                rec["pieces_failed"] = len(lost)
                out["sections_failed"] += 1
                out["sections_partial"] += 1
                _count(rep, "sections partly read by the teacher (tried again next time)")
            else:
                rec["facts"] = "proposed"
                rec.pop("pieces_failed", None)
                out["sections_done"] += 1
            if since_save >= FACT_BATCH_SECTIONS:
                save(since_save)
                since_save = 0
    finally:
        if since_save or batch:
            save(since_save)
    out["sections_pending"] = sum(1 for r in records if r.get("facts") in FACTS_TODO)
    return out
