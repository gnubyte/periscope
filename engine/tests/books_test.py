"""Private book import (periscope.packs.books): DRM-free EPUBs, PDFs and page photos read into knowledge packs, with
a stand-in vision reader and teacher (tests/stub_openai.py) and every fixture built here: no network, no model.
When $GODOT_BIN points at a Godot 4 binary, the Godot version tags are also checked against Godot itself.

    cd engine && GODOT_BIN=/path/to/godot .venv/bin/python -W ignore -m unittest tests/books_test.py -v
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from periscope.packs import PackStore, Teacher, TeacherError, read_jsonl  # noqa: E402
from periscope.packs import books as B  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")


# ====================================================================================== EPUB fixtures

CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""

OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="VERSION" unique-identifier="id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="id">urn:uuid:books-test</dc:identifier>
    <dc:title>Godot 4 by Example</dc:title>
    <dc:creator>A. Author</dc:creator>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    TOC_ITEM
    <item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>
    <item id="fig1" href="images/fig1.png" media-type="image/png"/>
    <item id="font" href="fonts/body.otf" media-type="font/otf"/>
  </manifest>
  <spine SPINE_TOC><itemref idref="ch1"/><itemref idref="ch2"/></spine>
</package>"""

NAV = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Contents</title></head>
<body><nav epub:type="toc"><h1>Contents</h1><ol>
  <li><a href="text/ch1.xhtml">Moving in 3D</a></li>
  <li><a href="text/ch2.xhtml#start">Shaders and Style</a><ol><li><a href="text/ch2.xhtml#toon">Toon shading</a></li></ol></li>
</ol></nav></body></html>"""

NCX = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><head/><docTitle><text>Godot 4 by Example</text></docTitle>
<navMap>
  <navPoint id="n1" playOrder="1"><navLabel><text>Moving in 3D</text></navLabel><content src="text/ch1.xhtml"/></navPoint>
  <navPoint id="n2" playOrder="2"><navLabel><text>Shaders and Style</text></navLabel><content src="text/ch2.xhtml#start"/>
    <navPoint id="n3" playOrder="3"><navLabel><text>Toon shading</text></navLabel><content src="text/ch2.xhtml#toon"/></navPoint>
  </navPoint>
</navMap></ncx>"""

G3_CODE = """extends KinematicBody

onready var cam = $Camera
export var speed = 5.0

func _physics_process(delta):
\tvar dir = Vector3.ZERO
\tif Input.is_action_pressed("move_forward"):
\t\tdir.z -= 1
\tmove_and_slide(dir * speed, Vector3.UP)"""

G4_CODE = """extends CharacterBody3D

@export var speed := 5.0
@onready var cam: Camera3D = $Camera3D

func _physics_process(delta: float) -> void:
\tvar input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
\tvar dir := (cam.global_basis * Vector3(input.x, 0, input.y)).normalized()
\tif dir.length() > 0 and speed < 10:
\t\tvelocity = dir * speed
\tmove_and_slide()"""

SHADER = """shader_type spatial;
uniform vec4 albedo : source_color = vec4(1.0);

void fragment() {
\tALBEDO = albedo.rgb;
}"""

CSHARP = """using Godot;

public partial class Player : CharacterBody2D
{
    public override void _PhysicsProcess(double delta)
    {
        MoveAndSlide();
    }
}"""


def _x(code: str) -> str:
    return code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


CH1 = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Chapter 1</title><style>p {{ margin: 0 }}</style></head>
<body><section epub:type="chapter">
<h1>Chapter 1: Moving in 3D</h1>
<p>In Godot 4, the forward direction of a <code>Node3D</code> is <em>-Z</em>.</p>
<span epub:type="pagebreak" id="page12" title="12"/>
<h2>The old way</h2>
<p>Godot 3 code looked like this:</p>
<pre class="language-gdscript">{_x(G3_CODE)}
</pre>
<h2>The Godot 4 way</h2>
<p>Move relative to the camera, not the body:</p>
<pre><code class="language-gdscript">{_x(G4_CODE)}
</code></pre>
<figure><img src="../images/fig1.png" alt="The camera rig seen from above"/><figcaption>Figure 1.1: Camera rig</figcaption></figure>
<table><caption>Default WASD actions</caption>
<tr><th>Key</th><th>Action</th></tr>
<tr><td>W</td><td>move_forward</td></tr>
<tr><td>S</td><td>move_back</td></tr>
</table>
<script>document.write("never shown")</script>
</section></body></html>"""

CH2 = f"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Shaders</title></head>
<body>
<p id="start">Shaders give a game its look, and a consistent palette matters more than detail.</p>
<h2 id="toon">Toon shading</h2>
<p>Albedo uniforms take a hint:</p>
<div class="sourceCode"><pre class="sourceCode glsl">{_x(SHADER)}</pre></div>
<p class="code">var a = 1</p>
<p class="code">var b = 2</p>
<p>The same player in C#:</p>
<pre class="language-csharp">{_x(CSHARP)}</pre>
<h3>Outlines</h3>
<ul><li>Use <code>source_color</code> for albedo.</li><li>Keep outlines dark.</li></ul>
</body></html>"""


SPHINX_CH = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Docs</title></head><body>
<section id="player"><h1>Coding the player<a class="headerlink" href="#player" title="Link">¶</a></h1>
<div class="sphinx-tabs docutils container"><div aria-label="Tabbed content" role="tablist"><button>GDScript</button><button>C#</button></div>
<div class="sphinx-tabs-panel code-tab group-tab" role="tabpanel"><div class="highlight-gdscript notranslate"><div class="highlight"><pre><span></span><span class="k">extends</span> <span class="n">CharacterBody3D</span>

<span class="nd">@export</span> <span class="k">var</span> <span class="n">speed</span> <span class="o">=</span> <span class="mi">14</span>
</pre></div></div></div>
<div class="sphinx-tabs-panel code-tab group-tab" role="tabpanel"><div class="highlight-csharp notranslate"><div class="highlight"><pre><span></span><span class="k">public</span> <span class="k">partial</span> <span class="k">class</span> <span class="nc">Player</span> : <span class="n">CharacterBody3D</span> { }
</pre></div></div></div></div>
<div class="highlight-gdscript notranslate"><table class="highlighttable"><tr><td class="linenos"><div class="linenodiv"><pre><span class="normal">1</span>
<span class="normal">2</span></pre></div></td><td class="code"><div class="highlight"><pre><span></span><span class="k">func</span> <span class="nf">_ready</span><span class="p">():</span>
	<span class="k">await</span> <span class="n">get_tree</span><span class="p">().</span><span class="n">process_frame</span>
</pre></div></td></tr></table></div>
<p>Use <code class="docutils literal notranslate"><span class="pre">move_and_slide()</span></code> each frame.</p>
</section></body></html>"""


def make_epub(path: Path, drm: str | None = None, epub2: bool = False, ch2: str = CH2) -> Path:
    """A small EPUB (two chapters, a table of contents, an image): EPUB 3 with a nav document, or EPUB 2 with an NCX
    (`epub2`). `drm`: None, "encryption" (an encrypted chapter listed in encryption.xml), "rights" (Adobe
    rights.xml), "lcp" (Readium license.lcpl) or "fonts" (an obfuscated font only, which isn't DRM)."""
    from periscope import strands
    png = strands.png_bytes(np.zeros((2, 2, 3), np.uint8))
    if epub2:
        opf = (OPF.replace("VERSION", "2.0").replace("SPINE_TOC", 'toc="ncx"')
               .replace("TOC_ITEM", '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'))
    else:
        opf = (OPF.replace("VERSION", "3.0").replace("SPINE_TOC", "")
               .replace("TOC_ITEM", '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>')
               .replace("<spine >", '<spine><itemref idref="nav" linear="no"/>'))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip")
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("OEBPS/content.opf", opf)
        z.writestr("OEBPS/toc.ncx" if epub2 else "OEBPS/nav.xhtml", NCX if epub2 else NAV)
        z.writestr("OEBPS/text/ch1.xhtml", CH1)
        z.writestr("OEBPS/text/ch2.xhtml", ch2)
        z.writestr("OEBPS/images/fig1.png", png)
        z.writestr("OEBPS/fonts/body.otf", b"\x00\x01fontdata")
        if drm in ("encryption", "fonts"):
            uri, algo = (("OEBPS/text/ch1.xhtml", "http://www.w3.org/2001/04/xmlenc#aes128-cbc") if drm == "encryption"
                         else ("OEBPS/fonts/body.otf", "http://www.idpf.org/2008/embedding"))
            z.writestr("META-INF/encryption.xml", f"""<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
  <enc:EncryptedData><enc:EncryptionMethod Algorithm="{algo}"/>
    <enc:CipherData><enc:CipherReference URI="{uri}"/></enc:CipherData></enc:EncryptedData>
</encryption>""")
        elif drm == "rights":
            z.writestr("META-INF/rights.xml", "<rights xmlns='http://ns.adobe.com/adept'/>")
        elif drm == "lcp":
            z.writestr("META-INF/license.lcpl", "{}")
    return path


# ====================================================================================== PDF fixtures


def book_pdf(pages: list[list[tuple]], mediabox: tuple[int, int] = (612, 792)) -> bytes:
    """A PDF written by hand (tests/strands_test.py's technique), with Helvetica (F1) and Courier (F2). Each page is a
    list of lines (font, size, x, y, text), where text may also be a list of (font, text) runs set on one line;
    every page is `mediabox` points (width, height) in size."""
    def esc(t: str) -> str:
        return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages)
    font1 = 3 + 2 * n
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (3 + 2 * i) for i in range(n)) + b"] /Count %d >>" % n]
    for i, lines in enumerate(pages):
        ops = []
        for font, size, x, y, text in lines:
            runs = text if isinstance(text, list) else [(font, text)]
            ops.append(f"BT {x} {y} Td " + " ".join(f"/{f} {size} Tf ({esc(t)}) Tj" for f, t in runs) + " ET")
        stream = "\n".join(ops).encode()
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Contents %d 0 R "
                    b"/Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> >> >>"
                    % (mediabox[0], mediabox[1], 4 + 2 * i, font1, font1 + 1))
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


HEADER = ("F1", 9, 72, 760, "Godot 4 by Example")
BOOK_PAGES = [
    [HEADER,
     ("F1", 22, 72, 720, "Chapter 2: Moving the Player"),
     ("F1", 11, 72, 690, "In Godot 4 the player node is a CharacterBody3D and you"),
     ("F1", 11, 72, 676, "move it with move_and_slide() each physics frame."),
     ("F1", 15, 72, 640, "Reading Input"),
     ("F1", 11, 72, 620, "Use Input.get_vector to read WASD:"),
     ("F2", 10, 72, 600, "extends CharacterBody3D"),
     ("F2", 10, 72, 586, "const SPEED = 5.0"),
     ("F2", 10, 72, 558, "func _physics_process(delta):"),
     ("F2", 10, 96, 544, 'var dir := Input.get_vector("left", "right", "up", "down")'),
     ("F1", 9, 300, 40, "37")],
    [HEADER,
     ("F2", 10, 96, 720, "velocity = Vector3(dir.x, 0, dir.y) * SPEED"),
     ("F2", 10, 96, 706, "move_and_slide()"),
     ("F1", 11, 72, 680, "Notice that the code never reads the camera."),
     ("F1", 9, 300, 40, "38")],
    [HEADER,
     ("F1", 15, 72, 720, "Camera Direction"),
     ("F1", 11, 72, 690, [("F1", "Rotate the input by the "), ("F2", "Camera3D"),
                          ("F1", " basis so W moves away from the camera.")]),
     ("F1", 9, 300, 40, "39")],
    [HEADER,
     ("F1", 22, 72, 720, "Chapter 3: Art and Style"),
     ("F1", 11, 72, 690, "Pick a limited palette and keep outlines dark."),
     ("F1", 9, 300, 40, "40")],
]
PDF_CODE = """extends CharacterBody3D
const SPEED = 5.0

func _physics_process(delta):
    var dir := Input.get_vector("left", "right", "up", "down")
    velocity = Vector3(dir.x, 0, dir.y) * SPEED
    move_and_slide()"""

_PAD = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")


def _rc4(key: bytes, data: bytes) -> bytes:
    s, j = list(range(256)), 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) % 256
        s[i], s[j] = s[j], s[i]
    out, i, j = bytearray(), 0, 0
    for c in data:
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        out.append(c ^ s[(s[i] + s[j]) % 256])
    return bytes(out)


def encrypted_pdf(text: str, permissions: int) -> bytes:
    """A one-page PDF encrypted with the standard security handler (RC4, 40-bit, revision 2), an empty user password
    and an owner password, so it opens without a password but carries `permissions` (the /P value)."""
    fid = hashlib.md5(b"books-test").digest()
    owner = _rc4(hashlib.md5((b"owner" + _PAD)[:32]).digest()[:5], _PAD)
    key = hashlib.md5(_PAD + owner + (permissions & 0xFFFFFFFF).to_bytes(4, "little") + fid).digest()[:5]
    user = _rc4(key, _PAD)
    stream = f"BT /F1 14 Tf 40 760 Td ({text}) Tj ET".encode()
    stream = _rc4(hashlib.md5(key + (4).to_bytes(3, "little") + (0).to_bytes(2, "little")).digest()[:10], stream)
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Filter /Standard /V 1 /R 2 /O <" + owner.hex().encode() + b"> /U <" + user.hex().encode()
            + b"> /P %d >>" % permissions]
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += (b"trailer\n<< /Size %d /Root 1 0 R /Encrypt 6 0 R /ID [<%s> <%s>] >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objs) + 1, fid.hex().encode(), fid.hex().encode(), xref))
    return bytes(out)


# ====================================================================================== the stand-in models


def image_bytes(body: dict) -> bytes | None:
    """The image a request carries (decoded from its data URL), or None."""
    c = (body.get("messages") or [{}])[-1].get("content")
    if not isinstance(c, list):
        return None
    for part in c:
        if isinstance(part, dict) and part.get("type") == "image_url":
            url = part["image_url"]["url"]
            assert url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")), url[:40]
            return base64.b64decode(url.split(",", 1)[1])
    return None


def prose_line(text: str) -> str | None:
    """The first line of prose (not code, a table or a figure) with at least four words."""
    in_code = False
    for ln in text.split("\n"):
        if ln.startswith("```"):
            in_code = not in_code
            continue
        s = ln.strip()
        if in_code or not s or s.startswith(("[Figure", "Table:")) or "|" in s:
            continue
        s = s.lstrip("- ").strip()
        if len(s.split()) >= 4:
            return s
    return None


def teacher_reply(body: dict):
    """The teacher's side: one fact per extraction call, quoting the first prose line verbatim; "yes" to every
    verification item."""
    text = StubOpenAI.last_user(body)
    if "List the facts in the text below" in text:
        chunk = text.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]
        line = prose_line(chunk)
        if not line:
            return "[]"
        words = line.split()
        return json.dumps([{"subject": words[0], "relation": "says", "object": " ".join(words[1:4]),
                            "statement": f"The book says: {line}", "aliases": [], "kind": "new", "span": line,
                            "confidence": 0.9}])
    if "does the QUOTE support the CLAIM" in text:
        return json.dumps(["yes"] * text.count("QUOTE:"))
    return "I don't know."


class BooksCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.store = PackStore([self.tmp / "packs"])

    def tearDown(self):
        self._tmp.cleanup()


# ====================================================================================== languages and Godot versions


class GodotVersionTest(unittest.TestCase):
    def test_markers(self):
        cases = [
            ("onready var cam = $Camera", None, "3"),
            ("export(int) var lives = 3", None, "3"),
            ("yield(get_tree().create_timer(1.0), \"timeout\")", None, "3"),
            ("var vel = move_and_slide(velocity, Vector2.UP)", None, "3"),
            ("var hp = 10 setget set_hp", None, "3"),
            ("# editor helper\ntool\nextends Node", None, "3"),
            ('$Button.connect("pressed", self, "_on_pressed")', None, "3"),
            ("extends KinematicBody2D", None, "3"),
            ("@onready var cam := $Camera3D", None, "4"),
            ("@export_range(0, 10) var lives := 3", None, "4"),
            ("await get_tree().create_timer(1.0).timeout", None, "4"),
            ("extends CharacterBody2D\nfunc _physics_process(d):\n\tmove_and_slide()", None, "4"),
            ("func _ready():\n\tsuper()", None, "4"),
            ("@tool\nextends Node", None, "4"),
            ("button.pressed.connect(_on_pressed)", None, "4"),
            ("public partial class Player : CharacterBody2D { }", "csharp", "4"),
            ("public class Player : KinematicBody2D { }", "csharp", "3"),
            ("uniform vec4 c : hint_albedo;", "gdshader", "3"),
            ("uniform vec4 c : source_color;", "gdshader", "4"),
            # await and super( are ordinary Python and C#: no markers there.
            ("class A(B):\n    def __init__(self):\n        super().__init__()\n        await x", "python", None),
            ("var x = 1\nfunc f():\n\treturn x", None, None),
            # A migration example with one marker of each: a tie, so unknown; two of one beats one of the other.
            ("onready var a = 1\n@onready var b = 2", None, None),
            ("@onready var a = 1\n@export var b = 2\nonready var c = 3", None, "4"),
        ]
        for code, lang, want in cases:
            with self.subTest(code=code):
                self.assertEqual(B.godot_version(code, lang), want, B.godot_markers(code, lang))

    # Godot 3 code Godot 4.8 rejects (GodotBinaryTest checks each against the real binary), by the marker it shows.
    GODOT3_RENAMES = [
        ("extends Node2D\n\nfunc _process(delta):\n\tupdate()", "update()"),
        ("extends Control\n\nfunc _process(delta):\n\tself.update()", "update()"),
        ("extends Label\n\nfunc _ready():\n\tupdate()", "update()"),
        ("extends TileMap\n\nfunc _ready():\n\tupdate()", "update()"),
        ("func _draw():\n\tdraw_circle(Vector2.ZERO, 4, Color.RED)\n\nfunc _process(delta):\n\tupdate()", "update()"),
        ("extends Node\n\nfunc _ready():\n\tvar x = stepify(1.234, 0.1)", "stepify("),
        ("extends Node\n\nfunc _ready():\n\tvar t = OS.get_ticks_msec()", "OS.get_ticks_msec()"),
        ("extends Node\n\nfunc _ready():\n\tvar t = OS.get_unix_time()", "OS.get_ticks_msec()"),
        ("extends Node\n\nfunc _ready():\n\tvar d = OS.get_datetime()", "OS.get_ticks_msec()"),
        ("extends Node\n\nfunc _ready():\n\tOS.window_fullscreen = true", "OS.window_"),
        ("extends Node\n\nfunc _ready():\n\tOS.set_window_title(\"x\")", "OS.window_"),
        ("extends Node\n\nfunc _ready():\n\tvar a: Array = []\n\tif a.empty():\n\t\tprint(1)", ".empty()"),
        ("extends Node\n\nfunc _ready():\n\tvar d := {}\n\tif d.empty():\n\t\tprint(1)", ".empty()"),
        ("extends Node3D\n\nfunc _ready():\n\ttranslation = Vector3(1, 0, 0)", "translation"),
        ("extends MeshInstance3D\n\nfunc _process(delta):\n\ttranslation.x += delta", "translation"),
        ("extends Reference", "extends Reference"),
        ("extends Node\n\nfunc _ready():\n\tvar f = funcref(self, \"_ready\")", "funcref("),
    ]
    # Code with the same names that isn't Godot 3 (Godot 4.8 accepts each, also checked against the binary).
    NOT_GODOT3 = [
        "extends Node2D\n\nfunc update():\n\tpass\n\nfunc _process(delta):\n\tupdate()",      # its own update()
        "extends AStarGrid2D\n\nfunc _init():\n\tupdate()",              # AStarGrid2D has update() in Godot 4
        "extends Node\n\nvar g := AStarGrid2D.new()\n\nfunc _ready():\n\tg.update()",
        "extends Node2D\n\nfunc update(delta):\n\tpass\n\nfunc _process(delta):\n\tupdate(delta)",
        "extends Node\n\nfunc stepify(x, s):\n\treturn x\n\nfunc _ready():\n\tprint(stepify(1, 2))",
        "extends Node\n\nfunc _ready():\n\tvar t = Time.get_ticks_msec()\n\tvar x = snapped(1.234, 0.1)",
        "extends Node\n\nfunc empty():\n\treturn true\n\nfunc _ready():\n\tif self.empty():\n\t\tprint(1)",
        "extends Node\n\nfunc _ready():\n\tvar a: Array = []\n\tif a.is_empty():\n\t\tprint(1)",
        "extends Node3D\n\nvar translation = 1\n\nfunc _ready():\n\ttranslation = 2",
        "extends Node3D\n\nfunc move(translation):\n\ttranslation = 2",
        "extends Control\n\nvar translation = tr(\"HELLO\")\n\nfunc _ready():\n\tprint(translation)",
        "extends Node3D\n\nfunc _ready():\n\tposition = Vector3(1, 0, 0)\n\tvar translation_speed = 2",
        "extends RefCounted\n\nfunc my_funcref(x):\n\treturn x\n\nfunc _ready():\n\tmy_funcref(1)",
    ]

    def test_godot3_renames(self):
        """Godot 3 calls and names Godot 4 renamed (update() → queue_redraw(), stepify → snapped, OS.get_ticks_msec →
        Time…, .empty() → is_empty(), translation → position, Reference → RefCounted, funcref → Callable) are
        Godot 3 markers; the same names used another way (the script's own update(), astar.update(), update(delta),
        a variable called translation…) aren't."""
        for code, marker in self.GODOT3_RENAMES:
            with self.subTest(code=code):
                found = B.godot_markers(code, "gdscript")["3"]
                self.assertTrue(any(m.startswith(marker) for m in found), found)
        for code in self.NOT_GODOT3:
            with self.subTest(code=code):
                self.assertEqual(B.godot_markers(code, "gdscript")["3"], [])
        # The smoke test's sample: a Godot 3 Node2D script whose only Godot 3 sign is update().
        g3 = "extends Node2D\n\nfunc _process(delta):\n\tvar a = 1\n\tif a < 2:\n\t\tupdate()"
        self.assertEqual(B.godot_version(g3), "3")
        self.assertEqual(B.godot_version(g3.replace("update()", "queue_redraw()")), None)
        # In comments and strings they don't count; in Python they never do.
        self.assertEqual(B.godot_version("extends Node2D\nfunc _process(d):\n\t# was update()\n\tqueue_redraw()"), None)
        self.assertEqual(B.godot_markers("import queue\nq = queue.Queue()\nwhile not q.empty():\n    q.get()\n"
                                         "d = {}\nd.update({1: 2})", "python"), {"3": [], "4": []})

    def test_comments_and_strings_dont_count(self):
        """Migration material mentions the other Godot's syntax in comments and strings: only real syntax counts."""
        cases = [
            ("extends Node\n# Godot 4: @onready, @export, await\nonready var x = $X", None, "3"),
            ("extends KinematicBody2D\n# In Godot 4 you would use await instead\nfunc _ready():\n"
             "    yield(get_tree(), \"idle_frame\")", None, "3"),
            ("extends Node\n## Godot 3 wrote onready var x and yield(\n@onready var x = $X\nfunc _ready():\n"
             "\tprint(\"no more yield( or setget here\")\n\tawait get_tree().process_frame", None, "4"),
            ('var s = "#fff" # onready var x\nonready var y = 1', None, "3"),        # a # in a string isn't a comment
            ('var doc = """\nonready var old = 1\n"""\n@onready var cam = $Camera3D', None, "4"),
            ("// KinematicBody was renamed\n/* MoveAndSlide(velocity) is gone */\npublic partial class P : "
             "CharacterBody3D {}", "csharp", "4"),
            ('string p = @"C:\\games\\" + "yield(";\nvar b = new CharacterBody3D();', "csharp", "4"),
            # connect("signal", self, "method") is still recognised: quotes are kept, only their text is hidden.
            ('$Button.connect("pressed", self, "_on_pressed")', None, "3"),
        ]
        for code, lang, want in cases:
            with self.subTest(code=code):
                self.assertEqual(B.godot_version(code, lang), want, B.godot_markers(code, lang))

    def test_markers_only_in_their_languages(self):
        js = "class A extends B {\n  constructor() { super(); }\n  async f() { await fetch(url); }\n}"
        self.assertEqual(B.godot_version(js, "javascript"), None)                     # labelled JavaScript
        self.assertEqual(B.godot_version(js), None)                                   # unlabelled, but C-like
        self.assertEqual(B.godot_version("override init() {\n    super.init()\n}", "swift"), None)
        self.assertEqual(B._code_item(js, "javascript")["godot"], None)
        # Godot class names count in any language: GDExtension C++ code is Godot 4 code.
        self.assertEqual(B.godot_version("void Foo::_ready() {\n  Node3D *n = memnew(Node3D);\n}", "cpp"), "4")
        self.assertEqual(B._code_item("Node3D *n = memnew(Node3D);", "cpp"), {"lang": "other", "godot": "4",
                                                                            "code": "Node3D *n = memnew(Node3D);"})
        # C# markers don't count in GDScript, nor GDScript ones in C#.
        self.assertEqual(B.godot_markers("MoveAndSlide(velocity)", "gdscript"), {"3": [], "4": []})
        self.assertEqual(B.godot_markers("var t = await Task.Delay(5);", "csharp"), {"3": [], "4": []})
        self.assertEqual(B.godot_markers("await x", "python"), {"3": [], "4": []})

    def test_guess_language(self):
        self.assertEqual(B.guess_language(G4_CODE), "gdscript")
        self.assertEqual(B.guess_language(G3_CODE), "gdscript")
        self.assertEqual(B.guess_language(CSHARP), "csharp")
        self.assertEqual(B.guess_language(SHADER), "gdshader")
        self.assertEqual(B.guess_language("#version 330\nvoid main() { gl_FragColor = vec4(1.0); }"), "glsl")
        self.assertEqual(B.guess_language("import os\n\ndef main():\n    print(None)"), "python")
        self.assertEqual(B.guess_language('{"name": "Player", "speed": 5}'), "json")
        self.assertEqual(B.guess_language("$ godot --headless"), "other")
        self.assertEqual(B.guess_language("echo hi", hint="bash"), "other")          # the author said what it is
        self.assertEqual(B.guess_language("x = 1", hint="cs"), "csharp")
        self.assertEqual(B.guess_language(SHADER, hint="glsl"), "gdshader")          # Godot's shading language
        self.assertEqual(B.guess_language(G4_CODE, hint="text"), "gdscript")         # a generic hint is ignored


# ====================================================================================== privacy


class PrivacyTest(unittest.TestCase):
    def test_is_local_url(self):
        local = ["http://127.0.0.1:11434/v1", "http://127.8.9.10/v1", "http://localhost:8080", "http://[::1]:8000/v1",
                 "http://192.168.1.50:8000/v1", "http://10.0.0.7/v1", "http://172.20.1.1/v1", "http://169.254.3.4/v1",
                 "http://spark.local:8000/v1", "http://spark:8000/v1", "http://dgx.lan/v1", "http://0.0.0.0:8000",
                 "http://100.101.102.103:8000/v1", "http://[fd00::5]/v1", "localhost:11434"]
        hosted = ["https://api.openai.com/v1", "https://api.anthropic.com", "http://8.8.8.8/v1",
                  "https://api.moonshot.ai/v1", "http://172.32.0.1/v1", "https://spark.example.com/v1", ""]
        for u in local:
            self.assertTrue(B.is_local_url(u), u)
        for u in hosted:
            self.assertFalse(B.is_local_url(u), u)

    def test_reader_privacy(self):
        self.assertEqual(B.reader_privacy(None)["local"], True)
        p = B.reader_privacy(Teacher(base_url="https://api.example.com/v1", model="big"))
        self.assertFalse(p["local"])
        self.assertIn("api.example.com", p["warning"])
        p = B.reader_privacy(Teacher.ollama("qwen2.5vl:7b"))
        self.assertEqual((p["local"], p["warning"]), (True, None))
        p = B.reader_privacy(Teacher.vision(model="claude-opus-5-5"))       # a hosted route behind Vision's gateway
        self.assertFalse(p["local"])
        self.assertIn("claude-opus-5-5", p["warning"])
        p = B.reader_privacy(Teacher.vision(model="spark-qwen4"))           # local, but say where pages go
        self.assertTrue(p["local"])
        self.assertIn("Vision's local API server", p["warning"])
        self.assertTrue(B.reader_privacy({"base_url": "http://192.168.1.9:8000/v1", "model": "gpt-oss-120b"})["local"])
        self.assertFalse(B.reader_privacy({"base_url": "http://127.0.0.1:4000/v1", "model": "gpt-5"})["local"])

    def test_where_a_local_gateway_is(self):
        """A local gateway serving a hosted model is refused with where it is in the right words: loopback is "on
        this computer", a private address "on your local network" (10.0.0.5 used to be called "on this computer"),
        a .local name or a tailnet address "on your own network"."""
        cases = [("http://127.0.0.1:9/v1", "on this computer"), ("http://localhost:8080/v1", "on this computer"),
                 ("http://[::1]:8000/v1", "on this computer"), ("http://0.0.0.0:8000/v1", "on this computer"),
                 ("http://10.0.0.5:8000/v1", "on your local network"),
                 ("http://192.168.1.9:8000/v1", "on your local network"),
                 ("http://[fd00::5]:8000/v1", "on your local network"),
                 ("http://spark.local:8000/v1", "on your own network"), ("http://spark:8000/v1", "on your own network"),
                 ("http://100.101.102.103:8000/v1", "on your own network")]
        for url, where in cases:
            with self.subTest(url=url):
                self.assertEqual(B.url_location(url), where)
                p = B.reader_privacy({"base_url": url, "model": "gpt-5"})
                self.assertFalse(p["local"])
                self.assertTrue(p["warning"].startswith(f"{url} is {where}, but the model 'gpt-5'"), p["warning"])
        self.assertIsNone(B.url_location("https://api.example.com/v1"))
        self.assertIsNone(B.url_location("http://8.8.8.8/v1"))

    def test_numeric_hosts_are_addresses_not_lan_names(self):
        """A dotless number is read by the C library as an IPv4 address (134744072 and 0x08080808 are 8.8.8.8), so
        it can't pass as a LAN name like `spark`."""
        for host in ("134744072", "0x08080808", "0X8080808", "01002004010", "4294967296", "09"):
            self.assertFalse(B.is_local_url(f"http://{host}/v1"), host)
            self.assertFalse(B.reader_privacy(Teacher(base_url=f"http://{host}/v1", model="m"))["local"], host)
        for host in ("2130706433", "0x7f000001", "0", "3232235777", "spark", "nas2", "dgx-spark"):
            self.assertTrue(B.is_local_url(f"http://{host}:8000/v1"), host)       # 127.0.0.1, 0.0.0.0, 192.168.1.1


class VisionStub:
    """Vision's local API server as books.py sees it: GET /v1/models lists `routes` (dicts with id, name,
    route_id, main and, when given, Vision's "private" verdict), POST /v1/chat/completions answers with
    `handler(body)`. While it runs, books.VISION_PORT is its port, so it is "Vision's local API server"."""

    def __init__(self, routes: list[dict], handler=teacher_reply):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.routes, self.handler = routes, handler
        self.requests: list[dict] = []
        self.listed = 0
        stub = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                stub.listed += 1
                self._send(200, {"object": "list", "data": [{"object": "model", "owned_by": "dsh", **r}
                                                            for r in stub.routes]})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                stub.requests.append(body)
                out = stub.handler(body)
                if isinstance(out, tuple):
                    self._send(*out)
                    return
                self._send(200, {"id": "x", "object": "chat.completion", "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": out}, "finish_reason": "stop"}]})

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        import threading
        from unittest import mock
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._port = mock.patch.object(B, "VISION_PORT", self.server.server_port)
        self._port.start()
        return self

    def __exit__(self, *a):
        self._port.stop()
        self.server.shutdown()
        self.server.server_close()


VISION_ROUTES = [
    {"id": "qwen4-35b-a3b", "name": "Spark Qwen4", "route_id": "r-spark", "main": False, "private": True},
    {"id": "big-model-1", "name": "Big teacher", "route_id": "r-big", "main": True, "private": False},
    {"id": "mystery-1", "name": "Old route", "route_id": "r-old", "main": False},          # no verdict given
]


class VisionRouteTest(BooksCase):
    """A route of Vision's local API server counts as local only when Vision reports it as private."""

    def test_vision_route_resolution(self):
        with VisionStub(VISION_ROUTES) as v:
            got = {m: B.vision_route(Teacher(base_url=v.url, model=m)) for m in
                   ("r-spark", "spark qwen4", "QWEN4-35B-A3B", "", "default", "no-such-route", "mystery-1")}
        self.assertEqual({m: (r["name"], r["private"]) for m, r in got.items()},
                         {"r-spark": ("Spark Qwen4", True), "spark qwen4": ("Spark Qwen4", True),
                          "QWEN4-35B-A3B": ("Spark Qwen4", True), "": ("Big teacher", False),
                          "default": ("Big teacher", False), "no-such-route": ("Big teacher", False),
                          "mystery-1": ("Old route", None)})
        self.assertTrue(got[""]["main"])
        self.assertIsNone(B.vision_route(Teacher.ollama("qwen2.5vl:7b")))           # not Vision: nothing asked

    def test_private_route_reads_hosted_route_refused(self):
        folder, files = ScansTest.make_scans(self)

        def handler(body):
            return SCAN_READINGS[files[image_bytes(body)]]

        with VisionStub(VISION_ROUTES, handler) as v:
            rep = {}
            book = B.read_book(folder, reader=Teacher(base_url=v.url, model="Spark Qwen4", retries=0), report=rep)
            self.assertEqual(len(book.sections), 3)
            self.assertFalse(any("Vision" in w for w in book.warnings), book.warnings)   # nothing to warn about
            self.assertTrue(any("reports as private" in n for n in rep["notes"]), rep["notes"])
            sent = len(v.requests)
            for model, why in (("", "isn't private"), ("big-model-1", "isn't private"),
                               ("mystery-1", "couldn't confirm")):
                with self.subTest(model=model), self.assertRaises(B.BookError) as cm:
                    B.read_book(folder, reader=Teacher(base_url=v.url, model=model, retries=0))
                self.assertIn(why, str(cm.exception))
                self.assertIn("allow_hosted=True", str(cm.exception))
            self.assertEqual(len(v.requests), sent)                                  # no page was sent
            book = B.read_book(folder, reader=Teacher(base_url=v.url, model="mystery-1", retries=0),
                               allow_hosted=True)
            self.assertTrue(any("allow_hosted=True" in w and "couldn't confirm" in w for w in book.warnings))

    def test_vision_not_answering_is_refused(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()                                                                  # nothing listens there now
        from unittest import mock
        folder, _ = ScansTest.make_scans(self)
        with mock.patch.object(B, "VISION_PORT", port), self.assertRaises(B.BookError) as cm:
            B.read_book(folder, reader=Teacher(base_url=f"http://127.0.0.1:{port}/v1", model="x", retries=0))
        self.assertIn("Vision didn't answer", str(cm.exception))

    def test_pack_teacher_on_vision_is_default_only_when_private(self):
        """docs/teach-your-models.md sets a pack's teacher to a Vision route, often a big hosted model: importing
        a book with no reader named must not send it the book's text."""
        epub = make_epub(self.tmp / "godot.epub")
        with VisionStub(VISION_ROUTES) as v:
            hosted = self.store.create("Hosted Vision teacher")
            hosted.set_meta(teacher={"base_url": v.url, "model": "big-model-1"})
            summary = B.import_book(hosted, epub)
            self.assertEqual((len(v.requests), summary["facts_proposed"], summary["privacy"]), (0, 0, {}))
            self.assertTrue(any("Vision" in w and "wasn't used for book pages" in w for w in summary["warnings"]))
            private = self.store.create("Private Vision teacher")
            private.set_meta(teacher={"base_url": v.url, "model": "r-spark", "retries": 0})
            summary = B.import_book(private, epub)
            self.assertGreater(summary["facts_proposed"], 0)
            self.assertTrue(summary["privacy"]["teacher"]["local"])
            self.assertTrue(v.requests and all(r["model"] == "r-spark" for r in v.requests))


# ====================================================================================== EPUB


class EpubTest(BooksCase):
    def test_structure_code_and_godot_tags(self):
        book = B.read_book(make_epub(self.tmp / "godot.epub"))
        self.assertEqual((book.title, book.author, book.kind, book.language),
                         ("Godot 4 by Example", "A. Author", "epub", "en"))
        self.assertEqual(book.chapters(), ["Chapter 1: Moving in 3D", "Shaders and Style"])
        by = {(s["chapter"], s["section"]): s for s in book.sections}

        intro = by[("Chapter 1: Moving in 3D", None)]
        self.assertEqual(intro["text"], "In Godot 4, the forward direction of a `Node3D` is -Z.")
        self.assertIsNone(intro["printed_page"])

        old = by[("Chapter 1: Moving in 3D", "The old way")]
        self.assertEqual(old["printed_page"], 12)                         # the page-break marker before it
        self.assertEqual(old["code"], [{"lang": "gdscript", "code": G3_CODE, "godot": "3"}])   # tabs kept verbatim
        self.assertIn("```gdscript\n" + G3_CODE + "\n```", old["text"])

        new = by[("Chapter 1: Moving in 3D", "The Godot 4 way")]
        self.assertEqual(new["code"], [{"lang": "gdscript", "code": G4_CODE, "godot": "4"}])   # &gt; &lt; decoded
        self.assertIn("[Figure: The camera rig seen from above]", new["text"])
        self.assertIn("Figure 1.1: Camera rig", new["text"])
        self.assertIn("Table: Default WASD actions\nKey | Action\nW | move_forward\nS | move_back", new["text"])
        self.assertNotIn("never shown", json.dumps(book.sections))         # scripts skipped

        # A document with no heading of its own takes its chapter name from the table of contents.
        lead = by[("Shaders and Style", None)]
        self.assertTrue(lead["text"].startswith("Shaders give a game its look"))
        toon = by[("Shaders and Style", "Toon shading")]
        langs = [(c["lang"], c["godot"]) for c in toon["code"]]
        self.assertEqual(langs, [("gdshader", "4"), ("gdscript", None), ("csharp", "4")])
        self.assertEqual(toon["code"][0]["code"], SHADER)
        self.assertEqual(toon["code"][1]["code"], "var a = 1\nvar b = 2")     # one-line code paragraphs joined
        self.assertEqual(toon["code"][2]["code"], CSHARP)
        outl = by[("Shaders and Style", "Toon shading › Outlines")]
        self.assertEqual(outl["text"], "- Use `source_color` for albedo.\n- Keep outlines dark.")
        # The nav document (the table of contents) isn't read as text.
        self.assertFalse(any("Moving in 3D" == s["text"].lstrip("- ") for s in book.sections))
        self.assertEqual(book.godot_counts(), {"3": 1, "4": 3, "unknown": 1})

    def test_epub2_ncx_and_unzipped_folder(self):
        book = B.read_book(make_epub(self.tmp / "old.epub", epub2=True))
        self.assertEqual(book.chapters(), ["Chapter 1: Moving in 3D", "Shaders and Style"])   # names from the NCX
        folder = self.tmp / "unzipped"
        with zipfile.ZipFile(make_epub(self.tmp / "z.epub")) as z:
            z.extractall(folder)
        same = B.read_book(folder)
        self.assertEqual((same.kind, same.chapters()), ("epub", book.chapters()))
        self.assertEqual([s["code"] for s in same.sections], [s["code"] for s in book.sections])

    def test_sphinx_markup(self):
        """Sphinx (how the Godot docs build as an EPUB) names the language on an enclosing div, puts line numbers
        in a table column, and adds ¶ permalinks and tab buttons: none of that should leak into the text or code."""
        book = B.read_book(make_epub(self.tmp / "docs.epub", ch2=SPHINX_CH))
        sec = next(s for s in book.sections if s["chapter"] == "Coding the player")
        self.assertEqual(sec["code"], [
            {"lang": "gdscript", "code": "extends CharacterBody3D\n\n@export var speed = 14", "godot": "4"},
            {"lang": "csharp", "code": "public partial class Player : CharacterBody3D { }", "godot": "4"},
            {"lang": "gdscript", "code": "func _ready():\n\tawait get_tree().process_frame", "godot": "4"}])
        self.assertTrue(sec["text"].endswith("Use `move_and_slide()` each frame."), sec["text"])
        self.assertNotIn("\u00b6", json.dumps(book.chapters(), ensure_ascii=False))
        self.assertNotIn("GDScript", sec["text"].split("```")[0])

    def test_code_markup_variants(self):
        blocks, title = B.xhtml_blocks(
            "<html><head><title>Ch 4</title></head><body>"
            '<div class="code"><p>func f():</p><p>\treturn 1</p></div>'
            '<pre class="programlisting" data-code-language="gdscript"><span class="lineno">1</span>var x := 2\n'
            '<span class="lineno">2</span>print(x)</pre>'
            "<p>Text with an icon <img src='i.png' alt=''/> and <tt>tt</tt>.</p>"
            '<div class="sourceCode"><pre class="sourceCode python">print(None)</pre></div>'
            "</body></html>")
        self.assertEqual(title, "Ch 4")
        code = [(b["code"], b["hint"]) for b in blocks if b["t"] == "code"]
        self.assertEqual(code, [("func f():\n\treturn 1", None), ("var x := 2\nprint(x)", "gdscript"),
                                ("print(None)", "python")])
        self.assertIn({"t": "p", "text": "Text with an icon [Figure] and `tt`."}, blocks)

    def test_drm_refused(self):
        for drm in ("encryption", "rights", "lcp"):
            with self.subTest(drm=drm):
                path = make_epub(self.tmp / f"{drm}.epub", drm=drm)
                with self.assertRaises(B.BookError) as cm:
                    B.read_book(path)
                self.assertEqual(str(cm.exception), B.DRM_MESSAGE)
        self.assertIn("won't remove DRM", B.DRM_MESSAGE)

    def test_utf16_and_utf32_chapters(self):
        """The EPUB spec allows UTF-16 content documents: a DRM-free UTF-16 book must read the same as the UTF-8
        one, not be mistaken for an encrypted one."""
        want = B.read_book(make_epub(self.tmp / "utf8.epub")).sections
        for enc in ("utf-16", "utf-16-be-bom", "utf-16-le-nobom", "utf-32"):
            with self.subTest(enc=enc):
                out = self.tmp / f"{enc}.epub"
                with zipfile.ZipFile(make_epub(self.tmp / "src.epub")) as zi, zipfile.ZipFile(out, "w") as zo:
                    for info in zi.infolist():
                        data = zi.read(info)
                        if info.filename.endswith(".xhtml"):
                            text = data.decode("utf-8").replace('encoding="utf-8"', f'encoding="{enc[:6]}"')
                            data = {"utf-16": lambda t: t.encode("utf-16"),
                                    "utf-16-be-bom": lambda t: b"\xfe\xff" + t.encode("utf-16-be"),
                                    "utf-16-le-nobom": lambda t: t.encode("utf-16-le"),
                                    "utf-32": lambda t: t.encode("utf-32")}[enc](text)
                        zo.writestr(info, data)
                self.assertEqual(B.read_book(out).sections, want)

    def test_missing_package_file_is_named(self):
        path = self.tmp / "noopf.epub"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr("META-INF/container.xml", CONTAINER)
        with self.assertRaises(B.BookError) as cm:
            B.read_book(path)
        self.assertIn("names OEBPS/content.opf, which is missing", str(cm.exception))
        self.assertNotIn("no META-INF/container.xml", str(cm.exception))

    def test_code_in_table_cells(self):
        """Side-by-side "Godot 3 | Godot 4" tables keep their listings whole, each tagged with its version and
        introduced by its column's heading; inline code in a cell stays in the cell."""
        g3 = 'onready var cam = $Camera\nfunc _ready():\n\tyield(get_tree(), "idle_frame")'
        g4 = "@onready var cam = $Camera3D\nfunc _ready():\n\tawait get_tree().process_frame"
        html = (f"<html><body><h2>Godot 3 vs Godot 4</h2><table><tr><th>Godot 3</th><th>Godot 4</th></tr>"
                f"<tr><td><pre>{_x(g3)}</pre></td><td><pre class='language-gdscript'>{_x(g4)}</pre></td></tr>"
                f"<tr><td><code>setget</code></td><td><code>set(value):</code></td></tr></table></body></html>")
        blocks, _ = B.xhtml_blocks(html)
        sec, = B._build_sections(blocks, "epub")
        self.assertEqual(sec["code"], [{"lang": "gdscript", "code": g3, "godot": "3"},
                                       {"lang": "gdscript", "code": g4, "godot": "4"}])
        self.assertTrue(sec["text"].startswith("Godot 3 | Godot 4\n[code 1] | [code 2]\n`setget` | `set(value):`"),
                        sec["text"])
        self.assertIn("[code 1] from the table (Godot 3):\n\n```gdscript\n" + g3, sec["text"])
        self.assertIn("[code 2] from the table (Godot 4):", sec["text"])

    def test_font_obfuscation_is_not_drm(self):
        book = B.read_book(make_epub(self.tmp / "fonts.epub", drm="fonts"))
        self.assertEqual(len(book.chapters()), 2)

    def test_formats_refused(self):
        kindle = self.tmp / "book.azw3"
        kindle.write_bytes(b"BOOKMOBI")
        with self.assertRaises(B.BookError) as cm:
            B.read_book(kindle)
        self.assertIn("won't remove DRM", str(cm.exception))
        broken = self.tmp / "broken.epub"
        broken.write_bytes(b"not a zip")
        with self.assertRaisesRegex(B.BookError, "isn't a valid EPUB"):
            B.read_book(broken)


# ====================================================================================== PDF


class PdfTest(BooksCase):
    def test_text_layer_fonts_code_and_page_numbers(self):
        pdf = self.tmp / "moving.pdf"
        pdf.write_bytes(book_pdf(BOOK_PAGES))
        rep = {}
        book = B.read_book(pdf, report=rep)
        self.assertEqual(book.kind, "pdf")
        self.assertEqual(book.chapters(), ["Chapter 2: Moving the Player", "Chapter 3: Art and Style"])
        got = [(s["chapter"], s["section"], s["page"], s["printed_page"]) for s in book.sections]
        self.assertEqual(got, [("Chapter 2: Moving the Player", None, 1, 37),
                               ("Chapter 2: Moving the Player", "Reading Input", 1, 37),
                               ("Chapter 2: Moving the Player", "Reading Input", 2, 38),
                               ("Chapter 2: Moving the Player", "Camera Direction", 3, 39),
                               ("Chapter 3: Art and Style", None, 4, 40)])
        # Courier lines are code; indentation is rebuilt from where each line starts, and the listing that runs on
        # to page 2 is kept whole, with the page it started on.
        code = book.sections[1]["code"]
        self.assertEqual(code, [{"lang": "gdscript", "code": PDF_CODE, "godot": "4"}])
        self.assertEqual(book.sections[2]["text"], "Notice that the code never reads the camera.")
        self.assertEqual(book.sections[3]["text"],
                         "Rotate the input by the `Camera3D` basis so W moves away from the camera.")
        # The running header and the page numbers are gone from the text, and that is said.
        self.assertNotIn("Godot 4 by Example", json.dumps(book.sections))
        self.assertTrue(any("running header" in w for w in book.warnings), book.warnings)
        self.assertEqual(rep["counts"]["running header/footer lines removed"], 4)

    def test_inset_listing_over_page_break(self):
        """A listing set further in than the book's usual code margin, continued on the next page: both parts are
        dedented by the same amount, so the indentation inside the listing survives."""
        pdf = self.tmp / "inset.pdf"
        pdf.write_bytes(book_pdf([
            [("F1", 11, 72, 720, "A first listing at the margin:"),
             ("F2", 10, 72, 700, "var a = 1"),
             ("F2", 10, 72, 686, "var b = 2"),
             ("F1", 11, 72, 660, "And an inset one:"),
             ("F2", 10, 90, 640, "func total():")],
            [("F2", 10, 114, 720, "return a + b"),
             ("F1", 11, 72, 690, "That returns three.")]]))
        book = B.read_book(pdf)
        codes = [c["code"] for s in book.sections for c in s["code"]]
        self.assertEqual(codes, ["var a = 1\nvar b = 2", "func total():\n    return a + b"])

    def test_vision_reader(self):
        pdf = self.tmp / "lights.pdf"
        pdf.write_bytes(book_pdf([[("F1", 14, 72, 720, "Chapter 5 Lighting")], [("F1", 14, 72, 720, "Shadows")]]))
        readings = ["# Chapter 5: Lighting\n\nUse a DirectionalLight3D for the sun.\n\n```gdscript\n"
                    "@onready var sun := $Sun\n```\n\n41",
                    "## Shadows\n\n| Setting | Value |\n|---|---|\n| shadow_enabled | true |\n\n"
                    "[Figure: Shadow cascades over a terrain]\n\n42"]
        seen = []

        def handler(body):
            img = image_bytes(body)
            seen.append(img)
            return readings[len(seen) - 1]

        with StubOpenAI(handler) as srv:
            book = B.read_book(pdf, reader=Teacher(base_url=srv.url, model="qwen2.5vl", retries=0))
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(img[:8] == b"\x89PNG\r\n\x1a\n" for img in seen))
        self.assertEqual([(s["chapter"], s["section"], s["page"], s["printed_page"]) for s in book.sections],
                         [("Chapter 5: Lighting", None, 1, 41), ("Chapter 5: Lighting", "Shadows", 2, 42)])
        self.assertEqual(book.sections[0]["code"], [{"lang": "gdscript", "code": "@onready var sun := $Sun",
                                                     "godot": "4"}])
        self.assertIn("Setting | Value\nshadow_enabled | true", book.sections[1]["text"])
        self.assertIn("[Figure: Shadow cascades over a terrain]", book.sections[1]["text"])

    def test_protected_pdfs(self):
        locked = self.tmp / "no-copy.pdf"
        locked.write_bytes(encrypted_pdf("Secret torque is 25 Nm", -20))       # copying text not allowed
        with self.assertRaises(B.BookError) as cm:
            B.read_book(locked)
        self.assertEqual(str(cm.exception), B.PDF_NO_COPY_MESSAGE)
        allowed = self.tmp / "owner-only.pdf"
        allowed.write_bytes(encrypted_pdf("The torque is 25 Nm", -4))          # encrypted, but copying allowed
        book = B.read_book(allowed)
        self.assertIn("The torque is 25 Nm", book.sections[0]["text"])

    def test_scanned_pdf_needs_a_reader(self):
        pdf = self.tmp / "scanned.pdf"
        pdf.write_bytes(book_pdf([[]]))
        with self.assertRaisesRegex(B.BookError, "no text layer"):
            B.read_book(pdf)

    def test_short_pages_keep_their_text(self):
        """A chapter-end page (the running header and one line) and a blank page (the header only): the header is
        taken out of every page and the one line is kept."""
        pages = [[HEADER, ("F1", 11, 72, 700, f"Body text line number {i} on this page here."),
                  ("F1", 11, 72, 680, "Another line of body text that is ordinary."),
                  ("F1", 9, 300, 40, str(10 + i))] for i in range(5)]
        pages.append([HEADER, ("F1", 11, 72, 700, "The end of the chapter."), ("F1", 9, 300, 40, "15")])
        pages.append([HEADER])
        pdf = self.tmp / "short.pdf"
        pdf.write_bytes(book_pdf(pages))
        rep = {}
        book = B.read_book(pdf, report=rep)
        self.assertNotIn("Godot 4 by Example", json.dumps(book.sections))
        self.assertEqual(rep["counts"]["running header/footer lines removed"], 7)
        self.assertEqual((book.sections[-1]["text"], book.sections[-1]["printed_page"]),
                         ("The end of the chapter.", 15))

    def test_three_page_running_header(self):
        """A 3-page PDF with the same running header on every page: the header is taken out (it used to be kept,
        as a section of its own before the first chapter and as stray text splitting the sections on pages 2 and 3).
        Two pages aren't enough to tell a header from text, so a 2-page PDF keeps it."""
        pages = [[HEADER, ("F1", 22, 72, 720, "Chapter 1: Getting Started"),
                  ("F1", 11, 72, 690, "Godot 4 uses typed GDScript."), ("F1", 9, 300, 40, "11")],
                 [HEADER, ("F1", 15, 72, 720, "Signals"),
                  ("F1", 11, 72, 690, "Signals are objects in Godot 4."), ("F1", 9, 300, 40, "12")],
                 [HEADER, ("F1", 22, 72, 720, "Chapter 2: Physics"),
                  ("F1", 11, 72, 690, "Use CharacterBody3D for players."), ("F1", 9, 300, 40, "13")]]
        pdf = self.tmp / "three.pdf"
        pdf.write_bytes(book_pdf(pages))
        rep = {}
        book = B.read_book(pdf, report=rep)
        self.assertNotIn("Godot 4 by Example", json.dumps(book.sections))
        self.assertEqual(rep["counts"]["running header/footer lines removed"], 3)
        self.assertEqual([(s["chapter"], s["section"], s["page"], s["printed_page"], s["text"]) for s in book.sections],
                         [("Chapter 1: Getting Started", None, 1, 11, "Godot 4 uses typed GDScript."),
                          ("Chapter 1: Getting Started", "Signals", 2, 12, "Signals are objects in Godot 4."),
                          ("Chapter 2: Physics", None, 3, 13, "Use CharacterBody3D for players.")])
        two = self.tmp / "two.pdf"
        two.write_bytes(book_pdf(pages[:2]))
        rep = {}
        book = B.read_book(two, report=rep)
        self.assertIn("Godot 4 by Example", json.dumps(book.sections))
        self.assertNotIn("running header/footer lines removed", rep["counts"])
        self.assertFalse(any("running header" in w for w in book.warnings), book.warnings)

    def test_repeated_numbered_headings_are_not_running_headers(self):
        """Body-size numbered headings set apart at the top of every page that differ only in their numbers ("1.4
        Exercises", "2.4 Exercises", "3.4 Exercises") are sections, not a running header; the real header on the same
        pages still goes."""
        pages = [[HEADER, ("F1", 11, 72, 720, f"{i}.4 Exercises"),
                  ("F1", 11, 72, 690, f"Try the challenges for chapter {i} before you read on."),
                  ("F1", 9, 300, 40, str(20 + i))] for i in (1, 2, 3)]
        pdf = self.tmp / "exercises.pdf"
        pdf.write_bytes(book_pdf(pages))
        rep = {}
        book = B.read_book(pdf, report=rep)
        self.assertEqual([(s["chapter"], s["text"]) for s in book.sections],      # no bigger heading: chapters
                         [(f"{i}.4 Exercises", f"Try the challenges for chapter {i} before you read on.")
                          for i in (1, 2, 3)])
        self.assertNotIn("Godot 4 by Example", json.dumps(book.sections))
        self.assertEqual(rep["counts"]["running header/footer lines removed"], 3)

    def test_code_at_page_edges_is_not_a_footer(self):
        """A listing ending in "}" at the bottom of page after page, the same class declaration at the top of each,
        and a caption sentence repeated with only its numbers changed: none of them is a running header or footer."""
        names = ["Player", "Enemy", "Camera", "Hud", "Door", "Coin"]
        pages = []
        for i, n in enumerate(names):
            pages.append([("F1", 11, 72, 720, f"Listing {i + 1} shows the {n.lower()} script for step {i + 1} of "
                                              f"this chapter."),
                          ("F2", 10, 72, 700, "public partial class Player : CharacterBody3D"),
                          ("F2", 10, 72, 686, "{"),
                          ("F2", 10, 96, 672, f"public void Tick{n}() => GD.Print(\"{n}\");"),
                          ("F2", 10, 72, 658, "}"),
                          ("F1", 9, 300, 40, str(20 + i))])
        pdf = self.tmp / "cs.pdf"
        pdf.write_bytes(book_pdf(pages))
        book = B.read_book(pdf)
        codes = [c["code"] for c in book.code_samples()]
        self.assertEqual(codes, [f"public partial class Player : CharacterBody3D\n{{\n    public void Tick{n}() => "
                                 f"GD.Print(\"{n}\");\n}}" for n in names])          # six whole listings, not merged
        self.assertFalse(any("running header" in w for w in book.warnings), book.warnings)
        self.assertTrue(all(s["text"].startswith("Listing ") for s in book.sections))
        self.assertEqual({c["lang"] for c in book.code_samples()}, {"csharp"})

    def test_cut_off_reading_uses_the_text_layer(self):
        """When the reader's transcription of a page looks cut off, that page is structured from its text layer
        (running header out, headings and code with indentation in), so the listing it starts is kept whole; a
        figure only the reader described is kept too."""
        pdf = self.tmp / "b.pdf"
        pdf.write_bytes(book_pdf(BOOK_PAGES))
        readings = ["# Chapter 2: Moving the Player\n\n[Figure: The player in the editor]\n\nIn Godot 4 the player",
                    "```gdscript\n    velocity = Vector3(dir.x, 0, dir.y) * SPEED\n    move_and_slide()\n```\n\n"
                    "Notice that the code never reads the camera.\n\n38",
                    "## Camera Direction\n\nRotate the input by the `Camera3D` basis so W moves away from the "
                    "camera.\n\n39",
                    "# Chapter 3: Art and Style\n\nPick a limited palette and keep outlines dark.\n\n40"]
        seen = []

        def handler(body):
            seen.append(1)
            return readings[len(seen) - 1]

        rep = {}
        with StubOpenAI(handler) as srv:
            book = B.read_book(pdf, reader=Teacher(base_url=srv.url, model="vl", retries=0), report=rep)
        # Page 1, and page 4, a short page whose reading leaves out a fifth of its words (header and page number).
        self.assertEqual(rep["counts"]["cut-off readings replaced by the page's text layer"], 2)
        self.assertTrue(any(n.startswith("b.pdf p.1:") and "cut off" in n for n in rep["notes"]), rep["notes"])
        self.assertEqual([c["code"] for c in book.code_samples()], [PDF_CODE])
        self.assertNotIn("Godot 4 by Example", json.dumps(book.sections))
        self.assertEqual([(s["chapter"], s["section"], s["printed_page"]) for s in book.sections[:2]],
                         [("Chapter 2: Moving the Player", None, 37), ("Chapter 2: Moving the Player",
                                                                        "Reading Input", 37)])
        self.assertIn("[Figure: The player in the editor]", book.sections[1]["text"])


class PageBreakTest(unittest.TestCase):
    """Which code at the top of a page continues the listing that ended the page before."""

    def sections(self, *pages: str) -> list[dict]:
        blocks = []
        for no, md in enumerate(pages, 1):
            blocks.append({"t": "page", "page": no, "printed": None, "file": f"p{no}.png"})
            blocks.extend(B.blocks_from_markdown(md)[0])
        return B._build_sections(blocks, "scans")

    def codes(self, *pages: str) -> list[tuple]:
        return [(c["lang"], c["code"]) for s in self.sections(*pages) for c in s["code"]]

    def test_different_languages_stay_apart(self):
        gd = "```gdscript\nfunc _ready():\n    $Button.pressed.connect(_on_pressed)\n```"
        cs = "```csharp\npublic override void _Ready()\n{\n    GetNode<Button>(\"Button\").Pressed += OnPressed;\n}\n```"
        got = self.codes("# Signals\n\n" + gd, cs + "\n\nThat is all.")
        self.assertEqual([lang for lang, _ in got], ["gdscript", "csharp"])
        # Unlabelled, but each clearly its own language: still apart.
        got = self.codes(gd.replace("gdscript", ""), cs.replace("csharp", ""))
        self.assertEqual([lang for lang, _ in got], ["gdscript", "csharp"])

    def test_a_new_script_starts_a_new_listing(self):
        got = self.codes("```gdscript\nextends Node\n\nvar a = 1\n```", "```gdscript\nextends Sprite2D\n```")
        self.assertEqual([code for _, code in got], ["extends Node\n\nvar a = 1", "extends Sprite2D"])

    def test_continuations_are_joined(self):
        got = self.codes("```gdscript\nfunc f():\n\tvar x = 1\n```", "```\n\treturn x\n```")
        self.assertEqual(got, [("gdscript", "func f():\n\tvar x = 1\n\treturn x")])
        shader = "```glsl\nshader_type spatial;\n\nvoid fragment() {\n```"
        got = self.codes(shader, "```glsl\n\tALBEDO = vec3(1.0);\n}\n```")
        self.assertEqual(got, [("gdshader", "shader_type spatial;\n\nvoid fragment() {\n\tALBEDO = vec3(1.0);\n}")])
        got = self.codes("```csharp\npublic partial class P : Node\n{\n```", "```csharp\n}\n```")
        self.assertEqual(got, [("csharp", "public partial class P : Node\n{\n}")])


# ====================================================================================== photos and scans

SCAN_READINGS = {
    "page1.png": "Page: 41\n# Chapter 3: Cameras\n\nIn Godot 4 a Camera3D looks down its own -Z axis.\n\n"
                 "```gdscript\nfunc _unhandled_input(event):\n\tif event is InputEventMouseMotion:\n```",
    "page2.png": "Page: 42\n```gdscript\n\t\trotate_y(-event.relative.x * 0.01)\n```\n\n## Mouse look\n\n"
                 "Clamp the pitch so the camera never flips over.\n\n[Figure: Pitch and yaw axes on a camera rig]",
    "page10.png": "Page: 43\n## WASD\n\n| Key | Direction |\n|---|---|\n| W | -Z (forward) |\n\n"
                  "Strafing uses the camera basis [unreadable] too.",
}


class ScansTest(BooksCase):
    def make_scans(self) -> tuple[Path, dict]:
        from periscope import strands
        d = self.tmp / "Godot Book ch3"
        d.mkdir()
        files = {}
        for width, name in ((3, "page10.png"), (2, "page2.png"), (1, "page1.png")):
            data = strands.png_bytes(np.full((2, width, 3), width * 40, np.uint8))
            (d / name).write_bytes(data)
            files[data] = name
        (d / "notes.txt").write_text("my notes")
        (d / ".DS_Store").write_bytes(b"\x00")
        return d, files

    def test_natural_order_data_urls_and_structure(self):
        folder, files = self.make_scans()
        order = []

        def handler(body):
            img = image_bytes(body)
            self.assertIn("fenced block with its language", StubOpenAI.last_user(body))
            order.append(files[img])                 # the exact bytes of one of the files
            return SCAN_READINGS[files[img]]

        with StubOpenAI(handler) as srv:
            book = B.read_book(folder, reader=Teacher(base_url=srv.url, model="qwen2.5vl", retries=0))
        self.assertEqual(order, ["page1.png", "page2.png", "page10.png"])
        self.assertEqual((book.title, book.kind), ("Godot Book ch3", "scans"))
        got = [(s["chapter"], s["section"], s["page"], s["printed_page"], s["file"]) for s in book.sections]
        self.assertEqual(got, [("Chapter 3: Cameras", None, 1, 41, "page1.png"),
                               ("Chapter 3: Cameras", "Mouse look", 2, 42, "page2.png"),
                               ("Chapter 3: Cameras", "WASD", 3, 43, "page10.png")])
        # The listing split over pages 1 and 2 is one code block.
        self.assertEqual(book.sections[0]["code"][0]["code"],
                         "func _unhandled_input(event):\n\tif event is InputEventMouseMotion:\n"
                         "\t\trotate_y(-event.relative.x * 0.01)")
        self.assertIn("[Figure: Pitch and yaw axes on a camera rig]", book.sections[1]["text"])
        self.assertIn("Key | Direction\nW | -Z (forward)", book.sections[2]["text"])
        self.assertTrue(any("notes.txt" in w for w in book.warnings), book.warnings)
        self.assertTrue(any("unreadable" in w and "page10.png" in w for w in book.warnings), book.warnings)

    def test_other_formats_refused(self):
        d = self.tmp / "photos"
        d.mkdir()
        (d / "p1.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
        (d / "p2.heic").write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 8)
        with self.assertRaises(B.BookError) as cm:
            B.read_book(d, reader=Teacher(base_url="http://127.0.0.1:9/v1"))
        self.assertIn("p2.heic", str(cm.exception))
        self.assertIn("JPEG or PNG", str(cm.exception))
        (d / "p2.heic").unlink()
        (d / "p3.jpg").write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 8)     # a HEIC photo named .jpg
        with self.assertRaisesRegex(B.BookError, r"p3\.jpg \(really HEIC\)"):
            B.read_book(d, reader=Teacher(base_url="http://127.0.0.1:9/v1"))
        with self.assertRaisesRegex(B.BookError, "JPEG or PNG"):
            heic = self.tmp / "one.heic"
            heic.write_bytes(b"\x00\x00\x00\x18ftypheic")
            B.read_book(heic)

    def test_needs_a_reader(self):
        folder, _ = self.make_scans()
        with self.assertRaisesRegex(B.BookError, "needs a vision reader"):
            B.read_book(folder)

    def test_folders_keep_their_order(self):
        """ch1/ then ch2/: every page of ch1 (natural-sorted), then every page of ch2, not page1 of each first."""
        from periscope import strands
        png = strands.png_bytes(np.zeros((2, 2, 3), np.uint8))
        for ch in ("ch2", "ch1"):
            (self.tmp / ch).mkdir()
            for i in (10, 2, 1):
                (self.tmp / ch / f"page{i}.png").write_bytes(png)
        files, warns = B.scan_files([self.tmp / "ch1", self.tmp / "ch2"])
        self.assertEqual([f"{f.parent.name}/{f.name}" for f in files],
                         ["ch1/page1.png", "ch1/page2.png", "ch1/page10.png",
                          "ch2/page1.png", "ch2/page2.png", "ch2/page10.png"])
        self.assertEqual(warns, [])
        # Loose files from two folders: grouped by folder, in the order the folders first appear; repeats read once.
        loose = [self.tmp / "ch2" / "page10.png", self.tmp / "ch1" / "page2.png", self.tmp / "ch2" / "page1.png",
                 self.tmp / "ch1" / "page2.png"]
        files, warns = B.scan_files(loose)
        self.assertEqual([f"{f.parent.name}/{f.name}" for f in files],
                         ["ch2/page1.png", "ch2/page10.png", "ch1/page2.png"])
        self.assertTrue(any("more than once" in w and "page2.png" in w for w in warns), warns)

    def test_hosted_reader_refused_unless_allowed(self):
        folder, files = self.make_scans()
        with self.assertRaises(B.BookError) as cm:
            B.read_book(folder, reader=Teacher(base_url="https://reader.example.com/v1", model="big-vision"))
        self.assertIn("reader.example.com", str(cm.exception))
        self.assertIn("allow_hosted=True", str(cm.exception))
        with StubOpenAI(lambda body: SCAN_READINGS[files[image_bytes(body)]]) as srv:
            hosted = Teacher(base_url=srv.url, model="gpt-5", retries=0)     # a local proxy to a hosted model
            with self.assertRaisesRegex(B.BookError, "gpt-5"):
                B.read_book(folder, reader=hosted)
            self.assertEqual(srv.requests, [])                                 # nothing was sent
            book = B.read_book(folder, reader=hosted, allow_hosted=True)
        self.assertEqual(len(book.sections), 3)
        self.assertTrue(any("allow_hosted=True" in w for w in book.warnings), book.warnings)

    def test_failed_pages_are_named(self):
        folder, files = self.make_scans()

        def handler(body):
            name = files[image_bytes(body)]
            return (400, {"error": {"message": "image too large"}}) if name == "page2.png" else SCAN_READINGS[name]

        with StubOpenAI(handler) as srv, self.assertLogs("periscope.packs", "WARNING"):
            book = B.read_book(folder, reader=Teacher(base_url=srv.url, model="vl", retries=0))
        self.assertEqual([s["file"] for s in book.sections], ["page1.png", "page10.png"])
        self.assertTrue(any("page2.png (page 2) couldn't be read" in w for w in book.warnings), book.warnings)

        with StubOpenAI(lambda body: (400, {"error": {"message": "no vision"}})) as srv:
            with self.assertRaises(TeacherError), self.assertLogs("periscope.packs", "WARNING"):
                B.read_book(folder, reader=Teacher(base_url=srv.url, model="vl", retries=0))


# ====================================================================================== importing into a pack


class ImportTest(BooksCase):
    def test_import_epub_into_pack(self):
        epub = make_epub(self.tmp / "godot.epub")
        pack = self.store.create("Godot 4")
        n_sections = len(B.read_book(epub).sections)
        with StubOpenAI(teacher_reply) as srv:
            teacher = Teacher(base_url=srv.url, model="local-teacher", retries=0)
            rep = {}
            summary = B.import_book(pack, [epub], reader=teacher, report=rep)
            pack = self.store.get(pack.slug)
            self.assertEqual(summary["sections"], n_sections)
            self.assertEqual(summary["sections_done"], n_sections)
            self.assertEqual(summary["sections_pending"], 0)
            self.assertEqual(summary["books"][0]["godot"], {"3": 1, "4": 3, "unknown": 1})

            # The licence marks.
            self.assertEqual(pack.meta["license"], "personal-copy")
            self.assertTrue(pack.meta["contains_personal_copies"])
            self.assertEqual([(c["title"], c["kind"]) for c in pack.meta["personal_copies"]],
                             [("Godot 4 by Example", "epub")])
            self.assertTrue(B.holds_personal_copies(pack))

            # The book as a source: one record per section.
            (doc, records), = pack.sources().items()
            self.assertEqual(summary["books"][0]["doc"], doc)
            self.assertEqual(len(records), n_sections)
            old = next(r for r in records if r["section"] == "The old way")
            self.assertEqual((old["chapter"], old["printed_page"], old["facts"]),
                             ("Chapter 1: Moving in 3D", 12, "proposed"))
            self.assertEqual(old["code"][0]["godot"], "3")

            # Code samples: one per code block, unchecked.
            samples = read_jsonl(pack.path / "samples.jsonl")
            self.assertEqual(len(samples), 5)
            self.assertEqual(summary["samples_added"], 5)
            g3 = next(s for s in samples if s["godot"] == "3")
            self.assertEqual({k: g3[k] for k in ("book", "chapter", "section", "lang", "code", "status")},
                             {"book": "Godot 4 by Example", "chapter": "Chapter 1: Moving in 3D",
                              "section": "The old way", "lang": "gdscript", "code": G3_CODE, "status": "unchecked"})
            self.assertTrue(all(set(s) >= {"id", "book", "chapter", "section", "page", "lang", "code", "godot",
                                           "status"} for s in samples))

            # Proposed facts, each with its book source; the Godot 3 section's facts are tagged.
            facts = pack.facts(status="proposed")
            self.assertEqual(len(facts), summary["facts_added"])
            self.assertGreaterEqual(len(facts), 4)
            for f in facts:
                self.assertEqual((f["source"]["kind"], f["source"]["ref"]), ("book", "Godot 4 by Example"))
                self.assertIn(f["source"]["chapter"], ("Chapter 1: Moving in 3D", "Shaders and Style"))
                self.assertIn("book", f["tags"])
            old_fact = next(f for f in facts if f["source"]["section"] == "The old way")
            self.assertEqual(old_fact["source"]["page"], 12)
            self.assertIn("godot-3", old_fact["tags"])
            self.assertEqual(old_fact["source"]["span"], "Godot 3 code looked like this:")

            # Importing the same book again adds nothing new, and asks the teacher nothing.
            calls = len(srv.requests)
            again = B.import_book(pack, epub, reader=teacher)
            self.assertEqual(len(srv.requests), calls)
            pack = self.store.get(pack.slug)
            self.assertEqual((again["samples_added"], again["facts_added"]), (0, 0))
            self.assertEqual(len(pack.meta["personal_copies"]), 1)
            self.assertEqual(len(read_jsonl(pack.path / "samples.jsonl")), 5)

    def test_max_sections_then_carry_on(self):
        epub = make_epub(self.tmp / "godot.epub")
        pack = self.store.create("Godot 4")
        with StubOpenAI(teacher_reply) as srv:
            teacher = Teacher(base_url=srv.url, model="local-teacher", retries=0)
            summary = B.import_book(pack, epub, teacher=teacher, max_sections=2)
            total = summary["sections"]
            self.assertEqual(summary["sections_done"], 2)
            self.assertEqual(summary["sections_pending"], total - 2)
            self.assertTrue(any("max_sections=2" in w and "propose_book_facts" in w for w in summary["warnings"]))
            doc = summary["books"][0]["doc"]
            more = B.propose_book_facts(pack, doc, teacher)
            self.assertEqual((more["sections_done"], more["sections_pending"]), (total - 2, 0))
            self.assertTrue(all(r["facts"] == "proposed" for r in pack.sources()[doc]))

    def test_unreachable_teacher_keeps_progress(self):
        """A teacher that never answers: the book is stored all the same, three sections are tried and marked
        failed, the rest stay pending, and the summary says why instead of raising."""
        epub = make_epub(self.tmp / "godot.epub")
        pack = self.store.create("Godot 4")
        with StubOpenAI(lambda body: (400, {"error": {"message": "model not loaded"}})) as srv:
            with self.assertLogs("periscope.packs", "WARNING") as logs:
                summary = B.import_book(pack, epub, teacher=Teacher(base_url=srv.url, model="t", retries=0))
            calls = len(srv.requests)
        self.assertTrue(any("model not loaded" in m for m in logs.output))
        self.assertIn("model not loaded", summary["teacher_error"])
        self.assertTrue(any("stopped answering" in w and "propose_book_facts" in w for w in summary["warnings"]))
        pack = self.store.get(pack.slug)
        (doc, records), = pack.sources().items()
        self.assertEqual([r["facts"] for r in records], ["failed"] * 3 + ["pending"] * (len(records) - 3))
        self.assertEqual(calls, 3)                                               # one try per section, then it stops
        self.assertEqual((summary["sections_failed"], summary["sections_pending"]), (3, len(records)))
        self.assertEqual(len(read_jsonl(pack.path / "samples.jsonl")), 5)       # sources and samples are kept
        with StubOpenAI(teacher_reply) as srv:
            res = B.propose_book_facts(pack, doc, Teacher(base_url=srv.url, model="t", retries=0))
        self.assertEqual(res["sections_pending"], 0)
        self.assertEqual(res["sections_done"], len(records))

    def test_teacher_dying_partway(self):
        """The teacher answers the first piece of a long section, then goes away: the long section keeps that
        piece's facts but is marked partial (tried again later), three more sections fail, and proposing stops
        there rather than calling a dead teacher for every remaining section."""
        long = "<h2>Long one</h2>" + "".join(
            f"<p>Paragraph {j} explains that CharacterBody3D moves with move_and_slide in Godot four.</p>"
            for j in range(150))
        short = "".join(f"<h2>Section {i}</h2><p>Section {i} says the forward direction of a Node3D is negative Z "
                        f"in Godot four.</p>" for i in range(10))
        epub = self.tmp / "long.epub"
        opf = ('<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
               '<dc:title>Long Book</dc:title></metadata><manifest>'
               '<item id="a" href="a.xhtml" media-type="application/xhtml+xml"/></manifest>'
               '<spine><itemref idref="a"/></spine></package>')
        with zipfile.ZipFile(epub, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr("META-INF/container.xml", CONTAINER)
            z.writestr("OEBPS/content.opf", opf)
            z.writestr("OEBPS/a.xhtml", f"<html><body><h1>Chapter 1: Moving</h1>{long}{short}</body></html>")
        pack = self.store.create("Godot 4")
        n = {"calls": 0}

        def dying(body):
            n["calls"] += 1
            return teacher_reply(body) if n["calls"] <= 2 else (503, {"error": {"message": "teacher went away"}})

        from periscope.packs.extract import chunk_text
        with StubOpenAI(dying) as srv, self.assertLogs("periscope.packs", "WARNING"):
            summary = B.import_book(pack, epub, teacher=Teacher(base_url=srv.url, model="t", retries=0))
        pack = self.store.get(pack.slug)
        (doc, records), = pack.sources().items()
        pieces = len(chunk_text(records[0]["text"]))
        self.assertGreaterEqual(pieces, 3)
        self.assertEqual((records[0]["section"], records[0]["facts"], records[0]["pieces_failed"]),
                         ("Long one", "partial", pieces - 1))
        self.assertEqual(records[0]["facts_count"], 1)
        self.assertEqual([r["facts"] for r in records[1:]], ["failed"] * 3 + ["pending"] * (len(records) - 4))
        self.assertEqual(n["calls"], 2 + (pieces - 1) + 3)          # not one call per remaining section
        self.assertIn("teacher went away", summary["teacher_error"])
        self.assertEqual((summary["sections_done"], summary["sections_failed"], summary["facts_added"]), (0, 4, 1))
        self.assertEqual(len(pack.facts(status="proposed")), 1)
        # Carrying on reads the partial section again; its first fact isn't added twice.
        with StubOpenAI(teacher_reply) as srv:
            res = B.propose_book_facts(pack, doc, Teacher(base_url=srv.url, model="t", retries=0))
        self.assertEqual((res["sections_pending"], res["sections_done"]), (0, len(records)))
        pack = self.store.get(pack.slug)
        self.assertTrue(all(r["facts"] == "proposed" and "pieces_failed" not in r for r in pack.sources()[doc]))
        statements = [f["statement"] for f in pack.facts(status="proposed")]
        self.assertEqual(len(statements), len(set(statements)))

    def test_propose_book_facts_gives_up_and_saves(self):
        pack = self.store.create("Godot 4")
        doc = B.import_book(pack, make_epub(self.tmp / "godot.epub"))["books"][0]["doc"]   # no teacher: all pending
        n = {"calls": 0}

        def dying(body):                 # sections 1 and 2 each take an extraction and a verification call
            n["calls"] += 1
            return teacher_reply(body) if n["calls"] <= 4 else (503, {"error": {"message": "gone"}})

        with StubOpenAI(dying) as srv, self.assertLogs("periscope.packs", "WARNING"):
            with self.assertRaisesRegex(TeacherError, "gone"):
                B.propose_book_facts(pack, doc, Teacher(base_url=srv.url, model="t", retries=0))
        records = self.store.get(pack.slug).sources()[doc]
        self.assertEqual([r["facts"] for r in records], ["proposed"] * 2 + ["failed"] * 3 + ["pending"])
        self.assertEqual(n["calls"], 4 + 3)
        self.assertEqual(len(self.store.get(pack.slug).facts(status="proposed")), 2)    # saved before raising

    def test_every_book_is_stored_before_facts_are_proposed(self):
        """Two books and a teacher that's down: both are stored and marked, the summary covers both, and the
        second book's sections are all pending (it wasn't tried once the teacher was found unreachable)."""
        epub = make_epub(self.tmp / "one.epub")
        pdf = self.tmp / "two.pdf"
        pdf.write_bytes(book_pdf(BOOK_PAGES))
        pack = self.store.create("Godot 4")
        with StubOpenAI(lambda body: (400, {"error": {"message": "model not loaded"}})) as srv:
            with self.assertLogs("periscope.packs", "WARNING"):
                summary = B.import_book(pack, [epub, pdf], teacher=Teacher(base_url=srv.url, model="t", retries=0))
            self.assertEqual(len(srv.requests), 3)
        pack = self.store.get(pack.slug)
        self.assertEqual([b["kind"] for b in summary["books"]], ["epub", "pdf"])
        self.assertEqual(len(pack.sources()), 2)
        self.assertEqual([c["kind"] for c in pack.meta["personal_copies"]], ["epub", "pdf"])
        pdf_doc = summary["books"][1]["doc"]
        self.assertTrue(all(r["facts"] == "pending" for r in pack.sources()[pdf_doc]))
        self.assertEqual(summary["books"][1]["sections_pending"], summary["books"][1]["sections"])
        self.assertIn("model not loaded", summary["teacher_error"])
        self.assertEqual(len(read_jsonl(pack.path / "samples.jsonl")), 6)        # 5 from the EPUB, 1 from the PDF

    def test_books_with_the_same_file_name(self):
        """~/A/book.epub and ~/B/book.epub are different books: two sources, both listed as personal copies. The
        same book found again (re-imported, or moved and renamed) is the source stored before."""
        (self.tmp / "a").mkdir()
        (self.tmp / "b").mkdir()
        first = make_epub(self.tmp / "a" / "book.epub")
        other = self.tmp / "b" / "book.epub"
        with zipfile.ZipFile(first) as zi, zipfile.ZipFile(other, "w") as zo:
            for info in zi.infolist():
                data = zi.read(info)
                if info.filename.endswith("content.opf"):
                    data = data.replace(b"Godot 4 by Example", b"A Different Book")
                if info.filename.endswith("ch1.xhtml"):
                    data = data.replace(b"Moving in 3D", b"Totally different chapter")
                zo.writestr(info, data)
        pack = self.store.create("Godot 4")
        summary = B.import_book(pack, [first, other])
        docs = [b["doc"] for b in summary["books"]]
        self.assertEqual(len(set(docs)), 2)
        pack = self.store.get(pack.slug)
        self.assertEqual({d: recs[0]["book"] for d, recs in pack.sources().items()},
                         {docs[0]: "Godot 4 by Example", docs[1]: "A Different Book"})
        self.assertEqual([(c["title"], c["doc"]) for c in pack.meta["personal_copies"]],
                         [("Godot 4 by Example", docs[0]), ("A Different Book", docs[1])])
        moved = self.tmp / "renamed.epub"
        moved.write_bytes(first.read_bytes())
        again = B.import_book(pack, moved)
        self.assertEqual(again["books"][0]["doc"], docs[0])
        self.assertEqual(len(self.store.get(pack.slug).sources()), 2)
        # Two photo folders with the same name are two books too.
        from periscope import strands
        for parent in ("x", "y"):
            d = self.tmp / parent / "ch3"
            d.mkdir(parents=True)
            (d / "p1.png").write_bytes(strands.png_bytes(np.full((2, 2, 3), 7, np.uint8)))
        scans = [B._source_name(B.Book(title="ch3", author=None, kind="scans"), self.tmp / p / "ch3") for p in "xy"]
        self.assertNotEqual(scans[0], scans[1])

    def test_no_teacher_stores_sections_only(self):
        pack = self.store.create("Godot 4")
        summary = B.import_book(pack, make_epub(self.tmp / "godot.epub"))
        pack = self.store.get(pack.slug)
        self.assertEqual(summary["facts_proposed"], 0)
        self.assertTrue(any("no facts were proposed" in w for w in summary["warnings"]))
        self.assertEqual(len(pack.sources()), 1)
        self.assertEqual(pack.meta["license"], "personal-copy")

    def test_pack_teacher_is_the_default_reader_only_when_local(self):
        epub = make_epub(self.tmp / "godot.epub")
        hosted = self.store.create("Hosted teacher")
        hosted.set_meta(teacher={"base_url": "https://api.example.com/v1", "model": "big"})
        summary = B.import_book(hosted, epub)
        self.assertEqual(summary["facts_proposed"], 0)
        self.assertTrue(any("api.example.com" in w and "isn't local" in w for w in summary["warnings"]))
        with StubOpenAI(teacher_reply) as srv:
            local = self.store.create("Local teacher")
            local.set_meta(teacher={"base_url": srv.url, "model": "spark"})
            summary = B.import_book(local, epub)
        self.assertGreater(summary["facts_proposed"], 0)

    def test_scans_and_pdf_together(self):
        pack = self.store.create("Godot 4")
        scans = ScansTest.make_scans(self)
        folder, files = scans
        pdf = self.tmp / "moving.pdf"
        pdf.write_bytes(book_pdf(BOOK_PAGES))

        def handler(body):
            img = image_bytes(body)
            return SCAN_READINGS[files[img]] if img is not None else teacher_reply(body)

        with StubOpenAI(handler) as srv:
            t = Teacher(base_url=srv.url, model="local-vl", retries=0)
            summary = B.import_book(pack, [pdf, folder], reader=t, use_vision=False)
        pack = self.store.get(pack.slug)
        self.assertEqual([b["kind"] for b in summary["books"]], ["pdf", "scans"])
        self.assertEqual([c["kind"] for c in pack.meta["personal_copies"]], ["pdf", "scans"])
        facts = pack.facts(status="proposed")
        pages = {(f["source"]["ref"], f["source"]["page"]) for f in facts}
        self.assertIn(("Godot Book ch3", 41), pages)
        self.assertIn(("moving", 37), pages)
        self.assertIn("godot-4", next(f for f in facts if f["source"]["section"] == "Reading Input")["tags"])

    def test_other_licence_kept(self):
        pack = self.store.create("Shared notes", license="CC-BY-4.0")
        B.import_book(pack, make_epub(self.tmp / "godot.epub"))
        pack = self.store.get(pack.slug)
        self.assertEqual(pack.meta["license"], "CC-BY-4.0")
        self.assertTrue(pack.meta["contains_personal_copies"])
        with self.assertRaises(PermissionError):
            self.store.export(pack.slug, self.tmp / "out")

    def test_export_refused_unless_forced(self):
        pack = self.store.create("Godot 4")
        B.import_book(pack, make_epub(self.tmp / "godot.epub"))
        with self.assertRaises(PermissionError) as cm:
            self.store.export(pack.slug, self.tmp / "out")
        self.assertIn("force=True", str(cm.exception))
        self.assertFalse((self.tmp / "out").exists() and any((self.tmp / "out").iterdir()))
        path = self.store.export(pack.slug, self.tmp / "out", force=True)
        with zipfile.ZipFile(path) as z:
            self.assertIn("samples.jsonl", z.namelist())
            self.assertEqual(json.loads(z.read("pack.json"))["license"], "personal-copy")
        plain = self.store.create("My own notes")
        self.assertTrue(Path(self.store.export(plain.slug, self.tmp / "out")).is_file())

    def test_either_licence_spelling_is_honoured(self):
        """pack.json can carry both `license` (written by PackStore.create) and `licence`: each is checked."""
        from periscope.packs.pack import holds_personal_copies as shared_rule
        for fields in ({"licence": "personal-copy"}, {"license": "CC-BY-4.0", "licence": "Personal-Copy "},
                       {"license": "personal-copy", "licence": "CC0"}, {"contains_personal_copies": True}):
            with self.subTest(fields=fields):
                p = self.store.create("Mixed")
                p.set_meta(**fields)
                self.assertTrue(B.holds_personal_copies(p))
                self.assertTrue(B.holds_personal_copies(p.meta))
                self.assertTrue(shared_rule(p.meta))
                with self.assertRaises(PermissionError):
                    self.store.export(p.slug, self.tmp / "out")
                self.assertTrue(Path(self.store.export(p.slug, self.tmp / "out", force=True)).is_file())
        self.assertFalse(B.holds_personal_copies({"license": "private", "licence": "CC0"}))
        self.assertFalse(B.holds_personal_copies(None))

    def test_refusals_leave_the_pack_untouched(self):
        epub = make_epub(self.tmp / "godot.epub")
        drm = make_epub(self.tmp / "drm.epub", drm="encryption")
        pack = self.store.create("Godot 4")
        version = pack.version
        with self.assertRaises(B.BookError) as cm:
            B.import_book(pack, epub, teacher=Teacher(base_url="https://api.example.com/v1", model="big"))
        self.assertIn("api.example.com", str(cm.exception))
        self.assertIn("book pages", str(cm.exception))
        with self.assertRaisesRegex(B.BookError, "DRM-protected"):
            B.import_book(pack, [epub, drm])
        pack = self.store.get(pack.slug)
        self.assertEqual((pack.version, pack.meta["license"], pack.sources()), (version, "private", {}))
        self.assertFalse((pack.path / "samples.jsonl").exists())


class DefaultReaderOrderTest(BooksCase):
    """Who reads a book's pages when the import names no reader (jobs.default_book_reader): the pack's reader, then
    Periscope's reader (only when someone saved one in settings.json), then the pack's teacher, then Periscope's
    teacher, each under the same privacy rule. No network: none of these URLs is Vision's port."""

    LOCAL_TEACHER = {"base_url": "http://127.0.0.1:9101/v1", "model": "spark"}
    SETTINGS_TEACHER = {"base_url": "http://127.0.0.1:9102/v1", "model": "setting"}
    SAVED_READER = {"base_url": "http://127.0.0.1:9103/v1", "model": "qwen2.5vl:7b", "api_key": "",
                    "api_key_env": "READER_KEY_VAR"}

    def order(self, pack, settings, use_teacher=True):
        from periscope.packs import jobs
        cands, _ = jobs._book_reader_candidates(pack, settings, use_teacher)
        return [(label, t.base_url, t.model) for label, t in cands]

    def test_nothing_saved_is_the_order_it_always_was(self):
        pack = self.store.create("Books", teacher=self.LOCAL_TEACHER,
                                 reader={"base_url": "http://127.0.0.1:9104/v1", "model": "vl"})
        settings = {"teacher": self.SETTINGS_TEACHER, "capture_folders": [], "model_folders": []}
        want = [("the pack's reader", "http://127.0.0.1:9104/v1", "vl"),
                ("the pack's teacher", "http://127.0.0.1:9101/v1", "spark"),
                ("Periscope's teacher", "http://127.0.0.1:9102/v1", "setting")]
        self.assertEqual(self.order(pack, settings), want)
        self.assertEqual(self.order(pack, {**settings, "reader": {}}), want, "an empty reader isn't a saved one")
        self.assertEqual(self.order(pack, settings, use_teacher=False), want[:1])

    def test_a_saved_reader_comes_before_the_packs_teacher(self):
        from periscope.packs import jobs
        pack = self.store.create("Books", teacher=self.LOCAL_TEACHER)
        settings = {"teacher": self.SETTINGS_TEACHER, "reader": self.SAVED_READER}
        self.assertEqual([x[0] for x in self.order(pack, settings)],
                         ["Periscope's reader", "the pack's teacher", "Periscope's teacher"])
        reader, why = jobs.default_book_reader(pack, settings)
        self.assertEqual((reader.base_url, reader.model, reader.api_key_env),
                         ("http://127.0.0.1:9103/v1", "qwen2.5vl:7b", "READER_KEY_VAR"))
        self.assertIsNone(why)
        # the pack's own reader still comes first; --no-teacher keeps both readers, never a teacher
        pack.set_meta(reader={"base_url": "http://127.0.0.1:9104/v1", "model": "vl"})
        self.assertEqual([x[0] for x in self.order(pack, settings)],
                         ["the pack's reader", "Periscope's reader", "the pack's teacher", "Periscope's teacher"])
        self.assertEqual([x[0] for x in self.order(pack, settings, use_teacher=False)],
                         ["the pack's reader", "Periscope's reader"])
        # the same server and model as the pack's teacher is offered once
        pack.meta.pop("reader")
        same = {**self.SAVED_READER, **self.LOCAL_TEACHER}
        self.assertEqual([x[0] for x in self.order(pack, {**settings, "reader": same})],
                         ["Periscope's reader", "Periscope's teacher"])

    def test_a_hosted_saved_reader_is_skipped_under_the_same_rule(self):
        from periscope.packs import jobs
        pack = self.store.create("Books", teacher=self.LOCAL_TEACHER)
        settings = {"teacher": self.SETTINGS_TEACHER,
                    "reader": {"base_url": "https://api.example.com/v1", "model": "vision-pro"}}
        reader, why = jobs.default_book_reader(pack, settings)
        self.assertEqual(reader.base_url, self.LOCAL_TEACHER["base_url"])
        self.assertIn("Periscope's reader (vision-pro at https://api.example.com/v1) wasn't given the book's pages", why)
        self.assertIn("Using the pack's teacher", why)
        reader, _ = jobs.default_book_reader(pack, settings, allow_hosted=True)
        self.assertEqual(reader.base_url, "https://api.example.com/v1", "allow_hosted: the first one at all")

    def test_import_books_reads_with_the_saved_reader(self):
        from periscope.packs import jobs
        epub = make_epub(self.tmp / "godot.epub")
        hosted = {"base_url": "https://api.example.com/v1", "model": "big"}
        with StubOpenAI(teacher_reply) as srv:
            pack = self.store.create("Books", teacher=hosted)
            settings = {"teacher": hosted, "reader": {"base_url": srv.url, "model": "local-vl"}}
            res = jobs.import_books(pack, epub, settings=settings)
            self.assertGreater(res["facts_added"], 0, "the saved reader read the book and proposed its facts")
            self.assertEqual(res["teacher"], f"local-vl at {srv.url}")
            self.assertTrue(srv.requests)
            # with nothing saved, the hosted teachers are skipped as before and nothing is sent anywhere
            n = len(srv.requests)
            pack2 = self.store.create("Books two", teacher=hosted)
            res = jobs.import_books(pack2, epub, settings={"teacher": hosted})
        self.assertEqual((res["facts_added"], len(srv.requests)), (0, n))
        self.assertTrue(any("wasn't given the book's pages" in w for w in res["warnings"]), res["warnings"])

    def test_a_reader_reads_and_a_local_teacher_proposes_the_facts(self):
        """A saved reader (a small vision model, say the Strands screen's gemma3:4b) reads pages; the facts are the
        teacher's job, so a local teacher still proposes them, also for an EPUB that needs no reader at all."""
        from periscope.packs import jobs
        epub = make_epub(self.tmp / "godot.epub")
        with StubOpenAI(teacher_reply) as rd, StubOpenAI(teacher_reply) as te:
            pack = self.store.create("Books")
            settings = {"teacher": {"base_url": te.url, "model": "teacher"},
                        "reader": {"base_url": rd.url, "model": "gemma3:4b"}}
            res = jobs.import_books(pack, epub, settings=settings)
            self.assertGreater(res["facts_added"], 0)
            self.assertEqual(res["teacher"], f"teacher at {te.url}")
            self.assertTrue(te.requests)
            self.assertEqual(rd.requests, [], "an EPUB has no pages to read, and the reader writes no facts")
            # the pack's own reader likewise leaves the facts to the pack's own (local) teacher
            pack2 = self.store.create("Books two", reader={"base_url": rd.url, "model": "vl"},
                                      teacher={"base_url": te.url, "model": "pack-teacher"})
            res = jobs.import_books(pack2, epub, settings={})
            self.assertEqual(res["teacher"], f"pack-teacher at {te.url}")
            self.assertEqual(rd.requests, [])
            # a book's text goes to no teacher off your machines: then the reader proposes them, as it always did
            n = len(te.requests)
            hosted = {"base_url": "https://api.example.com/v1", "model": "big"}
            pack3 = self.store.create("Books three", teacher=hosted)
            res = jobs.import_books(pack3, epub, settings={"teacher": hosted, "reader": settings["reader"]})
            self.assertEqual(res["teacher"], f"gemma3:4b at {rd.url}")
            self.assertTrue(any("wasn't given the book's text" in w and "proposes the facts too" in w
                                for w in res["warnings"]), res["warnings"])
            # allow_hosted lets a hosted reader be used; it never adds a second, hosted model for the facts
            pack4 = self.store.create("Books four", teacher=hosted)
            res = jobs.import_books(pack4, epub, settings={"teacher": hosted, "reader": settings["reader"]},
                                    allow_hosted=True)
            self.assertEqual(res["teacher"], f"gemma3:4b at {rd.url}")
            # --no-teacher: no teacher, no facts
            res = jobs.import_books(pack, epub, settings=settings, use_teacher=False)
            self.assertIsNone(res["teacher"])
            self.assertEqual(len(te.requests), n)

    def test_a_named_reader_still_proposes_the_facts(self):
        from periscope.packs import jobs
        epub = make_epub(self.tmp / "godot.epub")
        with StubOpenAI(teacher_reply) as rd, StubOpenAI(teacher_reply) as te:
            pack = self.store.create("Books", teacher={"base_url": te.url, "model": "teacher"})
            res = jobs.import_books(pack, epub, reader={"base_url": rd.url, "model": "vl"}, settings={})
        self.assertEqual(res["teacher"], f"vl at {rd.url}", "a reader named alone proposes the facts, as before")
        self.assertEqual(te.requests, [])


# ====================================================================================== safety limits


def add_members(epub: Path, members: dict[str, bytes], deflate: bool = True) -> Path:
    """`epub` with `members` added to its zip (deflated, or stored)."""
    with zipfile.ZipFile(epub, "a", zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return epub


def patch_directory(epub: Path, member: str, *, file_size: int | None = None, compress_size: int | None = None):
    """Rewrite the sizes the zip's central directory gives for `member` (the data itself is left alone), as a crafted
    zip bomb does."""
    data = bytearray(epub.read_bytes())
    name, at = member.encode(), 0
    while True:
        at = data.index(b"PK\x01\x02", at)
        n = int.from_bytes(data[at + 28:at + 30], "little")
        if bytes(data[at + 46:at + 46 + n]) == name:
            break
        at += 4
    if compress_size is not None:
        data[at + 20:at + 24] = compress_size.to_bytes(4, "little")
    if file_size is not None:
        data[at + 24:at + 28] = file_size.to_bytes(4, "little")
    epub.write_bytes(bytes(data))


def remake(src: Path, out: Path, opf=lambda data: data, members: dict[str, bytes] | None = None,
           compression: int = zipfile.ZIP_DEFLATED) -> Path:
    """`src`'s files copied to `out` with `compression`, its package file passed through `opf` (bytes in, bytes out),
    and `members` added (or put in place of the file of that name)."""
    members = dict(members or {})
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(out, "w", compression) as zo:
        for info in zi.infolist():
            data = members.pop(info.filename) if info.filename in members else zi.read(info)
            zo.writestr(info.filename, opf(data) if info.filename == "OEBPS/content.opf" else data)
        for name, data in members.items():
            zo.writestr(name, data)
    return out


def chapters_opf(names: list[str]):
    """An `opf` for `remake` that adds chapters text/<name>.xhtml to the manifest and the end of the spine."""
    items = "".join(f'<item id="{n}" href="text/{n}.xhtml" media-type="application/xhtml+xml"/>' for n in names)
    refs = "".join(f'<itemref idref="{n}"/>' for n in names)
    return lambda data: data.replace(b"</manifest>", items.encode() + b"</manifest>").replace(
        b"</spine>", refs.encode() + b"</spine>")


def prose(n_bytes: int, seed: int) -> bytes:
    """An XHTML chapter of about `n_bytes` of varied prose (random words), which packs like real text: 3-5 times."""
    import random
    rnd = random.Random(seed)
    words = ("node scene signal player camera physics frame input vector shader material light mesh body area "
             "script export ready process delta velocity collision layer mask tween timer animation sprite tile "
             "map resource instance group the a of and to in is that it for on with as you this by your").split()
    paras = []
    size = 0
    while size < n_bytes:
        p = "<p>" + " ".join(rnd.choice(words) for _ in range(rnd.randint(30, 80))) + ".</p>\n"
        paras.append(p)
        size += len(p)
    return ("<html><body><h1>Chapter</h1>\n" + "".join(paras) + "</body></html>").encode()


def zip_bytes(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return out.getvalue()


def png_header(width: int, height: int) -> bytes:
    """A PNG's signature, IHDR (claiming width x height) and IEND: all a header reader sees."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IEND", b""))


def jpeg_header(width: int, height: int, before_frame: bytes = b"", frame: bool = True) -> bytes:
    """A JPEG's markers as a camera writes them: SOI, a JFIF APP0, `before_frame` (more segments), the SOF0 frame
    header (width x height; left out when not `frame`), SOS, a little scan data, EOI."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, height, width, 3) + b"\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    sos = b"\xff\xda" + struct.pack(">H", 12) + b"\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00"
    return b"\xff\xd8" + app0 + before_frame + (sof if frame else b"") + sos + b"\x12\x34" * 8 + b"\xff\xd9"


class SafetyLimitsTest(BooksCase):
    """Book files from anywhere: zip bombs, huge photos and endless PDFs are refused before anything is unpacked from
    them or sent to a reader, with a BookError naming the limit, and import_book leaves the pack as it was."""

    def refused(self, paths, pattern: str, reader=None) -> str:
        """Import `paths` into a fresh pack: a BookError matching `pattern`, counted in the report, nothing read out
        of an EPUB (`_Files.read` never called), and every file of the pack byte-for-byte as it was. Returns the
        error."""
        pack = self.store.create(f"Refusals {len(self.store.list())}")

        def snapshot() -> dict:
            return {f.relative_to(pack.path).as_posix(): f.read_bytes() for f in pack.path.rglob("*") if f.is_file()}

        before = snapshot()
        rep: dict = {}
        with mock.patch.object(B._Files, "read", side_effect=AssertionError("a file was unpacked")), \
                self.assertRaisesRegex(B.BookError, pattern) as cm:
            B.import_book(pack, paths, reader=reader, report=rep)
        self.assertEqual(snapshot(), before, "the pack is as it was")
        self.assertEqual(self.store.get(pack.slug).sources(), {})
        self.assertEqual(rep["counts"].get("books refused (safety limits)"), 1, rep["counts"])
        return str(cm.exception)

    def test_high_ratio_zip_bomb(self):
        """30 MB of zeros packed into 30 KB: under the size limits, but a thousand times smaller packed."""
        epub = add_members(make_epub(self.tmp / "bomb.epub"), {"OEBPS/text/ch3.xhtml": b"\0" * 30_000_000})
        msg = self.refused(epub, r"EPUB_MAX_RATIO")
        self.assertRegex(msg, r"OEBPS/text/ch3\.xhtml would unpack to 30 MB from \d+ KB, [\d,]+ times its packed "
                              r"size, more than EPUB_MAX_RATIO \(100\) allows")
        self.assertIn("zip bomb", msg)
        self.assertIn("bomb.epub wasn't read", msg)
        self.assertIn("Nothing was unpacked from it", msg)
        # A big file that compresses like ordinary text (here, random bytes: not at all) is fine.
        ok = add_members(make_epub(self.tmp / "big-image.epub"), {"OEBPS/images/big.png": os.urandom(2_000_000)})
        self.assertEqual(len(B.read_book(ok).sections), len(B.read_book(make_epub(self.tmp / "plain.epub")).sections))
        # A directory that overstates the packed size doesn't hide it: no file packs bigger than the EPUB itself.
        liar = add_members(make_epub(self.tmp / "liar-bomb.epub"), {"OEBPS/text/ch3.xhtml": b"\0" * 30_000_000})
        patch_directory(liar, "OEBPS/text/ch3.xhtml", compress_size=30_000_000)
        msg = self.refused(liar, r"EPUB_MAX_RATIO")
        self.assertIn(f"OEBPS/text/ch3.xhtml would unpack to 30 MB from {B._size(liar.stat().st_size)}", msg)

    def test_zip_bomb_cut_into_small_files(self):
        """The same bomb cut into chapters just under EPUB_RATIO_MIN_BYTES, so no file is big enough to be checked
        alone (it once took 80 s and 1.5 GB to read and was saved to the pack): the whole book's ratio is checked."""
        chapter = b"<html><body>" + b"<p>a</p>" * 124_990 + b"</body></html>"          # 999,947 bytes
        self.assertLess(len(chapter), B.EPUB_RATIO_MIN_BYTES)
        names = [f"b{i}" for i in range(64)]
        bomb = remake(make_epub(self.tmp / "src.epub"), self.tmp / "split.epub", chapters_opf(names),
                      {f"OEBPS/text/{n}.xhtml": chapter for n in names})
        msg = self.refused(bomb, r"EPUB_MAX_RATIO")
        self.assertRegex(msg, r"its \d+ files would unpack to 64 MB from \d+ KB, [\d,]+ times their packed size, more "
                              r"than EPUB_MAX_RATIO \(100\) allows for the whole book \(a zip bomb")
        self.assertIn("EPUB_MAX_RATIO is a setting in periscope.packs.books", msg)
        # Directory sizes that overstate the packed sizes don't hide it either: the EPUB's size on disk is the cap.
        for n in names:
            patch_directory(bomb, f"OEBPS/text/{n}.xhtml", compress_size=len(chapter) // 2)
        self.assertIn(f"from {B._size(bomb.stat().st_size)}", self.refused(bomb, r"for the whole book"))
        # A real book over EPUB_RATIO_MIN_BYTES, many chapters of prose, packs a few times smaller and is read.
        names = [f"p{i}" for i in range(12)]
        book = remake(make_epub(self.tmp / "src2.epub"), self.tmp / "long.epub", chapters_opf(names),
                      {f"OEBPS/text/{n}.xhtml": prose(120_000, i) for i, n in enumerate(names)})
        with zipfile.ZipFile(book) as z:
            total = sum(i.file_size for i in z.infolist())
        self.assertGreater(total, B.EPUB_RATIO_MIN_BYTES)
        self.assertLess(total / book.stat().st_size, 10)
        self.assertEqual(len(B.read_book(book).sections), len(B.read_book(make_epub(self.tmp / "p.epub")).sections) + 12)

    def test_huge_declared_sizes(self):
        """The zip directory is believed before anything is unpacked: one file claiming 4 GB, or files claiming
        570 MB together, are refused from the directory alone."""
        one = make_epub(self.tmp / "huge.epub")
        patch_directory(one, "OEBPS/text/ch2.xhtml", file_size=0xFFFFFFF0)
        msg = self.refused(one, r"EPUB_MAX_MEMBER_BYTES")
        self.assertIn("OEBPS/text/ch2.xhtml would unpack to 4.3 GB, more than EPUB_MAX_MEMBER_BYTES (200 MB)", msg)
        total = make_epub(self.tmp / "total.epub")             # stored, so packed size = unpacked size: ratio 1
        for member in ("OEBPS/text/ch1.xhtml", "OEBPS/text/ch2.xhtml", "OEBPS/images/fig1.png"):
            patch_directory(total, member, file_size=190_000_000, compress_size=190_000_000)
        msg = self.refused(total, r"EPUB_MAX_TOTAL_BYTES")
        self.assertIn("would unpack to 570 MB, more than EPUB_MAX_TOTAL_BYTES (512 MB)", msg)
        self.assertIn("periscope.packs.books", msg)

    def test_sizes_that_lie(self):
        """A file whose data runs past the size the directory gives is refused when read, not unpacked in full."""
        epub = make_epub(self.tmp / "liar.epub")
        patch_directory(epub, "OEBPS/text/ch1.xhtml", file_size=100, compress_size=100)
        pack = self.store.create("Liar")
        before = (pack.path / "pack.json").read_bytes()
        # On this Python, zipfile stops at the declared size and its CRC check fails; where a zipfile hands back more
        # than the declared size, the length check behind it refuses the file.
        with self.assertRaisesRegex(B.BookError, r"OEBPS/text/ch1\.xhtml (couldn't be unpacked|unpacks to more)"):
            B.import_book(pack, epub)
        self.assertEqual((pack.path / "pack.json").read_bytes(), before)
        self.assertFalse((pack.path / "samples.jsonl").exists())
        real_read = zipfile.ZipExtFile.read

        def overrun(fh, n=-1):                     # a zipfile that hands back all n bytes asked for, CRC unchecked
            return (b"<p>" + b"x" * (n - 3)) if fh.name == "OEBPS/text/ch1.xhtml" else real_read(fh, n)

        rep: dict = {}
        with mock.patch.object(zipfile.ZipExtFile, "read", overrun), \
                self.assertRaises(B.BookError) as cm:
            B.import_book(pack, epub, report=rep)
        self.assertIn("liar.epub wasn't read: OEBPS/text/ch1.xhtml unpacks to more than the 100 bytes its zip "
                      "directory says (a disguised zip bomb). Nothing read from it was kept.", str(cm.exception))
        self.assertNotIn("is a setting", str(cm.exception))                  # no limit to raise for this one
        self.assertEqual(rep["counts"]["books refused (safety limits)"], 1)
        self.assertEqual((pack.path / "pack.json").read_bytes(), before)

    def test_too_many_files(self):
        many = make_epub(self.tmp / "many.epub")
        add_members(many, {f"OEBPS/x/{i}.xhtml": b"" for i in range(B.EPUB_MAX_MEMBERS)})
        # Refused from the zip's end record, before zipfile parses its directory at all.
        with mock.patch.object(B.zipfile, "ZipFile", side_effect=AssertionError("the directory was parsed")):
            with self.assertRaisesRegex(B.BookError, r"holds 10,00\d files, more than EPUB_MAX_MEMBERS \(10,000\)"):
                B.read_book(many)
        self.refused(many, "EPUB_MAX_MEMBERS")
        # An end record that understates the count doesn't get past the directory itself.
        data = bytearray(many.read_bytes())
        at = data.rindex(b"PK\x05\x06")
        data[at + 8:at + 12] = (5).to_bytes(2, "little") * 2
        many.write_bytes(bytes(data))
        self.assertEqual(B._zip_directory(many)[0], 5)
        self.refused(many, r"holds 10,00\d files, more than EPUB_MAX_MEMBERS")

    def test_crafted_end_records(self):
        """The end records are found as zipfile finds them, so a crafted one can't get a huge directory past the
        check and into zipfile's parse: an end record whose own bytes spell its signature a second time, and an
        honest-looking plain record in front of a zip64 one, which zipfile believes."""
        entry = struct.pack("<4s4B4HL2L5H2L", b"PK\x01\x02", 20, 3, 20, 0, 0, 0, 0, 0x21, 0, 0, 0, 1, 0, 0, 0, 0, 0,
                            0) + b"x"                                     # a 47-byte directory entry for "x"

        def end(entries: int, cd_size: int, disk: int = 0, disk_start: int = 0, comment: bytes = b"") -> bytes:
            return struct.pack("<4s4H2LH", b"PK\x05\x06", disk, disk_start, entries, entries, cd_size, 0,
                               len(comment)) + comment

        def zip64(n: int, plain_entries: int, plain_size: int) -> bytes:
            cd = entry * n
            return (cd + struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, len(cd), 0)
                    + struct.pack("<4sLQL", b"PK\x06\x07", 0, len(cd), 1) + end(plain_entries, plain_size))

        n = 20_000
        cases = {
            # The disk-number fields spell PK\5\6, so the last signature in the file is inside the record itself.
            "spelled": (entry * n + end(n, n * len(entry), disk=0x4B50, disk_start=0x0605), (n, n * len(entry))),
            # A zip64 record whose file count is the plain record's modulo 65,536: they agree, zip64 counts.
            "zip64": (zip64(65_541, 5, 65_541 * len(entry)), (65_541, 65_541 * len(entry))),
            # A comment after the record, as some zip tools write.
            "comment": (entry * n + end(n, n * len(entry), comment=b"made by a tool"), (n, n * len(entry))),
        }
        for label, (data, expected) in cases.items():
            with self.subTest(label):
                p = self.tmp / f"{label}.epub"
                p.write_bytes(data)
                self.assertEqual(B._zip_directory(p), expected)
                if hasattr(zipfile, "_EndRecData"):                # what zipfile itself will believe
                    with open(p, "rb") as fh:
                        rec = zipfile._EndRecData(fh)
                    self.assertEqual((rec[4], rec[5]), expected)
                with mock.patch.object(B.zipfile, "ZipFile", side_effect=AssertionError("the directory was parsed")):
                    self.refused(p, r"holds [\d,]+ files, more than EPUB_MAX_MEMBERS")
        # A plain record giving an honest-looking 5 files in 235 bytes in front of a zip64 record giving 20,000: only
        # a crafted file has records that disagree.
        p = self.tmp / "disagree.epub"
        p.write_bytes(zip64(n, 5, 235))
        with mock.patch.object(B.zipfile, "ZipFile", side_effect=AssertionError("the directory was parsed")):
            msg = self.refused(p, "zip end records disagree")
        self.assertIn("the zip64 one lists 20,000 files in a 940 KB directory, the plain one 5 in 235 bytes", msg)
        # The directory's size, which is what zipfile parses, is checked as well as the count it gives.
        p = self.tmp / "big-directory.epub"
        p.write_bytes(entry * 3000 + end(5, 3000 * len(entry), disk=0x4B50, disk_start=0x0605))
        with mock.patch.object(B, "EPUB_MAX_MEMBERS", 100), \
                mock.patch.object(B.zipfile, "ZipFile", side_effect=AssertionError("the directory was parsed")):
            self.refused(p, r"its zip directory is 141 KB, more than EPUB_MAX_MEMBERS \(100\) files need")
        # No end record zipfile could use: not a zip, said without parsing anything.
        p = self.tmp / "not-a-zip.epub"
        p.write_bytes(entry * 10 + b"PK\x05\x06" + b"\0" * 10)
        self.assertIsNone(B._zip_directory(p))
        with self.assertRaisesRegex(B.BookError, r"not-a-zip\.epub isn't a valid EPUB \(it isn't a zip file\)"):
            B.read_book(p, kind="epub")

    def test_archives_inside(self):
        inner = zip_bytes({"a.xhtml": b"<p>hi</p>"})
        cases = [("OEBPS/extras/samples.zip", inner, "it holds another archive, OEBPS/extras/samples.zip"),  # by name
                 ("OEBPS/text/inner.epub", b"", "it holds another archive, OEBPS/text/inner.epub"),
                 ("OEBPS/images/fig2.png", inner, "OEBPS/images/fig2.png is another archive"),       # by first bytes
                 ("OEBPS/styles/main.css", gzip.compress(b"body { color: black }"),
                  "OEBPS/styles/main.css is another archive")]
        for i, (name, data, why) in enumerate(cases):
            with self.subTest(name=name):
                epub = add_members(make_epub(self.tmp / f"nested{i}.epub"), {name: data})
                self.assertIn(why, self.refused(epub, "archives inside archives are how zip bombs are built"))

    def test_paths_outside_the_book(self):
        for i, name in enumerate(("../evil.xhtml", "/etc/evil.xhtml", "OEBPS\\..\\..\\evil.xhtml", "C:/evil.xhtml",
                                  "OEBPS/text/../../../evil.xhtml")):
            with self.subTest(name=name):
                epub = add_members(make_epub(self.tmp / f"paths{i}.epub"), {name: b"<p>x</p>"})
                msg = self.refused(epub, "points outside the book")
                self.assertIn(repr(name), msg)

    def reads(self):
        """A spy on _Files.read: patches it (use as a context manager) and gives the list of names read."""
        seen: list[str] = []
        real = B._Files.read

        def spy(files, name):
            seen.append(name)
            return real(files, name)
        return mock.patch.object(B._Files, "read", spy), seen

    def test_a_chapter_listed_many_times_is_read_once(self):
        """A spine listing one chapter over and over (EPUB doesn't allow it) once had it read over and over, up to
        512 MB from a 4 KB file: each chapter is read once, where it first appears, under the real limits."""
        chapter = prose(900_000, 1)                    # just under 1 MB of prose: no ratio check catches this one
        listed = b'<itemref idref="ch1"/>' * 300 + b'<itemref idref="again"/>'      # 300 times, and under another id
        again = b'<item id="again" href="text/CH1.xhtml" media-type="application/xhtml+xml"/>'
        src = make_epub(self.tmp / "src.epub")
        once = remake(src, self.tmp / "once.epub", members={"OEBPS/text/ch1.xhtml": chapter})
        loop = remake(src, self.tmp / "loop.epub",
                      lambda d: d.replace(b'<itemref idref="ch1"/>', listed).replace(b"</manifest>",
                                                                                  again + b"</manifest>"),
                      {"OEBPS/text/ch1.xhtml": chapter})
        self.assertLess(loop.stat().st_size, 600_000)
        patch, seen = self.reads()
        rep: dict = {}
        with patch:
            book = B.read_book(loop, report=rep)
        self.assertEqual(seen.count("OEBPS/text/ch1.xhtml"), 1, seen)
        self.assertEqual(book.sections, B.read_book(once).sections)       # the book as if it were listed once
        self.assertEqual(rep["counts"]["spine entries for a chapter already listed (read once)"], 300)
        self.assertIn("loop.epub: the spine lists 1 chapter file(s) more than once (OEBPS/text/ch1.xhtml 301 times); "
                      "each is read once, where it first appears", book.warnings)

    def test_text_to_read_is_limited(self):
        """Every byte read from an EPUB is text to parse, so the package file, table of contents and chapters are
        held to EPUB_MAX_TEXT_BYTES together: the chapters' sizes are checked before any of them is read (a book of
        65 MB of chapters, stored so nothing about it looks like a zip bomb, under the real limit), and each file's
        size before it is read."""
        big = remake(make_epub(self.tmp / "src.epub"), self.tmp / "big.epub", chapters_opf(["huge"]),
                     {"OEBPS/text/huge.xhtml": b"<p>" + b"x" * 65_000_000 + b"</p>"}, compression=zipfile.ZIP_STORED)
        patch, seen = self.reads()
        rep: dict = {}
        with patch, self.assertRaises(B.BookError) as cm:
            B.read_book(big, report=rep)
        msg = str(cm.exception)
        self.assertRegex(msg, r"big\.epub wasn't read: its 3 chapter files come to 65 MB of text \(with [\d.]+ KB "
                              r"already read for its package file and table of contents\), more than "
                              r"EPUB_MAX_TEXT_BYTES \(64 MB\)")
        self.assertIn("No chapter was read from it", msg)
        self.assertIn("EPUB_MAX_TEXT_BYTES is a setting in periscope.packs.books", msg)
        self.assertFalse([n for n in seen if "/text/" in n], seen)               # no chapter was read
        self.assertEqual(rep["counts"]["books refused (safety limits)"], 1)
        # One file bigger than what's left is refused before it's read: here the package file itself.
        small = make_epub(self.tmp / "small.epub")
        with zipfile.ZipFile(small) as z:
            container, opf = (z.getinfo(n).file_size for n in ("META-INF/container.xml", "OEBPS/content.opf"))
        patch, seen = self.reads()
        with patch, mock.patch.object(B, "EPUB_MAX_TEXT_BYTES", container + opf - 1), \
                self.assertRaisesRegex(B.BookError, r"reading OEBPS/content\.opf \([\d,]+ bytes\) would take the text "
                                                    r"read from it past EPUB_MAX_TEXT_BYTES"):
            B.read_book(small)
        self.assertEqual(seen[-1], "OEBPS/content.opf")                         # asked for, and refused unread
        # An unzipped EPUB folder is held to it too, by the files' sizes on disk.
        folder = self.tmp / "unzipped"
        with zipfile.ZipFile(big) as z:
            z.extractall(folder, [n for n in z.namelist() if not n.endswith("huge.xhtml")])
        with open(folder / "OEBPS" / "text" / "huge.xhtml", "wb") as fh:
            fh.truncate(65_000_000)                                              # sparse: no disk used
        with self.assertRaisesRegex(B.BookError, r"come to 65 MB of text .* more than EPUB_MAX_TEXT_BYTES"):
            B.read_book(folder)

    def test_unzipped_folder(self):
        folder = self.tmp / "unzipped"
        with zipfile.ZipFile(make_epub(self.tmp / "z.epub")) as z:
            z.extractall(folder)
            n_files = sum(1 for i in z.infolist() if not i.is_dir())
            biggest = max(i.file_size for i in z.infolist())
            total = sum(i.file_size for i in z.infolist())
        self.assertEqual(B.read_book(folder).kind, "epub")
        for setting, value, pattern in (("EPUB_MAX_MEMBERS", n_files - 1, "more than EPUB_MAX_MEMBERS"),
                                        ("EPUB_MAX_MEMBER_BYTES", biggest - 1, "more than EPUB_MAX_MEMBER_BYTES"),
                                        ("EPUB_MAX_TOTAL_BYTES", total - 1, "more than EPUB_MAX_TOTAL_BYTES")):
            with self.subTest(setting=setting), mock.patch.object(B, setting, value):
                self.assertIn("Nothing was read from it", self.refused(folder, pattern))
        secret = self.tmp / "secret.txt"
        secret.write_text("not part of the book")
        (folder / "OEBPS" / "text" / "notes.xhtml").symlink_to(secret)
        self.assertIn(str(secret.resolve()), self.refused(folder, r"OEBPS/text/notes\.xhtml links to .* outside"))

    def test_image_size_from_headers(self):
        from periscope import strands
        self.assertEqual(B.image_size(io.BytesIO(strands.png_bytes(np.zeros((2, 3, 3), np.uint8)))), (3, 2))
        self.assertEqual(B.image_size(io.BytesIO(png_header(4000, 3000))), (4000, 3000))
        self.assertEqual(B.image_size(io.BytesIO(jpeg_header(4032, 3024))), (4032, 3024))
        # EXIF before the frame header, fill bytes before a marker, and stray bytes between segments, as cameras
        # and decoders allow.
        exif = b"\xff\xe1" + struct.pack(">H", 2 + 30_000) + b"Exif\x00\x00" + b"\x00" * (30_000 - 6)
        self.assertEqual(B.image_size(io.BytesIO(jpeg_header(1200, 1600, exif + b"\x00\x00\xff\xff"))), (1200, 1600))
        progressive = jpeg_header(800, 600).replace(b"\xff\xc0", b"\xff\xc2")
        self.assertEqual(B.image_size(io.BytesIO(progressive)), (800, 600))
        for bad in (jpeg_header(10, 10, frame=False), b"\xff\xd8\xff\xe0\x00\x00", b"\xff\xd8", png_header(0, 5),
                    png_header(5, 5)[:20], b"GIF89a" + b"\x00" * 20, b""):
            self.assertIsNone(B.image_size(io.BytesIO(bad)), bad[:12])
        # Bytes read one at a time (fill bytes before a marker, stray bytes between segments) are capped for the whole
        # file: a "photo" of 0xFF after its start marker is given up on after _JPEG_MAX_JUNK of them, not read to its
        # end a byte at a time (150 MB of them once took minutes), and so is junk spread over many segments.
        fill = io.BytesIO(b"\xff\xd8" + b"\xff" * 5_000_000)
        self.assertIsNone(B.image_size(fill))
        self.assertLess(fill.tell(), B._JPEG_MAX_JUNK + 16)
        app = b"\xff\xe2" + struct.pack(">H", 8) + b"ICC\x00\x00\x00"
        spread = (app + b"\x00" * 30_000) * 3                                    # 90,000 stray bytes in all
        self.assertIsNone(B.image_size(io.BytesIO(jpeg_header(640, 480, spread))))
        self.assertEqual(B.image_size(io.BytesIO(jpeg_header(640, 480, (app + b"\x00" * 30_000) * 2))), (640, 480))
        self.assertEqual(B.image_size(io.BytesIO(jpeg_header(640, 480, app + b"\xff" * 1000))), (640, 480))

    def test_photos_too_big_to_send(self):
        from periscope import strands
        d = self.tmp / "photos"
        d.mkdir()
        (d / "page1.png").write_bytes(strands.png_bytes(np.zeros((4, 3, 3), np.uint8)))
        (d / "page2.png").write_bytes(png_header(20_000, 20_000))             # 400 megapixels claimed in 50 bytes
        (d / "page3.jpg").write_bytes(jpeg_header(30_000, 30_000))
        (d / "page4.jpg").write_bytes(jpeg_header(100, 100, frame=False))       # no size before the image data
        with StubOpenAI(lambda body: "# Page") as srv:
            reader = Teacher(base_url=srv.url, model="qwen2.5vl", retries=0)
            msg = self.refused(d, "can't be sent to a reader safely", reader=reader)
            self.assertEqual(srv.requests, [])                                     # nothing was sent
        self.assertIn("page2.png (20,000 x 20,000 pixels (400 megapixels), more than SCAN_MAX_PIXELS (200 "
                      "megapixels))", msg)
        self.assertIn("page3.jpg (30,000 x 30,000 pixels (900 megapixels)", msg)
        self.assertIn("page4.jpg (its width and height can't be read from its header", msg)
        self.assertNotIn("page1.png", msg)
        self.assertIn("2,000 to 4,000 pixels", msg)
        # Bytes as well as pixels.
        for f in ("page2.png", "page3.jpg", "page4.jpg"):
            (d / f).unlink()
        with mock.patch.object(B, "SCAN_MAX_IMAGE_BYTES", 40):
            with self.assertRaisesRegex(B.BookError, r"page1\.png \(\d+ bytes, more than SCAN_MAX_IMAGE_BYTES"):
                B.scan_files(d)
        self.assertEqual([f.name for f in B.scan_files(d)[0]], ["page1.png"])
        # Too many bytes is decided from the file's size, before its header is looked through at all.
        (d / "page5.jpg").write_bytes(b"\xff\xd8" + b"\xff" * 3000)
        with mock.patch.object(B, "SCAN_MAX_IMAGE_BYTES", 2000), \
                mock.patch.object(B, "image_size", wraps=B.image_size) as sized:
            with self.assertRaisesRegex(B.BookError, r"page5\.jpg \(3 KB, more than SCAN_MAX_IMAGE_BYTES \(2 KB\)\)"):
                B.scan_files(d)
        self.assertEqual(sized.call_count, 1)                                    # page1.png's only

    def test_book_max_pages_on_every_path(self):
        pdf = self.tmp / "moving.pdf"
        pdf.write_bytes(book_pdf(BOOK_PAGES))                   # four pages
        seen = []

        def reader_reply(body):
            seen.append(image_bytes(body))
            return f"# Page {len(seen)}\n\nThe page says something useful here."

        with mock.patch.object(B, "BOOK_MAX_PAGES", 2):
            for path in ("layout", "plain text"):
                with self.subTest(path=path):
                    rep: dict = {}
                    if path == "plain text":
                        with mock.patch.object(B, "_pdf_layout", side_effect=RuntimeError("no layout")):
                            book = B.read_book(pdf, report=rep)
                        self.assertTrue(any("structured from plain text" in w for w in book.warnings))
                    else:
                        book = B.read_book(pdf, report=rep)
                    self.assertEqual({s["page"] for s in book.sections}, {1, 2})
                    self.assertNotIn("Camera Direction", json.dumps(book.sections))     # page 3
                    self.assertEqual([w for w in book.warnings if "BOOK_MAX_PAGES" in w],
                                     ["moving.pdf: read the first 2 of 4 pages (BOOK_MAX_PAGES)"])
                    self.assertEqual(rep["counts"]["pages not read (over BOOK_MAX_PAGES)"], 2)
            with StubOpenAI(reader_reply) as srv:
                rep = {}
                book = B.read_book(pdf, reader=Teacher(base_url=srv.url, model="qwen2.5vl", retries=0), report=rep)
            self.assertEqual(len(seen), 2)
            self.assertEqual({s["page"] for s in book.sections}, {1, 2})
            self.assertEqual([w for w in book.warnings if "first 2 of 4" in w],          # said once, not twice
                             ["moving.pdf: read the first 2 of 4 pages (BOOK_MAX_PAGES)"])
            # ...in the report too (what the command line and HTTP show), under one name, not also as max_pages.
            self.assertEqual({k: v for k, v in rep["counts"].items() if "not read" in k},
                             {"pages not read (over BOOK_MAX_PAGES)": 2})
            self.assertEqual([n for n in rep["notes"] if "first 2 of 4" in n],
                             ["moving.pdf: read the first 2 of 4 pages (BOOK_MAX_PAGES)"])
            # Photos: the first BOOK_MAX_PAGES are sent, the rest named.
            folder, files = ScansTest.make_scans(self)
            order = []
            with StubOpenAI(lambda body: order.append(files[image_bytes(body)]) or SCAN_READINGS[order[-1]]) as srv:
                rep = {}
                book = B.read_book(folder, reader=Teacher(base_url=srv.url, model="qwen2.5vl", retries=0), report=rep)
            self.assertEqual(order, ["page1.png", "page2.png"])
            self.assertEqual(len(book.files), 2)
            self.assertTrue(any("first 2 of 3 page photos (BOOK_MAX_PAGES)" in w and "page10.png" in w
                                for w in book.warnings), book.warnings)
            self.assertEqual(rep["counts"]["pages not read (over BOOK_MAX_PAGES)"], 1)

    def test_pdf_page_too_big_to_render_for_a_reader(self):
        """A page 200 inches square would render as a 22,000-pixel-square image for the reader: refused before
        anything is sent; read from its text layer, it's fine. PDF pages have their own limit, PDF_MAX_RENDER_PIXELS,
        far below a photo's: a page just under the photo limit (SCAN_MAX_PIXELS) took 2.3 GB to render."""
        pdf = self.tmp / "poster.pdf"
        pdf.write_bytes(book_pdf([[("F1", 40, 72, 7000, "Chapter 1: A Very Big Page")]], mediabox=(14400, 14400)))
        with StubOpenAI(lambda body: "# Page") as srv:
            reader = Teacher(base_url=srv.url, model="qwen2.5vl", retries=0)
            msg = self.refused(pdf, "PDF_MAX_RENDER_PIXELS", reader=reader)
            # 127.8 inches square: 14,056 pixels square at 110 dpi, 198 megapixels, under SCAN_MAX_PIXELS.
            under = self.tmp / "under-photo-limit.pdf"
            under.write_bytes(book_pdf([[("F1", 40, 72, 7000, "Chapter 1: Big")]], mediabox=(9200, 9200)))
            self.assertIn("(198 megapixels), more than PDF_MAX_RENDER_PIXELS (40 megapixels)",
                          self.refused(under, "PDF_MAX_RENDER_PIXELS", reader=reader))
            self.assertEqual(srv.requests, [])
        self.assertIn("page 1 is 200 x 200 inches", msg)
        self.assertIn("22,000 x 22,000 pixels (484 megapixels)", msg)
        self.assertIn('use_vision=False in Python, --no-vision on the command line, or "use_vision": false over HTTP',
                      msg)
        self.assertIn("Nothing was sent to the reader", msg)
        self.assertIn("PDF_MAX_RENDER_PIXELS is a setting in periscope.packs.books", msg)
        self.assertIn("A Very Big Page", json.dumps(B.read_book(pdf).sections))
        # The biggest paper a book is printed on renders well under it: A0 (33.1 x 46.8 inches) is 19 megapixels.
        import pypdfium2 as pdfium
        a0 = self.tmp / "a0.pdf"
        a0.write_bytes(book_pdf([[("F1", 40, 72, 3000, "Chapter 1: A Map")]], mediabox=(2384, 3370)))
        doc = pdfium.PdfDocument(str(a0))
        try:
            B._check_render_sizes(doc, a0.name, 1, {})
        finally:
            doc.close()


# ====================================================================================== against Godot itself


@unittest.skipUnless(GODOT_BIN and Path(GODOT_BIN).is_file(), "set $GODOT_BIN to a Godot 4 binary")
class GodotBinaryTest(BooksCase):
    def check(self, code: str) -> tuple[int, str]:
        """Godot 4's own parse check of a script: (exit code, output)."""
        proj = self.tmp / "proj"
        proj.mkdir(exist_ok=True)
        (proj / "project.godot").write_text('config_version=5\n\n[application]\nconfig/name="books"\n')
        name = f"s{hashlib.sha1(code.encode()).hexdigest()[:8]}.gd"
        (proj / name).write_text(code + "\n")
        r = subprocess.run([GODOT_BIN, "--headless", "--path", str(proj), "--check-only", "--script", f"res://{name}"],
                           capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def test_version_tags_agree_with_godot(self):
        book = B.read_book(make_epub(self.tmp / "godot.epub"))
        tagged = [c for c in book.code_samples() if c["lang"] == "gdscript" and c["godot"]]
        self.assertEqual(sorted(c["godot"] for c in tagged), ["3", "4"])
        for c in tagged:
            code, out = self.check(c["code"])
            if c["godot"] == "4":
                self.assertEqual(code, 0, out)
            else:
                self.assertNotEqual(code, 0, out)
                self.assertTrue(re.search(r"removed in Godot 4|Parse Error", out), out)

    def test_comments_dont_decide_and_godot_agrees(self):
        """Code that mentions the other Godot in a comment or string is tagged by its syntax, and Godot 4.8 agrees:
        it rejects the one tagged 3 and accepts the one tagged 4."""
        g3 = "extends Node\n# Godot 4: @onready, @export, await\nonready var x = $X"
        g4 = ("extends Node\n# Godot 3 wrote: onready var x = $X, and yield(get_tree(), \"idle_frame\")\n"
              "@onready var x = $X\nfunc _ready():\n\tprint(\"no more yield( here\")\n\tawait get_tree().process_frame")
        self.assertEqual((B.godot_version(g3), B.godot_version(g4)), ("3", "4"))
        rc, out = self.check(g3)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("removed in Godot 4", out)
        rc, out = self.check(g4)
        self.assertEqual(rc, 0, out)

    def test_table_listings_agree_with_godot(self):
        html = ("<html><body><table><tr><th>Godot 3</th><th>Godot 4</th></tr><tr><td><pre>extends Node\n"
                "onready var cam = $Camera\nfunc _ready():\n\tyield(get_tree(), \"idle_frame\")</pre></td>"
                "<td><pre>extends Node\n@onready var cam = $Camera3D\nfunc _ready():\n\tawait get_tree().process_frame"
                "</pre></td></tr></table></body></html>")
        sec, = B._build_sections(B.xhtml_blocks(html)[0], "epub")
        self.assertEqual([c["godot"] for c in sec["code"]], ["3", "4"])
        self.assertNotEqual(self.check(sec["code"][0]["code"])[0], 0)
        rc, out = self.check(sec["code"][1]["code"])
        self.assertEqual(rc, 0, out)

    def test_godot3_renames_agree_with_godot(self):
        """Every example of the Godot 3 renames GodotVersionTest tags as Godot 3 is rejected by Godot 4.8 (CanvasItem
        update() with 'Function "update()" not found in base self.'), and every look-alike it leaves untagged is
        accepted."""
        for code, marker in GodotVersionTest.GODOT3_RENAMES:
            with self.subTest(code=code):
                rc, out = self.check(code)
                self.assertNotEqual(rc, 0, out)
                self.assertIn("Parse Error", out)
                if marker == "update()":
                    self.assertIn('Function "update()" not found in base self.', out)
        for code in GodotVersionTest.NOT_GODOT3:
            with self.subTest(code=code):
                rc, out = self.check(code)
                self.assertEqual(rc, 0, out)

    def test_rebuilt_pdf_indentation_parses(self):
        pdf = self.tmp / "moving.pdf"
        pdf.write_bytes(book_pdf(BOOK_PAGES))
        code = B.read_book(pdf).sections[1]["code"][0]["code"]
        rc, out = self.check(code)
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
