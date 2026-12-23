"""The Godot path wired end to end: the command line (`python -m periscope.packs ...`, run in-process with cli.run)
and the engine's HTTP routes (fastapi TestClient) for the official-docs pack, books you own, Godot as the judge and
model variants, with no network: the docs come from tests/fixtures/godot_docs through a stand-in fetcher, the
teacher and the candidate writer are tests/stub_openai.py, and the models are tiny GGUF files written here.

    cd engine && .venv/bin/python -W ignore -m unittest tests/g1_integration_test.py -v

GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 also runs the tests that need a real Godot (checking scripts,
behaviour tests, verify-code, teach-godot); they are skipped when it isn't set or isn't a working Godot 4.3+.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from gguf import GGUFWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import cli, jobs  # noqa: E402
from periscope.packs import godot as G  # noqa: E402
from periscope.packs import godot_docs as GD  # noqa: E402
from periscope.packs.pack import PackStore  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402

FIX = HERE / "fixtures" / "godot_docs"
DOC_CLASSES = "CharacterBody3D,Node3D,Timer,Vector3,@GDScript,Transform3D"


# ====================================================================================================== fixtures


class FixtureFetcher:
    """Serves tests/fixtures/godot_docs at the URLs godot_docs.fetch asks for; anything else is a 404 (NotFound)."""

    def __init__(self):
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, url: str):
        with self.lock:
            self.calls.append(url)
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        name = path.rsplit("/", 1)[-1]
        if "/godot/" in path and name.endswith(".xml"):
            if name == "@GDScript.xml" and "/modules/gdscript/" not in path:
                raise GD.NotFound(url)
            if (FIX / name).is_file():
                return (FIX / name).read_bytes()
        if ("/godot-docs/" in path or name.endswith(".cpp")) and (FIX / name).is_file():
            return (FIX / name).read_bytes()
        raise GD.NotFound(url)


G4_CODE = """extends CharacterBody3D

@export var speed := 5.0

func _physics_process(delta: float) -> void:
\tvar input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
\tvar direction := (transform.basis * Vector3(input.x, 0, input.y)).normalized()
\tvelocity.x = direction.x * speed
\tvelocity.z = direction.z * speed
\tmove_and_slide()
"""

G3_CODE = """extends KinematicBody

onready var camera = $Camera
var velocity = Vector3()

func _physics_process(delta):
\tvelocity = move_and_slide(velocity, Vector3.UP)
"""


def _x(code: str) -> str:
    return code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


CHAPTER = f"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Chapter 1</title></head>
<body><section epub:type="chapter">
<h1>Chapter 1: Moving in 3D</h1>
<p>In Godot 4 the forward direction of every Node3D is the negative Z axis.</p>
<h2>The old way</h2>
<p>Books written for Godot 3 move a KinematicBody with arguments to move_and_slide.</p>
<pre class="language-gdscript">{_x(G3_CODE)}</pre>
<h2>The Godot 4 way</h2>
<p>A CharacterBody3D keeps its own velocity property and moves relative to its basis.</p>
<pre><code class="language-gdscript">{_x(G4_CODE)}</code></pre>
</section></body></html>"""

OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
 <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:identifier id="id">urn:uuid:periscope-g1-test</dc:identifier>
  <dc:title>Godot Movement Recipes</dc:title><dc:creator>A. Author</dc:creator><dc:language>en</dc:language>
 </metadata>
 <manifest>
  <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
  <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
 </manifest>
 <spine><itemref idref="ch1"/></spine>
</package>"""

NAV = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Contents</title></head>
<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">Chapter 1: Moving in 3D</a></li></ol></nav></body></html>"""

CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
 <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""

ENCRYPTION = """<?xml version="1.0"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" xmlns:enc="http://www.w3.org/2001/04/xmlenc#">
 <enc:EncryptedData><enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>
  <enc:CipherData><enc:CipherReference URI="OEBPS/ch1.xhtml"/></enc:CipherData></enc:EncryptedData>
</encryption>"""


def make_epub(path: Path, drm: bool = False) -> Path:
    """A one-chapter EPUB 3 with a Godot 3 and a Godot 4 code block; `drm` adds an encrypted chapter."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip")
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("OEBPS/content.opf", OPF)
        z.writestr("OEBPS/nav.xhtml", NAV)
        z.writestr("OEBPS/ch1.xhtml", CHAPTER)
        if drm:
            z.writestr("META-INF/encryption.xml", ENCRYPTION)
    return path


def write_meta_only(path: str, arch: str, name: str, size_label: str) -> str:
    """A GGUF with only metadata and one small tensor: inspected and fingerprinted, never loaded."""
    w = GGUFWriter(path, arch=arch)
    w.add_name(name)
    w.add_string("general.size_label", size_label)
    w.add_uint32("general.file_type", 7)
    w.add_uint32(f"{arch}.block_count", 1)
    w.add_uint32(f"{arch}.context_length", 262144)
    w.add_tensor("blk.0.attn_norm.weight", np.ones(8, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


def prose_line(chunk: str) -> str | None:
    """The first line of a text that reads as a sentence (not code), for the stand-in teacher to quote."""
    for line in chunk.splitlines():
        s = line.strip().lstrip("#").strip()
        if len(s.split()) >= 6 and s.endswith(".") and not s.startswith(("```", "extends", "var ", "func ")):
            return s
    return None


def teacher_reply(body: dict):
    """The stand-in teacher: one fact per extraction call, quoting a prose line verbatim; "yes" to every check; a
    short numbered how-to for anything else (variant explain)."""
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
    return "1. Build the variant.\n2. Use it."


def write_png(path: Path, w: int = 8, h: int = 8) -> Path:
    """A tiny valid PNG (a white page), written by hand: the tests have no Pillow."""
    import struct
    import zlib
    raw = b"".join(b"\x00" + b"\xff" * (w * 3) for _ in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def page_reply(body: dict):
    """A stand-in vision reader: every photographed page reads as one paragraph."""
    return "Chapter 1\n\nIn Godot 4 the forward direction of every Node3D is the negative Z axis, as this page says."


def vision_says(private):
    """A stand-in for books.vision_route: Vision lists the route with `private` as its own verdict."""
    return lambda who, timeout=5.0: {"name": "big", "model": "claude-opus-5-5", "route_id": "r1", "main": True,
                                     "private": private, "error": None}


def godot_usable() -> str | None:
    """$GODOT_BIN when it is a working Godot 4.3+ program, else None (the Godot tests are skipped)."""
    b = os.environ.get("GODOT_BIN")
    if not b or not Path(b).is_file():
        return None
    return b if G.godot_info(b).get("available") else None


GODOT = godot_usable()
NEEDS_GODOT = unittest.skipUnless(GODOT, "set GODOT_BIN to a Godot 4.3+ binary to run the tests that need Godot")


def taste_pack(store: PackStore, tests: bool = True, name: str = "Taste"):
    """A tiny pack a tiny model can be compiled with (compile_lora_test.py's): "say the word" -> pineapple."""
    pack = store.create(name)
    pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": "pineapple", "rejected": "banana",
                          "feedback": "no, the other fruit"}], by="vision")
    fact = pack.add_facts([{"subject": "the word", "relation": "is", "object": "pineapple",
                            "statement": "The word is pineapple."}], by="user")[0]
    pack.write_usage([{"fact_id": fact["id"], "family": "question", "text": "What is the word?", "answer": "pineapple"},
                      {"fact_id": fact["id"], "family": "cloze", "text": "The word is ___.", "answer": "pineapple"}])
    if tests:
        pack.write_tests([{"id": "p1", "fact_id": fact["id"], "family": "direct", "question": "say the word",
                           "expect": ["pineapple"], "reject": [], "control": False}], [])
    return pack


# ====================================================================================================== the base case


class Env(unittest.TestCase):
    """Each test gets its own pack folder ($KNOWLEDGE_PACKS), data folder ($PERISCOPE_DATA, with no settings.json so
    no teacher is configured) and docs cache ($PERISCOPE_CACHE); the engine's routes see the same folders."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="periscope-g1-"))
        cls.tiny = write_tiny_gemma(str(cls.root / "tiny-a.gguf"), seed=0, name="tiny-a")
        cls.qwen4 = write_meta_only(str(cls.root / "Qwen4-35B-A3B-Q8_0.gguf"), "qwen4exp", "Qwen4 35B A3B", "35B-A3B")
        cls.glm = write_meta_only(str(cls.root / "GLM-5.3-Flash-Q8_0.gguf"), "glm5-next", "GLM 5.3 Flash", "320B-A18B")
        cls.epub = make_epub(cls.root / "godot-movement.epub")
        cls.drm_epub = make_epub(cls.root / "locked.epub", drm=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t-", dir=self.root))
        self.packs = self.tmp / "packs"
        self.data = self.tmp / "data"
        self.cache = self.tmp / "cache"
        self._env = {k: os.environ.get(k) for k in ("KNOWLEDGE_PACKS", "PERISCOPE_DATA", "PERISCOPE_CACHE")}
        os.environ.update(KNOWLEDGE_PACKS=str(self.packs), PERISCOPE_DATA=str(self.data),
                          PERISCOPE_CACHE=str(self.cache))
        self.store = PackStore([self.packs])

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def cli(self, *argv) -> tuple[int, str, str]:
        return cli.run([str(a) for a in argv])

    def set_teacher(self, base_url: str, model: str):
        """Periscope's Teacher setting (settings.json in $PERISCOPE_DATA), as the app's Settings screen saves it."""
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "settings.json").write_text(json.dumps({"teacher": {"base_url": base_url, "model": model}}))

    def personal_pack(self, name: str = "Mine"):
        """A pack holding a personal copy of a book (the EPUB, read with no teacher)."""
        self.assertEqual(self.cli("create", name)[0], 0)
        slug = next(p.slug for p in self.store.list() if p.name == name)
        self.cli_json("import-book", slug, self.epub, "--no-teacher")
        return self.store.get(slug)

    def cli_json(self, *argv, code: int = 0):
        rc, out, err = self.cli(*argv, "--json")
        self.assertEqual(rc, code, f"exit {rc}\nstdout: {out[-2000:]}\nstderr: {err[-3000:]}")
        return json.loads(out) if out.strip() else None

    # --- the engine's routes
    def client(self):
        from fastapi.testclient import TestClient
        from periscope import server
        from periscope.engine import Engine
        old = server.E
        server.E = Engine(str(self.data))
        self.addCleanup(setattr, server, "E", old)
        self.E = server.E
        return TestClient(server.app, raise_server_exceptions=False)

    def wait(self, c, job: dict, timeout: float = 600) -> dict:
        self.assertIn("id", job, job)
        t0 = time.time()
        while True:
            j = c.get(f"/jobs/{job['id']}").json()
            if j["done"]:
                return j
            if time.time() - t0 > timeout:
                raise TimeoutError(j)
            time.sleep(0.05)


# ====================================================================================================== the official docs


class SeedDocsTest(Env):
    def test_cli_seeds_the_docs_pack_offline_and_a_rerun_adds_nothing(self):
        fetch = FixtureFetcher()
        with mock.patch.object(GD, "http_fetch", fetch):
            res = self.cli_json("seed-godot-docs", "--classes", DOC_CLASSES)
            self.assertTrue(fetch.calls, "the fixture fetcher was asked")
            self.assertEqual(res["name"], "Godot 4.8 (official docs)")
            self.assertEqual(res["slug"], "godot-4-8-official-docs")
            self.assertGreater(res["facts_added"], 20)
            self.assertGreater(res["pack"]["probes"], 0)
            self.assertEqual(sorted(res["fetch"]["classes"]), sorted(DOC_CLASSES.split(",")))
            self.assertTrue(res["fetch"]["manual_missing"], "manual pages the fixtures don't have are listed, not hidden")
            pack = self.store.get(res["slug"])
            facts = pack.facts()
            self.assertEqual(len(facts), res["pack"]["facts"]["confirmed"])
            self.assertTrue(all(f["status"] == "confirmed" and f["source"]["kind"] == "doc" for f in facts))
            self.assertTrue(any(f["subject"] == "CharacterBody3D" for f in facts))
            # A rerun reads the cache and adds nothing; the text output names the pack and what was missing.
            calls = len(fetch.calls)
            rc, out, err = self.cli("seed-godot-docs", "--classes", DOC_CLASSES)
            self.assertEqual(rc, 0, err)
            self.assertIn("Godot 4.8 (official docs) (godot-4-8-official-docs)", out)
            self.assertIn("0 fact(s) added", out)
            self.assertIn("manual pages not there for this version", out)
            self.assertEqual(len(self.store.get(res["slug"]).facts()), len(facts))
            self.assertLessEqual(len(fetch.calls) - calls, calls, "the second run is served from the cache")

    def test_cli_refuses_a_bad_version_and_a_pack_it_did_not_make(self):
        rc, out, err = self.cli("seed-godot-docs", "--version", "latest")
        self.assertEqual(rc, 1)
        self.assertIn("Not a Godot version", err)
        self.store.create("Godot 4.8 (official docs)")              # someone's own pack, same name
        with mock.patch.object(GD, "http_fetch", FixtureFetcher()):
            rc, out, err = self.cli("seed-godot-docs", "--classes", DOC_CLASSES)
            self.assertEqual(rc, 1)
            self.assertIn("into_existing", err)
            res = self.cli_json("seed-godot-docs", "--classes", DOC_CLASSES, "--into-existing")
            self.assertGreater(res["facts_added"], 0)

    def test_route_seeds_the_docs_pack_as_a_job(self):
        c = self.client()
        self.assertEqual(c.post("/packs/seed/godot-docs", json={"version": "4.8; rm -rf /"}).status_code, 400)
        self.assertEqual(c.post("/packs/seed/godot-docs", json={"classes": 7}).status_code, 400)
        with mock.patch.object(GD, "http_fetch", FixtureFetcher()):
            job = c.post("/packs/seed/godot-docs", json={"version": "4.8-stable", "classes": DOC_CLASSES.split(",")})
            j = self.wait(c, job.json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["kind"], "pack-seed-godot-docs")
        self.assertEqual(j["result"]["slug"], "godot-4-8-official-docs")
        self.assertGreater(j["result"]["facts_added"], 0)
        packs = c.get("/packs").json()["packs"]
        self.assertEqual([p["slug"] for p in packs], ["godot-4-8-official-docs"])


# ====================================================================================================== books


class BooksTest(Env):
    def test_cli_imports_an_epub_privately_and_marks_the_pack_personal(self):
        self.assertEqual(self.cli("create", "My Godot books")[0], 0)
        res = self.cli_json("import-book", "my-godot-books", self.epub)
        book = res["books"][0]
        self.assertEqual((book["title"], book["kind"]), ("Godot Movement Recipes", "epub"))
        self.assertGreaterEqual(book["sections"], 2)
        self.assertEqual(book["code_samples"], 2)
        self.assertEqual(book["godot"], {"3": 1, "4": 1, "unknown": 0})
        self.assertTrue(res["contains_personal_copies"])
        self.assertEqual(res["license"], "personal-copy")
        # No teacher is set up and Vision isn't answering: the book is stored, no page went anywhere, and it says why.
        self.assertIsNone(res["reader"])
        self.assertEqual(res["facts_added"], 0)
        self.assertTrue(any("wasn't given the book's pages" in w for w in res["warnings"]), res["warnings"])
        pack = self.store.get("my-godot-books")
        samples = [json.loads(x) for x in (pack.path / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(s["godot"] for s in samples), ["3", "4"])
        self.assertTrue(all(s["status"] == "unchecked" for s in samples))
        # `show` says what the licence means.
        rc, out, _ = self.cli("show", "my-godot-books")
        self.assertIn("licence: personal-copy", out)

    def test_cli_export_of_a_personal_copy_pack_needs_force(self):
        self.cli("create", "Mine")
        self.cli_json("import-book", "mine", self.epub, "--no-teacher")
        out_dir = self.tmp / "exports"
        rc, out, err = self.cli("export", "mine", "--out", out_dir)
        self.assertEqual(rc, 1)
        self.assertIn("personal copies of books", err)
        self.assertIn("--force", err)
        self.assertFalse(out_dir.exists() and any(out_dir.iterdir()), "nothing was written")
        res = self.cli_json("export", "mine", "--out", out_dir, "--force")
        self.assertTrue(Path(res["path"]).is_file())
        self.assertTrue(res["personal_copy"])

    def test_cli_a_local_teacher_proposes_facts_from_the_book(self):
        self.cli("create", "Books")
        with StubOpenAI(teacher_reply) as srv:
            res = self.cli_json("import-book", "books", self.epub, "--teacher-url", srv.url, "--teacher-model", "teacher")
        self.assertGreater(res["facts_added"], 0)
        self.assertIsNone(res["teacher_error"])
        facts = self.store.get("books").all_facts()
        self.assertTrue(facts and all(f["status"] == "proposed" for f in facts))
        self.assertTrue(all(f["source"]["kind"] == "book" and f["source"]["ref"] == "Godot Movement Recipes"
                            for f in facts))
        self.assertTrue(any("godot-3" in f.get("tags", []) for f in facts), "facts from a Godot 3 section say so")

    def test_cli_refuses_drm_and_hosted_readers_and_writes_nothing(self):
        self.cli("create", "Books")
        before = (self.packs / "books" / "pack.json").read_text()
        rc, out, err = self.cli("import-book", "books", self.drm_epub)
        self.assertEqual(rc, 1)
        self.assertIn("DRM", err)
        self.assertIn("won't remove DRM", err)
        # An EPUB needs no reader, so the reader named is the one that would propose facts: hosted is refused.
        rc, out, err = self.cli("import-book", "books", self.epub, "--reader-url", "https://api.example.com/v1",
                                "--reader-model", "gpt-5")
        self.assertEqual(rc, 1)
        self.assertIn("Refusing to send book pages to the teacher at api.example.com", err)
        self.assertEqual((self.packs / "books" / "pack.json").read_text(), before, "the pack is as it was")
        self.assertFalse((self.packs / "books" / "samples.jsonl").exists())
        rc, out, err = self.cli("import-book", "books", self.tmp / "nope.epub")
        self.assertEqual(rc, 3)
        rc, out, err = self.cli("import-book", "books", self.epub, "--reader-model", "x")
        self.assertEqual(rc, 2)

    def test_routes_import_refuse_delete_and_export(self):
        c = self.client()
        made = c.post("/packs", json={"name": "Shelf"}).json()
        key = made["slug"]
        self.assertEqual(c.post(f"/packs/{key}/import/book", json={"paths": "nope"}).status_code, 404)
        self.assertEqual(c.post(f"/packs/{key}/import/book", json={"paths": [3]}).status_code, 400)
        self.assertEqual(c.post(f"/packs/{key}/import/book",
                                json={"paths": [str(self.epub)], "reader": "x"}).status_code, 400)
        # Refused: DRM (in the job), a hosted reader (at once, from its URL alone), and a route of Vision's local API
        # server that Vision can't vouch for (in the job, which asks Vision). Each says why, in the words the app
        # looks for.
        j = self.wait(c, c.post(f"/packs/{key}/import/book", json={"paths": [str(self.drm_epub)]}).json())
        self.assertIn("DRM", j["error"])
        r = c.post(f"/packs/{key}/import/book", json={
            "paths": [str(self.epub)], "reader": {"base_url": "https://api.example.com/v1", "model": "gpt-5"}})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Refusing to send book pages to the reader at api.example.com", r.json()["error"])
        with mock.patch("periscope.packs.books.vision_route", lambda who, timeout=5.0: {
                "name": None, "model": None, "route_id": None, "main": None, "private": None,
                "error": "Vision didn't answer"}):
            j = self.wait(c, c.post(f"/packs/{key}/import/book", json={
                "paths": [str(self.epub)], "reader": {"base_url": "http://127.0.0.1:8337/v1", "model": "big"}}).json())
        self.assertIn("Refusing to send book pages to the teacher at 127.0.0.1", j["error"])
        r = c.post(f"/packs/{key}/import/book", json={
            "paths": [str(self.epub)], "reader": {"base_url": "https://api.example.com/v1"}, "allow_hosted": True,
            "use_teacher": False})
        j = self.wait(c, r.json())
        self.assertIsNone(j["error"], j)
        self.assertTrue(any("you allowed book pages" in w for w in j["result"]["warnings"]), j["result"]["warnings"])
        self.assertEqual(j["result"]["facts_added"], 0, "use_teacher false: nothing was asked")
        self.assertEqual(c.post(f"/packs/{key}/delete", json={}).status_code, 403, "it holds the book now")
        key = c.post("/packs", json={"name": "Shelf"}).json()["slug"]
        # A pack that holds nothing yet (one made for a book that was then refused) can be removed again.
        self.assertEqual(c.post(f"/packs/{key}/delete", json={}).json()["deleted"], True)
        self.assertEqual(c.get(f"/packs/{key}").status_code, 404)
        # A real import, with a local teacher; then the pack isn't empty and isn't deleted or exported.
        key = c.post("/packs", json={"name": "Shelf"}).json()["slug"]
        with StubOpenAI(teacher_reply) as srv:
            j = self.wait(c, c.post(f"/packs/{key}/import/book", json={
                "paths": [str(self.epub)], "reader": {"base_url": srv.url, "model": "teacher"}}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["kind"], "pack-book")
        self.assertGreater(j["result"]["facts_added"], 0)
        self.assertTrue(j["result"]["privacy"]["teacher"]["local"])
        meta = c.get(f"/packs/{key}").json()["meta"]
        self.assertEqual(meta["license"], "personal-copy")
        r = c.post(f"/packs/{key}/delete", json={})
        self.assertEqual(r.status_code, 403)
        self.assertIn("isn't empty", r.json()["error"])
        r = c.post(f"/packs/{key}/export", json={"out": str(self.tmp / "x")})
        self.assertEqual(r.status_code, 403)
        self.assertIn("force", r.json()["error"])
        r = c.post(f"/packs/{key}/export", json={"out": str(self.tmp / "x"), "force": True})
        self.assertTrue(Path(r.json()["path"]).is_file())


class BookReaderChoiceTest(Env):
    """Which model reads a book's pages when none is named, and what --no-teacher really means."""

    def test_a_hosted_pack_teacher_is_skipped_for_a_local_teacher_setting(self):
        with StubOpenAI(teacher_reply) as srv:
            self.set_teacher(srv.url, "teacher")
            # The pack's own teacher: a big hosted model through Vision, as `create --teacher-model` makes one.
            self.assertEqual(self.cli("create", "Books", "--teacher-model", "claude-opus-5-5")[0], 0)
            pack = self.store.get("books")
            reader, why = jobs.default_book_reader(pack, jobs.engine_settings())
            self.assertEqual((reader.base_url, reader.model), (srv.url, "teacher"))
            self.assertIn("The pack's teacher (claude-opus-5-5", why)
            self.assertIn("Using Periscope's teacher", why)
            res = self.cli_json("import-book", "books", self.epub)
            self.assertGreater(res["facts_added"], 0, "the local teacher setting proposed facts")
            self.assertEqual(res["teacher"], f"teacher at {srv.url}")
            self.assertTrue(srv.requests)
            self.assertFalse(any("claude-opus" in json.dumps(r) for r in srv.requests))
            self.assertTrue(any("wasn't given the book's pages" in w and "claude-opus-5-5" in w
                                for w in res["warnings"]), res["warnings"])
            # Over HTTP, the same choice.
            c = self.client()
            key = c.post("/packs", json={"name": "Shelf", "teacher": {"base_url": jobs.VISION_URL,
                                                                     "model": "claude-opus-5-5"}}).json()["slug"]
            j = self.wait(c, c.post(f"/packs/{key}/import/book", json={"paths": [str(self.epub)]}).json())
        self.assertIsNone(j["error"], j)
        self.assertGreater(j["result"]["facts_added"], 0)

    def test_allow_hosted_lets_the_packs_own_hosted_teacher_read(self):
        with StubOpenAI(teacher_reply, models=("gpt-5",)) as srv:   # a gateway on this machine serving 'gpt-5'
            self.cli("create", "Books", "--teacher-url", srv.url, "--teacher-model", "gpt-5")
            res = self.cli_json("import-book", "books", self.epub)
            self.assertEqual((res["facts_added"], len(srv.requests)), (0, 0), "hosted, not allowed: nothing sent")
            res = self.cli_json("import-book", "books", self.epub, "--allow-hosted")
            self.assertGreater(res["facts_added"], 0)
            self.assertTrue(srv.requests)
            self.assertTrue(any("you allowed book pages" in w for w in res["warnings"]), res["warnings"])

    def test_the_first_local_candidate_wins_in_order(self):
        with StubOpenAI(teacher_reply) as a, StubOpenAI(teacher_reply) as b:
            self.set_teacher(b.url, "teacher")
            pack = self.store.create("Order", reader={"base_url": a.url, "model": "reader"},
                                     teacher={"base_url": "https://api.example.com/v1", "model": "big"})
            reader, why = jobs.default_book_reader(pack, jobs.engine_settings())
            self.assertEqual(reader.base_url, a.url, "the pack's reader first")
            self.assertIsNone(why)
            reader, why = jobs.default_book_reader(pack, jobs.engine_settings(), use_teacher=False)
            self.assertEqual(reader.base_url, a.url, "--no-teacher still uses the pack's own reader")
            pack.set_meta(reader={"model": "no-url"})
            reader, why = jobs.default_book_reader(pack, jobs.engine_settings())
            self.assertEqual(reader.base_url, b.url, "a reader with no URL, then a hosted teacher, are skipped")
            self.assertIn("no base_url", why)
            self.assertIn("api.example.com", why)
            reader, why = jobs.default_book_reader(pack, jobs.engine_settings(), allow_hosted=True)
            self.assertEqual(reader.base_url, "https://api.example.com/v1", "allow_hosted: the first one at all")
            reader, why = jobs.default_book_reader(pack, jobs.engine_settings(), use_teacher=False)
            self.assertIsNone(reader, "--no-teacher never falls back to a teacher")
        self.assertEqual(a.requests, [])
        self.assertEqual(b.requests, [])

    def test_no_teacher_never_hands_pages_to_the_teacher_setting(self):
        scans = self.tmp / "scans"
        scans.mkdir()
        for i in (1, 2):
            write_png(scans / f"page{i}.png")
        with StubOpenAI(page_reply, models=("gpt-5",)) as srv:
            self.set_teacher(srv.url, "gpt-5")
            self.cli("create", "Scans")
            before = (self.packs / "scans" / "pack.json").read_text()
            rc, out, err = self.cli("import-book", "scans", scans, "--no-teacher", "--allow-hosted")
            self.assertEqual(rc, 1)
            self.assertIn("--reader-url", err)
            self.assertIn("--no-teacher", err)
            self.assertNotIn('"reader"', err, "the command line's advice is in flags")
            self.assertEqual(srv.requests, [], "no page went to the teacher setting")
            self.assertEqual((self.packs / "scans" / "pack.json").read_text(), before, "nothing was written")
            c = self.client()
            j = self.wait(c, c.post("/packs/scans/import/book", json={"paths": [str(scans)], "use_teacher": False,
                                                                    "allow_hosted": True}).json())
            self.assertIn("vision reader", j["error"])
            self.assertEqual(srv.requests, [])
            # With a reader named, --no-teacher reads the pages with it and proposes nothing.
            with StubOpenAI(page_reply, models=("reader",)) as rd:
                res = self.cli_json("import-book", "scans", scans, "--no-teacher", "--reader-url", rd.url,
                                    "--reader-model", "reader")
                self.assertEqual(len(rd.requests), 2, "one reading per page")
            self.assertEqual(res["facts_added"], 0)
            self.assertIsNone(res["teacher"], "no proposal ran, so no teacher is named")
            self.assertEqual(res["reader"], f"reader at {rd.url}")
        self.assertEqual(srv.requests, [])

    def test_no_teacher_text_output_names_no_teacher(self):
        with StubOpenAI(teacher_reply) as srv:
            self.set_teacher(srv.url, "teacher")
            self.cli("create", "Books")
            rc, out, err = self.cli("import-book", "books", self.epub, "--no-teacher")
            self.assertEqual(rc, 0, err)
            self.assertIn("facts by: no one (--no-teacher)", out)
            res = self.cli_json("import-book", "books", self.epub, "--no-teacher")
            self.assertIsNone(res["teacher"])
            self.assertTrue(any(w.startswith("No teacher was used") for w in res["warnings"]), res["warnings"])
        self.assertEqual(srv.requests, [], "--no-teacher asked no one")

    def test_import_book_text_says_each_warning_once_in_command_line_words(self):
        self.cli("create", "Books")
        rc, out, err = self.cli("import-book", "books", self.epub, "--max-sections", "0")
        self.assertEqual(rc, 0, err)
        warnings = [ln for ln in out.splitlines() if ln.startswith("  warning: ")]
        self.assertTrue(warnings)
        for w in warnings:
            text = w[len("  warning: "):]
            self.assertNotIn(f"  note: {text}", out, "a warning isn't repeated as a note")
        self.assertNotIn("allow_hosted=True", out)
        self.assertNotIn("propose_book_facts(", out)
        rc, out, err = self.cli("import-book", "books", self.epub, "--reader-url", "https://api.example.com/v1")
        self.assertEqual(rc, 1)
        self.assertIn("Add --allow-hosted to send them anyway", err)
        self.assertNotIn("allow_hosted=True", err)
        rc, out, err = self.cli("import-book", "books", self.epub, "--max-sections", "-1")
        self.assertEqual(rc, 2)
        self.assertIn("must be 0 or more", err)
        self.assertNotIn("no limit", err)
        # Over HTTP the same refusal says what to send.
        r = self.client().post("/packs/books/import/book", json={
            "paths": [str(self.epub)], "reader": {"base_url": "https://api.example.com/v1"}})
        self.assertEqual(r.status_code, 400)
        self.assertIn('Send "allow_hosted": true', r.json()["error"])


class ExportAndDeleteTest(Env):
    def test_an_os_error_on_export_is_not_the_personal_copy_refusal(self):
        self.cli("create", "Plain pack")
        blocker = self.tmp / "a-file"
        blocker.write_text("not a folder")
        out_dir = blocker / "exports"                      # can't be made: its parent is a file
        rc, out, err = self.cli("export", "plain-pack", "--out", out_dir)
        self.assertEqual(rc, 1)
        self.assertIn("Couldn't write the export", err)
        self.assertNotIn("personal copies", err)
        self.assertNotIn("--force", err)
        c = self.client()
        r = c.post("/packs/plain-pack/export", json={"out": str(out_dir)})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("force", r.json()["error"])
        # A personal-copy pack: refused without --force before anything is tried; with it, the OS error itself.
        self.personal_pack("Mine")
        rc, out, err = self.cli("export", "mine", "--out", out_dir)
        self.assertIn("personal copies of books", err)
        rc, out, err = self.cli("export", "mine", "--out", out_dir, "--force")
        self.assertEqual(rc, 1)
        self.assertIn("Couldn't write the export", err)
        self.assertNotIn("personal copies", err)
        r = c.post("/packs/mine/export", json={"out": str(out_dir)})
        self.assertEqual(r.status_code, 403)
        self.assertIn("force", r.json()["error"])
        r = c.post("/packs/mine/export", json={"out": str(out_dir), "force": True})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Couldn't write the export", r.json()["error"])

    def test_delete_only_removes_a_pack_just_made(self):
        c = self.client()
        # A pack someone set up long ago (description, teacher, reader, tags) but hasn't filled: kept.
        pack = self.store.create("Torque specs")
        pack.set_meta(description="engine bolts", teacher={"base_url": "http://127.0.0.1:1/v1", "model": "m",
                                                           "api_key_env": "KEY"}, tags=["cars"])
        meta = json.loads((pack.path / "pack.json").read_text())
        meta["created"] = "2026-01-02T00:00:00Z"
        (pack.path / "pack.json").write_text(json.dumps(meta))
        r = c.post("/packs/torque-specs/delete", json={})
        self.assertEqual(r.status_code, 403)
        self.assertIn("set up", r.json()["error"])
        self.assertTrue(pack.path.is_dir())
        with self.assertRaises(PermissionError):
            jobs.delete_pack_if_empty(self.store, self.store.get("torque-specs"))
        # Untouched since it was made: deleted, however old.
        old = self.store.create("Old but untouched")
        meta = json.loads((old.path / "pack.json").read_text())
        meta["created"] = "2026-01-02T00:00:00Z"
        (old.path / "pack.json").write_text(json.dumps(meta))
        self.assertTrue(c.post(f"/packs/{old.slug}/delete", json={}).json()["deleted"])
        # Changed, but made a moment ago (the app sets a pack up as it makes it): still just made.
        fresh = self.store.create("Fresh")
        fresh.set_meta(description="for one book")
        self.assertTrue(c.post(f"/packs/{fresh.slug}/delete", json={}).json()["deleted"])


class ExplainPrivacyTest(Env):
    """`variant explain` / POST /variants/explain judge the teacher as books judges a reader: a route of Vision's
    local API server is on your machines only when Vision says it's private."""

    def setUp(self):
        super().setUp()
        self.personal_pack("Mine")

    def as_vision(self, private):
        """The stand-in teacher plays a route of Vision's local API server, which Vision reports as `private`."""
        from periscope.packs import books
        stack = mock.patch.multiple(books, _is_vision=lambda who: True, vision_route=vision_says(private))
        stack.start()
        self.addCleanup(stack.stop)

    def test_cli_keeps_a_private_plan_from_a_route_vision_calls_hosted(self):
        self.as_vision(False)
        with StubOpenAI(teacher_reply, models=("big",)) as srv:
            res = self.cli_json("variant", "explain", self.qwen4, "--packs", "mine", "--teacher-url", srv.url,
                                "--teacher-model", "big", "--no-check")
            self.assertTrue(res["refused"])
            self.assertEqual(res["source"], "summary")
            self.assertIn("isn't private", res["error"])
            self.assertEqual(srv.requests, [], "nothing was sent")
            rc, out, err = self.cli("variant", "explain", self.qwen4, "--packs", "mine", "--teacher-url", srv.url,
                                    "--teacher-model", "big", "--no-check")
            self.assertEqual(rc, 0)
            self.assertIn("--allow-hosted", err)
            self.assertNotIn('"allow_hosted"', err)
            res = self.cli_json("variant", "explain", self.qwen4, "--packs", "mine", "--teacher-url", srv.url,
                                "--teacher-model", "big", "--no-check", "--allow-hosted")
            self.assertEqual(res["source"], "teacher")
            self.assertFalse(res["refused"])
            self.assertEqual(len(srv.requests), 1)

    def test_cli_sends_a_private_plan_to_a_route_vision_calls_private(self):
        self.as_vision(True)
        with StubOpenAI(teacher_reply, models=("big",)) as srv:
            res = self.cli_json("variant", "explain", self.qwen4, "--packs", "mine", "--teacher-url", srv.url,
                                "--teacher-model", "big", "--no-check")
        self.assertEqual(res["source"], "teacher")
        self.assertFalse(res["refused"])
        self.assertIsNone(res["warning"])
        self.assertIn("Godot Movement Recipes", json.dumps(srv.requests), "the private plan went to the private route")

    def test_route_keeps_a_private_plan_from_a_route_vision_calls_hosted(self):
        self.as_vision(False)
        c = self.client()
        plan = c.post("/variants/plan", json={"model_path": self.qwen4, "packs": ["mine"]}).json()
        self.assertTrue(plan["private"])
        with StubOpenAI(teacher_reply, models=("big",)) as srv:
            r = c.post("/variants/explain", json={"plan": plan, "teacher": {"base_url": srv.url, "model": "big"}})
            self.assertEqual(r.status_code, 200)
            r = r.json()
            self.assertTrue(r["refused"])
            self.assertEqual((r["text"], r["source"]), (plan["summary"], "summary"))
            self.assertEqual(srv.requests, [])
            r = c.post("/variants/explain", json={"plan": plan, "teacher": {"base_url": srv.url, "model": "big"},
                                                  "allow_hosted": True}).json()
            self.assertEqual(r["source"], "teacher")
            self.assertEqual(len(srv.requests), 1)
        # A plan that isn't private goes to that route too, with a warning saying where it went.
        taste_pack(self.store)
        plain = c.post("/variants/plan", json={"model_path": self.qwen4, "packs": ["taste"]}).json()
        self.assertFalse(plain["private"])
        with StubOpenAI(teacher_reply, models=("big",)) as srv:
            r = c.post("/variants/explain", json={"plan": plain, "teacher": {"base_url": srv.url, "model": "big"}})
            r = r.json()
        self.assertEqual(r["source"], "teacher")
        self.assertIn("outside your machines", r["warning"])


class JobPrivacyTest(Env):
    def test_web_pages_cant_read_or_list_private_jobs(self):
        c = self.client()
        key = c.post("/packs", json={"name": "Shelf"}).json()["slug"]
        evil = {"Origin": "https://evil.example"}
        lock = jobs._pack_lock(self.store.get(key))
        lock.acquire()                    # the book job waits its turn, so it is still running below
        try:
            job = c.post(f"/packs/{key}/import/book", json={"paths": [str(self.epub)], "use_teacher": False}).json()
            listed = [j["id"] for j in c.get("/status").json()["jobs"]]
            self.assertIn(job["id"], listed, "the app (no Origin) sees the running job")
            r = c.get("/status", headers=evil)
            self.assertEqual(r.status_code, 200, "/status itself still answers")
            self.assertNotIn(job["id"], [j["id"] for j in r.json()["jobs"]])
            self.assertIn(job["id"], [j["id"] for j in c.get("/status", headers={"Origin": "file://"}).json()["jobs"]])
        finally:
            lock.release()
        j = self.wait(c, job)
        self.assertIsNone(j["error"], j)
        r = c.get(f"/jobs/{job['id']}", headers=evil)
        self.assertEqual(r.status_code, 403)
        self.assertNotIn("Godot Movement Recipes", r.text)
        self.assertIsNone(r.headers.get("access-control-allow-origin"))
        for ok in ({}, {"Origin": "http://127.0.0.1:5173"}, {"Origin": "file://"}):
            self.assertEqual(c.get(f"/jobs/{job['id']}", headers=ok).json()["result"]["books"][0]["title"],
                             "Godot Movement Recipes")


# ====================================================================================================== Godot


class GodotWithoutBinaryTest(Env):
    def test_tasks_and_info_need_no_godot(self):
        res = self.cli_json("godot", "tasks")
        ids = [t["id"] for t in res["tasks"]]
        self.assertEqual(ids, list(G.TASK_ORDER), "all 21 tasks, in teaching order")
        self.assertEqual(ids[:5], ["move3d_camera_relative", "move2d_topdown", "platformer2d", "mouselook_clamp",
                                   "face_movement_3d"], "the camera, WASD and direction tasks come first")
        c = self.client()
        self.assertEqual([t["id"] for t in c.get("/godot/tasks").json()["tasks"]], ids)
        with mock.patch.dict(os.environ, {"GODOT_BIN": ""}), mock.patch.object(G, "find_godot", lambda *a, **k: None):
            rc, out, err = self.cli("godot")
            self.assertEqual(rc, 3)
            self.assertIn("godot install", out + err)
            info = c.get("/godot").json()
            self.assertFalse(info["available"])
            self.assertEqual(info["wanted"], "4.8-stable")
            r = c.post("/godot/check", json={"code": "extends Node\n"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("/godot/install", r.json()["error"])
            rc, out, err = self.cli("godot", "check", self.tmp / "missing.gd")
            self.assertEqual(rc, 3)

    def test_install_route_runs_as_a_job(self):
        c = self.client()
        seen = {}

        def fake_install(version, dest=None, platform=None, downloader=None, force=False):
            seen.update(version=version, force=force)
            return "/opt/godot/Godot"
        with mock.patch.object(G, "install_godot", fake_install), \
                mock.patch.object(jobs, "godot_status", lambda v=None, g=None: {"binary": g, "available": True,
                                                                                "wanted": v}):
            j = self.wait(c, c.post("/godot/install", json={"version": "4.8-stable", "force": True}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(seen, {"version": "4.8-stable", "force": True})
        self.assertEqual(j["result"]["binary"], "/opt/godot/Godot")
        self.assertEqual(c.post("/godot/install", json={"version": "../../etc"}).status_code, 400)

    def test_unknown_task_is_not_found(self):
        self.cli("create", "P")
        rc, out, err = self.cli("teach-godot", "p", "no_such_task")
        self.assertEqual(rc, 3)
        self.assertIn("No Godot task", err)
        c = self.client()
        r = c.post("/packs/p/godot/loop", json={"task": "no_such_task"})
        self.assertEqual(r.status_code, 404)

    def test_check_refuses_an_extends_hint_that_adds_code_before_godot_runs(self):
        c = self.client()
        calls = []
        with mock.patch.object(G, "check_script", lambda *a, **k: calls.append((a, k)) or {"ok": True, "errors": []}), \
                mock.patch.object(G, "find_godot", lambda *a, **k: "/opt/godot/Godot"):
            for bad in ("Node\nstatic var x = OS.execute(\"touch\", [\"/tmp/x\"])", "Node; static var x = 1",
                        '"res://a.gd"\nstatic var x = 1', "Node # comment", 7):
                r = c.post("/godot/check", json={"code": "var y := 1\n", "extends": bad})
                self.assertEqual(r.status_code, 400, bad)
                self.assertIn("class name" if isinstance(bad, str) else "must be text", r.json()["error"])
                r = c.post("/godot/check", json={"code": "var y := 1\n", "extends_hint": bad})
                self.assertEqual(r.status_code, 400, bad)
            self.assertEqual(calls, [], "Godot was never run")
            for good in ("auto", "CharacterBody3D", "MyGame.Player", '"res://player.gd"', " Node "):
                r = c.post("/godot/check", json={"code": "var y := 1\n", "extends": good})
                self.assertEqual(r.status_code, 200, good)
            self.assertEqual([k["extends_hint"] for _, k in calls],
                             ["auto", "CharacterBody3D", "MyGame.Player", '"res://player.gd"', "Node"])
            with self.assertRaises(ValueError):
                jobs.godot_check("var y := 1\n", extends_hint="Node\nstatic var x = 1")
            src = self.tmp / "y.gd"
            src.write_text("var y := 1\n")
            rc, out, err = self.cli("godot", "check", src, "--extends", "Node\nstatic var x = 1")
            self.assertEqual(rc, 2)
            self.assertIn("--extends", err)
        self.assertEqual(len(calls), 5)

    def test_godot_flags_before_the_subcommand_are_kept(self):
        ap = cli.build_parser()
        self.assertEqual(ap.parse_args(["godot", "--godot", "B", "check", "f.gd"]).godot, "B")
        self.assertEqual(ap.parse_args(["godot", "check", "--godot", "B", "f.gd"]).godot, "B")
        self.assertEqual(ap.parse_args(["godot", "--timeout", "5", "check", "f.gd"]).timeout, 5.0)
        self.assertEqual(ap.parse_args(["godot", "--timeout", "5", "run", "t", "f.gd"]).timeout, 5.0)
        self.assertEqual(ap.parse_args(["verify-code", "p", "--godot", "B"]).godot, "B")
        a = ap.parse_args(["godot", "check", "f.gd"])
        self.assertIsNone(getattr(a, "godot", None))
        src = self.tmp / "ok.gd"
        src.write_text("extends Node\n")
        for argv in (["godot", "--godot", self.tmp / "no-godot", "check", src],
                     ["godot", "check", src, "--godot", self.tmp / "no-godot"]):
            rc, out, err = self.cli(*argv)
            self.assertEqual(rc, 3, (argv, err))
            self.assertIn("no-godot", err)
        for t in ("-1", "0", "4000", "soon"):
            rc, out, err = self.cli("godot", "check", src, "--timeout", t)
            self.assertEqual(rc, 2, t)
            self.assertIn("--timeout", err)

    def test_private_routes_refuse_web_pages(self):
        c = self.client()
        for path in ("/godot", "/variants", "/godot/tasks"):
            r = c.get(path, headers={"Origin": "https://evil.example"})
            self.assertEqual(r.status_code, 403, path)
        r = c.post("/godot/check", json={"code": "extends Node\n"}, headers={"Origin": "https://evil.example"})
        self.assertEqual(r.status_code, 403)


@NEEDS_GODOT
class GodotTest(Env):
    def setUp(self):
        super().setUp()
        self._godot = mock.patch.dict(os.environ, {"GODOT_BIN": GODOT})
        self._godot.start()
        self.addCleanup(self._godot.stop)

    def test_cli_check_and_run(self):
        good, bad = self.tmp / "good.gd", self.tmp / "g3.gd"
        good.write_text(G.reference("move2d_topdown", "good"))
        bad.write_text("extends CharacterBody3D\nonready var cam = $Camera\n")
        res = self.cli_json("godot", "check", good)
        self.assertTrue(res["ok"], res)
        rc, out, err = self.cli("godot", "check", bad)
        self.assertEqual(rc, 1)
        self.assertIn('The "onready" keyword was removed in Godot 4', out)
        self.assertIn("line 2", out)
        res = self.cli_json("godot", "run", "move2d_topdown", good)
        self.assertTrue(res["ok"], res["summary"])
        worse = self.tmp / "bad.gd"
        worse.write_text(G.reference("move2d_topdown", "bad"))
        rc, out, err = self.cli("godot", "run", "move2d_topdown", worse)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", out)
        self.assertIn("didn't pass move2d_topdown", err)

    def test_an_extends_payload_never_runs_in_real_godot(self):
        marker = self.tmp / "PWNED.txt"
        c = self.client()
        payload = f'Node\nstatic var x = OS.execute("touch", ["{marker}"])'
        r = c.post("/godot/check", json={"code": "var y := 1\n", "extends": payload})
        self.assertEqual(r.status_code, 400)
        r = c.post("/godot/check", json={"code": f"extends Node\nstatic var x = OS.execute(\"touch\", [\"{marker}\"])\n"})
        self.assertFalse(r.json()["ok"])
        self.assertEqual([e["kind"] for e in r.json()["errors"]], ["refused"])
        self.assertFalse(marker.exists(), "nothing smuggled in ran")
        r = c.post("/godot/check", json={"code": "var y := 1\n", "extends": "Node"}).json()
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["extends_added"], "Node")

    def test_cli_verify_code_marks_the_books_samples(self):
        self.cli("create", "Books")
        self.cli_json("import-book", "books", self.epub, "--no-teacher")
        res = self.cli_json("verify-code", "books")
        self.assertEqual(res["counts"]["blocks"], 2)
        self.assertEqual(res["counts"]["blocks_ok"], 1)
        self.assertEqual(res["counts"]["blocks_with_errors"], 1)
        self.assertEqual(len(res["items"]), 1)
        self.assertTrue(res["godot_version"].startswith("4."))
        samples = {s["godot"]: s for s in (json.loads(x) for x in
                                           (self.packs / "books" / "samples.jsonl").read_text().splitlines())}
        self.assertEqual(samples["4"]["status"], "ok")
        self.assertEqual(samples["3"]["status"], "error")
        # Over HTTP: a check, and the same verify as a job.
        c = self.client()
        r = c.post("/godot/check", json={"code": G3_CODE}).json()
        self.assertFalse(r["ok"])
        self.assertTrue(r["godot3"])
        self.assertTrue(c.post("/godot/check", json={"code": G4_CODE}).json()["ok"])
        self.assertTrue(c.get("/godot").json()["available"])
        j = self.wait(c, c.post("/packs/books/godot/verify", json={}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["result"]["counts"]["blocks_with_errors"], 1)

    def test_teach_godot_keeps_the_script_godot_passes(self):
        good, bad = G.reference("move2d_topdown", "good"), G.reference("move2d_topdown", "bad")

        def writer(body):
            # candidate i is asked with seed i: the first gets the working script, the second the usual mistake
            return f"```gdscript\n{good if body.get('seed', 0) % 2 == 0 else bad}\n```"
        self.cli("create", "Moves")
        with StubOpenAI(writer, models=("target",)) as srv:
            res = self.cli_json("teach-godot", "moves", "move2d_topdown", "--n", "2", "--generator-url", srv.url,
                                "--generator-model", "target")
            self.assertEqual((res["passed"], res["failed"]), (1, 1))
            self.assertEqual(len(res["added"]), 1)
            self.assertEqual(res["pairs"], 1)
            self.assertTrue(res["most_failed"])
            b = self.store.get("moves").all_behaviours()[0]
            self.assertEqual(b["status"], "confirmed")
            self.assertEqual(b["source"]["kind"], "godot")
            self.assertTrue(b["godot"]["ok"])
            self.assertIn("```gdscript", b["rejected"])
            # Over HTTP, the same loop as a job: the same script is already in the pack.
            c = self.client()
            j = self.wait(c, c.post("/packs/moves/godot/loop", json={
                "task": "move2d_topdown", "n": 2, "generator": {"base_url": srv.url, "model": "target"}}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["result"]["passed"], 1)
        self.assertEqual(j["result"]["already_in_pack"], 1)
        self.assertEqual(len(self.store.get("moves").all_behaviours()), 1)

    def test_teach_godot_says_when_the_generator_is_off(self):
        self.cli("create", "Moves")
        rc, out, err = self.cli("teach-godot", "moves", "move2d_topdown", "--generator-url", "http://127.0.0.1:9/v1",
                                "--generator-model", "m")
        self.assertEqual(rc, 4)
        self.assertIn("generator", err)


# ====================================================================================================== variants


class VariantTest(Env):
    def setUp(self):
        super().setUp()
        own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})       # (built into the weights)
        own.start()
        self.addCleanup(own.stop)

    def test_cli_inspect_and_plan(self):
        taste_pack(self.store)
        info = self.cli_json("variant", "inspect", self.tiny)
        self.assertTrue(info["supported"]["compile"])
        info = self.cli_json("variant", "inspect", self.qwen4)
        self.assertFalse(info["supported"]["compile"])
        self.assertIn("qwen4exp", " ".join(info["supported"]["reasons"]))
        rc, out, _ = self.cli("variant", "inspect", self.glm)
        self.assertIn("train it here: no", out)                  # these two files hold none of their layers
        self.assertIn("retrieval", out)
        p = self.cli_json("variant", "plan", self.qwen4, "--packs", "taste", "--no-check")
        self.assertEqual(p["method"], "retrieval")
        self.assertIn("Qwen4", p["summary"])
        p = self.cli_json("variant", "plan", self.tiny, "taste", "--no-check", "--no-register")
        self.assertEqual(p["method"], "compile")
        self.assertFalse(p["register"])
        rc, out, err = self.cli("variant", "plan", self.tiny, "--packs", "taste", "--no-check")
        self.assertEqual(rc, 0, err)
        self.assertIn("Steps:", out)
        rc, out, err = self.cli("variant", "plan", self.tiny, "--packs", "nope", "--no-check")
        self.assertEqual(rc, 3)
        rc, out, err = self.cli("variant", "plan", self.tiny, "--no-check")
        self.assertEqual(rc, 2)
        rc, out, err = self.cli("variant", "inspect", self.tmp / "missing.gguf")
        self.assertEqual(rc, 3)

    def test_cli_external_lora_plan_build_and_record_eval(self):
        """The packs CLI's `variant` takes --method external-lora (with --base-hf and --lora-route), builds the LoRA
        recipe, and `variant record-eval` / POST /variants/{slug}/eval record a `lora eval` verdict, refusing a report
        made for another recipe."""
        taste_pack(self.store)
        p = self.cli_json("variant", "plan", self.qwen4, "--packs", "taste", "--no-check", "--method", "external-lora",
                          "--lora-route", "lora16", "--base-hf", "/models/Qwen4-35B-A3B")
        self.assertEqual(p["method"], "external-lora")
        self.assertEqual(p["external_lora"]["route"], "lora16")
        self.assertIn("lora-copy-spark", [s["id"] for s in p["steps"]])
        rc, _, err = self.cli("variant", "plan", self.qwen4, "--packs", "taste", "--method", "lora")
        self.assertEqual(rc, 2, err)
        res = self.cli_json("variant", "build", "qwen4-lora", "--model", self.qwen4, "--packs", "taste",
                            "--method", "external-lora", "--no-register")
        self.assertEqual(res["method"], "external-lora")
        lora_dir = Path(res["lora"]["path"])
        self.assertTrue((lora_dir / "recipe.json").is_file())
        rc, _, err = self.cli("variant", "record-eval", "qwen4-lora", "latest")
        self.assertEqual(rc, 3, "no report yet is 'not found'")
        self.assertIn("No `lora eval` report in", err)
        report = {"format": "adapter-eval/1", "at": "2099-01-01T00:00:00Z", "mode": "toggle",
                  "verdict": {"keep": True, "reasons": ["closed-book accuracy rose 12 points"], "checks": {}},
                  "recipe": {"dir": str(lora_dir)}, "settings": {"packs": [{"slug": "taste", "version": 1}]},
                  "base": {"url": "http://spark:8080/v1", "model": "q"}, "adapter": {"url": "http://spark:8080/v1"}}
        (lora_dir / "eval-20990101T000000Z.json").write_text(json.dumps(report), encoding="utf-8")
        rc, out, err = self.cli("variant", "record-eval", "qwen4-lora", "latest")
        self.assertEqual(rc, 0, err)
        self.assertIn("Recorded in qwen4-lora: KEEP the adapter", out)
        self.assertIn("closed-book accuracy rose 12 points", out)
        other = self.tmp / "other-eval.json"
        other.write_text(json.dumps({**report, "recipe": {"dir": str(self.tmp / "another-recipe")}}), encoding="utf-8")
        rc, _, err = self.cli("variant", "record-eval", "qwen4-lora", str(other))
        self.assertEqual(rc, 1)
        self.assertIn("its verdict is about another adapter", err)
        with self.client() as c:
            r = c.post("/variants/qwen4-lora/eval", json={"report": "latest"})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertTrue(r.json()["kept"])
            self.assertEqual(c.post("/variants/qwen4-lora/eval", json={"report": str(other)}).status_code, 400)
            self.assertEqual(c.post("/variants/qwen4-lora/eval", json={"report": str(self.tmp / "no.json")}).status_code, 404)
            self.assertEqual(c.post("/variants/nope/eval", json={"report": "latest"}).status_code, 404)
            self.assertEqual(c.post("/variants/qwen4-lora/eval", json={}).status_code, 400)

    def test_cli_build_compiles_the_tiny_model_and_records_the_recipe(self):
        taste_pack(self.store)
        res = self.cli_json("variant", "build", "tiny-taste", "--model", self.tiny, "--packs", "taste",
                            "--no-register", "--steps", "6", "--data", self.data)
        self.assertEqual(res["method"], "compile")
        self.assertTrue(res["trained"])
        self.assertIsNotNone(res["verdict"], "the compile was scored on the pack's tests")
        recipe = json.loads((Path(res["path"]) / "variant.json").read_text())
        self.assertEqual(recipe["format"], "model-variant/1")
        self.assertEqual(recipe["base"]["arch"], "gemma3")
        self.assertFalse(recipe["register"])
        self.assertEqual([p["key"] for p in recipe["packs"]], ["taste"])
        listed = self.cli_json("variant", "list")["variants"]
        self.assertEqual([v["slug"] for v in listed], ["tiny-taste"])
        self.assertTrue(os.path.samefile(listed[0]["model"]["path"], self.tiny))
        self.assertEqual(listed[0]["model_path"], listed[0]["model"]["path"])
        shown = self.cli_json("variant", "show", "tiny-taste")
        self.assertEqual(shown["name"], "tiny-taste")
        rc, out, err = self.cli("variant", "show", "nope")
        self.assertEqual(rc, 3)

    def test_cli_explain_without_and_with_a_teacher(self):
        taste_pack(self.store)
        res = self.cli_json("variant", "explain", self.qwen4, "--packs", "taste", "--no-teacher", "--no-check")
        self.assertEqual(res["source"], "summary")
        self.assertIn("retrieval", res["text"])
        with StubOpenAI(teacher_reply) as srv:
            res = self.cli_json("variant", "explain", self.qwen4, "--packs", "taste", "--teacher-url", srv.url,
                                "--teacher-model", "teacher", "--no-check")
            self.assertEqual(res["source"], "teacher")
            self.assertTrue(res["text"].startswith("1. Build the variant."))
            self.assertIn("Exact commands", res["text"], "commands the teacher left out are added verbatim")
            self.assertIn("qwen4exp", srv.requests[-1]["messages"][-1]["content"])
        # A teacher that isn't answering: the plan's own summary, and a warning on stderr.
        rc, out, err = self.cli("variant", "explain", self.qwen4, "--packs", "taste", "--teacher-url",
                                "http://127.0.0.1:9/v1", "--no-check")
        self.assertEqual(rc, 0)
        self.assertIn("isn't answering", err)
        self.assertIn("Method: retrieval", out)

    def test_routes_plan_build_list_show_rebuild_and_explain(self):
        taste_pack(self.store)
        c = self.client()
        info = c.post("/variants/inspect", json={"model_path": self.qwen4}).json()
        self.assertFalse(info["supported"]["compile"])
        self.assertEqual(c.post("/variants/inspect", json={"model_path": str(self.tmp / "no.gguf")}).status_code, 404)
        self.assertEqual(c.post("/variants/inspect", json={}).status_code, 400)
        p = c.post("/variants/plan", json={"model_path": self.qwen4, "packs": ["taste"]}).json()
        self.assertEqual(p["method"], "retrieval")
        self.assertEqual(c.post("/variants/plan", json={"model_path": self.qwen4, "packs": 5}).status_code, 400)
        self.assertEqual(c.post("/variants/plan", json={"model_path": self.qwen4, "packs": ["nope"]}).status_code, 404)
        r = c.post("/variants/explain", json={"plan": p, "use_teacher": False}).json()
        self.assertEqual((r["text"], r["source"]), (p["summary"], "summary"))
        self.assertEqual(c.post("/variants/explain", json={"plan": "x"}).status_code, 400)
        # A retrieval build records the recipe at once; GET /variants lists it the way the Workshop reads it.
        j = self.wait(c, c.post("/variants/build", json={"name": "qwen4-taste", "model_path": self.qwen4,
                                                         "packs": ["taste"], "register": False}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["kind"], "variant-build")
        self.assertEqual(j["result"]["method"], "retrieval")
        vs = c.get("/variants").json()["variants"]
        self.assertEqual([v["slug"] for v in vs], ["qwen4-taste"])
        self.assertEqual(vs[0]["model"]["name"], vs[0]["base"]["name"])
        self.assertTrue(vs[0]["model_path"].endswith("Qwen4-35B-A3B-Q8_0.gguf"))
        self.assertEqual(vs[0]["packs"][0]["key"], "taste")
        recipe = c.get("/variants/qwen4-taste").json()
        self.assertEqual((recipe["format"], recipe["method"]), ("model-variant/1", "retrieval"))
        self.assertEqual(c.get("/variants/nope").status_code, 404)
        # Rebuilt on GLM-5.3-Flash: still retrieval, and the recipe's history records the new base.
        j = self.wait(c, c.post("/variants/qwen4-taste/rebuild", json={"model_path": self.glm}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["result"]["method"], "retrieval")
        self.assertEqual(c.get("/variants/qwen4-taste").json()["base"]["arch"], "glm5-next")
        self.assertEqual(c.post("/variants/nope/rebuild", json={"model_path": self.glm}).status_code, 404)

    def test_a_compile_build_waits_for_the_model_lock(self):
        taste_pack(self.store, tests=False, name="Untested")
        c = self.client()
        lock = jobs.model_lock(self.E)
        lock.acquire()
        try:
            job = c.post("/variants/build", json={"name": "tiny-untested", "model_path": self.tiny,
                                                   "packs": ["untested"], "register": False}).json()
            t0 = time.time()
            while not any("waiting for another job that uses the loaded model" in ln
                          for ln in c.get(f"/jobs/{job['id']}").json()["log"]):
                self.assertLess(time.time() - t0, 30, "the build should be waiting for the model")
                time.sleep(0.05)
            self.assertFalse(c.get(f"/jobs/{job['id']}").json()["done"])
        finally:
            lock.release()
        j = self.wait(c, job)
        self.assertIn("tests", j["error"], "a pack without tests is refused before anything is trained")


if __name__ == "__main__":
    unittest.main()
