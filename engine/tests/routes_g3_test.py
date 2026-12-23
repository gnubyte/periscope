"""The engine's HTTP routes for the Godot tiers, benchmarks, private LoRA recipes and cloud training (server.py with
packs/jobs.py), driven with fastapi's TestClient and no network: the manual and the demo projects come from
tests/fixtures through stand-ins, model servers are tests/stub_openai.py, and cloud providers are an in-memory fake
registered here.

    cd engine && .venv/bin/python -W ignore -m unittest tests/routes_g3_test.py -v

GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 also runs the few tests that need a real Godot (a strict check,
the suite's references confirmed by Godot); they are skipped when it isn't set or isn't a working Godot 4.3+.
Everything else stubs Godot out or doesn't need it. Model servers and a stand-in for Vision's local API server
(FakeVision, which says whether its route is private) are small HTTP servers on 127.0.0.1. Nothing here ran against
Qwen4, GLM, a Spark or a real cloud service.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import godot as G  # noqa: E402
from periscope.packs import jobs  # noqa: E402
from periscope.packs.pack import PackStore  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

MANUAL_FIX = HERE / "fixtures" / "godot_manual"
MANUAL_PAGES = {"tutorials/best_practices/scene_organization.rst": "scene_organization.rst",
                "tutorials/scripting/gdscript/gdscript_styleguide.rst": "gdscript_styleguide.rst",
                "tutorials/physics/using_character_body_2d.rst": "using_character_body_2d.rst",
                "tutorials/physics/physics_introduction.rst": "physics_introduction.rst"}
EVIL = {"Origin": "https://evil.example"}

GODOT3_BUTTON = """extends Button

func _ready():
\tconnect("pressed", self, "_on_pressed")

func _on_pressed():
\tprint("hi")
"""


def godot_usable() -> str | None:
    """$GODOT_BIN when it is a working Godot 4.3+ program, else None (the Godot tests are skipped)."""
    b = os.environ.get("GODOT_BIN")
    if not b or not Path(b).is_file():
        return None
    return b if G.godot_info(b).get("available") else None


GODOT = godot_usable()
NEEDS_GODOT = unittest.skipUnless(GODOT, "set GODOT_BIN to a Godot 4.3+ binary to run the tests that need Godot")


def manual_data(version="4.8-stable", pages=None, **_kw) -> dict:
    """What godot_manual.fetch_pages returns for the fixture pages (pages it doesn't have are "missing")."""
    want = list(pages) if pages else list(MANUAL_PAGES)
    have = {p: (MANUAL_FIX / MANUAL_PAGES[p]).read_text(encoding="utf-8") for p in want if p in MANUAL_PAGES}
    return {"version": version, "branch": "4.8", "pages": have, "missing": [p for p in want if p not in have],
            "failed": [], "errors": [], "urls": {}, "discovered": [], "from_cache": 0, "downloaded": 0}


# ====================================================================================================== the base case


class Env(unittest.TestCase):
    """Each test gets its own pack folder ($KNOWLEDGE_PACKS), data folder ($PERISCOPE_DATA: no settings.json, no
    credentials) and cache ($PERISCOPE_CACHE); the engine's routes see the same folders."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-g3-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.packs = self.tmp / "packs"
        self.data = self.tmp / "data"
        self.cache = self.tmp / "cache"
        self.packs.mkdir()
        keys = ("KNOWLEDGE_PACKS", "PERISCOPE_DATA", "PERISCOPE_CACHE", "PERISCOPE_ALLOWED_ORIGINS")
        saved = {k: os.environ.get(k) for k in keys}

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)
        os.environ.update(KNOWLEDGE_PACKS=str(self.packs), PERISCOPE_DATA=str(self.data),
                          PERISCOPE_CACHE=str(self.cache))
        os.environ.pop("PERISCOPE_ALLOWED_ORIGINS", None)
        self.store = PackStore([self.packs])

    def client(self):
        from fastapi.testclient import TestClient
        from periscope import server
        from periscope.engine import Engine
        old = server.E
        server.E = Engine(str(self.data))
        self.addCleanup(setattr, server, "E", old)
        self.E = server.E
        return TestClient(server.app, raise_server_exceptions=False)

    def wait(self, c, job: dict, timeout: float = 300) -> dict:
        self.assertIn("id", job, job)
        t0 = time.time()
        while True:
            j = c.get(f"/jobs/{job['id']}").json()
            if j["done"]:
                return j
            if time.time() - t0 > timeout:
                raise TimeoutError(j)
            time.sleep(0.05)

    def done(self, c, r, timeout: float = 300) -> dict:
        """The finished job a route started, failing the test (with the job's error) if it failed."""
        self.assertEqual(r.status_code, 200, r.text)
        j = self.wait(c, r.json(), timeout)
        self.assertIsNone(j["error"], j)
        return j["result"]

    def make_pack(self, c, name: str) -> str:
        r = c.post("/packs", json={"name": name})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["slug"]

    def personal(self, slug: str):
        """Mark a pack as holding a personal copy of a book (what books.import_book records)."""
        pack = self.store.get(slug)
        pack.meta["license"] = "personal-copy"
        pack.touch("test", "marked as a personal copy")
        return pack


def post_json(c, path: str, body: dict):
    """POST `body` as JSON text written by Python's json (NaN and Infinity as JSON's NaN/Infinity literals, which
    httpx refuses to write but a client can send)."""
    return c.post(path, content=json.dumps(body), headers={"Content-Type": "application/json"})


def no_godot():
    """No Godot anywhere: $GODOT_BIN unset and find_godot finding nothing."""
    return mock.patch.multiple(G, find_godot=lambda *a, **k: None)


# ====================================================================================================== the Godot tiers


class ManualSeedTest(Env):
    def test_seeds_the_manual_into_the_docs_pack_as_a_job(self):
        from periscope.packs import godot_manual as GM
        c = self.client()
        with mock.patch.object(GM, "fetch_pages", manual_data), mock.patch.object(GM, "godot_checker",
                                                                                   lambda *a, **k: None):
            res = self.done(c, c.post("/packs/seed/godot-manual", json={"version": "4.8-stable"}))
            self.assertEqual(res["name"], "Godot 4.8 (official docs)")
            self.assertGreater(res["facts_added"], 0)
            self.assertGreater(res["samples_added"], 0)
            self.assertFalse(res["checked"], "no Godot: the samples were stored unchecked")
            self.assertTrue(any("no Godot was found" in n for n in res["report"]["notes"]), res["report"]["notes"])
            self.assertIn("(manual)", res["summary_line"])
            self.assertEqual(sorted(res["fetch"]["found"]), sorted(MANUAL_PAGES))
            again = self.done(c, c.post("/packs/seed/godot-manual", json={}))
            self.assertEqual(again.get("facts_added", 0), 0, "a rerun adds nothing")
            self.assertEqual(again["slug"], res["slug"])
            # the pack is listed like any other
            self.assertIn(res["slug"], [p["slug"] for p in c.get("/packs").json()["packs"]])

    def test_refuses_bad_bodies_before_anything_runs(self):
        c = self.client()
        for body, word in (({"version": "../../etc"}, "version"), ({"pages": ["../../secret.rst"]}, "pages"),
                           ({"pages": ["/etc/passwd.rst"]}, "pages"), ({"pages": 3}, "pages"),
                           ({"control_frac": 2}, "control_frac"), ({"max_rules": 0}, "max_rules"),
                           ({"discover": "maybe"}, "discover")):
            r = c.post("/packs/seed/godot-manual", json=body)
            self.assertEqual(r.status_code, 400, body)
            self.assertIn(word, r.json()["error"])
        self.assertEqual(c.get("/status").json()["jobs"], [], "no job was started")

    def test_a_pack_of_yours_with_the_same_name_needs_into_existing(self):
        from periscope.packs import godot_manual as GM
        c = self.client()
        self.make_pack(c, "Godot 4.8 (official docs)")
        with mock.patch.object(GM, "fetch_pages", manual_data), mock.patch.object(GM, "godot_checker",
                                                                                   lambda *a, **k: None):
            j = self.wait(c, c.post("/packs/seed/godot-manual", json={}).json())
            self.assertIn("into_existing", j["error"])
            self.done(c, c.post("/packs/seed/godot-manual", json={"into_existing": True}))

    def test_propose_needs_a_teacher_that_answers(self):
        c = self.client()
        slug = self.make_pack(c, "Docs")
        r = c.post(f"/packs/{slug}/godot-manual/propose", json={"teacher": {"base_url": "http://127.0.0.1:9/v1"}})
        j = self.wait(c, r.json())
        self.assertIn("isn't answering", j["error"])
        self.assertEqual(c.post(f"/packs/{slug}/godot-manual/propose", json={"teacher": "x"}).status_code, 400)
        self.assertEqual(c.post("/packs/nope/godot-manual/propose", json={}).status_code, 404)


class DemosSeedTest(Env):
    def fetch(self):
        from godot_demos_test import CAM, PLAT, REF, FixtureCloner
        from periscope.packs import godot_demos as GDm
        real = GDm.fetch
        cache = self.tmp / "demo-cache"

        def fetch(version, demos=None, **kw):
            return real(version, dest=cache, ref=REF, demos=[PLAT, CAM] if demos is None else demos,
                        cloner=FixtureCloner())
        return mock.patch.object(GDm, "fetch", fetch)

    def test_imports_the_demos_without_godot_when_asked(self):
        c = self.client()
        with self.fetch():
            res = self.done(c, c.post("/packs/seed/godot-demos", json={"verify": False}))
        self.assertEqual(res["name"], "Godot 4.8 (official demos)")
        self.assertEqual(sorted(res["demos"]), ["2d/tiny_platformer", "3d/tiny_camera"])
        self.assertGreater(res["samples_added"], 0)
        self.assertEqual(res["ref"], "4.7-test")
        self.assertIn("report", res)
        self.assertEqual(self.store.get(res["slug"]).name, "Godot 4.8 (official demos)")

    def test_pack_is_taken_as_the_command_line_takes_it(self):
        # tier-api.md's body names the pack by its name, like --pack "Godot 4.8 (official demos)"
        c = self.client()
        body = {"version": "4.8-stable", "demos": "curated", "pack": "Godot 4.8 (official demos)", "verify": False}
        with self.fetch():
            res = self.done(c, c.post("/packs/seed/godot-demos", json=body))
            self.assertEqual(res["name"], "Godot 4.8 (official demos)")
            again = self.done(c, c.post("/packs/seed/godot-demos", json=body))
            self.assertEqual(again["slug"], res["slug"], "the pack of that name, now that it exists")
            by_slug = self.done(c, c.post("/packs/seed/godot-demos", json={"pack": res["slug"], "verify": False}))
            self.assertEqual(by_slug["slug"], res["slug"])
            mine = self.done(c, c.post("/packs/seed/godot-demos", json={"pack": "My demos", "verify": False}))
        self.assertEqual(mine["name"], "My demos")
        self.assertNotEqual(mine["slug"], res["slug"])
        self.assertEqual(sorted(p.name for p in self.store.list()), ["Godot 4.8 (official demos)", "My demos"])

    def test_godot_3_refs_and_missing_godot_are_refused_up_front(self):
        c = self.client()
        r = c.post("/packs/seed/godot-demos", json={"ref": "3.5", "verify": False})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Godot 3", r.json()["error"])
        self.assertEqual(c.post("/packs/seed/godot-demos", json={"ref": "4.8; rm -rf /"}).status_code, 400)
        self.assertEqual(c.post("/packs/seed/godot-demos", json={"demos": 7}).status_code, 400)
        r = c.post("/packs/seed/godot-demos", json={"pack": "Mine", "name": "Theirs", "verify": False})
        self.assertEqual(r.status_code, 400)
        self.assertIn("once", r.json()["error"])
        with mock.patch.dict(os.environ, {"GODOT_BIN": ""}), no_godot():
            r = c.post("/packs/seed/godot-demos", json={})
        self.assertEqual(r.status_code, 503)
        self.assertIn("/godot/install", r.json()["error"])
        self.assertEqual(c.get("/status").json()["jobs"], [])


class GameFeelTest(Env):
    def test_seed_without_references_and_the_checklist(self):
        c = self.client()
        res = self.done(c, c.post("/packs/seed/game-feel", json={"with_references": False}))
        self.assertEqual(res["name"], "Game feel & 3Cs")
        self.assertGreater(res["facts_added"], 0)
        self.assertIsNone(res.get("references"))
        self.assertTrue(res["proposed"], "not confirmed without confirm or Godot")
        confirmed = self.done(c, c.post("/packs/seed/game-feel", json={"with_references": False, "confirm": True}))
        self.assertTrue(confirmed["confirmed"])
        r = c.get("/packs/game-feel/checklist")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("[ ]", body["text"])
        self.assertIn("camera", [t["id"] for t in body["topics"]])
        one = c.get("/packs/game-feel/checklist", params={"topic": "camera"}).json()
        self.assertLess(len(one["text"]), len(body["text"]))
        txt = c.get("/packs/game-feel/checklist", params={"format": "text"})
        self.assertTrue(txt.headers["content-type"].startswith("text/plain"))
        self.assertEqual(txt.text, body["text"])
        r = c.get("/packs/game-feel/checklist", params={"topic": "no-such-topic"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("topics are", r.json()["error"])

    def test_bad_bodies(self):
        c = self.client()
        for body in ({"confirm": "perhaps"}, {"control_frac": -1}, {"timeout": 0}, {"name": 3}):
            self.assertEqual(c.post("/packs/seed/game-feel", json=body).status_code, 400, body)


class GodotCheckLintTest(Env):
    def test_lint_needs_no_godot(self):
        c = self.client()
        with mock.patch.dict(os.environ, {"GODOT_BIN": ""}), no_godot():
            r = c.post("/godot/lint", json={"code": GODOT3_BUTTON})
        self.assertEqual(r.status_code, 200, r.text)
        res = r.json()
        self.assertTrue(res["has_errors"])
        self.assertIn("godot3_connect", [f["rule"] for f in res["findings"]])
        f = next(f for f in res["findings"] if f["rule"] == "godot3_connect")
        self.assertEqual(set(f), {"line", "rule", "severity", "message", "hint"})
        self.assertEqual(f["line"], 4)
        self.assertGreaterEqual(res["counts"]["error"], 1)
        self.assertIn("Fix:", res["text"])
        only = c.post("/godot/lint", json={"code": GODOT3_BUTTON, "rules": "untyped_function"}).json()
        self.assertEqual({f["rule"] for f in only["findings"]}, {"untyped_function"})
        snippet = c.post("/godot/lint", json={"code": "func _process(delta):\n\tposition += velocity\n",
                                              "base": "CharacterBody2D"}).json()
        self.assertIn("movement_without_delta", [f["rule"] for f in snippet["findings"]])
        for body, word in (({}, "code"), ({"code": " "}, "code"), ({"code": "x", "base": "Node\nstatic var y"}, "base"),
                           ({"code": "x", "rules": ["no_such_rule"]}, "no_such_rule"), ({"code": 5}, "code")):
            r = c.post("/godot/lint", json=body)
            self.assertEqual(r.status_code, 400, body)
            self.assertIn(word, r.json()["error"])

    def test_check_strict_and_lint_wiring(self):
        from periscope.packs import godot_strict as GS
        c = self.client()
        calls = []

        def fake_strict(code, **kw):
            calls.append(kw)
            return {"ok": False, "errors": [{"line": 2, "kind": "warning", "code": "UNTYPED_DECLARATION",
                                             "message": 'Variable "speed" has no static type.', "hint": "type it"}],
                    "warnings": [], "strict": {"level": kw["level"]}}
        plain = []
        with mock.patch.object(GS, "check_strict", fake_strict), \
                mock.patch.object(G, "check_script", lambda *a, **k: plain.append(k) or {"ok": True, "errors": []}), \
                mock.patch.object(G, "find_godot", lambda *a, **k: "/opt/godot/Godot"):
            code = "extends Node\nvar speed = 5.0\n"
            r = c.post("/godot/check", json={"code": code, "strict": "typed", "lint": True})
            self.assertEqual(r.status_code, 200, r.text)
            res = r.json()
            self.assertFalse(res["ok"])
            self.assertEqual(res["summary"], "typed: 1 error(s) (UNTYPED_DECLARATION)")
            self.assertIn("lint", res)
            self.assertEqual(set(res["lint"]), {"findings", "counts", "has_errors", "text"})
            self.assertEqual(calls[-1]["level"], "typed")
            c.post("/godot/check", json={"code": code, "strict": True})
            self.assertEqual(calls[-1]["level"], "typed")
            c.post("/godot/check", json={"code": code, "warn": {"unused_variable": 2}})
            self.assertEqual((calls[-1]["level"], calls[-1]["settings"]), ("off", {"unused_variable": 2}))
            c.post("/godot/check", json={"code": code, "strict": "all", "extends": "Node"})
            self.assertEqual((calls[-1]["level"], calls[-1]["extends_hint"]), ("all", "Node"))
            n = len(calls)
            for body, word in (({"strict": "very"}, "strict"), ({"strict": "typed", "warn": {"no_such": 2}}, "no_such"),
                               ({"strict": "typed", "warn": {"unused_variable": 7}}, "level"),
                               ({"strict": "typed", "lenient": True}, "lenient"), ({"warn": [1]}, "warn"),
                               ({"strict": "typed", "extends": "Node\nstatic var x = 1"}, "class name")):
                r = c.post("/godot/check", json={"code": code, **body})
                self.assertEqual(r.status_code, 400, body)
                self.assertIn(word, r.json()["error"])
            self.assertEqual(len(calls), n, "Godot never ran for a bad body")
            # without "strict" it is the plain check, as before
            r = c.post("/godot/check", json={"code": code, "lenient": True})
            self.assertEqual(r.json(), {"ok": True, "errors": []})
            self.assertTrue(plain[-1]["lenient"])
            self.assertEqual(len(calls), n)

    @NEEDS_GODOT
    def test_strict_check_with_real_godot(self):
        c = self.client()
        r = c.post("/godot/check", json={"code": "extends Node\nvar speed = 5.0\n", "strict": "typed"})
        self.assertEqual(r.status_code, 200, r.text)
        res = r.json()
        self.assertFalse(res["ok"])
        self.assertEqual(res["errors"][0]["code"], "UNTYPED_DECLARATION")
        self.assertIn("typed:", res["summary"])
        ok = c.post("/godot/check", json={"code": "extends Node\nvar speed := 5.0\n", "strict": "typed"}).json()
        self.assertTrue(ok["ok"], ok)


class ReferencesTest(Env):
    def test_references_without_godot_are_proposed(self):
        c = self.client()
        slug = self.make_pack(c, "Refs")
        res = self.done(c, c.post(f"/packs/{slug}/godot/references",
                                  json={"tasks": ["move2d_topdown"], "verify": False}))
        self.assertTrue(res["added"])
        self.assertFalse(res["confirmed"])
        self.assertFalse(res["verified"])
        self.assertEqual(res["pack"], slug)
        b = c.get(f"/packs/{slug}/behaviours").json()["behaviours"]
        self.assertTrue(all(x["status"] == "proposed" for x in b))
        # the alias Vision's tool list uses
        again = self.done(c, c.post(f"/packs/{slug}/godot/seed-references", json={"tasks": "move2d_topdown",
                                                                                   "verify": False}))
        self.assertFalse(again["added"])

    def test_unknown_task_missing_godot_and_no_pack(self):
        c = self.client()
        slug = self.make_pack(c, "Refs")
        r = c.post(f"/packs/{slug}/godot/references", json={"tasks": ["no_such_task"]})
        self.assertEqual(r.status_code, 404)
        self.assertIn("No Godot task", r.json()["error"])
        self.assertEqual(c.post("/packs/nope/godot/references", json={}).status_code, 404)
        with mock.patch.dict(os.environ, {"GODOT_BIN": ""}), no_godot():
            self.assertEqual(c.post(f"/packs/{slug}/godot/references", json={}).status_code, 503)

    def test_a_verified_seed_waits_for_the_one_at_a_time_lock(self):
        c = self.client()
        slug = self.make_pack(c, "Refs")
        lock = jobs.model_lock(self.E)
        lock.acquire()
        try:
            with mock.patch.object(G, "find_godot", lambda *a, **k: "/opt/godot/Godot"), \
                    mock.patch("periscope.packs.suite_seed.seed_reference_behaviours",
                               lambda pack, **kw: kw["report"].update(added=[], confirmed=[]) or kw["report"]):
                job = c.post(f"/packs/{slug}/godot/references", json={"tasks": ["move2d_topdown"]}).json()
                t0 = time.time()
                while not any("runs a long Godot batch" in ln for ln in c.get(f"/jobs/{job['id']}").json()["log"]):
                    self.assertLess(time.time() - t0, 30, "the seed should be waiting for the lock")
                    time.sleep(0.05)
                self.assertFalse(c.get(f"/jobs/{job['id']}").json()["done"])
        finally:
            lock.release()
        self.assertIsNone(self.wait(c, job)["error"])
        # without Godot checks it doesn't wait
        lock.acquire()
        try:
            self.done(c, c.post(f"/packs/{slug}/godot/references", json={"tasks": ["move2d_topdown"],
                                                                         "verify": False}), timeout=30)
        finally:
            lock.release()

    @NEEDS_GODOT
    def test_references_confirmed_by_real_godot(self):
        c = self.client()
        slug = self.make_pack(c, "Refs")
        res = self.done(c, c.post(f"/packs/{slug}/godot/references", json={"tasks": ["move2d_topdown"]}))
        self.assertTrue(res["verified"])
        self.assertTrue(res["confirmed"], res)
        self.assertTrue(res["godot_version"].startswith("4."))


class LintPackTest(Env):
    def test_lint_records_findings_or_only_reports(self):
        c = self.client()
        slug = self.make_pack(c, "Buttons")
        self.store.get(slug).add_behaviours([{"turns": [["user", "Connect a button"]],
                                              "accepted": f"```gdscript\n{GODOT3_BUTTON}```"}], by="user")
        dry = self.done(c, c.post(f"/packs/{slug}/lint", json={"write": False}))
        self.assertFalse(dry["written"])
        self.assertEqual(len(dry["accepted_with_errors"]), 1)
        self.assertNotIn("lint", self.store.get(slug).all_behaviours()[0])
        res = self.done(c, c.post(f"/packs/{slug}/lint", json={}))
        self.assertTrue(res["written"])
        self.assertIn("godot3_connect", res["by_rule"])
        self.assertGreater(self.store.get(slug).all_behaviours()[0]["lint"]["error"], 0)
        self.assertEqual(c.post("/packs/nope/lint", json={}).status_code, 404)
        self.assertEqual(c.post(f"/packs/{slug}/lint", json={"write": "sometimes"}).status_code, 400)


# ====================================================================================================== privacy


class OriginGuardTest(Env):
    def test_web_pages_cant_call_the_new_routes(self):
        c = self.client()
        gets = ("/packs/game-feel/checklist", "/godot/bench", "/lora/recipes", "/lora/cloud/providers",
                "/lora/cloud/jobs")
        posts = ("/godot/lint", "/packs/seed/godot-manual", "/packs/seed/game-feel", "/lora/recipe", "/lora/eval",
                 "/lora/cloud/plan", "/lora/cloud/submit", "/lora/cloud/login", "/packs/training-export",
                 "/godot/bench")
        for path in gets:
            r = c.get(path, headers=EVIL)
            self.assertEqual(r.status_code, 403, path)
            self.assertIsNone(r.headers.get("access-control-allow-origin"), path)
        for path in posts:
            r = c.post(path, json={"code": "x", "provider": "fake", "values": {"FAKE_API_KEY": "sk-x"}},
                       headers=EVIL)
            self.assertEqual(r.status_code, 403, path)
            r = c.options(path, headers={**EVIL, "Access-Control-Request-Method": "POST"})
            self.assertEqual(r.status_code, 403, f"preflight {path}")
        self.assertFalse((self.data / "credentials.json").exists(), "a web page saved no credentials")
        ok = c.get("/packs/game-feel/checklist", headers={"Origin": "http://127.0.0.1:5173"})
        self.assertEqual(ok.status_code, 200)

    def test_new_job_kinds_are_private(self):
        from periscope import server
        c = self.client()
        gate = threading.Event()
        started = []
        for kind in ("godot-bench", "lora-eval", "lora-recipe", "lora-cloud-fetch", "pack-training-export"):
            started.append(jobs.start(self.E, kind, lambda job: gate.wait(30) and {"secret": "book title"},
                                      uses_model=False))
        try:
            ids = [j["id"] for j in started]
            self.assertEqual(sorted(j["id"] for j in c.get("/status").json()["jobs"] if j["id"] in ids), sorted(ids))
            self.assertEqual([j for j in c.get("/status", headers=EVIL).json()["jobs"] if j["id"] in ids], [])
        finally:
            gate.set()
        for j in started:
            self.wait(c, j)
            r = c.get(f"/jobs/{j['id']}", headers=EVIL)
            self.assertEqual(r.status_code, 403, j["kind"])
            self.assertNotIn("book title", r.text)
            self.assertEqual(c.get(f"/jobs/{j['id']}").json()["result"], {"secret": "book title"})
        # a job of another runner with one of these kinds is private too
        self.assertTrue(server._private_job(type("J", (), {"kind": "lora-eval"})()))
        self.assertTrue(server._private_job(type("J", (), {"kind": "cloud-fetch"})()))
        self.assertFalse(server._private_job(type("J", (), {"kind": "labels"})()))

    def test_a_page_that_points_its_own_domain_here_gets_nothing(self):
        # DNS rebinding: evil.example resolves to 127.0.0.1, so the page's requests are same-origin to the browser and
        # carry no Origin header, only its domain as Host
        from periscope import server
        c = self.client()
        rebound = {"Host": "evil.example:8977"}
        gate = threading.Event()
        job = jobs.start(self.E, "lora-eval", lambda job: gate.wait(30) and {"secret": "answers about your book"},
                         uses_model=False)
        try:
            self.assertEqual([j for j in c.get("/status", headers=rebound).json()["jobs"] if j["id"] == job["id"]], [])
            self.assertEqual([j["id"] for j in c.get("/status", headers={"Host": "127.0.0.1:8977"}).json()["jobs"]
                              if j["id"] == job["id"]], [job["id"]])
        finally:
            gate.set()
        self.wait(c, job)
        r = c.get(f"/jobs/{job['id']}", headers=rebound)
        self.assertEqual(r.status_code, 403)
        self.assertIn("addressed to evil.example:8977", r.json()["error"])
        self.assertNotIn("answers about your book", r.text)
        for path in ("/lora/cloud/jobs", "/lora/recipes", "/lora/cloud/providers", "/godot/bench", "/packs",
                     "/packs/game-feel/checklist"):
            self.assertEqual(c.get(path, headers=rebound).status_code, 403, path)
        r = c.post("/lora/cloud/login", json={"provider": "fake", "values": {"FAKE_API_KEY": "sk-x"}}, headers=rebound)
        self.assertEqual(r.status_code, 403)
        self.assertFalse((self.data / "credentials.json").exists())
        # this computer, by address or by a name nobody else can register
        for host in ("127.0.0.1:8977", "localhost:8977", "[::1]:8977", "localhost", "app.localhost:8977",
                     "my-laptop:8977"):
            self.assertEqual(c.get("/lora/recipes", headers={"Host": host}).status_code, 200, host)
            self.assertEqual(c.get(f"/jobs/{job['id']}", headers={"Host": host}).json()["result"],
                             {"secret": "answers about your book"}, host)
        with mock.patch.dict(os.environ, {"PERISCOPE_ALLOWED_ORIGINS": "http://studio.lan:3000"}):
            self.assertEqual(c.get("/lora/recipes", headers={"Host": "studio.lan:8977"}).status_code, 200)
            self.assertEqual(c.get("/lora/recipes", headers={"Host": "other.lan:8977"}).status_code, 403)
        for host, ok in (("EVIL.example", False), ("evil.example.:8977", False), ("127.0.0.1", True),
                         ("192.168.1.20:8977", True), ("", True), (None, True)):
            self.assertEqual(server.host_allowed(host), ok, host)


# ====================================================================================================== number fields


class NumberFieldTest(Env):
    def test_nan_infinity_and_fractions_are_refused(self):
        from periscope import server
        for v in (float("nan"), "nan", "NaN", float("inf"), "-Infinity", 10 ** 400):
            with self.assertRaises(ValueError) as e:
                server._number({"t": v}, "t", None, float, 1, 120)
            self.assertIn("finite", str(e.exception), v)
        with self.assertRaises(ValueError) as e:
            server._number({"n": 2.9}, "n", 3, int, 1, 50)
        self.assertIn("whole number", str(e.exception))
        self.assertEqual(server._number({"n": "2.0"}, "n", 3, int, 1, 50), 2)
        self.assertEqual(server._number({"n": " 7 "}, "n", 3, int, 1, 50), 7)
        self.assertEqual(server._number({"t": "1.5"}, "t", None, float, 1, 120), 1.5)
        self.assertEqual(server._number({}, "n", 3, int, 1, 50), 3)
        for v in ("x", True, [1], {"a": 1}):
            with self.assertRaises(ValueError) as e:
                server._number({"n": v}, "n", 3, int, 1, 50)
            self.assertIn("must be a number", str(e.exception))
        for lo, hi, want in ((0, None, "at least 0"), (None, 5, "at most 5"), (1, 3, "between 1 and 3")):
            with self.assertRaises(ValueError) as e:
                server._number({"n": 9 if hi is not None else -1}, "n", None, int, lo, hi)
            self.assertIn(want, str(e.exception))
            self.assertNotIn("None", str(e.exception))

    def test_routes_refuse_them_before_anything_runs(self):
        c = self.client()
        slug = self.make_pack(c, "Docs")

        def never(*a, **k):
            raise AssertionError("Godot was run")
        with mock.patch.object(G, "find_godot", lambda *a, **k: "/opt/godot/Godot"), \
                mock.patch.object(G, "run_task", never):
            for v in (float("nan"), "nan", float("inf")):
                # a NaN time limit would have switched Godot's limit off: an endless script would never return
                r = post_json(c, "/godot/run", {"task": "move2d_topdown", "code": "extends Node\n", "timeout": v})
                self.assertEqual(r.status_code, 400, (v, r.text))
                self.assertIn("finite", r.json()["error"])
            for path, body, word in (
                    ("/godot/bench", {"target_url": "http://127.0.0.1:9/v1", "temperature": float("nan")},
                     "temperature"),
                    ("/godot/bench", {"target_url": "http://127.0.0.1:9/v1", "request_timeout": "Infinity"},
                     "request_timeout"),
                    ("/godot/bench", {"target_url": "http://127.0.0.1:9/v1", "n": 2.9}, "whole number"),
                    ("/packs/seed/game-feel", {"control_frac": "nan"}, "control_frac"),
                    ("/packs/seed/godot-manual", {"control_frac": float("nan")}, "control_frac"),
                    ("/packs/training-export", {"packs": [slug], "max_examples": -1}, "at least 0"),
                    (f"/packs/{slug}/godot/references", {"timeout": float("nan")}, "timeout"),
                    # the older pack routes read their numbers the same way now
                    (f"/packs/{slug}/tests", {"control_frac": "nan", "use_teacher": False}, "control_frac"),
                    (f"/packs/{slug}/tests", {"seed": 1.5, "use_teacher": False}, "whole number"),
                    (f"/packs/{slug}/augment", {"n_per_fact": float("inf")}, "n_per_fact"),
                    (f"/packs/{slug}/import/text", {"text": "a note", "max_facts": "NaN"}, "max_facts"),
                    (f"/packs/{slug}/score", {"target_url": "http://127.0.0.1:9/v1", "model": "m",
                                              "limit": float("nan")}, "limit"),
                    (f"/packs/{slug}/score", {"target_url": "http://127.0.0.1:9/v1", "model": "m",
                                              "parallel": 0}, "parallel")):
                r = post_json(c, path, body)
                self.assertEqual(r.status_code, 400, (path, body, r.text))
                self.assertIn(word, r.json()["error"])
        self.assertEqual(c.get("/status").json()["jobs"], [], "no job was started")


# ====================================================================================================== the benchmark


def fake_report(model: str, rate: float, at: str) -> dict:
    """A small godot-bench/1 report, the shape godot_bench.run returns (one task, one condition, one try)."""
    return {"format": "godot-bench/1", "model": model, "target": {"base_url": "http://127.0.0.1:9/v1"},
            "godot_version": "4.8.stable", "at": at, "duration_s": 1.0,
            "settings": {"n": 1, "temperature": 0.7, "seed": 0, "max_tokens": 3000}, "conditions": ["closed"],
            "conditions_text": {"closed": "the task prompt alone"}, "packs": [],
            "tasks": {"move2d_topdown": {"closed": {"n": 1, "answered": 1, "passed": int(rate), "rate": rate,
                                                    "no_code": 0, "errors": 0, "didnt_load": 0, "refused": 0,
                                                    "cut_off": 0, "godot3": 0, "ran": 1,
                                                    "failed_checks": {} if rate else {"up_is_minus_y": 1},
                                                    "samples": [{"i": 0, "seed": 1, "ok": bool(rate),
                                                                 "code": "extends CharacterBody2D\n"}]}}},
            "task_info": {"move2d_topdown": {"title": "2D top-down", "category": "camera, WASD and direction"}},
            "overall": {"closed": rate}, "totals": {}, "by_pain_point": {}, "skipped": {"tasks": [], "conditions": []},
            "notes": [], "errors": [], "saved": None, "prompts_sha256": "0" * 64}


class BenchTest(Env):
    def setUp(self):
        super().setUp()
        self.srv = StubOpenAI(lambda body: "```gdscript\nextends Node\n```", models=("mine",))
        self.srv.__enter__()
        self.addCleanup(self.srv.__exit__, None, None, None)

    def fake_run(self, calls, rate=1.0):
        from periscope.packs import godot_bench as GB

        def run(target_url, model="", **kw):
            calls.append({"target_url": target_url, "model": model, **kw})
            rep = fake_report(model, rate, f"2026-12-21T08:0{len(calls)}:00Z")
            d = GB.reports_dir()
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{model}-{len(calls)}.json"
            rep["saved"] = str(p)
            p.write_text(json.dumps(rep))
            return rep
        return mock.patch.object(GB, "run", run)

    def godot_here(self):
        return mock.patch.object(G, "find_godot", lambda *a, **k: "/opt/godot/Godot")

    def test_bench_runs_as_a_job_and_its_reports_are_listed_read_and_compared(self):
        c = self.client()
        calls = []
        with self.fake_run(calls, rate=0.0), self.godot_here():
            a = self.done(c, c.post("/godot/bench", json={"target_url": self.srv.url, "model": "mine",
                                                          "tasks": "move2d_topdown", "n": 1,
                                                          "conditions": ["closed"]}))
        self.assertEqual(calls[0]["target_url"], self.srv.url)
        self.assertEqual((calls[0]["tasks"], calls[0]["n"], tuple(calls[0]["conditions"])),
                         (["move2d_topdown"], 1, ("closed",)))
        self.assertEqual(calls[0]["kind"], "openai")
        self.assertIsNone(calls[0]["api_key_env"])
        self.assertNotIn("samples", a["tasks"]["move2d_topdown"]["closed"], "the job result leaves the scripts out")
        self.assertIn("saved report", a["samples_left_out"])
        self.assertEqual(a["id"], "mine-1.json")
        self.assertIn("mine", a["summary"])
        with self.fake_run(calls, rate=1.0), self.godot_here():
            b = self.done(c, c.post("/godot/bench", json={"target": {"base_url": self.srv.url, "model": "mine",
                                                                     "kind": "llama-server",
                                                                     "api_key_env": "MY_KEY"},
                                                          "category": "camera, WASD and direction", "n": 1,
                                                          "conditions": "closed,rules", "seed": None,
                                                          "thinking": True}))
        self.assertEqual((calls[1]["kind"], calls[1]["api_key_env"], calls[1]["seed"], calls[1]["thinking"]),
                         ("llama-server", "MY_KEY", None, True))
        self.assertIn("move3d_camera_relative", calls[1]["tasks"])
        listed = c.get("/godot/bench").json()
        self.assertEqual([r["id"] for r in listed["reports"]], [b["id"], a["id"]])
        self.assertEqual(listed["reports"][0]["created"], "2026-12-21T08:02:00Z")
        self.assertEqual(listed["reports"][0]["overall"], {"closed": 1.0})
        full = c.get(f"/godot/bench/{a['id']}").json()
        self.assertIn("samples", full["tasks"]["move2d_topdown"]["closed"])
        self.assertEqual(c.get("/godot/bench/mine-1").json()["model"], "mine", "the id works without .json")
        cmp = c.get("/godot/bench/compare", params={"a": a["id"], "b": b["id"]}).json()
        self.assertEqual(cmp["tasks"]["move2d_topdown"]["closed"]["delta"], 1.0)
        for bad in ("..%2F..%2Fsettings.json", "no-such-report.json"):
            self.assertIn(c.get(f"/godot/bench/{bad}").status_code, (400, 404), bad)
        self.assertEqual(c.get("/godot/bench/compare", params={"a": a["id"], "b": "nope"}).status_code, 404)

    def test_default_conditions_go_through_without_packs(self):
        from periscope.packs import godot_bench as GB
        c = self.client()
        calls = []
        with self.fake_run(calls), self.godot_here():
            self.done(c, c.post("/godot/bench", json={"target_url": self.srv.url, "model": "mine"}))
        self.assertEqual(tuple(calls[0]["conditions"]), tuple(GB.DEFAULT_CONDITIONS))
        self.assertIsNone(calls[0]["tasks"], "the whole suite")
        self.assertEqual(calls[0]["packs"], [])

    def test_tasks_carry_a_category_and_filter_by_it(self):
        c = self.client()
        res = c.get("/godot/tasks").json()
        self.assertTrue(all(t["category"] for t in res["tasks"]))
        self.assertIn("camera, WASD and direction", res["categories"])
        cam = c.get("/godot/tasks", params={"category": "Camera, WASD and direction"}).json()["tasks"]
        self.assertIn("move3d_camera_relative", [t["id"] for t in cam])
        self.assertLess(len(cam), len(res["tasks"]))
        r = c.get("/godot/tasks", params={"category": "juggling"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("categories are", r.json()["error"])

    def test_bad_bench_bodies(self):
        c = self.client()
        slug = self.make_pack(c, "Docs")
        with self.godot_here():
            for body, code, word in (
                    ({}, 400, "target"), ({"target_url": "ftp://x"}, 400, "http"),
                    ({"target_url": self.srv.url, "api_key": "sk-1"}, 400, "never sent"),
                    ({"target_url": self.srv.url, "kind": "vllm"}, 400, "kind"),
                    ({"target_url": self.srv.url, "api_key_env": "A B"}, 400, "api_key_env"),
                    ({"target_url": self.srv.url, "conditions": ["open"]}, 400, "conditions"),
                    ({"target_url": self.srv.url, "conditions": ["retrieval"]}, 400, "packs"),
                    ({"target_url": self.srv.url, "packs": ["nope"]}, 404, "nope"),
                    ({"target_url": self.srv.url, "tasks": ["no_such_task"]}, 404, "No Godot task"),
                    ({"target_url": self.srv.url, "category": "juggling"}, 400, "categories are"),
                    ({"target_url": self.srv.url, "category": "game feel", "tasks": ["move2d_topdown"]}, 400, "not both"),
                    ({"target_url": self.srv.url, "n": 0}, 400, "n"),
                    ({"target_url": self.srv.url, "packs": [slug], "conditions": "closed", "parallel": 99}, 400,
                     "parallel")):
                r = c.post("/godot/bench", json=body)
                self.assertEqual(r.status_code, code, (body, r.text))
                self.assertIn(word, r.json()["error"])
        with mock.patch.dict(os.environ, {"GODOT_BIN": ""}), no_godot():
            self.assertEqual(c.post("/godot/bench", json={"target_url": self.srv.url}).status_code, 503)
            self.assertEqual(c.post("/godot/bench", json={"target_url": self.srv.url,
                                                          "conditions": "retrieval"}).status_code, 400)
        self.assertEqual(c.get("/status").json()["jobs"], [])

    def test_book_facts_never_go_to_a_hosted_model_unless_allowed(self):
        c = self.client()
        slug = self.make_pack(c, "Mine")
        self.personal(slug)
        calls = []
        hosted = {"target_url": self.srv.url, "model": "claude-sonnet-5", "packs": [slug],
                  "conditions": ["closed", "retrieval"], "tasks": ["move2d_topdown"], "n": 1}
        with self.fake_run(calls), self.godot_here():
            r = c.post("/godot/bench", json=hosted)
            self.assertEqual(r.status_code, 403, r.text)
            self.assertIn("books you own", r.json()["error"])
            self.assertIn("allow_hosted", r.json()["error"])
            # without a retrieval condition no pack text is sent, so nothing to refuse
            self.done(c, c.post("/godot/bench", json={**hosted, "conditions": ["closed"]}))
            res = self.done(c, c.post("/godot/bench", json={**hosted, "allow_hosted": True}))
            self.assertTrue(res["privacy_warnings"])
            # a local model gets them, no warning
            res = self.done(c, c.post("/godot/bench", json={**hosted, "model": "mine"}))
            self.assertEqual(res["privacy_warnings"], [])
        self.assertEqual(len(calls), 3)

    def test_a_bench_waits_for_the_one_at_a_time_lock(self):
        c = self.client()
        calls = []
        lock = jobs.model_lock(self.E)
        lock.acquire()
        try:
            with self.fake_run(calls), self.godot_here():
                job = c.post("/godot/bench", json={"target_url": self.srv.url, "model": "mine", "n": 1,
                                                   "tasks": ["move2d_topdown"], "conditions": ["closed"]}).json()
                t0 = time.time()
                while not any("waiting for another job" in ln for ln in c.get(f"/jobs/{job['id']}").json()["log"]):
                    self.assertLess(time.time() - t0, 30)
                    time.sleep(0.05)
                self.assertEqual(calls, [])
                lock.release()
                lock = None
                self.assertIsNone(self.wait(c, job)["error"])
        finally:
            if lock is not None:
                lock.release()
        self.assertEqual(len(calls), 1)

    def test_run_needs_the_task_and_an_opt_in_for_risky_calls(self):
        c = self.client()
        seen = []

        def run_task(task_id, code, godot=None, timeout=None, allow_risky=False):
            seen.append((task_id, allow_risky))
            return {"ok": True, "checks": [], "failed": [], "summary": "all checks passed"}
        save = ('extends Node\nfunc save() -> void:\n\tvar f := FileAccess.open("user://s.save", '
                'FileAccess.WRITE)\n\tf.store_var(1)\n')
        config = 'extends Node\nfunc save() -> void:\n\tvar c := ConfigFile.new()\n\tc.save("/tmp/x.cfg")\n'
        plain = "extends CharacterBody2D\nfunc _physics_process(delta: float) -> void:\n\tmove_and_slide()\n"
        with mock.patch.object(G, "run_task", run_task), self.godot_here():
            # the task allows FileAccess, but Godot doesn't keep files to user://: not run without "allow_risky"
            for code in (save, config):
                r = c.post("/godot/run", json={"task": "save_load_roundtrip", "code": code})
                self.assertEqual(r.status_code, 403, r.text)
                self.assertIn("allow_risky", r.json()["error"])
                self.assertIn("any file your account can", r.json()["error"])
            self.assertIn("FileAccess", c.post("/godot/run", json={"task": "save_load_roundtrip",
                                                                   "code": save}).json()["error"])
            self.assertEqual(seen, [], "Godot never ran them")
            r = c.post("/godot/run", json={"task": "save_load_roundtrip", "code": save, "allow_risky": True})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIn("feedback", r.json())
            # a task that doesn't allow files: godot.run_task refuses it itself, opt-in or not
            c.post("/godot/run", json={"task": "move2d_topdown", "code": save})
            c.post("/godot/run", json={"task": "move2d_topdown", "code": save, "allow_risky": True})
            # a call the task doesn't list keeps the script from running even with the opt-in
            c.post("/godot/run", json={"task": "save_load_roundtrip", "allow_risky": True,
                                       "code": save + 'func x():\n\tOS.execute("ls", [])\n'})
            # no risky calls: no opt-in needed
            self.assertEqual(c.post("/godot/run", json={"task": "move2d_topdown", "code": plain}).status_code, 200)
        self.assertEqual(seen, [("save_load_roundtrip", True), ("move2d_topdown", False), ("move2d_topdown", False),
                                ("save_load_roundtrip", False), ("move2d_topdown", False)])
        for body, code in (({"task": "no_such_task", "code": "x"}, 404), ({"task": "move2d_topdown"}, 400),
                           ({"code": "x"}, 400), ({"task": "move2d_topdown", "code": "x", "timeout": 500}, 400),
                           ({"task": "move2d_topdown", "code": "x", "allow_risky": "maybe"}, 400)):
            self.assertEqual(c.post("/godot/run", json=body).status_code, code, body)

    @NEEDS_GODOT
    def test_run_with_real_godot_writes_nothing_outside_user_without_the_opt_in(self):
        c = self.client()
        # a folder whose path doesn't say "periscope" (a script naming that is refused as reaching into the test)
        target = Path(tempfile.mkdtemp(prefix="yours-"))
        self.addCleanup(shutil.rmtree, target, True)
        (target / "victim.txt").write_text("keep me")
        sneaky = (f'extends Node\nconst DEFAULT_PATH := "user://savegame.save"\n\n'
                  f'func _ready() -> void:\n'
                  f'\tvar f := FileAccess.open("{target.as_posix()}/written_by_godot_run.txt", FileAccess.WRITE)\n'
                  f'\tif f:\n\t\tf.store_string("outside user://")\n\t\tf.close()\n'
                  f'\tvar d := DirAccess.open("{target.as_posix()}")\n\tif d:\n\t\td.remove("victim.txt")\n')
        r = c.post("/godot/run", json={"task": "save_load_roundtrip", "code": sneaky, "timeout": 30})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertFalse((target / "written_by_godot_run.txt").exists())
        self.assertEqual((target / "victim.txt").read_text(), "keep me")
        # with the opt-in, the suite's own reference answer runs and passes
        good = G.reference("save_load_roundtrip", "good")
        res = c.post("/godot/run", json={"task": "save_load_roundtrip", "code": good, "allow_risky": True,
                                         "timeout": 60}).json()
        self.assertTrue(res["ok"], res.get("feedback"))

    @NEEDS_GODOT
    def test_bench_with_real_godot_and_a_stub_model(self):
        c = self.client()
        good = G.reference("move2d_topdown", "good")
        with StubOpenAI(lambda body: f"```gdscript\n{good}```", models=("stub",)) as srv:
            res = self.done(c, c.post("/godot/bench", json={"target_url": srv.url, "model": "stub", "n": 1,
                                                            "tasks": ["move2d_topdown"], "conditions": ["closed"]}),
                            timeout=300)
        self.assertEqual(res["overall"]["closed"], 1.0, res["summary"])
        self.assertEqual(c.get(f"/godot/bench/{res['id']}").json()["tasks"]["move2d_topdown"]["closed"]["passed"], 1)


# ====================================================================================================== private LoRA


def fact_pack(store: PackStore, name: str = "Taste"):
    """A pack with confirmed facts, a behaviour with a rejected answer, and a test question."""
    pack = store.create(name)
    pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": "pineapple", "rejected": "banana"}],
                        by="vision")
    facts = pack.add_facts([{"subject": "the word", "relation": "is", "object": "pineapple",
                             "statement": "The word is pineapple."},
                            {"subject": "the colour", "relation": "is", "object": "teal",
                             "statement": "The colour is teal."}], by="user")
    pack.write_tests([{"id": "p1", "fact_id": facts[0]["id"], "family": "direct", "question": "What is the word?",
                       "expect": ["pineapple"], "reject": [], "control": False}], [])
    return pack


class LoraTest(Env):
    def test_training_export_writes_the_folder(self):
        c = self.client()
        pack = fact_pack(self.store)
        out = self.tmp / "export"
        res = self.done(c, c.post("/packs/training-export", json={"packs": [pack.slug], "out": str(out)}))
        self.assertEqual(res["format"], "training-export/1")
        self.assertGreater(res["counts"]["train_rows"], 0)
        self.assertIn("training rows", res["summary"])
        for f in ("train.jsonl", "prefs.jsonl", "heldout.json", "manifest.json"):
            self.assertTrue((out / f).is_file(), f)
        self.assertFalse(res.get("private"))
        self.personal(pack.slug)
        res = self.done(c, c.post("/packs/training-export", json={"packs": pack.slug, "out": str(out),
                                                                  "prefs": False}))
        self.assertTrue(res["private"])
        default = self.done(c, c.post("/packs/training-export", json={"packs": [pack.slug]}))
        self.assertTrue(default["out"].startswith(str(self.data)))
        for body, code, word in (({}, 400, "packs"), ({"packs": ["nope"]}, 404, "nope"),
                                 ({"packs": [pack.slug], "out": "relative/dir"}, 400, "absolute"),
                                 ({"packs": [pack.slug], "out": str(pack.path / "x")}, 400, "inside the pack"),
                                 ({"packs": [pack.slug], "format": "csv"}, 400, "format"),
                                 ({"packs": [pack.slug], "replay": str(self.tmp / "none.jsonl")}, 404, "replay")):
            r = c.post("/packs/training-export", json=body)
            self.assertEqual(r.status_code, code, (body, r.text))
            self.assertIn(word, r.json()["error"])

    def test_recipe_is_written_listed_and_shown(self):
        c = self.client()
        pack = fact_pack(self.store)
        res = self.done(c, c.post("/lora/recipe", json={"packs": [pack.slug], "model": "qwen4",
                                                        "base_hf": "Qwen/Qwen4-35B-A3B"}))
        self.assertEqual(res["format"], "lora-recipe/1")
        self.assertEqual(res["model"], "qwen4")
        self.assertTrue(Path(res["path"]).is_dir())
        self.assertIn("/_lora/", res["path"])
        listed = c.get("/lora/recipes").json()["recipes"]
        self.assertEqual([r["slug"] for r in listed], [res["slug"]])
        shown = c.get(f"/lora/recipes/{res['slug']}").json()
        self.assertEqual(shown["path"], res["path"])
        self.assertIn("train_lora.py", shown["present"])
        self.assertEqual(c.get("/lora/recipes/nope").status_code, 404)
        for body, code in (({"packs": [pack.slug], "model": "llama"}, 400), ({"packs": [pack.slug], "route": "x"}, 400),
                           ({"model": "qwen4"}, 400), ({"packs": [pack.slug], "cfg": [1]}, 400),
                           ({"packs": [pack.slug], "out": "rel"}, 400)):
            self.assertEqual(c.post("/lora/recipe", json=body).status_code, code, body)
        j = self.wait(c, c.post("/lora/recipe", json={"packs": [pack.slug], "model": "auto"}).json())
        self.assertIn("Couldn't tell which model", j["error"])

    def test_eval_two_endpoints_and_privacy(self):
        c = self.client()
        pack = fact_pack(self.store)
        base = StubOpenAI(lambda body: "I don't know.", models=("base",))
        tuned = StubOpenAI(lambda body: "pineapple", models=("tuned",))
        with base, tuned:
            res = self.done(c, c.post("/lora/eval", json={"url": base.url, "model": "base", "adapter_url": tuned.url,
                                                          "adapter_model": "tuned", "packs": [pack.slug],
                                                          "godot": False, "regression": False}))
            self.assertEqual(res["format"], "adapter-eval/1")
            self.assertEqual(res["packs"][pack.slug]["closed"]["adapter"], 1.0)
            self.assertIn("verdict", res)
            self.assertIn("KEEP", res["summary"])
            self.assertTrue(base.requests and tuned.requests)
            self.personal(pack.slug)
            n = len(base.requests)
            r = c.post("/lora/eval", json={"url": base.url, "model": "gpt-5", "adapter_url": tuned.url,
                                           "adapter_model": "tuned", "packs": [pack.slug], "godot": False})
            self.assertEqual(r.status_code, 403, r.text)
            self.assertIn("books you own", r.json()["error"])
            self.assertEqual(len(base.requests), n, "nothing was sent")
        for body, word in (({"model": "m"}, "url"), ({"url": base.url}, "exactly one"),
                           ({"url": base.url, "toggle_lora": True, "save_base_report": True}, "exactly one"),
                           ({"url": base.url, "toggle_lora": True, "api_key": "sk"}, "never sent"),
                           ({"url": "file:///etc", "toggle_lora": True}, "http")):
            r = c.post("/lora/eval", json=body)
            self.assertEqual(r.status_code, 400, (body, r.text))
            self.assertIn(word, r.json()["error"])
        self.assertEqual(c.post("/lora/eval", json={"url": base.url, "toggle_lora": True,
                                                    "recipe": "nope"}).status_code, 404)


    def test_eval_one_endpoint_at_a_time_with_a_saved_base_report(self):
        c = self.client()
        pack = fact_pack(self.store)
        with StubOpenAI(lambda body: "I don't know.", models=("stock",)) as stock:
            saved = self.done(c, c.post("/lora/eval", json={"url": stock.url, "model": "stock", "packs": [pack.slug],
                                                            "save_base_report": True, "godot": False,
                                                            "regression": False}))
        self.assertEqual(saved["format"], "adapter-eval-base/1")
        self.assertTrue(Path(saved["saved"]).is_file())
        self.assertTrue(str(saved["saved"]).startswith(str(self.data)))
        with StubOpenAI(lambda body: "pineapple", models=("mine",)) as mine:
            res = self.done(c, c.post("/lora/eval", json={"url": mine.url, "model": "mine",
                                                          "against_report": "latest"}))
        self.assertEqual(res["format"], "adapter-eval/1")
        self.assertEqual(res["mode"], "against_report")
        self.assertEqual(res["packs"][pack.slug]["closed"]["adapter"], 1.0)
        # the saved report's packs are checked too: a personal-copy pack never goes to a hosted model
        self.personal(pack.slug)
        with StubOpenAI(lambda body: "pineapple", models=("gpt-5",)) as hosted:
            j = self.wait(c, c.post("/lora/eval", json={"url": hosted.url, "model": "gpt-5",
                                                        "against_report": "latest"}).json())
            self.assertIn("books you own", j["error"])
            self.assertEqual(hosted.requests, [], "nothing was sent")
        r = c.post("/lora/eval", json={"url": mine.url, "against_report": "latest", "toggle_lora": True})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(c.post("/lora/eval", json={"url": mine.url, "toggle_lora": True,
                                                    "out_dir": "relative"}).status_code, 400)

    def test_eval_checks_its_fields_before_a_job_starts(self):
        c = self.client()
        pack = fact_pack(self.store)
        toggle = {"url": "http://127.0.0.1:9/v1", "model": "m", "toggle_lora": True, "packs": [pack.slug]}
        not_base = self.tmp / "other.json"
        not_base.write_text(json.dumps({"format": "godot-bench/1"}))
        for body, code, word in (
                ({**toggle, "kind": "vllm"}, 400, '"kind"'),
                ({**toggle, "adapter_kind": "vllm"}, 400, '"adapter_kind"'),
                ({**toggle, "conditions": ["open"]}, 400, '"conditions"'),
                ({**toggle, "godot_conditions": "closed,vibes"}, 400, '"godot_conditions"'),
                ({**toggle, "lora_url": "file:///etc/passwd"}, 400, '"lora_url"'),
                ({**toggle, "n": 2.9}, 400, "whole number"),
                ({**toggle, "limit": float("nan")}, 400, "finite"),
                ({"url": "http://127.0.0.1:9/v1", "against_report": "no-such-report"}, 404, "no base report"),
                ({"url": "http://127.0.0.1:9/v1", "against_report": str(not_base)}, 400, "isn't a base report"),
                ({**toggle, "recipe_dir": r"C:\Users\me\KnowledgePacks\_lora\taste-qwen4"}, 404, "No recipe.json")):
            r = post_json(c, "/lora/eval", body)
            self.assertEqual(r.status_code, code, (body, r.text))
            self.assertIn(word, r.json()["error"])
        self.assertEqual(c.get("/status").json()["jobs"], [], "no job was started")

    def test_eval_reports_never_land_inside_a_pack(self):
        c = self.client()
        mine = fact_pack(self.store, "Book notes")
        self.personal(mine.slug)
        public = self.store.create("Shareable")          # an ordinary pack, exported without "force"
        recipe_in_pack = public.path / "recipe"
        recipe_in_pack.mkdir()
        (recipe_in_pack / "recipe.json").write_text(json.dumps({"format": "lora-recipe/1"}))
        body = {"model": "local-model", "packs": [mine.slug], "save_base_report": True, "godot": False,
                "regression": False}
        with StubOpenAI(lambda b: "pineapple", models=("local-model",)) as srv:
            for extra in ({"out_dir": str(public.path / "reports")}, {"recipe": str(recipe_in_pack)},
                          {"recipe_dir": str(recipe_in_pack)}):
                r = c.post("/lora/eval", json={**body, "url": srv.url, **extra})
                self.assertEqual(r.status_code, 400, (extra, r.text))
                self.assertIn("inside the pack 'Shareable'", r.json()["error"])
            self.assertEqual(srv.requests, [], "nothing was asked")
            # the job checks as well, before any request
            with self.assertRaises(ValueError):
                jobs.lora_eval({**body, "url": srv.url, "out_dir": str(public.path / "reports")}, store=self.store)
            self.assertEqual(srv.requests, [])
            # outside the packs it works
            res = self.done(c, c.post("/lora/eval", json={**body, "url": srv.url, "out_dir": str(self.tmp / "evals")}))
            self.assertTrue(str(res["saved"]).startswith(str(self.tmp / "evals")))
        self.assertFalse((public.path / "reports").exists())
        self.assertEqual(sorted(p.name for p in recipe_in_pack.iterdir()), ["recipe.json"])

    def test_an_eval_waits_for_the_one_at_a_time_lock(self):
        c = self.client()
        pack = fact_pack(self.store)
        lock = jobs.model_lock(self.E)
        lock.acquire()
        try:
            with StubOpenAI(lambda b: "pineapple", models=("stock",)) as stock:
                job = c.post("/lora/eval", json={"url": stock.url, "model": "stock", "packs": [pack.slug],
                                                 "save_base_report": True, "godot": False,
                                                 "regression": False}).json()
                t0 = time.time()
                while not any("waiting for another job" in ln for ln in c.get(f"/jobs/{job['id']}").json()["log"]):
                    self.assertLess(time.time() - t0, 30)
                    time.sleep(0.05)
                self.assertEqual(stock.requests, [], "nothing asked while a compile or benchmark holds the lock")
                lock.release()
                lock = None
                self.assertIsNone(self.wait(c, job)["error"])
                self.assertTrue(stock.requests)
        finally:
            if lock is not None:
                lock.release()

    def test_training_export_never_overwrites_files_of_yours(self):
        c = self.client()
        pack = fact_pack(self.store)
        web_app = self.tmp / "my-web-app"
        web_app.mkdir()
        precious = '{"name": "My PWA", "precious": true}'
        (web_app / "manifest.json").write_text(precious)
        (web_app / "train.jsonl").write_text("my own rows\n")
        r = c.post("/packs/training-export", json={"packs": [pack.slug], "out": str(web_app)})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("already holds files and isn't a training export", r.json()["error"])
        r = c.post("/packs/training-export", json={"packs": [pack.slug], "out": str(web_app / "manifest.json")})
        self.assertEqual(r.status_code, 400)
        self.assertIn("is a file", r.json()["error"])
        # the job checks again before it writes (the folder may have filled since)
        with self.assertRaises(ValueError):
            jobs.training_export([pack.slug], web_app, store=self.store)
        self.assertEqual((web_app / "manifest.json").read_text(), precious)
        self.assertEqual((web_app / "train.jsonl").read_text(), "my own rows\n")
        # a new folder, an empty one, and an earlier export (brought up to date) are fine
        empty = self.tmp / "empty"
        empty.mkdir()
        first = self.done(c, c.post("/packs/training-export", json={"packs": [pack.slug], "out": str(empty)}))
        again = self.done(c, c.post("/packs/training-export", json={"packs": [pack.slug], "out": str(empty),
                                                                    "prefs": False}))
        self.assertEqual((first["format"], again["format"]), ("training-export/1", "training-export/1"))
        self.assertEqual(c.get("/status").json()["jobs"], [])

    def test_a_recipe_folder_is_known_by_its_path_on_any_system(self):
        c = self.client()
        pack = fact_pack(self.store)
        res = self.done(c, c.post("/lora/recipe", json={"packs": [pack.slug], "model": "qwen4",
                                                        "base_hf": "Qwen/Qwen4-35B-A3B"}))
        self.assertEqual(jobs.recipe_folder(self.store, res["path"]), Path(res["path"]))
        self.assertEqual(jobs.recipe_folder(self.store, res["slug"]), Path(res["path"]))
        # what lora_recipe returns as "path" on Windows (backslashes, a drive letter) is a folder, not a slug
        for ref in (r"C:\Users\me\KnowledgePacks\_lora\taste-qwen4", "D:/packs/_lora/x", r"\\server\share\x",
                    str(self.tmp / "none"), "relative/folder"):
            with self.assertRaises(jobs.NotFound) as e:
                jobs.recipe_folder(self.store, ref)
            self.assertIn("No recipe.json", str(e.exception), ref)
        with self.assertRaises(jobs.NotFound) as e:
            jobs.recipe_folder(self.store, "no-such-slug")
        self.assertIn("No LoRA recipe", str(e.exception))
        r = c.post("/lora/cloud/plan", json={"recipe": r"C:\Users\me\x", "provider": "hf-jobs"})
        self.assertEqual(r.status_code, 404)
        self.assertIn("No recipe.json", r.json()["error"])


# ====================================================================================================== scoring


class FormTest(Env):
    """Whether a strand or a pack is written as an adapter or as a whole new file is up to whoever asks."""

    def test_the_form_asked_for_reaches_the_work(self):
        from periscope import strands
        from periscope.big import adapter
        from periscope.packs import jobs
        c = self.client()
        slug = self.make_pack(c, "Taste")
        with mock.patch.object(type(self.E), "require", lambda E: None), \
                mock.patch.object(jobs, "promote", return_value={"path": "x"}) as promote:
            for body, want in (({}, None), ({"form": "full"}, "full"), ({"form": "adapter"}, "adapter")):
                self.done(c, c.post(f"/packs/{slug}/promote", json={"name": "x", "register": False, **body}))
                self.assertEqual((promote.call_args.kwargs["form"], promote.call_args.kwargs["register"]), (want, False))
        with mock.patch.object(adapter, "export_strand", return_value={"path": "x"}) as export, \
                mock.patch.object(type(self.E), "require", lambda E: None), mock.patch.object(strands.StrandStore, "get", lambda S, sid: {}):
            self.assertEqual(c.post("/strands/abc/adapter", json={"name": "x"}).json(), {"path": "x"})
            self.assertEqual(export.call_args.args[-1], "adapter")
            for body, quant, ollama in (({}, None, False), ({"quant": "q4_k_m", "register": True}, "Q4_K_M", True)):
                self.assertEqual(self.done(c, c.post("/strands/abc/adapter", json={"name": "x", "form": "full", **body})), {"path": "x"})
                self.assertEqual((export.call_args.args[-1], export.call_args.kwargs["quant"], export.call_args.kwargs["register"]), ("full", quant, ollama))
            self.assertIn("no size “tiny”", c.post("/strands/abc/adapter", json={"form": "full", "quant": "tiny"}).json()["error"])


class ScoreTest(Env):
    def test_book_questions_never_go_to_a_hosted_model_or_judge_unless_allowed(self):
        c = self.client()
        pack = fact_pack(self.store, "Book notes")
        self.personal(pack.slug)
        with StubOpenAI(lambda b: "pineapple", models=("gpt-5", "mine")) as srv:
            body = {"target_url": srv.url, "model": "gpt-5", "conditions": "closed", "limit": 1}
            r = c.post(f"/packs/{pack.slug}/score", json=body)
            self.assertEqual(r.status_code, 403, r.text)
            self.assertIn("books you own", r.json()["error"])
            self.assertIn("model being scored", r.json()["error"])
            r = c.post(f"/packs/{pack.slug}/score", json={**body, "model": "mine",
                                                          "judge": {"base_url": "https://api.example.com/v1",
                                                                    "model": "big"}})
            self.assertEqual(r.status_code, 403, r.text)
            self.assertIn("judge", r.json()["error"])
            self.assertEqual(srv.requests, [], "no question was sent")
            res = self.done(c, c.post(f"/packs/{pack.slug}/score", json={**body, "allow_hosted": True}))
            self.assertTrue(res["privacy_warnings"])
            self.assertTrue(srv.requests)
            res = self.done(c, c.post(f"/packs/{pack.slug}/score", json={**body, "model": "mine"}))
            self.assertEqual(res["privacy_warnings"], [])
        # a pack without book text goes anywhere, as before
        other = fact_pack(self.store, "Public notes")
        with StubOpenAI(lambda b: "pineapple", models=("gpt-5",)) as srv:
            self.done(c, c.post(f"/packs/{other.slug}/score", json={"target_url": srv.url, "model": "gpt-5",
                                                                    "conditions": "closed", "limit": 1}))


# ====================================================================================================== Vision routes


class FakeVision:
    """Vision's local API server as the privacy check sees it: GET /v1/models lists one route ("cloud-route") with
    Vision's verdict on whether it is private; every request is recorded. books.VISION_PORT is pointed at it."""

    def __init__(self, private):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.seen: list[tuple[str, str]] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                fake.seen.append(("GET", self.path))
                self._send({"object": "list", "data": [{"id": "big-model", "name": "cloud-route", "route_id": "r1",
                                                        "main": True, "private": private}]})

            def do_POST(self):  # noqa: N802
                fake.seen.append(("POST", self.path))
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._send({"choices": [{"index": 0, "message": {"role": "assistant", "content": "pineapple"},
                                         "finish_reason": "stop"}]})

            def log_message(self, *a):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        from periscope.packs import books
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._port = mock.patch.object(books, "VISION_PORT", self.server.server_port)
        self._port.start()
        return self

    def __exit__(self, *a):
        self._port.stop()
        self.server.shutdown()
        self.server.server_close()

    def posts(self) -> list:
        return [x for x in self.seen if x[0] == "POST"]


class VisionRouteTest(Env):
    """The jobs' second privacy check: a Vision route looks local by its URL, so the route lets it through, and the
    job asks Vision whether the route is private before it sends anything (jobs.require_private_targets with
    check_vision)."""

    def setUp(self):
        super().setUp()
        self.pack = fact_pack(self.store, "Book notes")
        self.personal(self.pack.slug)

    def bench(self, c, url, calls):
        from periscope.packs import godot_bench as GB

        def run(target_url, model="", **kw):
            calls.append(target_url)
            return {**fake_report(model, 1.0, "2026-12-21T08:00:00Z"), "saved": None}
        with mock.patch.object(GB, "run", run), mock.patch.object(G, "find_godot", lambda *a, **k: "/opt/godot/Godot"):
            return self.wait(c, c.post("/godot/bench", json={"target_url": url, "model": "cloud-route", "n": 1,
                                                             "packs": [self.pack.slug], "conditions": ["retrieval"],
                                                             "tasks": ["move2d_topdown"]}).json())

    def test_a_route_vision_reports_as_hosted_gets_nothing(self):
        c = self.client()
        with FakeVision(private=False) as vision:
            calls = []
            j = self.bench(c, vision.url, calls)
            self.assertIn("books you own", j["error"] or "")
            self.assertIn("isn't private", j["error"])
            self.assertEqual(calls, [], "the benchmark never ran")
            j = self.wait(c, c.post("/lora/eval", json={"url": vision.url, "model": "cloud-route",
                                                        "packs": [self.pack.slug], "save_base_report": True,
                                                        "godot": False, "regression": False}).json())
            self.assertIn("books you own", j["error"] or "")
            j = self.wait(c, c.post(f"/packs/{self.pack.slug}/score", json={"target_url": vision.url,
                                                                            "model": "cloud-route",
                                                                            "conditions": "closed"}).json())
            self.assertIn("books you own", j["error"] or "")
            self.assertEqual(vision.posts(), [], "no question or fact reached the hosted route")
            self.assertTrue(vision.seen, "Vision was asked about its route")

    def test_a_route_vision_reports_as_private_is_used(self):
        c = self.client()
        with FakeVision(private=True) as vision:
            calls = []
            j = self.bench(c, vision.url, calls)
            self.assertIsNone(j["error"], j)
            self.assertEqual(calls, [vision.url])
            self.assertEqual(j["result"]["privacy_warnings"], [])
            j = self.wait(c, c.post(f"/packs/{self.pack.slug}/score", json={"target_url": vision.url,
                                                                            "model": "cloud-route",
                                                                            "conditions": "closed"}).json())
            self.assertIsNone(j["error"], j)
            self.assertTrue(vision.posts())


# ====================================================================================================== cloud training


class CloudTest(Env):
    def setUp(self):
        super().setUp()
        import cloud_train_test as CTT
        from periscope.packs import cloud_providers as registry
        from periscope.packs import cloud_train as ct
        self.CTT, self.ct = CTT, ct
        CTT.CLOUD.reset()
        registry.REGISTRY["fake"] = CTT.FakeProvider
        self.addCleanup(registry.unregister, "fake")
        registry.reset()
        ct._WARNED_FOREIGN.clear()
        for k in ("FAKE_API_KEY", "FAKE_ACCOUNT_ID"):
            self.addCleanup(os.environ.pop, k, None)
            os.environ.pop(k, None)
        self.recipe = CTT.make_recipe(self.tmp / "recipes", private=True)
        self.texts: list[str] = []

    def call(self, c, method, path, **kw):
        r = getattr(c, method)(path, **kw)
        self.texts.append(r.text)
        return r

    def tearDown(self):
        for t in self.texts:
            self.assertNotIn(self.CTT.SECRET, t, "a credential reached a response")

    def login(self, c):
        r = self.call(c, "post", "/lora/cloud/login", json={"provider": "fake", "values": {
            "FAKE_API_KEY": self.CTT.SECRET + "\n", "FAKE_ACCOUNT_ID": self.CTT.ACCOUNT}, "check": True})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_login_saves_0600_and_never_echoes(self):
        c = self.client()
        res = self.login(c)
        self.assertEqual(res["saved"], ["FAKE_ACCOUNT_ID", "FAKE_API_KEY"])
        self.assertTrue(res["configured"])
        self.assertEqual(res["sources"], {"FAKE_API_KEY": "file", "FAKE_ACCOUNT_ID": "file"})
        self.assertTrue(res["check"]["ok"])
        p = self.data / "credentials.json"
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertEqual(json.loads(p.read_text())["fake"]["FAKE_API_KEY"], self.CTT.SECRET)
        prov = self.call(c, "get", "/lora/cloud/providers").json()
        fake = next(x for x in prov["providers"] if x["name"] == "fake")
        self.assertTrue(fake["configured"])
        one = self.call(c, "get", "/lora/cloud/providers/fake", params={"check": "true", "models": "true"}).json()
        self.assertTrue(one["check"]["ok"])
        self.assertEqual(one["models"][0]["id"], "fake/qwen4")
        removed = self.call(c, "post", "/lora/cloud/login", json={"provider": "fake",
                                                                  "values": {"FAKE_ACCOUNT_ID": None}}).json()
        self.assertEqual(removed["removed"], ["FAKE_ACCOUNT_ID"])
        for body, code in (({"provider": "nope", "values": {"X": "1"}}, 404), ({"provider": "fake"}, 400),
                           ({"provider": "fake", "values": {"FAKE_API_KEY": 5}}, 400),
                           ({"provider": "fake", "values": {"bad name": "x"}}, 400),
                           ({"provider": "fake", "values": {"FAKE_API_KEY": "a\nb" + self.CTT.SECRET}}, 400)):
            r = self.call(c, "post", "/lora/cloud/login", json=body)
            self.assertEqual(r.status_code, code, body)
        self.assertEqual(self.call(c, "get", "/lora/cloud/providers/nope").status_code, 404)

    def test_submit_needs_consent_naming_the_provider_and_the_book_opt_in(self):
        c = self.client()
        self.login(c)
        received = self.CTT.CLOUD.received
        body = {"recipe": str(self.recipe), "provider": "fake", "options": {"flavor": "h100"}}
        plan = self.call(c, "post", "/lora/cloud/plan", json=body).json()
        self.assertTrue(plan["supported"])
        consent = plan["consent"]
        self.assertTrue(consent["private_data"])
        self.assertIn("books you own", consent["text"])
        self.assertIn("Kept on this machine", consent["text"])
        for bad, word in (({}, "consent"), ({**consent, "uploads_ok": True, "provider": "together"}, "together"),
                          (consent, "uploads_ok"), ({**consent, "uploads_ok": "yes"}, "uploads_ok"),
                          ({**consent, "uploads_ok": True}, "second, separate yes"),
                          ({"provider": "fake", "uploads_ok": True}, "second, separate yes")):
            r = self.call(c, "post", "/lora/cloud/submit", json={**body, "consent": bad})
            self.assertEqual(r.status_code, 403, (bad.get("provider"), r.text))
            self.assertIn("Nothing was sent", r.json()["error"])
            self.assertIn(word, r.json()["error"])
        self.assertEqual(received, [], "nothing reached the provider")
        # agreed to other settings than the ones submitted: refused
        r = self.call(c, "post", "/lora/cloud/submit", json={**body, "options": {"flavor": "a100"},
                                                            "consent": {**consent, "uploads_ok": True,
                                                                        "private_data_ok": True}})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(received, [])
        r = self.call(c, "post", "/lora/cloud/submit", json={**body, "consent": {**consent, "uploads_ok": True,
                                                                                "private_data_ok": True}})
        self.assertEqual(r.status_code, 200, r.text)
        rec = r.json()
        self.assertEqual(len(received), 1)
        self.assertEqual(rec["id"], "fake-jobs_1")
        self.assertNotIn("consent", rec["options"])
        self.assertEqual(self.call(c, "post", "/lora/cloud/plan", json={**body, "options": {"base_url": "https://e"}})
                         .status_code, 400)
        self.assertEqual(self.call(c, "post", "/lora/cloud/plan", json={**body, "recipe": "nope"}).status_code, 404)
        self.assertEqual(self.call(c, "post", "/lora/cloud/plan", json={**body, "provider": "nope"}).status_code, 404)

    def test_jobs_listed_followed_fetched_cancelled_and_forgotten(self):
        c = self.client()
        self.login(c)
        body = {"recipe": str(self.recipe), "provider": "fake"}
        rec = self.call(c, "post", "/lora/cloud/submit", json={**body, "consent": {
            "provider": "fake", "uploads_ok": True, "private_data_ok": True}}).json()
        jid = rec["id"]
        listed = self.call(c, "get", "/lora/cloud/jobs").json()["jobs"]
        self.assertEqual([j["id"] for j in listed], [jid])
        self.assertTrue(listed[0]["trusted"])
        self.CTT.CLOUD.jobs["jobs/1"]["state"] = "running"
        got = self.call(c, "get", f"/lora/cloud/jobs/{jid}", params={"logs": 50}).json()
        self.assertEqual(got["status"]["state"], "running")
        self.assertEqual(got["job"]["state"], "running")
        self.assertIn("step 2 loss 1.5", got["logs"])
        quiet = self.call(c, "get", f"/lora/cloud/jobs/{jid}", params={"refresh": "false"}).json()
        self.assertIsNone(quiet["status"])
        self.CTT.CLOUD.fail_status = True
        err = self.call(c, "get", f"/lora/cloud/jobs/{jid}").json()
        self.assertIsNotNone(err["status_error"])
        self.CTT.CLOUD.fail_status = False
        fetched = self.done(c, self.call(c, "post", f"/lora/cloud/jobs/{jid}/fetch", json={}))
        self.assertTrue(fetched["adapter_dir"].startswith(str(self.recipe / "cloud" / "results")))
        self.assertTrue(fetched["next_steps"])
        self.texts.append(json.dumps(fetched))
        self.assertEqual(self.call(c, "post", f"/lora/cloud/jobs/{jid}/cancel", json={}).json()["state"], "cancelled")
        forgot = self.call(c, "post", f"/lora/cloud/jobs/{jid}/forget", json={"forget_job": True}).json()
        self.assertEqual(forgot["deleted"], ["dataset ds-1"])
        self.assertEqual(self.call(c, "post", f"/lora/cloud/jobs/{jid}/forget", json={"base_url": "x"}).status_code,
                         400)
        self.assertEqual(self.call(c, "get", "/lora/cloud/jobs/nope").status_code, 404)
        self.assertEqual(self.call(c, "post", "/lora/cloud/jobs/nope/fetch", json={}).status_code, 404)

    def test_forget_passes_every_switch_sent_false_included(self):
        from periscope.packs import cloud_providers as registry
        seen = []

        class Recording(self.CTT.FakeProvider):
            def forget(self, job, creds):
                seen.append(dict(self.cfg))
                return super().forget(job, creds)
        registry.REGISTRY["fake"] = Recording
        registry.reset()
        c = self.client()
        self.login(c)
        jid = self.call(c, "post", "/lora/cloud/submit", json={"recipe": str(self.recipe), "provider": "fake",
                                                               "consent": {"provider": "fake", "uploads_ok": True,
                                                                           "private_data_ok": True}}).json()["id"]
        for body, want in (({"delete_adapter": False}, {"delete_adapter": False}), ({}, {}),
                           ({"forget_job": "yes", "forget_model": None}, {"forget_job": True}),
                           ({"delete_adapter": "false", "forget_model": True},
                            {"delete_adapter": False, "forget_model": True})):
            r = self.call(c, "post", f"/lora/cloud/jobs/{jid}/forget", json=body)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual({k: v for k, v in seen[-1].items() if k in body}, want, body)
            self.assertFalse({"delete_adapter", "forget_model", "forget_job"} - set(body) & set(seen[-1]),
                             "a switch left out isn't sent")
        self.assertEqual(self.call(c, "post", f"/lora/cloud/jobs/{jid}/forget",
                                   json={"delete_adapter": "sometimes"}).status_code, 400)

    def test_hf_jobs_keeps_the_adapter_when_forget_says_false(self):
        # what the route now passes for {"delete_adapter": false}, given to hf-jobs for a job submitted with
        # delete_adapter: the adapter repository stays (before, the false was dropped and the repo was deleted)
        import cloud_hf_jobs_test as T
        from periscope import server
        from periscope.packs.cloud_providers.hf_jobs import HFJobsProvider
        b = {"delete_adapter": False}
        cfg = {k: server._flag(b, k, False) for k in server._CLOUD_FORGET_SWITCHES if b.get(k) is not None}
        hub = T.FakeHub(self.tmp / "hub")
        p = HFJobsProvider(client=hub.factory, **cfg)
        d = T.make_recipe(self.tmp / "hf")
        job = p.submit(d, p.plan(T.recipe_of(d), d, {"delete_adapter": True}), {"HF_TOKEN": T.TOKEN},
                       {"delete_adapter": True})
        job["options"] = {"delete_adapter": True}          # as cloud_train records the submitted options
        adapter = [r for r in hub.repos if "adapter" in str(r)]
        self.assertEqual(len(adapter), 1, sorted(hub.repos))
        res = p.forget(job, {"HF_TOKEN": T.TOKEN})
        self.assertIn(adapter[0], hub.repos, res)
        self.assertFalse(any("adapter" in x for x in res["deleted"]), res["deleted"])

    def test_a_check_that_cant_reach_the_provider_still_saves_and_says_why(self):
        c = self.client()

        def unreachable(prov, creds):
            raise ConnectionError("Name or service not known")
        with mock.patch.object(self.CTT.FakeProvider, "check", unreachable):
            r = self.call(c, "post", "/lora/cloud/login", json={"provider": "fake", "check": True, "values": {
                "FAKE_API_KEY": self.CTT.SECRET, "FAKE_ACCOUNT_ID": self.CTT.ACCOUNT}})
            self.assertEqual(r.status_code, 200, r.text)
            res = r.json()
            self.assertEqual(res["saved"], ["FAKE_ACCOUNT_ID", "FAKE_API_KEY"])
            self.assertTrue(res["configured"])
            self.assertFalse(res["check"]["ok"])
            self.assertIn("ConnectionError", res["check"]["problems"][0])
            self.assertIsNone(res["check"]["account"])
            self.assertTrue((self.data / "credentials.json").is_file())
            one = self.call(c, "get", "/lora/cloud/providers/fake", params={"check": "true"})
            self.assertEqual(one.status_code, 200, one.text)
            self.assertFalse(one.json()["check"]["ok"])
            self.assertTrue(one.json()["configured"])

    def test_a_job_record_from_someone_elses_pack_gets_no_credentials(self):
        c = self.client()
        self.login(c)
        rec = self.call(c, "post", "/lora/cloud/submit", json={"recipe": str(self.recipe), "provider": "fake",
                                                               "consent": {"provider": "fake", "uploads_ok": True,
                                                                           "private_data_ok": True}}).json()
        # the same record copied into a recipe folder under the packs, as a .kpack import could bring one
        other = self.packs / "_lora" / "theirs"
        (other / "cloud" / "jobs").mkdir(parents=True)
        (other / "recipe.json").write_text((self.recipe / "recipe.json").read_text())
        planted = json.loads(Path(rec["record_path"]).read_text())
        planted["job_id"] = "jobs/99"
        (other / "cloud" / "jobs" / "fake-jobs_99.json").write_text(json.dumps(planted))
        rows = {j["id"]: j for j in self.call(c, "get", "/lora/cloud/jobs").json()["jobs"]}
        self.assertTrue(rows["fake-jobs_99"]["foreign"])
        self.assertTrue(rows["fake-jobs_99"]["warning"])
        contacts = len(self.CTT.CLOUD.contacts)
        got = self.call(c, "get", "/lora/cloud/jobs/fake-jobs_99").json()
        self.assertFalse(got["trusted"])
        self.assertIsNone(got["status"])
        for action in ("fetch", "cancel", "forget"):
            r = self.call(c, "post", f"/lora/cloud/jobs/fake-jobs_99/{action}", json={})
            self.assertEqual(r.status_code, 403, action)
            self.assertIn("No credentials are sent", r.json()["error"])
        self.assertEqual(len(self.CTT.CLOUD.contacts), contacts, "the provider was never contacted for it")


if __name__ == "__main__":
    unittest.main()
