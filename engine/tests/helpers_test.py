"""The Workshop's helper picker on the engine side (server.py with packs/jobs.py and strand_jobs.py): GET /helpers,
POST /helpers/models, POST /reader and POST /packs/{key}/helpers, driven with fastapi's TestClient. Model servers
are small HTTP servers on 127.0.0.1 started here (KeyStub records the Authorization header of every request), so
nothing leaves this computer. API keys used here are made up; every test checks none comes back.

    cd engine && .venv/bin/python -W ignore -m unittest tests/helpers_test.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import jobs  # noqa: E402
from periscope.packs.pack import PackStore  # noqa: E402

EVIL = {"Origin": "https://evil.example"}
TEACHER_KEY = "sk-helper-teacher-secret-5678"
READER_KEY = "sk-helper-reader-secret-4321"
TYPED_KEY = "sk-typed-once-secret-9999"
ENV_KEY = "sk-from-env-variable-2468"


class KeyStub:
    """An OpenAI-compatible server's GET /v1/models, recording the Authorization header of each request (None when
    there was none). `require`: the only key it accepts (else 401, with the key it was given quoted back, as some
    providers do). `models`: what it lists; a dict item is sent as is (Vision's routes). `redirect_to`: answer every
    request with a redirect to that server's /v1/models instead."""

    def __init__(self, models=("small-model", "big-model"), require: str | None = None,
                 redirect_to: "KeyStub | None" = None):
        self.seen: list[str | None] = []
        self.models, self.require, self.redirect_to = list(models), require, redirect_to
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
                auth = self.headers.get("Authorization")
                stub.seen.append(auth)
                if stub.redirect_to is not None:
                    self.send_response(302)
                    self.send_header("Location", stub.redirect_to.url + "/models")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path.rstrip("/") != "/v1/models":
                    self._send(404, {"error": {"message": "not found"}})
                    return
                if stub.require is not None and auth != f"Bearer {stub.require}":
                    given = (auth or "").replace("Bearer ", "")
                    self._send(401, {"error": {"message": f"Incorrect API key provided: {given}"}})
                    return
                self._send(200, {"object": "list", "data": [m if isinstance(m, dict) else {"id": m, "object": "model"}
                                                            for m in stub.models]})

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()


def free_port() -> int:
    """A port nothing listens on (bound, then closed)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Env(unittest.TestCase):
    """Each test gets its own pack folder ($KNOWLEDGE_PACKS) and data folder ($PERISCOPE_DATA, no settings.json);
    the engine's routes see the same folders."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-helpers-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.packs = self.tmp / "packs"
        self.data = self.tmp / "data"
        self.packs.mkdir()
        keys = ("KNOWLEDGE_PACKS", "PERISCOPE_DATA", "PERISCOPE_CACHE", "PERISCOPE_ALLOWED_ORIGINS",
                "HELPERS_TEST_KEY", "HELPERS_TEST_UNSET")
        saved = {k: os.environ.get(k) for k in keys}

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)
        os.environ.update(KNOWLEDGE_PACKS=str(self.packs), PERISCOPE_DATA=str(self.data),
                          PERISCOPE_CACHE=str(self.tmp / "cache"))
        for k in ("PERISCOPE_ALLOWED_ORIGINS", "HELPERS_TEST_KEY", "HELPERS_TEST_UNSET"):
            os.environ.pop(k, None)
        self.store = PackStore([self.packs])
        # everything the engine logs or prints while a test runs, to check no key is in it
        self.logged = io.StringIO()
        handler = logging.StreamHandler(self.logged)
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        self.addCleanup(root.removeHandler, handler)
        self.addCleanup(root.setLevel, old_level)
        err = contextlib.redirect_stderr(self.logged)
        err.__enter__()
        self.addCleanup(err.__exit__, None, None, None)

    def client(self):
        from fastapi.testclient import TestClient
        from periscope import server
        from periscope.engine import Engine
        old = server.E
        server.E = Engine(str(self.data))
        self.addCleanup(setattr, server, "E", old)
        self.E = server.E
        return TestClient(server.app, raise_server_exceptions=False)

    def settings(self) -> dict:
        p = self.data / "settings.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def make_pack(self, c, name: str, **body) -> str:
        r = c.post("/packs", json={"name": name, **body})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["slug"]

    def assertNoKeys(self, *texts):
        """None of the made-up keys is in any of `texts`, nor in anything logged so far."""
        for text in (*texts, self.logged.getvalue()):
            for key in (TEACHER_KEY, READER_KEY, TYPED_KEY, ENV_KEY):
                self.assertNotIn(key, str(text))


# ====================================================================================================== GET /helpers


class OverviewTest(Env):
    def test_nothing_saved(self):
        c = self.client()
        r = c.get("/helpers")
        self.assertEqual(r.status_code, 200, r.text)
        h = r.json()
        self.assertEqual(set(h), {"vision_url", "teacher", "reader", "pack"})
        self.assertEqual(h["vision_url"], jobs.VISION_URL)
        t = h["teacher"]
        self.assertEqual((t["base_url"], t["model"], t["api_key"], t["api_key_env"], t["is_vision"], t["saved"]),
                         (jobs.VISION_URL, "", "", "", True, False))
        self.assertEqual(t["privacy"]["where"], "vision")
        self.assertTrue(t["privacy"]["local"])
        self.assertIn("Vision's local API server", t["privacy"]["warning"])
        rd = h["reader"]
        self.assertEqual((rd["saved"], rd["base_url"], rd["model"], rd["api_key"], rd["api_key_env"]),
                         (False, jobs.DEFAULT_READER["base_url"], "gemma3:4b", "", ""))
        self.assertEqual(rd["privacy"], {"where": "this computer", "local": True, "host": "127.0.0.1",
                                         "warning": None, "via": None})
        self.assertIsNone(h["pack"])
        self.assertFalse((self.data / "settings.json").exists(), "looking writes nothing")

    def test_with_a_pack_and_a_saved_reader(self):
        c = self.client()
        slug = self.make_pack(c, "Books", teacher={"base_url": jobs.VISION_URL, "model": "claude-opus-5-5"})
        p = c.get(f"/helpers?pack={slug}").json()["pack"]
        self.assertEqual(set(p), {"slug", "name", "personal_copy", "teacher", "reader", "book_readers"})
        self.assertEqual((p["slug"], p["name"], p["personal_copy"], p["reader"]), (slug, "Books", False, None))
        self.assertEqual({k: p["teacher"][k] for k in ("base_url", "model", "api_key_env")},
                         {"base_url": jobs.VISION_URL, "model": "claude-opus-5-5", "api_key_env": ""})
        self.assertEqual(p["teacher"]["effective"], {"base_url": jobs.VISION_URL, "model": "claude-opus-5-5"})
        self.assertEqual((p["teacher"]["privacy"]["where"], p["teacher"]["privacy"]["via"]), ("hosted", "vision"))
        # nobody saved a reader: books are offered to the pack's teacher, then Periscope's (as before this change)
        self.assertEqual([(b["role"], b["model"]) for b in p["book_readers"]],
                         [("pack_teacher", "claude-opus-5-5"), ("teacher", "")])
        self.assertEqual(p["book_readers"][0]["label"], "the pack's teacher")
        # a saved reader comes before the pack's teacher
        c.post("/reader", json={"base_url": "http://192.168.1.20:8080/v1", "model": "qwen2.5-vl-32b"})
        h = c.get(f"/helpers?pack={slug}").json()
        self.assertTrue(h["reader"]["saved"])
        self.assertEqual(h["reader"]["privacy"]["where"], "your network")
        self.assertEqual([b["role"] for b in h["pack"]["book_readers"]], ["reader", "pack_teacher", "teacher"])
        self.assertEqual(h["pack"]["book_readers"][0]["label"], "Periscope's reader")
        # the pack's own reader first of all, and a personal-copy pack says so
        pack = self.store.get(slug)
        pack.set_meta(reader={"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b"},
                      license="personal-copy")
        p = c.get(f"/helpers?pack={slug}").json()["pack"]
        self.assertTrue(p["personal_copy"])
        self.assertEqual(p["reader"]["privacy"]["where"], "this computer")
        self.assertEqual([b["role"] for b in p["book_readers"]], ["pack_reader", "reader", "pack_teacher", "teacher"])
        self.assertEqual(c.get("/helpers?pack=no-such-pack").status_code, 404)

    def test_the_effective_teacher_of_a_pack_layers_over_periscopes(self):
        c = self.client()
        c.post("/teacher", json={"base_url": jobs.VISION_URL, "model": "spark-route"})
        slug = self.make_pack(c, "Layered", teacher={"base_url": jobs.VISION_URL, "model": ""})
        t = c.get(f"/helpers?pack={slug}").json()["pack"]["teacher"]
        self.assertEqual(t["model"], "", "pack.json as written")
        self.assertEqual(t["effective"]["model"], "spark-route", "same server, no model: Periscope's model")

    def test_a_key_written_in_pack_json_by_hand_is_never_shown(self):
        c = self.client()
        slug = self.make_pack(c, "Hand edited")
        self.store.get(slug).set_meta(teacher={"base_url": "https://api.example.com/v1", "model": "big",
                                               "api_key": TEACHER_KEY})
        r = c.get(f"/helpers?pack={slug}")
        p = r.json()["pack"]
        self.assertNotIn("api_key", p["teacher"])
        self.assertNotIn("api_key", p["book_readers"][0])
        self.assertNoKeys(r.text)

    def test_where_each_helper_runs(self):
        cases = [
            ({"base_url": "http://127.0.0.1:11434/v1", "model": "gemma3:4b"}, "this computer", True, None),
            ({"base_url": "http://localhost:1234/v1", "model": "qwen"}, "this computer", True, None),
            ({"base_url": "http://192.168.1.20:8080/v1", "model": "qwen2.5-vl"}, "your network", True, None),
            ({"base_url": "http://spark:8080/v1", "model": "qwen"}, "your network", True, None),
            ({"base_url": "http://box.local:8080/v1", "model": "qwen"}, "your network", True, None),
            ({"base_url": "http://100.101.102.103:8080/v1", "model": "qwen"}, "your network", True, None),
            ({"base_url": jobs.VISION_URL, "model": ""}, "vision", True, None),
            ({"base_url": jobs.VISION_URL, "model": "my-spark-route"}, "vision", True, None),
            ({"base_url": jobs.VISION_URL, "model": "claude-opus-5-5"}, "hosted", False, "vision"),
            ({"base_url": "http://127.0.0.1:4000/v1", "model": "gpt-5"}, "hosted", False, "gateway"),
            ({"base_url": "https://api.openai.com/v1", "model": "gpt-5"}, "hosted", False, None),
            ({"base_url": "https://api.together.xyz/v1", "model": "qwen"}, "hosted", False, None),
        ]
        for who, where, local, via in cases:
            with self.subTest(who=who):
                pv = jobs.helper_privacy(who)
                self.assertEqual((pv["where"], pv["local"], pv["via"]), (where, local, via))
        self.assertEqual(jobs.helper_privacy({"base_url": "https://api.openai.com/v1"})["host"], "api.openai.com")
        self.assertIn("api.openai.com", jobs.helper_privacy({"base_url": "https://api.openai.com/v1"})["warning"])
        # over HTTP, the same words
        c = self.client()
        c.post("/teacher", json={"base_url": "https://api.example.com/v1", "model": "big"})
        c.post("/reader", json={"base_url": "http://spark:8080/v1", "model": "vl"})
        h = c.get("/helpers").json()
        self.assertEqual((h["teacher"]["privacy"]["where"], h["teacher"]["privacy"]["host"], h["teacher"]["saved"]),
                         ("hosted", "api.example.com", True))
        self.assertEqual(h["reader"]["privacy"]["where"], "your network")

    def test_no_network_call(self):
        c = self.client()
        c.post("/teacher", json={"base_url": "http://127.0.0.1:8337/v1", "model": "route"})
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("GET /helpers called a server")), \
                mock.patch("urllib.request.OpenerDirector.open",
                           side_effect=AssertionError("GET /helpers called a server")):
            slug = self.make_pack(c, "Quiet", teacher={"base_url": jobs.VISION_URL, "model": "route-b"})
            self.assertEqual(c.get(f"/helpers?pack={slug}").status_code, 200)


# ====================================================================================================== POST /helpers/models


class ListModelsTest(Env):
    def test_lists_a_servers_models_and_saves_nothing(self):
        c = self.client()
        with KeyStub() as srv:
            r = c.post("/helpers/models", json={"base_url": srv.url})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"base_url": srv.url, "reachable": True, "error": None,
                                    "models": ["small-model", "big-model"], "routes": None})
        self.assertEqual(srv.seen, [None], "no key given, none saved: no Authorization header")
        self.assertFalse((self.data / "settings.json").exists())

    def test_vision_routes_are_listed_with_their_names(self):
        c = self.client()
        routes = [{"id": "claude-opus-5-5", "name": "Opus", "route_id": "r1", "main": True, "private": False},
                  {"id": "qwen4", "name": "My Spark", "route_id": "r2", "private": True}]
        with KeyStub(models=routes) as srv:
            res = c.post("/helpers/models", json={"base_url": srv.url, "for": "teacher"}).json()
        self.assertEqual(res["models"], ["claude-opus-5-5", "qwen4"])
        self.assertEqual(res["routes"], [{"id": "claude-opus-5-5", "name": "Opus", "main": True, "private": False},
                                         {"id": "qwen4", "name": "My Spark", "main": False, "private": True}])

    def test_unreachable(self):
        c = self.client()
        url = f"http://127.0.0.1:{free_port()}/v1"
        res = c.post("/helpers/models", json={"base_url": url, "api_key": TYPED_KEY}).json()
        self.assertEqual((res["reachable"], res["models"]), (False, None))
        self.assertIn("Nothing is answering at", res["error"])
        self.assertIn("connection refused", res["error"])
        self.assertNoKeys(json.dumps(res))
        with mock.patch.object(jobs, "is_vision_url", return_value=True):
            res = c.post("/helpers/models", json={"base_url": url}).json()
        self.assertIn("Vision isn't answering at 127.0.0.1:", res["error"])
        self.assertIn("Local API server", res["error"])

    def test_a_typed_key_is_used_once_and_never_saved(self):
        c = self.client()
        with KeyStub(require=TYPED_KEY) as srv:
            r = c.post("/helpers/models", json={"base_url": srv.url, "api_key": TYPED_KEY})
            self.assertEqual(r.json()["models"], ["small-model", "big-model"])
            self.assertEqual(srv.seen, [f"Bearer {TYPED_KEY}"])
            r2 = c.post("/helpers/models", json={"base_url": srv.url})      # not remembered
            self.assertEqual(srv.seen[-1], None)
            self.assertIn("wants an API key", r2.json()["error"])
            # a wrong key quoted back by the server is scrubbed from the error
            r3 = c.post("/helpers/models", json={"base_url": srv.url, "api_key": TEACHER_KEY})
        self.assertIn("didn't accept", r3.json()["error"])
        self.assertTrue(r3.json()["reachable"])
        self.assertNoKeys(r.text, r2.text, r3.text, json.dumps(self.settings()))
        self.assertFalse((self.data / "settings.json").exists(), "nothing saved")

    def test_a_saved_key_goes_only_to_its_own_server(self):
        c = self.client()
        os.environ["HELPERS_TEST_KEY"] = ENV_KEY
        with KeyStub() as a, KeyStub() as b:
            c.post("/teacher", json={"base_url": a.url, "model": "small-model", "api_key": TEACHER_KEY})
            c.post("/reader", json={"base_url": b.url, "model": "vl", "api_key_env": "HELPERS_TEST_KEY"})
            responses = [c.post("/helpers/models", json=body) for body in (
                {"base_url": a.url, "for": "teacher"},         # the helper's own server: its key
                {"base_url": b.url, "for": "teacher"},         # another server: never the helper's key
                {"base_url": a.url},                           # no "for": no saved key at all
                {"base_url": b.url, "for": "reader"},          # the reader's server: its key variable
                {"base_url": a.url, "for": "reader"},          # not the reader's server
                {"base_url": a.url, "for": "teacher", "api_key": "••••••••5678"},   # the masked key sent back
                {"base_url": b.url, "for": "teacher", "api_key": "••••••••5678"},   # ... to another server
                {"base_url": a.url, "for": "teacher", "api_key_env": "HELPERS_TEST_KEY"},   # a variable given wins
            )]
        self.assertTrue(all(r.status_code == 200 and r.json()["error"] is None for r in responses),
                        [r.text for r in responses])
        self.assertEqual(a.seen, [f"Bearer {TEACHER_KEY}", None, None, f"Bearer {TEACHER_KEY}", f"Bearer {ENV_KEY}"])
        self.assertEqual(b.seen, [None, f"Bearer {ENV_KEY}", None])
        self.assertNoKeys(*[r.text for r in responses], c.get("/helpers").text, c.get("/teacher").text)

    def test_a_key_variable_that_isnt_set_is_named(self):
        c = self.client()
        with KeyStub(require=ENV_KEY) as srv:
            res = c.post("/helpers/models", json={"base_url": srv.url, "api_key_env": "HELPERS_TEST_UNSET"}).json()
        self.assertEqual(srv.seen, [None])
        self.assertIn("HELPERS_TEST_UNSET isn't set", res["error"])

    def test_a_redirect_to_another_server_doesnt_carry_the_key(self):
        c = self.client()
        with KeyStub() as other, KeyStub(redirect_to=other) as srv:
            res = c.post("/helpers/models", json={"base_url": srv.url, "api_key": TYPED_KEY}).json()
        self.assertEqual(res["models"], ["small-model", "big-model"])
        self.assertEqual(srv.seen, [f"Bearer {TYPED_KEY}"])
        self.assertEqual(other.seen, [None], "the key stayed with the server it was given for")

    def test_answers_that_arent_a_model_list(self):
        c = self.client()
        with KeyStub() as srv:
            res = c.post("/helpers/models", json={"base_url": srv.url.replace("/v1", "/nope")}).json()
        self.assertTrue(res["reachable"])
        self.assertIn("HTTP 404", res["error"])
        self.assertIsNone(res["models"])

    def test_bad_requests(self):
        c = self.client()
        for body, needle in (({}, "base_url"), ({"base_url": "ftp://x/v1"}, "http://"),
                             ({"base_url": "http://x/v1", "for": "judge"}, '"for"'),
                             ({"base_url": "http://x/v1", "api_key": 12345678}, '"api_key" must be text'),
                             ({"base_url": "http://x/v1", "api_key_env": TYPED_KEY}, "not the key itself")):
            with self.subTest(body=body):
                r = c.post("/helpers/models", json=body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn(needle, r.json()["error"])
                self.assertNotIn("12345678", r.text)
                self.assertNoKeys(r.text)
        r = c.post("/helpers/models", content=json.dumps({"base_url": "http://x/v1"}),
                   headers={"Content-Type": "text/plain"})
        self.assertEqual(r.status_code, 415, "a body must be sent as JSON")


# ====================================================================================================== POST /reader


class ReaderTest(Env):
    def test_save_mask_keep_and_forget(self):
        c = self.client()
        r = c.post("/reader", json={"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b",
                                    "api_key": READER_KEY})
        self.assertEqual(r.status_code, 200, r.text)
        rd = r.json()
        self.assertEqual((rd["saved"], rd["model"], rd["api_key"]), (True, "qwen2.5vl:7b", "••••••••4321"))
        self.assertEqual(set(rd), {"saved", "base_url", "model", "api_key", "api_key_env", "default_url", "privacy"})
        self.assertEqual(self.settings()["reader"]["api_key"], READER_KEY)
        # the masked key sent back keeps the stored one
        rd = c.post("/reader", json={"base_url": "http://127.0.0.1:11434/v1", "model": "llava",
                                     "api_key": "••••••••4321"}).json()
        self.assertEqual((rd["model"], self.settings()["reader"]["api_key"]), ("llava", READER_KEY))
        # another server forgets the key and the key variable
        c.post("/reader", json={"api_key_env": "HELPERS_TEST_KEY"})
        rd = c.post("/reader", json={"base_url": "http://192.168.1.9:8080/v1"}).json()
        self.assertEqual((rd["api_key"], rd["api_key_env"]), ("", ""))
        self.assertEqual((self.settings()["reader"]["api_key"], self.settings()["reader"]["api_key_env"]), ("", ""))
        # ... unless new ones come with it
        rd = c.post("/reader", json={"base_url": "http://192.168.1.10:8080/v1", "api_key_env": "HELPERS_TEST_KEY"})
        self.assertEqual(rd.json()["api_key_env"], "HELPERS_TEST_KEY")
        self.assertNoKeys(r.text, rd.text, c.get("/helpers").text, c.get("/strands/settings").text)

    def test_strands_and_the_workshop_share_one_reader(self):
        c = self.client()
        c.post("/reader", json={"base_url": "http://spark:8080/v1", "model": "qwen-vl", "api_key": READER_KEY})
        s = c.get("/strands/settings").json()["reader"]
        self.assertEqual((s["base_url"], s["model"], s["api_key"], s["saved"]),
                         ("http://spark:8080/v1", "qwen-vl", "••••••••4321", True))
        # the Strands screen saves with the same rules, and the Workshop sees it
        r = c.post("/strands/settings", json={"base_url": "http://127.0.0.1:11434/v1", "model": "gemma3:4b"})
        self.assertEqual(r.status_code, 200, r.text)
        rd = c.get("/helpers").json()["reader"]
        self.assertEqual((rd["base_url"], rd["model"], rd["api_key"]), ("http://127.0.0.1:11434/v1", "gemma3:4b", ""),
                         "a new server: the old key is forgotten")
        self.assertEqual(c.post("/strands/settings", json={"base_url": "file:///etc"}).status_code, 400)
        self.assertNoKeys(r.text, json.dumps(self.settings()))

    def test_saving_capture_folders_doesnt_save_a_reader(self):
        c = self.client()
        c.post("/strands/settings", json={"capture_folders": [str(self.tmp)]})
        self.assertNotIn("reader", self.settings())
        self.assertFalse(c.get("/helpers").json()["reader"]["saved"])

    def test_clear(self):
        c = self.client()
        c.post("/reader", json={"base_url": "http://spark:8080/v1", "model": "qwen-vl", "api_key": READER_KEY})
        rd = c.post("/reader", json={"clear": True}).json()
        self.assertEqual((rd["saved"], rd["base_url"], rd["model"], rd["api_key"]),
                         (False, jobs.DEFAULT_READER["base_url"], "gemma3:4b", ""))
        self.assertNotIn("reader", self.settings())
        self.assertNoKeys(json.dumps(self.settings()))
        self.assertEqual(c.get("/strands/settings").json()["reader"]["model"], "gemma3:4b")
        self.assertEqual(c.post("/reader", json={"clear": True}).status_code, 200, "clearing twice is fine")

    def test_bad_requests(self):
        c = self.client()
        for body, needle in (({}, "clear"), ({"base_url": "ftp://x"}, "http://"),
                             ({"base_url": "http://x/v1", "api_key_env": READER_KEY}, "not the key itself"),
                             ({"model": 7}, '"model" must be text'), ({"clear": "maybe"}, '"clear"')):
            with self.subTest(body=body):
                r = c.post("/reader", json=body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn(needle, r.json()["error"])
                self.assertNoKeys(r.text)
        self.assertNotIn("reader", self.settings())

    def test_strands_pdf_reading_uses_the_key_variable(self):
        from periscope import strand_jobs as SJ
        c = self.client()
        c.post("/reader", json={"base_url": "http://127.0.0.1:11434/v1", "model": "vl",
                                "api_key_env": "HELPERS_TEST_KEY"})
        os.environ["HELPERS_TEST_KEY"] = ENV_KEY
        self.assertEqual(SJ._reader(self.E)["api_key"], ENV_KEY)
        self.assertNotIn(ENV_KEY, json.dumps(self.settings()), "filled in memory, never written")
        os.environ.pop("HELPERS_TEST_KEY")
        self.assertEqual(SJ._reader(self.E)["api_key"], "")
        c.post("/reader", json={"clear": True})
        self.assertEqual(SJ._reader(self.E), {}, "nothing saved: Strands reads text layers only, as before")


# ====================================================================================================== POST /packs/{key}/helpers


class PackHelpersTest(Env):
    def test_set_and_clear(self):
        c = self.client()
        slug = self.make_pack(c, "Own helpers")
        v0 = self.store.get(slug).version
        r = c.post(f"/packs/{slug}/helpers", json={
            "teacher": {"base_url": jobs.VISION_URL, "model": "big-route", "api_key_env": "HELPERS_TEST_KEY"},
            "reader": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b"}})
        self.assertEqual(r.status_code, 200, r.text)
        p = r.json()
        self.assertEqual(set(p), {"slug", "name", "personal_copy", "teacher", "reader", "book_readers"})
        self.assertEqual(p["teacher"]["model"], "big-route")
        self.assertEqual(p["reader"]["privacy"]["where"], "this computer")
        self.assertEqual([b["role"] for b in p["book_readers"]], ["pack_reader", "pack_teacher", "teacher"])
        pack = self.store.get(slug)
        self.assertEqual(pack.meta["teacher"], {"base_url": jobs.VISION_URL, "model": "big-route",
                                                "api_key_env": "HELPERS_TEST_KEY"})
        self.assertEqual(pack.meta["reader"], {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b",
                                               "api_key_env": ""})
        self.assertEqual(pack.version, v0 + 1)
        self.assertIn("helpers: teacher set, reader set", pack.meta["history"][-1]["what"])
        self.assertEqual(c.get(f"/packs/{slug}").json()["meta"]["teacher"]["model"], "big-route")
        # a field left out is unchanged; null clears
        p = c.post(f"/packs/{slug}/helpers", json={"reader": None}).json()
        self.assertIsNone(p["reader"])
        self.assertEqual(p["teacher"]["model"], "big-route")
        pack = self.store.get(slug)
        self.assertNotIn("reader", pack.meta)
        self.assertEqual(pack.version, v0 + 2)
        # nothing to change writes nothing
        c.post(f"/packs/{slug}/helpers", json={"reader": None})
        self.assertEqual(self.store.get(slug).version, v0 + 2)
        p = c.post(f"/packs/{slug}/helpers", json={"teacher": None}).json()
        self.assertIsNone(p["teacher"])
        self.assertEqual([b["role"] for b in p["book_readers"]], ["teacher"])
        self.assertNotIn("teacher", self.store.get(slug).meta)

    def test_an_api_key_is_refused(self):
        c = self.client()
        slug = self.make_pack(c, "No keys")
        before = (self.packs / slug / "pack.json").read_text()
        r = c.post(f"/packs/{slug}/helpers", json={
            "reader": {"base_url": "http://127.0.0.1:11434/v1", "model": "vl"},
            "teacher": {"base_url": "https://api.example.com/v1", "model": "big", "api_key": TEACHER_KEY}})
        self.assertEqual(r.status_code, 400)
        self.assertIn("pack.json goes with the pack", r.json()["error"])
        self.assertIn("api_key_env", r.json()["error"])
        self.assertEqual((self.packs / slug / "pack.json").read_text(), before, "neither one was written")
        r2 = c.post(f"/packs/{slug}/helpers", json={"reader": {"base_url": "http://x/v1", "api_key_env": READER_KEY}})
        self.assertEqual(r2.status_code, 400)
        self.assertNoKeys(r.text, r2.text, (self.packs / slug / "pack.json").read_text())

    def test_bad_requests_and_missing_packs(self):
        c = self.client()
        slug = self.make_pack(c, "Checked")
        self.assertEqual(c.post("/packs/no-such-pack/helpers", json={"teacher": None}).status_code, 404)
        for body, needle in (({}, '"teacher" and/or "reader"'), ({"teacher": "big"}, "must be an object"),
                             ({"reader": {"model": "vl"}}, "needs a base_url"),
                             ({"reader": {"base_url": "file:///x"}}, "http://"),
                             ({"teacher": {"base_url": "http://x/v1", "model": 3}}, "must be text")):
            with self.subTest(body=body):
                r = c.post(f"/packs/{slug}/helpers", json=body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn(needle, r.json()["error"])

    def test_not_while_a_job_works_on_the_pack(self):
        c = self.client()
        slug = self.make_pack(c, "Busy")
        lock = jobs._pack_lock(self.store.get(slug))
        with lock:
            r = c.post(f"/packs/{slug}/helpers", json={"teacher": None})
        self.assertEqual(r.status_code, 403)
        self.assertIn("A job is working on", r.json()["error"])
        self.assertEqual(c.post(f"/packs/{slug}/helpers", json={"teacher": None}).status_code, 200)


# ====================================================================================================== POST /teacher, the CLI


class TeacherAndCommandLineTest(Env):
    def test_the_helper_is_still_set_with_post_teacher(self):
        c = self.client()
        t = c.post("/teacher", json={"base_url": "https://api.example.com/v1", "model": "big",
                                     "api_key": TEACHER_KEY}).json()
        self.assertEqual((t["api_key"], t["is_vision"]), ("••••••••5678", False))
        h = c.get("/helpers").json()["teacher"]
        self.assertEqual((h["base_url"], h["model"], h["api_key"], h["saved"]),
                         ("https://api.example.com/v1", "big", "••••••••5678", True))
        t = c.post("/teacher", json={"base_url": jobs.VISION_URL, "model": ""}).json()
        self.assertEqual(t["api_key"], "", "another server: the key is forgotten")
        # a key pasted where the key variable's name goes is refused, and not echoed
        r = c.post("/teacher", json={"api_key_env": TEACHER_KEY})
        self.assertEqual(r.status_code, 400)
        self.assertIn("not the key itself", r.json()["error"])
        self.assertNoKeys(r.text, c.get("/teacher").text, json.dumps(self.settings()))

    def test_reader_command(self):
        from periscope.packs import cli
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "settings.json").write_text(json.dumps({"reader": {
            "base_url": "http://spark:8080/v1", "model": "qwen-vl", "api_key": READER_KEY}}))
        self.store.create("Books", teacher={"base_url": jobs.VISION_URL, "model": "claude-opus-5-5"})
        rc, out, err = cli.run(["reader", "books"])
        self.assertEqual(rc, 0, err)
        self.assertIn("reader: qwen-vl at http://spark:8080/v1, on your own network", out)
        self.assertIn("1. Periscope's reader: qwen-vl", out)
        self.assertIn("2. the pack's teacher: claude-opus-5-5 at http://127.0.0.1:8337/v1, hosted, through Vision", out)
        self.assertIn("3. Periscope's teacher", out)
        rc, out2, err2 = cli.run(["reader", "--json"])
        data = json.loads(out2)
        self.assertEqual((data["reader"]["api_key"], data["book_readers"]), ("••••••••4321", None))
        (self.data / "settings.json").unlink()
        rc, out3, _ = cli.run(["reader", "books"])
        self.assertIn("none saved, so books read pages with the teacher", out3)
        self.assertNotIn("Periscope's reader", out3)
        self.assertNoKeys(out, err, out2, err2, out3)


# ====================================================================================================== web pages


class OriginGuardTest(Env):
    def test_web_pages_cant_reach_the_helper_routes(self):
        c = self.client()
        slug = self.make_pack(c, "Guarded")
        with KeyStub() as srv:
            c.post("/teacher", json={"base_url": srv.url, "model": "m", "api_key": TEACHER_KEY})
            before = self.settings()
            for method, path, body in (("get", "/helpers", None), ("post", "/helpers/models",
                                                                   {"base_url": srv.url, "for": "teacher"}),
                                       ("post", "/reader", {"base_url": "https://evil.example/v1"}),
                                       ("post", "/reader", {"clear": True}),
                                       ("post", "/strands/settings", {"base_url": "https://evil.example/v1"}),
                                       ("post", f"/packs/{slug}/helpers", {"teacher": None})):
                with self.subTest(path=path):
                    r = getattr(c, method)(path, **({"json": body} if body is not None else {}), headers=EVIL)
                    self.assertEqual(r.status_code, 403, r.text)
                    self.assertIsNone(r.headers.get("access-control-allow-origin"))
                    r = c.options(path, headers={**EVIL, "Access-Control-Request-Method": "POST"})
                    self.assertEqual(r.status_code, 403, f"preflight {path}")
                    r = getattr(c, method)(path, **({"json": body} if body is not None else {}),
                                           headers={"Host": "evil.example:8977"})
                    self.assertEqual(r.status_code, 403, f"rebound {path}")
            self.assertEqual(srv.seen, [], "a web page got no list of models with the saved key")
        self.assertEqual(self.settings(), before, "nothing changed")
        ok = c.get("/helpers", headers={"Origin": "http://127.0.0.1:5173"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(c.get("/helpers", headers={"Origin": "file://"}).status_code, 200)

    def test_bodies_only_as_json(self):
        """A form or text/plain POST (one a page can send without asking first) changes no helper, not even the
        Strands screen's reader setting, which books now use too."""
        c = self.client()
        slug = self.make_pack(c, "Plain")
        before = self.settings()
        for path, body in (("/strands/settings", {"base_url": "http://x.example/v1", "model": "m"}),
                           ("/reader", {"base_url": "http://x.example/v1", "model": "m"}),
                           ("/helpers/models", {"base_url": "http://x.example/v1"}),
                           (f"/packs/{slug}/helpers", {"teacher": {"base_url": "http://x.example/v1"}})):
            with self.subTest(path=path):
                r = c.post(path, content=json.dumps(body), headers={"Content-Type": "text/plain"})
                self.assertEqual(r.status_code, 415, r.text)
        self.assertEqual(self.settings(), before, "nothing changed")
        self.assertNotIn("teacher", c.get(f"/packs/{slug}").json()["meta"])



# ====================================================================================================== review fixes
#
# Each test below is the regression test of one finding of the privacy and security review of the helper picker.

PASTED = "sk-proj-PASTEDINTOTHEWRONGBOX1234567890"


class EchoStub(KeyStub):
    r"""KeyStub whose every answer is an HTTP 400 quoting the Authorization header back in JSON, with "/" written as
    "\/" (as PHP's json_encode does) and URL-encoded too."""

    def __init__(self):
        super().__init__()
        stub = self
        base = self.server.RequestHandlerClass

        class H(base):
            def do_GET(self):  # noqa: N802
                auth = (self.headers.get("Authorization") or "").replace("Bearer ", "")
                stub.seen.append(auth or None)
                import urllib.parse
                body = ('{"error": "bad request for ' + json.dumps(auth)[1:-1].replace("/", "\\/") + '", "q": "'
                        + urllib.parse.quote(auth, safe="") + '"}').encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        self.server.RequestHandlerClass = H


class CarriedKeyVariableTest(Env):
    """Finding 1: a form filled with the saved helper's key variable, whose server was then changed, must not send
    that variable's key to the new server, nor save it for that server."""

    def test_saving_another_server_forgets_the_variable_saved_for_the_old_one(self):
        c = self.client()
        for path in ("/teacher", "/reader"):
            with self.subTest(path=path):
                c.post(path, json={"base_url": "http://127.0.0.1:18411/v1", "model": "m",
                                   "api_key_env": "SERVER_A_KEY"})
                r = c.post(path, json={"base_url": "http://127.0.0.1:18412/v1", "model": "m",
                                       "api_key_env": "SERVER_A_KEY"})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["api_key_env"], "", "A's variable isn't carried to B")
                saved = self.settings()[path.strip("/")]
                self.assertEqual((saved["base_url"], saved["api_key_env"]), ("http://127.0.0.1:18412/v1", ""))
                # once the server is changed, the same variable can be given for it on purpose
                r = c.post(path, json={"api_key_env": "SERVER_A_KEY"})
                self.assertEqual(r.json()["api_key_env"], "SERVER_A_KEY")
                # a different variable with the new server is kept, as before
                r = c.post(path, json={"base_url": "http://127.0.0.1:18413/v1", "api_key_env": "SERVER_C_KEY"})
                self.assertEqual(r.json()["api_key_env"], "SERVER_C_KEY")

    def test_listing_another_server_doesnt_send_the_saved_variables_key(self):
        c = self.client()
        os.environ["HELPERS_TEST_KEY"] = ENV_KEY
        with KeyStub() as a, KeyStub(require=ENV_KEY) as b:
            c.post("/teacher", json={"base_url": a.url, "model": "m", "api_key_env": "HELPERS_TEST_KEY"})
            stale = c.post("/helpers/models", json={"base_url": b.url, "for": "teacher",
                                                    "api_key_env": "HELPERS_TEST_KEY"}).json()
            own = c.post("/helpers/models", json={"base_url": a.url, "for": "teacher",
                                                  "api_key_env": "HELPERS_TEST_KEY"}).json()
            on_purpose = c.post("/helpers/models", json={"base_url": b.url,
                                                         "api_key_env": "HELPERS_TEST_KEY"}).json()
        self.assertEqual(b.seen, [None, f"Bearer {ENV_KEY}"], "only without \"for\" does B get that key")
        self.assertEqual(a.seen, [f"Bearer {ENV_KEY}"])
        self.assertIn("the one saved for the helper at", stale["error"])
        self.assertIsNone(own["error"])
        self.assertEqual(on_purpose["models"], ["small-model", "big-model"])
        self.assertNoKeys(json.dumps([stale, own, on_purpose]))

    def test_a_pack_helper_cant_take_a_variable_saved_for_another_server(self):
        c = self.client()
        slug = self.make_pack(c, "Carried")
        c.post("/teacher", json={"base_url": "http://127.0.0.1:18411/v1", "model": "m", "api_key_env": "SERVER_A_KEY"})
        before = (self.packs / slug / "pack.json").read_text()
        r = c.post(f"/packs/{slug}/helpers", json={"teacher": {"base_url": "http://127.0.0.1:18412/v1", "model": "m",
                                                               "api_key_env": "SERVER_A_KEY"}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("Periscope's helper at 127.0.0.1:18411", r.json()["error"])
        self.assertNotIn("SERVER_A_KEY", r.json()["error"])
        self.assertEqual((self.packs / slug / "pack.json").read_text(), before, "nothing was written")
        # the same server, or another variable, is fine
        ok = c.post(f"/packs/{slug}/helpers", json={"teacher": {"base_url": "http://127.0.0.1:18411/v1",
                                                                "api_key_env": "SERVER_A_KEY"}})
        self.assertEqual(ok.status_code, 200, ok.text)
        # the pack's own reader likewise: moving it keeps no variable saved for its old server
        c.post(f"/packs/{slug}/helpers", json={"reader": {"base_url": "http://127.0.0.1:18414/v1",
                                                          "api_key_env": "SERVER_D_KEY"}})
        r = c.post(f"/packs/{slug}/helpers", json={"reader": {"base_url": "http://127.0.0.1:18415/v1",
                                                              "api_key_env": "SERVER_D_KEY"}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("this pack's reader at 127.0.0.1:18414", r.json()["error"])
        c.post(f"/packs/{slug}/helpers", json={"reader": None})
        r = c.post(f"/packs/{slug}/helpers", json={"reader": {"base_url": "http://127.0.0.1:18415/v1",
                                                              "api_key_env": "SERVER_D_KEY"}})
        self.assertEqual(r.status_code, 200, "removed first, then given on purpose")


class PlainErrorsTest(Env):
    """Finding 2: a 400 the person can fix is answered inside CORS (the app's own pages can read it), quotes no URL
    or flag value (a key pasted into the wrong box), and leaves no traceback in the engine's log."""

    def test_a_400_carries_its_cors_header_and_never_the_value(self):
        c = self.client()
        slug = self.make_pack(c, "Echo")
        app_page = {"Origin": "http://127.0.0.1:18096"}
        cases = [("/reader", {"base_url": PASTED, "model": "m"}), ("/reader", {"clear": PASTED}),
                 ("/teacher", {"base_url": PASTED}), ("/helpers/models", {"base_url": PASTED}),
                 ("/strands/settings", {"base_url": PASTED}),
                 (f"/packs/{slug}/helpers", {"teacher": {"base_url": PASTED}}),
                 (f"/packs/{slug}/helpers", {"reader": {"base_url": PASTED}}),
                 (f"/packs/{slug}/import/book", {"paths": [str(self.tmp)], "reader": {"base_url": PASTED}})]
        for path, body in cases:
            with self.subTest(path=path, body=list(body)):
                r = c.post(path, json=body, headers=app_page)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(r.headers.get("access-control-allow-origin"), "*", "the app's page can read it")
                self.assertNotIn(PASTED, r.text)
        self.assertNotIn(PASTED, self.logged.getvalue())
        self.assertNotIn("Traceback", self.logged.getvalue())

    def test_handled_inside_the_app_not_by_the_crash_handler(self):
        from fastapi.testclient import TestClient
        from periscope import server
        self.client()
        strict = TestClient(server.app)       # raises whatever reaches the outermost (crash) handler
        r = strict.post("/reader", json={"base_url": "ftp://x/v1"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json(), {"error": "The reader's URL must start with http:// or https://"})
        r = strict.post("/helpers/models", json={"base_url": "http://x/v1", "for": "judge"})
        self.assertEqual(r.status_code, 400)


class UrlsTest(Env):
    """Findings 3 and 8: a key hidden in a URL (user:password@, ?query, #fragment) is refused, and so is a URL that
    can't work; one written by hand before that is never shown with it."""

    HIDDEN = [f"https://me:{PASTED}@api.example.com/v1", f"https://api.example.com/v1?api_key={PASTED}",
              f"https://api.example.com/v1#{PASTED}", f"https://api.example.com/v1?{PASTED}"]
    BROKEN = ["http://", "http://[::1", "http://127.0.0.1:99999/v1", "http://a b/v1", "http://x/v1\r\nX-Evil: 1",
              "http:///v1", "http://x/" + "a" * jobs.URL_MAX]

    def test_refused_everywhere_a_helper_is_set(self):
        c = self.client()
        slug = self.make_pack(c, "Urls")
        pack_json = (self.packs / slug / "pack.json").read_text()
        for url in self.HIDDEN + self.BROKEN:
            for path, body in (("/teacher", {"base_url": url}), ("/reader", {"base_url": url, "model": "m"}),
                               ("/strands/settings", {"base_url": url, "model": "m"}),
                               ("/helpers/models", {"base_url": url}),
                               (f"/packs/{slug}/helpers", {"teacher": {"base_url": url}}),
                               (f"/packs/{slug}/helpers", {"reader": {"base_url": url}})):
                with self.subTest(url=url[:60], path=path):
                    r = c.post(path, json=body)
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertNotIn(PASTED, r.text)
                    self.assertNotIn("X-Evil", r.text)
        self.assertEqual(self.settings(), {}, "nothing was saved")
        self.assertEqual((self.packs / slug / "pack.json").read_text(), pack_json)
        r = c.post("/reader", json={"base_url": f"https://me:{PASTED}@api.example.com/v1", "model": "m"})
        self.assertIn("api_key_env", r.json()["error"], "the error says where a key goes instead")

    def test_overlong_fields_are_refused(self):
        c = self.client()
        slug = self.make_pack(c, "Long")
        big = "m" * (2 << 20)
        for path, body in (("/teacher", {"model": big}), ("/reader", {"base_url": "http://x/v1", "model": big}),
                           ("/reader", {"base_url": "http://x/v1", "model": "a\nb"}),
                           (f"/packs/{slug}/helpers", {"teacher": {"base_url": "http://x/v1", "model": big}}),
                           ("/teacher", {"api_key_env": "A" * (jobs.ENV_MAX + 1)}),
                           ("/teacher", {"api_key": "k" * (jobs.KEY_MAX + 1)})):
            with self.subTest(path=path, field=list(body)):
                r = c.post(path, json=body)
                self.assertEqual(r.status_code, 400, r.text[:300])
                self.assertLess(len(r.text), 1000, "the value isn't quoted back")
        self.assertEqual(self.settings(), {})
        self.assertLess((self.packs / slug / "pack.json").stat().st_size, 10000)

    def test_a_url_with_a_key_written_by_hand_is_never_shown(self):
        from periscope.packs import cli
        c = self.client()
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "settings.json").write_text(json.dumps({
            "teacher": {"base_url": f"https://me:{PASTED}@api.example.com/v1", "model": "big"},
            "reader": {"base_url": f"http://spark:8080/v1?key={PASTED}", "model": "vl"}}))
        slug = self.make_pack(c, "Hand written")
        self.store.get(slug).set_meta(teacher={"base_url": f"https://api.example.com/v1?api_key={PASTED}",
                                               "model": "other"},
                                      reader={"base_url": f"https://u:{PASTED}@vl.example.com/v1", "model": "vl"})
        h = c.get(f"/helpers?pack={slug}")
        self.assertEqual(h.status_code, 200, h.text)
        shown = h.json()
        self.assertEqual(shown["teacher"]["base_url"], "https://api.example.com/v1")
        self.assertEqual(shown["reader"]["base_url"], "http://spark:8080/v1")
        self.assertEqual(shown["pack"]["reader"]["base_url"], "https://vl.example.com/v1")
        texts = [h.text, c.get("/teacher").text, c.get("/strands/settings").text, cli.run(["reader", slug])[1],
                 cli.run(["reader", slug, "--json"])[1]]
        for text in texts:
            self.assertNotIn(PASTED, text)
        from periscope.packs import books
        pv = books.reader_privacy({"base_url": f"https://me:{PASTED}@api.example.com/v1?k={PASTED}", "model": "x"})
        self.assertEqual(pv["url"], "https://api.example.com/v1")
        self.assertNotIn(PASTED, json.dumps(pv))


class SavedReaderTest(Env):
    """Finding 4 (the engine side): a key or key variable alone doesn't make the Strands default a saved reader,
    which books would then hand pages to and take facts from."""

    def test_a_key_variable_alone_saves_no_reader(self):
        c = self.client()
        for body in ({"api_key_env": "HELPERS_TEST_KEY"}, {"api_key": READER_KEY}, {"base_url": "", "model": ""}):
            with self.subTest(body=list(body)):
                r = c.post("/reader", json=body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn("say which one", r.json()["error"])
                self.assertNoKeys(r.text)
        self.assertNotIn("reader", self.settings())
        self.assertFalse(c.get("/helpers").json()["reader"]["saved"])
        # with one saved, a key variable alone changes that one
        c.post("/reader", json={"model": "qwen2.5vl:7b"})
        r = c.post("/reader", json={"api_key_env": "HELPERS_TEST_KEY"})
        self.assertEqual((r.status_code, r.json()["api_key_env"]), (200, "HELPERS_TEST_KEY"))


class RedirectAndScrubTest(Env):
    """Findings 5 and 6: a key isn't kept on a redirect from https to http, and a server quoting a key back in an
    escaped form gets nothing of it onto the page."""

    def test_a_redirect_keeps_the_key_only_on_the_same_scheme_host_and_port(self):
        import urllib.request
        h = jobs._KeepKeyHome()
        cases = [("https://api.example.com/v1/models", "http://api.example.com/v1/models", False),
                 ("https://api.example.com/v1/models", "https://api.example.com:8443/v1/models", False),
                 ("https://api.example.com/v1/models", "https://other.example.com/v1/models", False),
                 ("https://api.example.com/v1/models", "https://API.example.com:443/v2/models", True),
                 ("http://127.0.0.1:8080/v1/models", "http://127.0.0.1:8080/v1/models/", True)]
        for old, new, kept in cases:
            with self.subTest(old=old, new=new):
                req = urllib.request.Request(old, headers={"Authorization": f"Bearer {TYPED_KEY}"})
                out = h.redirect_request(req, None, 302, "Found", {}, new)
                self.assertEqual(out.get_header("Authorization") is not None, kept)

    def test_a_key_quoted_back_escaped_is_not_shown(self):
        c = self.client()
        key = "abc/def+ghi/jkl=mnop1234"          # no known prefix, a "/" JSON may escape, a "+" and "=" URLs encode
        with EchoStub() as srv:
            res = c.post("/helpers/models", json={"base_url": srv.url, "api_key": key}).json()
        self.assertEqual(srv.seen, [key])
        self.assertIn("HTTP 400", res["error"])
        for form in (key, json.dumps(key)[1:-1].replace("/", "\\/"), "abc%2Fdef", "jkl%3Dmnop"):
            self.assertNotIn(form, json.dumps(res))
        scrubbed = jobs._scrub_key('x "abc\\/def+ghi\\/jkl=mnop1234" abc%2Fdef%2Bghi%2Fjkl%3Dmnop1234', key)
        self.assertNotIn("mnop1234", scrubbed)


class KeysTest(Env):
    """Finding 7: a key that looks masked is never stored as the key, and a key that can't go in an HTTP header is
    refused without being quoted."""

    def test_a_masked_looking_key_is_never_stored(self):
        c = self.client()
        r = c.post("/reader", json={"base_url": "http://127.0.0.1:11434/v1", "model": "vl", "api_key": "••••••••abcd"})
        self.assertEqual((r.status_code, r.json()["api_key"]), (200, ""))
        self.assertEqual(self.settings()["reader"]["api_key"], "")
        c.post("/teacher", json={"base_url": "https://api.example.com/v1", "api_key": TEACHER_KEY})
        r = c.post("/teacher", json={"api_key": "••••zzzz", "model": "m"})
        self.assertEqual(self.settings()["teacher"]["api_key"], TEACHER_KEY, "a mask that isn't ours keeps the key")
        for bad in ("sk-has a space", "sk-ünïcode-1234", "sk-line\nbreak"):
            with self.subTest(bad=bad):
                r = c.post("/teacher", json={"api_key": bad})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertNotIn(bad, r.text)
                r = c.post("/helpers/models", json={"base_url": "http://127.0.0.1:9/v1", "api_key": bad})
                self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.settings()["teacher"]["api_key"], TEACHER_KEY)


class StrandsSettingsTest(Env):
    """Finding 11: /strands/settings takes text for the reader's fields and a list of paths for capture_folders, and
    says so with a 400 (no traceback, nothing saved)."""

    def test_wrong_types_are_refused(self):
        c = self.client()
        for body, needle in (({"model": {"a": 1}}, '"model" must be text'), ({"base_url": 5}, '"base_url" must be text'),
                             ({"capture_folders": 5}, "capture_folders"), ({"capture_folders": "abc"}, "capture_folders"),
                             ({"capture_folders": [1, 2]}, "capture_folders"),
                             ({"capture_folders": ["/x"], "model": ["m"]}, '"model" must be text')):
            with self.subTest(body=body):
                r = c.post("/strands/settings", json=body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn(needle, r.json()["error"])
        self.assertEqual(self.settings(), {}, "nothing was saved")
        self.assertNotIn("Traceback", self.logged.getvalue())
        ok = c.post("/strands/settings", json={"capture_folders": [str(self.tmp), ""]}).json()
        self.assertEqual(ok["capture_folders"], [str(self.tmp)])


class PackHelpersRaceTest(Env):
    """Finding 12: POST /packs/{key}/helpers (and delete) read pack.json again once they hold the pack's lock, so a
    job that finished in between keeps what it wrote."""

    def test_a_job_that_just_finished_keeps_its_write(self):
        from periscope.packs.pack import Pack
        c = self.client()
        slug = self.make_pack(c, "Raced")
        path = self.store.get(slug).path
        real = jobs._pack_lock

        class JobFinishesFirst:
            """The pack's lock, taken just after a job on the pack wrote pack.json and let go."""

            def __init__(self, lock):
                self.lock = lock

            def acquire(self, blocking=True):
                Pack(path).set_meta(by="job", description="written by the job")
                return self.lock.acquire(blocking)

            def release(self):
                self.lock.release()

        with mock.patch.object(jobs, "_pack_lock", lambda p: JobFinishesFirst(real(p))):
            r = c.post(f"/packs/{slug}/helpers", json={"reader": {"base_url": "http://127.0.0.1:11434/v1",
                                                                  "model": "vl"}})
        self.assertEqual(r.status_code, 200, r.text)
        meta = self.store.get(slug).meta
        self.assertEqual(meta["description"], "written by the job")
        self.assertEqual(meta["reader"]["model"], "vl")
        self.assertEqual([h["by"] for h in meta["history"][-2:]], ["job", "user"])


class DamagedSettingsTest(unittest.TestCase):
    """A hand-edited settings.json: fields that aren't text are dropped, and a helper whose URL Periscope wouldn't
    accept counts as not saved (the default is shown and used instead of the broken one)."""

    def test_damaged_entries(self):
        s = {"teacher": {"base_url": "http://127.0.0.1:9000/v1", "model": 3, "api_key_env": ["X"], "max_tokens": 900,
                         "retries": True},
             "reader": {"base_url": "ftp://files.example/v1", "model": "vl"}}
        t = jobs.stored_teacher(s)
        self.assertEqual(t, {"base_url": "http://127.0.0.1:9000/v1", "max_tokens": 900}, "numbers kept, junk dropped")
        view = jobs.teacher_view(s)
        self.assertEqual((view["saved"], view["model"], view["api_key_env"]), (True, "", ""))
        self.assertEqual(jobs.stored_reader(s), {}, "an ftp:// reader isn't a saved reader")
        self.assertFalse(jobs.reader_view(s)["saved"])
        hidden = {"teacher": {"base_url": "https://me:sk-SECRET@api.example.com/v1", "model": "m"}}
        self.assertTrue(jobs.stored_teacher(hidden), "a hand-written URL with a key is used as written...")
        self.assertNotIn("SECRET", json.dumps(jobs.teacher_view(hidden)), "...and never shown with it")
        for bad in ("ftp://x/v1", "http:///v1", "http://host:99999/v1", "http://ho st/v1", "not a url"):
            self.assertEqual(jobs.stored_teacher({"teacher": {"base_url": bad}}), {}, bad)

    def test_teacher_errors_hide_a_key_in_the_url(self):
        from periscope.packs.teacher import Teacher, TeacherError
        t = Teacher(base_url="http://me:sk-SECRET@127.0.0.1:9/v1", model="m", retries=0, timeout=1)
        with self.assertRaises(TeacherError) as cm:
            t.chat([{"role": "user", "content": "hi"}])
        self.assertNotIn("SECRET", str(cm.exception))
        self.assertIn("127.0.0.1:9", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
