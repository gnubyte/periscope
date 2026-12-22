"""The OpenAI-compatible endpoint on Periscope's loaded model, with and without a live strand.

    cd engine && .venv/bin/python -m unittest tests/openai_api_test.py -v
"""
from __future__ import annotations

import contextlib
import json
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import httpx  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from periscope import openai_api, strands as st  # noqa: E402
from periscope.engine import Engine  # noqa: E402
from periscope.gguf_io import GGUFSet  # noqa: E402
from periscope.tokenizer import make_tokenizer  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402


class OpenAIEndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-openai-"))
        path = write_tiny_gemma(str(cls.tmp / "tiny.gguf"), name="tiny-openai")
        cls.E = Engine(str(cls.tmp / "data"))
        cls.E.load("tiny-openai", path)
        for _ in range(600):
            if cls.E.status["state"] != "loading":
                break
            time.sleep(0.05)
        assert cls.E.status["state"] == "ready", cls.E.status
        app = FastAPI()
        app.include_router(openai_api.router)
        openai_api.bind(lambda: cls.E)
        cls.c = TestClient(app, raise_server_exceptions=False)

    def ask(self, model, max_tokens=8):
        r = self.c.post("/v1/chat/completions", json={"model": model, "max_tokens": max_tokens, "messages": [
            {"role": "system", "content": "be brief"}, {"role": "user", "content": "say the word"}]})
        return r

    def test_dialog_folding(self):
        system, turns = openai_api.dialog([{"role": "system", "content": "s"}, {"role": "assistant", "content": "x"},
                                           {"role": "user", "content": [{"type": "text", "text": "a"}]},
                                           {"role": "user", "content": "b"}])
        self.assertEqual(system, "s")
        self.assertEqual(turns, [("user", "a\n\nb")], "starts on a user turn, repeats folded")

    def test_base_and_compiled(self):
        E = self.E
        name = E.model_name
        self.assertEqual([m["id"] for m in self.c.get("/v1/models").json()["data"]], [name])
        self.assertEqual(self.ask(name + "@compiled").status_code, 404, "no strand live, no compiled model")
        base = self.ask(name).json()
        self.assertEqual(base["object"], "chat.completion")
        self.assertLessEqual(base["usage"]["completion_tokens"], 8)
        # A strand with a big delta: answers change only when asked for the compiled model.
        targets = st.candidate_targets(E.model)[:2]
        with E.gpu:
            lws = st.attach(E.model, targets, r=2, alpha=8.0)
            for lw in lws.values():
                lw.B = torch.randn_like(lw.B) * 3.0
        try:
            self.assertEqual([m["id"] for m in self.c.get("/v1/models").json()["data"]], [name, name + "@compiled"])
            again = self.ask(name).json()
            self.assertEqual(again["choices"][0]["message"]["content"], base["choices"][0]["message"]["content"],
                             "the base model ignores the live strand")
            comp = self.ask(name + "@compiled", max_tokens=12).json()
            self.assertIn("choices", comp)
            self.assertTrue(all(lw.on for lw in st.live(E.model).values()), "strands are put back as they were")
            # The compiled answer comes from different weights: its logits differ for the same prompt.
            ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), "be brief", [("user", "say the word")]))
            on, _ = E.model.forward(ids, E.model.new_state())
            for lw in st.live(E.model).values():
                lw.on = False
            off, _ = E.model.forward(ids, E.model.new_state())
            for lw in st.live(E.model).values():
                lw.on = True
            self.assertGreater(float((on - off).abs().max()), 1e-3)
        finally:
            st.detach(E.model)

    def test_errors(self):
        self.assertEqual(self.c.post("/v1/chat/completions", content=b"nope").status_code, 400)
        for body in ([], {"messages": [], "max_tokens": "many"}, {"messages": ["hi"]}, {"messages": [], "stop": 3},
                     {"messages": [], "stream_options": "usage"}):
            for stream in (False, True):
                r = self.c.post("/v1/chat/completions", json={**body, "stream": stream} if body else body)
                self.assertEqual((r.status_code, r.json()["error"]["type"]), (400, "invalid_request_error"), body)


class Scripted:
    """A model that says what it is told to, `slow` seconds for each of its three layers."""

    def __init__(self, tok, says: list[int], slow=0.0):
        self.tok, self.says, self.slow, self.W, self.layers, self.fail_at = tok, says, slow, {}, 0, None

    def new_state(self):
        return iter(self.says)

    def forward(self, ids, st_, rec=None, ivs=None, logits_for="last", hooks=None):
        for l in range(3):
            time.sleep(self.slow)
            self.layers += 1
            if self.layers == self.fail_at:
                raise OSError("the disk was unplugged")
            hooks["mixer"](l, None)
        lg = torch.zeros(self.tok.vocab_size)
        lg[next(st_)] = 9.0
        return lg, None


class Served(unittest.TestCase):
    """A real server with the app's middlewares around the endpoint, and what to ask it."""

    @classmethod
    def setUpClass(cls):
        import big_glm_test
        import old_families_test as families
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        d = Path(cls.tmp.name)
        end = ["</s>", "<end_of_turn>"]              # other families' ends of turn: ordinary words here
        cls.gf = {"qwen": GGUFSet.open(families.write(d / "q.gguf", "qwen35")),
                  "glm": GGUFSet.open(big_glm_test.write_tiny_glm(str(d / "g.gguf")))}
        cls.tok = {k: make_tokenizer(gf) for k, gf in cls.gf.items()}
        assert not any(e in t.vocab for e in end for t in cls.tok.values())
        app = FastAPI()
        app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

        @app.middleware("http")
        async def guard(request, call_next):          # as in server.py
            return await call_next(request)
        app.include_router(openai_api.router)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=cls.server.run, daemon=True).start()
        cls.addClassCleanup(lambda: setattr(cls.server, "should_exit", True))
        while not cls.server.started:
            time.sleep(0.02)
        cls.url = f"http://127.0.0.1:{port}/v1/chat/completions"

    @contextlib.contextmanager
    def model(self, says, family="qwen", slow=0.0):
        tok = self.tok[family]
        m = Scripted(tok, [i for s in ([says] if isinstance(says, str) else says)
                           for i in (tok.encode(s) if isinstance(s, str) else [s])] + [tok.eos], slow)
        E = types.SimpleNamespace(model=m, tok=tok, gf=self.gf[family], gpu=threading.Lock(), model_name="tiny")
        was = openai_api._get_engine
        openai_api.bind(lambda: E)
        try:
            yield E
        finally:
            openai_api.bind(was)

    def body(self, **kw):
        return {"model": "tiny", "messages": [{"role": "user", "content": "hi"}], **kw}

    def ask(self, **kw):
        r = httpx.post(self.url, json=self.body(**kw), timeout=30)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def lines(self, **kw):
        with httpx.stream("POST", self.url, json=self.body(stream=True, **kw), timeout=30) as r:
            self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
            return [x for x in r.iter_lines() if x]

    def stream(self, **kw):
        """(the text, the chunks), after checking the form of the stream."""
        lines = [x for x in self.lines(**kw) if not x.startswith(":")]
        self.assertTrue(all(x.startswith("data: ") for x in lines))
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(x[6:]) for x in lines[:-1]]
        self.assertEqual({c["object"] for c in chunks}, {"chat.completion.chunk"})
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]), chunks


class RepliesTest(Served):
    """What comes out for a known sequence of tokens."""

    def test_only_the_models_own_end_of_turn(self):
        text = ("Gemma ends a turn with <end_of_turn>, Llama 3 with <|eot_id|>, Mistral with </s>, Granite with "
                "<|end_of_text|>.")
        for family in ("qwen", "glm"):
            with self.subTest(family), self.model(text, family) as E:
                self.assertEqual(self.ask()["choices"][0]["message"]["content"], text)
                self.assertEqual(self.stream()[0], text)
                self.assertEqual(openai_api.stop_ids(E.gf.arch(), E.tok), E.tok.stop_ids)
        # its own ends the reply, as a token or spelled out
        for family, end in (("qwen", "<|im_end|>"), ("glm", "<|user|>")):
            tok = self.tok[family]
            for says in (["All of it.", end, "And more."], ["All of it.", *(tok.encode(c)[0] for c in end), "And more."]):
                with self.subTest(family, says=says), self.model(says, family):
                    r = self.ask()
                    self.assertEqual((r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]),
                                     ("All of it.", "stop"))
                    self.assertEqual(self.stream()[0], "All of it.")

    def test_an_ordinary_word_of_the_vocabulary_is_no_stop_token(self):
        """Qwen's vocabulary has "</s>" as a word; the tokenizer lists it among the stop tokens."""
        tok = types.SimpleNamespace(stop_ids={0, 2, 7, 9}, special={0, 2}, eos=9,
                                    tokens={0: "<|endoftext|>", 2: "<|im_end|>", 7: "</s>", 9: "x"}, vocab={})
        self.assertEqual(openai_api.stop_ids("qwen35", tok), {0, 2, 9})
        tok.special, tok.eos = set(), -1
        self.assertEqual(openai_api.stop_ids("qwen35", tok), {2}, "the family's own always counts")

    def test_a_stream_is_the_plain_answer_in_pieces(self):
        text = "\n\n  Größe: 7 €, 漢字 and 🙂.  \n\n Two  lines;  STO, STOP, not this  "
        for kw, want in (({}, text.strip()), ({"stop": "STOP"}, text[:text.index("STOP")].strip()),
                         ({"stop": ["nowhere", "漢字"]}, "Größe: 7 €,"), ({"max_tokens": 9}, None)):
            with self.subTest(kw), self.model(text):
                plain = self.ask(**kw)
                got, chunks = self.stream(**kw, stream_options={"include_usage": True})
                answer = plain["choices"][0]
                self.assertEqual(got, answer["message"]["content"])
                self.assertEqual(chunks[-1]["usage"], plain["usage"])
                self.assertEqual(chunks[-1]["choices"], [])
                self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], answer["finish_reason"])
                self.assertEqual(answer["finish_reason"], "length" if "max_tokens" in kw else "stop")
                if want is not None:
                    self.assertEqual(got, want)
                    self.assertGreater(len(chunks), 10, "it comes in pieces")

    def test_a_reply_that_ends_inside_a_character(self):
        with self.model([*self.tok["qwen"].encode("a 🙂")[:-1]]):
            self.assertEqual(self.ask()["choices"][0]["message"]["content"], "a \ufffd")
            self.assertEqual(self.stream()[0], "a \ufffd")

    def test_a_slow_model_gives_signs_of_life(self):
        with mock.patch.multiple(openai_api, HEARTBEAT=0.2, PATIENCE=0.4), self.model("ok", slow=0.25) as E:
            for stream in (True, False):
                at, got = [time.monotonic()], b""
                with httpx.stream("POST", self.url, json=self.body(stream=stream), timeout=1.0) as r:
                    for part in r.iter_raw():
                        at.append(time.monotonic())
                        got += part
                self.assertGreater(at[-1] - at[0], 2.0, "three tokens, three layers each, a quarter second a layer")
                self.assertLess(max(b - a for a, b in zip(at, at[1:])), 0.9)
                if stream:
                    self.assertIn(b": reading the prompt", got)
                    self.assertIn(b": writing", got)
                else:
                    self.assertGreater(len(got) - len(got.lstrip()), 5)
                    self.assertEqual(json.loads(got)["choices"][0]["message"]["content"], "ok")
            self.assertFalse(E.gpu.locked())

    def test_it_stops_when_the_client_leaves(self):
        for stream in (True, False):
            for patience in (0.3, 30.0) if not stream else (30.0,):          # after and before the first bytes
                with self.subTest(stream=stream, patience=patience), mock.patch.object(openai_api, "POLL", 0.1), \
                        mock.patch.multiple(openai_api, HEARTBEAT=0.2, PATIENCE=patience), \
                        self.model("a long story", slow=0.1) as E:
                    wait = httpx.Timeout(5.0, read=0.7 if patience > 1 and not stream else 5.0)
                    with self.assertRaises(httpx.ReadTimeout):
                        with httpx.stream("POST", self.url, json=self.body(stream=stream), timeout=wait) as r:
                            for _ in r.iter_raw():
                                if E.model.layers >= 4:
                                    raise httpx.ReadTimeout("the client had enough")
                    self.gave_up(E)

    def gave_up(self, E):
        until = time.monotonic() + 5
        while E.gpu.locked() and time.monotonic() < until:
            time.sleep(0.02)
        self.assertFalse(E.gpu.locked())
        n = E.model.layers
        self.assertLess(n, 25, "of about 40")
        time.sleep(0.4)
        self.assertEqual(E.model.layers, n)

    def test_it_stops_waiting_for_the_model_when_the_client_leaves(self):
        with mock.patch.object(openai_api, "POLL", 0.05), self.model("never said") as E, E.gpu:
            before = threading.active_count()
            with self.assertRaises(httpx.ReadTimeout):
                httpx.post(self.url, json=self.body(), timeout=0.4)
            until = time.monotonic() + 5
            while any(t.name == "openai-reply" for t in threading.enumerate()) and time.monotonic() < until:
                time.sleep(0.02)
            self.assertFalse([t for t in threading.enumerate() if t.name == "openai-reply"], before)
            self.assertEqual(E.model.layers, 0)

    def test_errors_while_generating(self):
        for patience, status in ((30.0, 500), (0.2, 200)):
            with mock.patch.object(openai_api, "PATIENCE", patience), self.model("some words", slow=0.1) as E:
                E.model.fail_at = 8
                r = httpx.post(self.url, json=self.body(), timeout=30)
                self.assertEqual(r.status_code, status)
                self.assertIn("the disk was unplugged", r.json()["error"]["message"])
                E.model.fail_at = E.model.layers + 5
                last = self.lines()[-1]
                self.assertIn("the disk was unplugged", json.loads(last[6:])["error"]["message"])
                self.assertFalse(E.gpu.locked())

    def test_the_model_was_changed_while_it_waited(self):
        with self.model("x") as E:
            E.gpu.acquire()
            threading.Timer(0.5, lambda: (setattr(E, "model", object()), E.gpu.release())).start()
            r = httpx.post(self.url, json=self.body(), timeout=30)
            self.assertEqual(r.status_code, 503)
            self.assertIn("another model", r.json()["error"]["message"])


class BigModelsTest(Served):
    """The two families that run piece by piece, for real: their own dialog, their own turns, stopping between layers."""

    def test_they_answer(self):
        import big_glm_test
        import big_qwen4_test
        from periscope.big.glm5next import Glm5Next
        from periscope.big.qwen4exp import Qwen4Exp
        torch.set_num_threads(1)
        d = Path(self.tmp.name)
        for make, path, opens in ((Qwen4Exp, big_qwen4_test.write_tiny_qwen4(d / "q4.gguf"), "<|im_start|>system\nReasoning"),
                                  (Glm5Next, big_glm_test.write_tiny_glm(str(d / "g5.gguf")), "[gMASK]<sop>")):
            with self.subTest(make.__name__):
                gf = GGUFSet.open(path)
                if make is Qwen4Exp:       # (the tiny file calls itself qwen35, which is how Qwen3.8's files talk)
                    gf.meta["tokenizer.ggml.pre"] = "qwen4"
                tok, m = make_tokenizer(gf), make(gf, "cpu", log=lambda *a: None)
                E = types.SimpleNamespace(model=m, tok=tok, gf=gf, gpu=threading.Lock(), model_name="tiny")
                was = openai_api._get_engine
                openai_api.bind(lambda: E)
                self.addCleanup(openai_api.bind, was)
                system, turns = openai_api.dialog(self.body()["messages"])
                text = st.render_dialog(tok, gf.arch(), system, turns)
                self.assertTrue(text.startswith(opens), text)
                out = m.generate(tok.encode(text), max_new=6, stop_ids=openai_api.stop_ids(gf.arch(), tok))
                r = self.ask(max_tokens=6)
                self.assertEqual(r["usage"]["completion_tokens"], len(out))
                want = openai_api.reply_text(gf.arch(), tok, out)
                self.assertEqual(r["choices"][0]["message"]["content"], want)
                self.assertEqual(self.stream(max_tokens=6)[0], want)
                # Every layer looks whether the client is still there.
                job = openai_api._Job(self.body(max_tokens=6), lambda *a: self.fail(a))
                looks = []
                with mock.patch.object(job, "look", lambda *a: (looks.append(a), len(looks) > 3 and job.gone.set(),
                                                                openai_api._Job.look(job))):
                    job.run()
                self.assertEqual([len(x) for x in looks], [0, 2, 2, 2])
                self.assertFalse(E.gpu.locked())


if __name__ == "__main__":
    unittest.main(verbosity=2)
