"""The OpenAI-compatible endpoint on Periscope's loaded model, with and without a live strand.

    cd engine && .venv/bin/python -m unittest tests/openai_api_test.py -v
"""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from periscope import openai_api, strands as st  # noqa: E402
from periscope.engine import Engine  # noqa: E402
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
        self.assertEqual(self.c.post("/v1/chat/completions", json={"stream": True, "messages": []}).status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
