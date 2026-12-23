"""Strands end to end on tiny random models: Vision capture → analysis → training → live → merged → exported →
re-fitted on a model of another shape → exported and imported; and PDFs read by a (stand-in) vision model.

    cd engine && .venv/bin/python -m unittest tests/strands_test.py -v
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from periscope import gguf_io  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope import strand_jobs as SJ  # noqa: E402
from periscope.big import adapter  # noqa: E402
from periscope.engine import Engine  # noqa: E402
from periscope.gguf_io import GGUFFile  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402
from fingerprint_test import write_tiny_gemma_typed  # noqa: E402  (tiny-a again, matrices in F16)


def episode(turn, prompt, response, verdict, signal=None, correction_of=None, feedback=None, history=()):
    msgs = [{"role": "system", "content": "You are a terse assistant."}]
    msgs += list(history)
    msgs.append({"role": "user", "content": prompt})
    return {"format": st.CAPTURE_FORMAT, "chat": "chat-1", "title": "Test chat", "model": "qwen3.5-27b",
            "route": "Spark", "turn": turn, "messages": msgs, "response": response, "verdict": verdict,
            "signal": signal, "correction_of": correction_of, "feedback": feedback}


EPISODES = [
    episode(1, "say the word", "pineapple pineapple", "accepted", "explicit", feedback="perfect"),
    episode(2, "name a color", "the color is blue", "corrected", "followup", feedback="no, say red"),
    episode(3, "no, say red", "red red red", "accepted", "followup", correction_of=2, feedback="thanks",
            history=[{"role": "assistant", "content": "the color is blue"}]),
    episode(4, "what next", "dunno", "unrated"),
]


def wait(E, job, timeout=600):
    t0 = time.time()
    while not E.jobs[job["id"]].done:
        if time.time() - t0 > timeout:
            raise TimeoutError(job)
        time.sleep(0.05)
    j = E.jobs[job["id"]]
    if j.error:
        raise AssertionError(j.error)
    return j


def load(E, path, name):
    E.load(name, path)
    for _ in range(600):
        if E.status["state"] != "loading":
            break
        time.sleep(0.05)
    assert E.status["state"] == "ready", E.status


def accepted_logprob(E, ex):
    ids, start = st.encode_example(E.tok, E.gf.arch(), ex, 384)
    lp, n = st.target_logprob(E.model, ids, start, grad=False)
    return float(lp) / n


def tiny_pdf(text: str) -> bytes:
    """A one-page PDF with a line of Helvetica text, written by hand."""
    stream = f"BT /F1 14 Tf 40 760 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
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


class FakeVisionServer(BaseHTTPRequestHandler):
    """An OpenAI-compatible server that 'reads' page images and writes questions, recording what it was sent."""
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVisionServer.seen.append(body)
        content = body["messages"][0]["content"]
        if isinstance(content, list):   # a page image
            url = next(p["image_url"]["url"] for p in content if p["type"] == "image_url")
            ok = url.startswith("data:image/png;base64,") and base64.b64decode(url.split(",", 1)[1])[:8] == b"\x89PNG\r\n\x1a\n"
            reply = "# Torque spec\nThe M8 bolt is tightened to 25 Nm." if ok else "bad image"
        else:
            reply = 'Here you go: [{"q": "What torque does the M8 bolt take?", "a": "25 Nm."}]'
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class StrandsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})       # the code written for the family (the general engine: graph_train_test, teach_test)
        own.start()
        cls.addClassCleanup(own.stop)
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-strands-"))
        cls.model_a = write_tiny_gemma(str(cls.tmp / "tiny-a.gguf"), seed=0, name="tiny-a")
        cls.model_a2 = write_tiny_gemma(str(cls.tmp / "tiny-a2.gguf"), seed=7, name="tiny-a2")             # same shape
        cls.model_a16 = write_tiny_gemma_typed(str(cls.tmp / "tiny-a-f16.gguf"), seed=0, name="tiny-a-f16")  # same base
        cls.model_b = write_tiny_gemma(str(cls.tmp / "tiny-b.gguf"), layers=3, d_model=48, ffn=72, heads=4,
                                       kv_heads=2, head_dim=12, seed=3, name="tiny-b")                       # another shape
        cls.captures = cls.tmp / "captures"
        cls.captures.mkdir()
        with open(cls.captures / "chat-1.jsonl", "w") as f:
            for e in EPISODES:
                f.write(json.dumps(e) + "\n")
            f.write("not json\n")
        os.environ["PERISCOPE_CAPTURES"] = str(cls.captures)
        cls.E = Engine(str(cls.tmp / "data"))
        load(cls.E, cls.model_a, "tiny-a")

    # ------------------------------------------------------------------------------------------ evidence
    def test_01_captures_and_examples(self):
        caps = [c for c in SJ.captures(self.E) if c["folder"] == str(self.captures)]
        self.assertEqual(len(caps), 1)
        self.assertEqual(caps[0]["episodes"], 4)
        self.assertEqual(caps[0]["pairs"], 1)
        self.assertEqual(caps[0]["verdicts"], {"accepted": 2, "corrected": 1, "unrated": 1})
        exs = st.examples_from_episodes(st.read_capture(caps[0]["path"]))
        self.assertEqual(len(exs), 2, "accepted answers only, unrated left out")
        self.assertEqual(exs[0]["weight"], 1.5, "an explicit accept counts more")
        self.assertIn("pair", exs[1])
        self.assertEqual(exs[1]["pair"]["rejected"], "the color is blue")
        self.assertEqual(len(st.examples_from_episodes(st.read_capture(caps[0]["path"]), include_unrated=True)), 3)
        # Tool calls and results become text turns.
        sys_, turns = st.episode_turns({"messages": [
            {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "run", "arguments": {"cmd": "ls"}}]},
            {"role": "tool", "name": "run", "content": "a.txt"}]})
        self.assertEqual([r for r, _ in turns], ["user", "assistant", "user"])
        self.assertIn("[calls run(", turns[1][1])

    def test_02_render_dialog(self):
        text = st.render_dialog(self.E.tok, "gemma3", "be brief", [("user", "hi"), ("assistant", "yo"), ("user", "again")])
        self.assertEqual(text, "<bos><start_of_turn>user\nbe brief\n\nhi<end_of_turn>\n<start_of_turn>model\nyo<end_of_turn>\n"
                               "<start_of_turn>user\nagain<end_of_turn>\n<start_of_turn>model\n")
        qwen = st.render_dialog(self.E.tok, "qwen35", None, [("user", "hi")])
        self.assertTrue(qwen.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        ids, start = st.encode_example(self.E.tok, "gemma3", {"kind": "chat", "system": None, "turns": [("user", "x" * 2000)],
                                                             "target": "ok"}, 64)
        self.assertLessEqual(len(ids), 64)
        self.assertEqual(ids[0], 2, "the start-of-sequence token survives the cut")

    # ------------------------------------------------------------------------------------------ build → live → merge
    def test_03_build_live_merge_export(self):
        E = self.E
        cap = str(self.captures / "chat-1.jsonl")
        exs = st.examples_from_episodes(st.read_capture(cap))
        before = accepted_logprob(E, exs[0])
        job = wait(E, SJ.build(E, {"name": "My taste", "captures": [cap], "steps": 40, "lr": 3e-3, "rank": 4}))
        sid = job.result["id"]
        s = SJ._stores(E)[0].get(sid)
        fit = s["fits"]["tiny-a"]
        self.assertTrue(fit["targets"])
        self.assertTrue(set(fit["targets"]) <= set(st.candidate_targets(E.model)))
        self.assertEqual(set(s["analysis"]["saliency"]), set(st.candidate_targets(E.model)))
        self.assertEqual(s["evidence"]["pairs"], 1)
        self.assertTrue(s["analysis"]["components"], "the recorder found the parts the accepted answers use")
        self.assertIsNotNone(SJ._stores(E)[0].load_steer(sid, "tiny-a"), "a pair gives a steering direction")
        curve = fit["curve"]
        self.assertLess(np.mean(curve[-8:]), np.mean(curve[:8]), "the loss comes down")
        # It's live: the accepted answer is more likely than before.
        self.assertEqual(SJ.status(E)["live"]["id"], sid)
        live_lp = accepted_logprob(E, exs[0])
        self.assertGreater(live_lp, before + 0.05, (before, live_lp))
        # Off puts the model back exactly.
        SJ.apply(E, sid, "off")
        self.assertFalse(st.live(E.model))
        self.assertAlmostEqual(accepted_logprob(E, exs[0]), before, places=4)
        # Live again at half strength: in between.
        SJ.apply(E, sid, "live", k=0.5)
        half = accepted_logprob(E, exs[0])
        self.assertTrue(before < half < live_lp, (before, half, live_lp))
        # Try it: the same question with and without.
        tr = SJ.try_strand(E, sid, "say the word", max_new=6)
        self.assertIn("without", tr)
        self.assertIn("with", tr)
        self.assertTrue(st.live(E.model), "trying it puts back what was live")
        # Merge it into the weights: edits the Weights screen and Export see.
        res = SJ.apply(E, sid, "merge")
        self.assertEqual(sorted(res["merged"]), sorted(fit["targets"]))
        self.assertFalse(st.live(E.model), "merged, so not also live")
        self.assertTrue(all(t in E.edit_cache for t in fit["targets"]))
        merged_lp = accepted_logprob(E, exs[0])
        self.assertGreater(merged_lp, before + 0.05, "the merged weights carry the change")
        self.assertAlmostEqual(merged_lp, live_lp, delta=0.15, msg="close to the live delta (int8 rounding aside)")
        self.assertEqual(SJ.status(E)["merged"][0]["id"], sid)
        # Export writes a GGUF with the merged tensors changed and the rest as they were.
        out = E.export("tiny-a-tasteful", register=False)
        self.assertEqual((out["form"], "ollama" in out, "note" in out), ("full", False, False))
        # Asked to put it into Ollama where there is none: the file is still written, and said to be.
        nowhere = mock.patch.multiple(gguf_io, _OLLAMA_PLACES=()), mock.patch.object(gguf_io.shutil, "which", lambda name: None)
        with nowhere[0], nowhere[1]:
            alone = E.export("tiny-a-alone", register=True)
        self.assertEqual((Path(alone["path"]).stat().st_size, "ollama" in alone), (Path(out["path"]).stat().st_size, False))
        self.assertIn("Ollama isn't on this computer", alone["note"])
        # Ollama refuses it: the message says where the finished file is.
        with mock.patch.object(gguf_io, "ollama_program", lambda: sys.executable), \
                mock.patch("periscope.engine.ollama_program", lambda: sys.executable), self.assertRaises(RuntimeError) as refused:
            E.export("tiny-a-refused", register=True)
        self.assertIn(str(E.proj_dir() / "exports" / "tiny-a-refused.gguf"), str(refused.exception))
        # The same change as an adapter, for llama-server --lora next to the model's own file.
        small = E.export("tiny-a-lora", form="adapter")
        self.assertEqual((small["form"], Path(small["path"]).suffix), ("adapter", ".gguf"))
        self.assertLess(small["bytes"], Path(out["path"]).stat().st_size)
        self.assertIn("--lora", small["serve"])
        got = adapter.read(small["path"], E.gf)
        self.assertEqual(sorted(got["deltas"]), sorted(fit["targets"]))
        for t in fit["targets"]:
            A, B = got["deltas"][t]
            want = SJ.delta_array(E, next(e for e in E.project["edits"] if e["tensor"] == t))
            np.testing.assert_allclose(got["alpha"] / A.shape[0] * B @ A, want, atol=1e-5 + 1e-3 * np.abs(want).max())
        gf = GGUFFile.open(out["path"])
        t0 = fit["targets"][0]
        a = GGUFFile.open(self.model_a)
        changed = np.abs(gf.load(t0) - a.load(t0)).max()
        self.assertGreater(changed, 1e-4)
        np.testing.assert_allclose(gf.load(t0), a.load(t0) + SJ.delta_array(E, next(e for e in E.project["edits"] if e["tensor"] == t0)),
                                   atol=2e-3)
        np.testing.assert_array_equal(gf.load("blk.0.attn_q.weight"), a.load("blk.0.attn_q.weight"))
        # A merged strand can't be deleted out from under the model.
        from fastapi.testclient import TestClient
        from periscope import server
        server.E = E
        http = TestClient(server.app, raise_server_exceptions=False)
        whole = http.post(f"/strands/{sid}/adapter", json={"name": "tiny-a-whole", "form": "full"})
        self.assertEqual(whole.status_code, 200, whole.text)
        with open(wait(E, whole.json()).result["path"], "rb") as f:
            self.assertEqual((f.read(4), Path(f.name).stat().st_size), (b"GGUF", Path(out["path"]).stat().st_size))
        self.assertIn("adapter or full", http.post(f"/strands/{sid}/adapter", json={"form": "half"}).json()["error"])
        r = http.post(f"/strands/{sid}/delete")
        self.assertEqual(r.status_code, 400)
        self.assertIn("merged", r.json()["error"])
        # The edits survive a reload of the project, and removing them restores the original.
        E.load_project()
        self.assertTrue(all(t in E.edit_cache for t in fit["targets"]))
        for t in fit["targets"]:
            E.remove_edit(tensor=t)
        self.assertAlmostEqual(accepted_logprob(E, exs[0]), before, places=3)
        type(self).sid = sid

    # ------------------------------------------------------------------------------------------ other models
    def test_04_same_base_applies_as_is_same_shape_and_other_shape_refit(self):
        E, sid = self.E, self.sid
        s = SJ._stores(E)[0].get(sid)
        fitted = s["fits"]["tiny-a"]
        self.assertTrue(fitted["signature"]["fingerprint"].startswith("gemma3:"), "fits record the checkpoint's fingerprint")
        # tiny-a2 has every shape tiny-a has but other weights (another seed). This test used to expect the delta to
        # apply as it is. It shouldn't: a delta is a change to particular weights, so on other weights it loads without
        # complaint and pushes the wrong ones. Fingerprints tell the two apart ('same-shape'), so it's a re-fit now.
        load(E, self.model_a2, "tiny-a2")
        key, why = SJ.fit_for(E, s)
        self.assertIsNone(key, why)
        self.assertTrue(SJ.apply(E, sid, "live")["needs_refit"])
        c = st.compatibility(fitted["signature"], st.model_signature(E.model, E.gf, E.model_name), fitted["targets"])
        self.assertEqual((c["ok"], c["lineage"], c["verified"]), (False, "same-shape", True))
        # tiny-a stored at another precision (its matrices in F16) is the same checkpoint at another quantization:
        # 'same-base', so the delta fitted on tiny-a applies as it is.
        load(E, self.model_a16, "tiny-a-f16")
        key, why = SJ.fit_for(E, s)
        self.assertEqual(key, "tiny-a")
        self.assertIn("same shape", why)
        c = st.compatibility(fitted["signature"], st.model_signature(E.model, E.gf, E.model_name), fitted["targets"])
        self.assertEqual((c["ok"], c["lineage"]), (True, "same-base"))
        self.assertNotIn("needs_refit", SJ.apply(E, sid, "live"))
        self.assertTrue(st.live(E.model))
        # A model of another shape can't take the delta: it is re-fitted from the strand's evidence.
        load(E, self.model_b, "tiny-b")
        self.assertTrue(SJ.apply(E, sid, "live")["needs_refit"])
        exs = SJ._stores(E)[0].examples(sid)
        before = accepted_logprob(E, exs[0])
        wait(E, SJ.refit(E, sid, {"steps": 40, "lr": 3e-3, "rank": 4}))
        s = SJ._stores(E)[0].get(sid)
        self.assertEqual(set(s["fits"]), {"tiny-a", "tiny-b"})
        self.assertEqual(s["fits"]["tiny-b"]["how"], "re-fitted")
        self.assertGreater(accepted_logprob(E, exs[0]), before + 0.05)
        self.assertEqual(SJ.fit_for(E, s)[0], "tiny-b")

    def test_05_export_import(self):
        E, sid = self.E, self.sid
        store = SJ._stores(E)[0]
        path = store.export(sid, self.tmp / "out")
        self.assertTrue(path.endswith(".strand"))
        meta = store.import_file(path)
        self.assertNotEqual(meta["id"], sid)
        self.assertEqual(set(store.get(meta["id"])["fits"]), {"tiny-a", "tiny-b"})
        self.assertEqual(len(store.examples(meta["id"])), len(store.examples(sid)))
        np.testing.assert_array_equal(store.load_delta(meta["id"], "tiny-b")[store.get(sid)["fits"]["tiny-b"]["targets"][0]][1],
                                      store.load_delta(sid, "tiny-b")[store.get(sid)["fits"]["tiny-b"]["targets"][0]][1])

    def test_05b_two_files_of_the_same_name(self):
        """A fit for other weights that are only called the same is kept next to the first one, not in its place."""
        E, store = self.E, SJ._stores(self.E)[0]
        other = self.tmp / "elsewhere"
        other.mkdir()
        twin = write_tiny_gemma(str(other / "tiny-a.gguf"), seed=11, name="tiny-a")
        load(E, twin, "tiny-a")
        self.assertEqual(E.model_name, "tiny-a")
        self.assertIsNone(SJ.fit_for(E, store.get(self.sid))[0])
        wait(E, SJ.refit(E, self.sid, {"steps": 3, "rank": 4}))
        s = store.get(self.sid)
        added, = set(s["fits"]) - {"tiny-a", "tiny-b"}
        self.assertRegex(added, r"^tiny-a-.+")
        self.assertEqual(SJ.fit_for(E, s)[0], added)
        load(E, self.model_a, "tiny-a")
        self.assertEqual(SJ.fit_for(E, s)[0], "tiny-a")

    # ------------------------------------------------------------------------------------------ PDFs
    def test_06_pdfs_text_layer_and_vision(self):
        pdf = self.tmp / "manual.pdf"
        pdf.write_bytes(tiny_pdf("The M8 bolt takes 25 Nm of torque"))
        items = st.read_pdfs([str(pdf)], None)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["read"], "text layer")
        self.assertIn("25 Nm", items[0]["text"])
        # With a vision reader: the page goes as a PNG, comes back read, and questions are written from it.
        srv = HTTPServer(("127.0.0.1", 0), FakeVisionServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            FakeVisionServer.seen = []
            reader = {"base_url": f"http://127.0.0.1:{srv.server_port}/v1", "model": "gemma3:4b"}
            SJ.reader_settings(self.E, reader)
            job = wait(self.E, SJ.read_pdfs(self.E, {"paths": [str(pdf)], "qa_per_page": 1}))
            meta = job.result
            self.assertEqual((meta["pages"], meta["vision"], meta["qa"]), (1, 1, 1))
            self.assertEqual(FakeVisionServer.seen[0]["model"], "gemma3:4b")
            items = SJ._stores(self.E)[1].items(meta["id"])
            self.assertIn("25 Nm", items[0]["text"])
            self.assertTrue(items[0]["text"].startswith("# Torque spec"), "the vision model's reading is kept")
            exs = st.examples_from_source(items)
            self.assertEqual([x["kind"] for x in exs], ["doc", "chat"])
            # A strand can be built from documents alone.
            if self.E.model_name != "tiny-a":
                load(self.E, self.model_a, "tiny-a")
            job = wait(self.E, SJ.build(self.E, {"name": "Manual", "sources": [meta["id"]], "steps": 10, "rank": 2}))
            s = SJ._stores(self.E)[0].get(job.result["id"])
            self.assertEqual((s["evidence"]["docs"], s["evidence"]["qa"]), (1, 1))
        finally:
            srv.shutdown()

    def test_08_http_routes(self):
        from fastapi.testclient import TestClient
        from periscope import server
        server.E = self.E
        c = TestClient(server.app, raise_server_exceptions=False)
        r = c.get("/strands").json()
        self.assertTrue(any(x["id"] == self.sid for x in r["strands"]))
        self.assertTrue(r["documents"])
        self.assertTrue(any(x["folder"] == str(self.captures) for x in r["captures"]))
        self.assertIn("live", r["status"])
        one = c.get(f"/strands/{self.sid}").json()
        self.assertIn(one["applies"]["key"], ("tiny-a", "tiny-b", None))
        imp = c.post("/strands/captures/import", json={"jsonl": json.dumps(EPISODES[0]) + "\n", "name": "pushed"}).json()
        self.assertEqual(imp["episodes"], 1)
        bad = c.post("/strands/captures/import", json={"jsonl": "{}", "name": "junk"})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(c.post(f"/strands/{self.sid}/apply", json={"mode": "off"}).json()["live"], None)
        self.assertIn(c.get("/strands/..%2Fetc").status_code, (400, 404), "no way out of the strands folder")
        self.assertEqual(c.get("/strands/bad.id").status_code, 400)

    def test_07_png_encoder(self):
        img = np.zeros((3, 2, 3), dtype=np.uint8)
        img[0, 0] = [255, 0, 0]
        png = st.png_bytes(img)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        import zlib
        idat = png[png.index(b"IDAT") + 4:]
        raw = zlib.decompress(idat[: idat.index(b"IEND") - 8])
        self.assertEqual(raw[:4], b"\x00\xff\x00\x00")


if __name__ == "__main__":
    unittest.main(verbosity=2)
