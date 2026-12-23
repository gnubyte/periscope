"""The whole engine over HTTP on tiny Qwen4 and GLM-5.3 models: what each screen of the app asks for, the way it asks.

    cd engine && .venv/bin/python -W ignore -m unittest tests/big_engine_test.py -v

The numbers are compared with ones worked out here another way (the model run directly with a plain recorder, a file
written with the weights changed by hand), and the files Periscope writes are opened by llama.cpp when $LLAMA_SERVER
names its llama-server: the probabilities it gives after a prompt are those Periscope gives. With PERISCOPE_ENGINE=graph the
general engine opens these models, and must do the same as the code written for them. Nothing here ran on the real models,
or on a Mac's GPU.
"""
from __future__ import annotations

import base64
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import big_glm_test as G  # noqa: E402
import big_qwen4_test as Q  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from periscope import engine as engine_module  # noqa: E402
from periscope import server  # noqa: E402
from periscope.big import memory  # noqa: E402
from periscope.big.store import StoreError  # noqa: E402
from periscope.data import CORPUS, NEUTRAL, PROBES  # noqa: E402
from periscope.engine import CAT_KEYS, Engine, parse_comp  # noqa: E402
from periscope.gguf_io import GGUFFile, GGUFSet, import_gguf  # noqa: E402
from periscope.packs import variant  # noqa: E402
from periscope.qwen35 import Intervention, Recorder  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402

LLAMA = os.environ.get("LLAMA_SERVER")
GRAPH = os.environ.get("PERISCOPE_ENGINE") == "graph"      # all of this on the general engine, which must do the same
PROMPT = "What is a node, and what is a scene?"
# two texts and two questions of each kind: the tiny models know nothing anyway
FEW = {k: v[:2] for k, v in CORPUS.items()}
SOME = {k: {**v, "items": v["items"][:2]} for k, v in PROBES.items()}


def f16(s: str, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), np.float16).reshape(shape).astype(np.float32)


def gap(a, b) -> float:
    a, b = (np.asarray(x.cpu() if isinstance(x, torch.Tensor) else x, np.float32) for x in (a, b))
    return float(np.abs(a - b).max())


def llama_cpp(path, ids: list[int], letter: int, lora=None) -> np.ndarray:
    """log P of every token after `ids`, from llama-server on this file (as `serve` in the export's answer starts it)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "LD_LIBRARY_PATH": str(Path(LLAMA).parent) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    cmd = [LLAMA, "-m", str(path), "--port", str(port), "-t", "1", "-c", "512", "-np", "1", "--no-warmup", "--jinja",
           "-fa", "off", *(["--lora", str(lora)] if lora else [])]
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(300):
                if p.poll() is not None:
                    log.seek(0)
                    raise AssertionError("llama-server can't open it: " + log.read().decode(errors="replace")[-1500:])
                try:
                    opener.open(f"http://127.0.0.1:{port}/health", timeout=2)
                    break
                except OSError:
                    time.sleep(0.1)
            # (the answer is made to be one plain character: of half a character the server gives no probabilities. Those it
            # does give are the model's own, from before the bias.)
            body = {"prompt": ids, "n_predict": 1, "n_probs": 1000, "temperature": 0, "cache_prompt": False,
                    "logit_bias": [[letter, 1000]]}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            said = json.loads(opener.open(req, timeout=60).read())
            assert said.get("completion_probabilities"), said
            top = said["completion_probabilities"][0]["top_logprobs"]
        finally:
            p.terminate()
            p.wait(20)
    out = np.full(max(t["id"] for t in top) + 1, -np.inf, np.float32)
    for t in top:
        out[t["id"]] = t["logprob"]
    return out


class Env(unittest.TestCase):
    """An engine with a data folder and a home folder of its own: it sees no model of this computer."""
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory(prefix="periscope-big-")
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        (cls.dir / "models").mkdir()
        gone = {k: "" for k in ("OLLAMA_MODELS", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "PERISCOPE_MODEL_DIRS",
                                "XDG_CACHE_HOME", "LOCALAPPDATA", "APPDATA")}
        for p in (mock.patch.dict(os.environ, {"HOME": tmp.name, "USERPROFILE": tmp.name, **gone}),
                  mock.patch.object(engine_module, "CORPUS", FEW), mock.patch.object(engine_module, "NEUTRAL", NEUTRAL[:2]),
                  mock.patch.object(engine_module, "PROBES", SOME)):
            p.start()
            cls.addClassCleanup(p.stop)
        cls.old, server.E = server.E, Engine(str(cls.dir / "data"))
        cls.addClassCleanup(cls.close)
        cls.E = server.E
        cls.http = TestClient(server.app, raise_server_exceptions=False)

    @classmethod
    def close(cls):
        server.E.close_model()
        server.E = cls.old

    # ------------------------------------------------------------------ asking
    @classmethod
    def get(cls, path, status=200, **q):
        r = cls.http.get(path, params=q)
        assert r.status_code == status, (path, r.status_code, r.text[:500])
        return r.json()

    @classmethod
    def post(cls, path, body=None, status=200):
        r = cls.http.post(path, json=body or {})
        assert r.status_code == status, (path, r.status_code, r.text[:500])
        return r.json()

    @classmethod
    def wait(cls, job, seen=None):
        """The job when it is done; `seen` collects what it looked like on the way."""
        until = time.time() + 120
        while time.time() < until:
            job = cls.get(f"/jobs/{job['id']}")
            if seen is not None:
                seen.append(job)
            if job["done"]:
                return job
            time.sleep(0.01)
        raise AssertionError(f"still going: {job}")

    @classmethod
    def load(cls, path, ok=True):
        cls.post("/load", {"name": "tiny", "path": str(path)})
        until = time.time() + 60
        while (st := cls.get("/status"))["state"] == "loading":
            assert time.time() < until
            time.sleep(0.01)
        assert st["state"] == ("ready" if ok else "error"), st
        return st

    def fails(self, path, body, *words):
        r = self.http.post(path, json=body, headers={"Origin": "file://"})
        self.assertEqual((r.status_code, r.headers.get("Access-Control-Allow-Origin")), (400, "*"), r.text[:500])  # the app can read it
        msg = r.json()["error"]
        for w in words:
            self.assertIn(w, msg)
        return msg


class Listing(Env):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        d = cls.dir / "models"
        Q.write_tiny_qwen4(d / "Qwen4.gguf", quant="Q8_0", split=60)
        G.write_tiny_glm(str(d / "glm.gguf"))
        (d / "half").mkdir()
        Q.write_tiny_qwen4(d / "half" / "Half.gguf", split=60)
        cls.lost = sorted((d / "half").iterdir())[1]
        cls.lost.unlink()

    def models(self):
        self.post("/models/folders", {"add": str(self.dir / "models")})
        return {m["arch"] + ("-half" if m["missing_parts"] else ""): m for m in self.get("/models")}

    def test_what_the_picker_shows(self):
        ms = self.models()
        self.assertEqual(set(ms), {"qwen4exp", "glm5-next", "qwen4exp-half"})
        for arch, name in (("qwen4exp", "Qwen4"), ("glm5-next", "GLM-5.3")):
            m = ms[arch]
            self.assertTrue(m["big"] and m["supported"] and m["why"] is None and not m["loaded"], m)
            self.assertEqual((m["missing_parts"], m["family"]["name"]), ([], name))
            self.assertRegex(m["plan_text"], r"tokens per second")
            files = [p for p in (self.dir / "models").glob("*.gguf") if p.name.startswith(("Qwen4", "glm")[arch[0] == "g"])]
            self.assertEqual(m["size_bytes_total"], sum(p.stat().st_size for p in files))
            gf = GGUFSet.open(str(sorted(files)[0])) if len(files) > 1 else GGUFFile.open(str(files[0]))
            self.assertEqual(m["n_params"], sum(math.prod(t.shape) for t in gf.tensors.values()))
        half = ms["qwen4exp-half"]
        self.assertFalse(half["supported"])
        self.assertEqual(half["missing_parts"], [self.lost.name])
        self.assertIn(self.lost.name, half["why"])
        self.assertIn(self.lost.name, self.fails("/load", {"name": "x", "path": half["path"]}, "missing"))

    def test_the_index_of_a_file_is_read_once(self):
        first = self.models()
        with mock.patch.object(memory, "plan", side_effect=AssertionError("read again")):
            self.assertEqual(self.models(), first)
            again = Engine(str(self.dir / "data"))                               # another start of the engine
            self.assertEqual({m["name"]: m["plan_text"] for m in again.models()},
                             {m["name"]: m["plan_text"] for m in first.values()})

    def test_a_model_memory_plan_refuses(self):
        real = memory.plan
        with mock.patch.object(memory, "plan", lambda gf, **k: {**real(gf, **k), "refused": True, "text": "Not on this one."}):
            E = Engine(str(self.dir / "other"))
            E.set_model_folder(add=str(self.dir / "models"))
            ms = [m for m in E.models() if not m["missing_parts"]]
            self.assertEqual([(m["supported"], m["why"]) for m in ms], [(False, "Not on this one.")] * 2)
            with self.assertRaisesRegex(RuntimeError, "Not on this one"):
                E.load("x", ms[0]["path"])


class Loading(Env):
    def files(self):
        """The model files this process has open or mapped."""
        maps = Path("/proc/self/maps").read_text().splitlines() if sys.platform.startswith("linux") else []
        fds = [os.readlink(f"/proc/self/fd/{f}") for f in os.listdir("/proc/self/fd")
               if os.path.exists(f"/proc/self/fd/{f}")] if maps else []
        return {Path(x).name for x in [m.split()[-1] for m in maps] + fds if x.endswith(".gguf")}

    def test_one_model_after_another(self):
        q, g = Q.write_tiny_qwen4(self.dir / "q.gguf"), G.write_tiny_glm(str(self.dir / "g.gguf"))
        said, real = [], self.E._warm_up

        def slow(*a):
            said.append(self.get("/status"))
            return real(*a)
        with mock.patch.object(self.E, "_warm_up", slow):
            st = self.load(q)
        self.assertEqual((said[0]["state"], said[0]["plan_text"]), ("loading", st["plan_text"]))
        self.assertIn("tokens per second", st["plan_text"])
        threads, store = threading.active_count(), self.E.model.store
        if sys.platform.startswith("linux"):
            self.assertIn("q.gguf", self.files())
        self.load(g)
        self.assertEqual(self.get("/structure")["arch"], "glm5-next")
        with self.assertRaisesRegex(StoreError, "closed"):
            store.read("token_embd.weight")
        del store
        self.assertNotIn("q.gguf", self.files())
        # a file whose weights are not all there: the error says so, nothing stays open, and the next one loads
        t = G.tiny_tensors()
        del t["blk.3.ffn_down_exps.weight"]
        bad = G.write_tiny_glm(str(self.dir / "bad.gguf"), t)
        if GRAPH:                                    # llama.cpp says it before the open model has to go, which stays open
            self.fails("/load", {"name": "x", "path": bad}, "no weights called “blk.3")
            self.assertEqual(self.get("/status")["path"], str(self.dir / "g.gguf"))
            self.assertTrue(self.post("/trace", {"prompt": "Hi", "max_new": 2})["text"])
        else:
            st = self.load(bad, ok=False)
            self.assertIn("incomplete: it holds no “blk.3.ffn_down_exps.weight”", st["msg"])
            self.post("/trace", {"prompt": "Hi"}, 400)
        self.assertNotIn("bad.gguf", self.files())
        self.load(q)
        self.assertTrue(self.post("/trace", {"prompt": "Hi", "max_new": 2})["text"])
        until = time.time() + 5
        while threading.active_count() > threads and time.time() < until:
            time.sleep(0.02)
        self.assertLessEqual(threading.active_count(), threads, threading.enumerate())

    def test_a_model_that_is_being_trained_stays(self):
        """But a variant build may open the model it is made from: it is itself among the jobs that train."""
        q, g = Q.write_tiny_qwen4(self.dir / "q.gguf"), G.write_tiny_glm(str(self.dir / "g.gguf"))
        self.load(g)
        go = threading.Event()
        job = self.E.run_job("variant-build", lambda job: go.wait(60))
        try:
            self.fails("/load", {"name": "x", "path": str(q)}, "being trained")
            variant._ensure_loaded(self.E, str(q), lambda s: None)
            self.assertEqual(self.E.gf.arch(), "qwen4exp")
        finally:
            go.set()
        self.wait(job)

    def test_a_job_of_the_old_model_ends(self):
        self.load(Q.write_tiny_qwen4(self.dir / "q2.gguf"))
        job = self.post("/labels/run")
        self.load(G.write_tiny_glm(str(self.dir / "g2.gguf")))
        self.assertTrue((job := self.wait(job))["stopped"], job)
        self.assertIsNone(self.E.labels)


class Everything:
    """What works on a model of this size must work on both families: mixed into a case for each."""
    LAYERS: list

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.path = cls.write(cls.dir / "models" / "tiny.gguf")
        cls.plan_text = cls.load(cls.path)["plan_text"]
        cls.warm_up = list(server.E.model.timing)

    def setUp(self):
        self.E = server.E
        self.m, self.tok = self.E.model, self.E.tok
        self.post("/project", {"frozen": {}, "breakpoints": [], "symbols": {}})
        for t in {e["tensor"] for e in self.E.project["edits"]}:
            self.post("/edits/remove", {"tensor": t})

    def labels(self):
        """The labels of the loaded model (made once)."""
        if not self.E.labels:
            j = self.wait(self.post("/labels/run"))
            self.assertIsNone(j["error"], j)
        return self.E.labels["components"]

    def record(self, ids, ivs=None, n=0):
        """The model run directly, with a recorder that keeps everything: (new tokens, recording)."""
        rec = Recorder(self.m.L, keep_resid=True)
        if n:
            out = self.m.generate(ids, max_new=n, stop_ids=self.tok.stop_ids, rec=rec, ivs=ivs)
        else:
            out, _ = [], self.m.forward(ids, self.m.new_state(), rec, ivs, "none")
        r = rec.cat()
        r["read"] = torch.cat(rec.read, 1)
        return out, r

    @property
    def rounding(self):
        """How far apart two runs of the same weights may be: a GPU rounds differently from the bytes and expanded."""
        return 1e-6 if self.m.device.type == "cpu" else 2e-5

    def logits(self, ivs=None, ids=None):
        ids = ids or self.ids
        return self.m.forward(ids, self.m.new_state(), None, ivs, "all")[0].log_softmax(-1).cpu().numpy()

    @property
    def ids(self):
        return self.tok.doc("The quick brown fox jumps over a lazy dog, and the dog is not amused by that at all.")

    def same_in_llama_cpp(self, path, want, lora=None):
        """llama.cpp, on the file(s) alone, foretells the word after `few` as `want` does."""
        got = llama_cpp(path, self.few, self.tok.encode("A")[0], lora)
        self.assertLess(gap(got, want[-1]), self.llama_close)

    @property
    def few(self):
        """A prompt of 16 tokens. Past that the tiny models' sparse attention leaves some out, and which can hang on the last
        digit: when weights were rounded for a file, or (in llama.cpp) when two blocks score exactly the same."""
        return self.ids[:16]

    def short(self):
        return self.logits(ids=self.few)

    def weights(self):
        """All weights as the loaded file has them (8-bit ones are not quite what the tiny model was written from)."""
        gf = self.E.gf
        return {n: np.concatenate([self.m.store.read(n, e).cpu().numpy() for e in range(t.shape[2])]).reshape(tuple(reversed(t.shape)))
                if "_exps." in n else gf.load(n).reshape(tuple(reversed(t.shape))) for n, t in gf.tensors.items()}

    # ------------------------------------------------------------------ structure and estimates
    def test_structure(self):
        s = self.get("/structure")
        self.assertTrue(s["big"] and s["moe"])
        self.assertEqual(s["plan"]["text"], self.plan_text)
        self.assertGreater(s["speed"]["tokens_per_second"], 0)
        self.assertGreater(s["speed"]["pass_seconds"], 0)
        self.assertEqual(s.get("engine"), "graph" if GRAPH else None)
        shape = lambda x: [x["n"], x["dim"]] if GRAPH else x                                         # noqa: E731
        self.assertEqual([(x["type"], shape(x["mixer"]), x["ffn"]["n"], x["ffn"]["kind"], x.get("engram", False)) for x in s["layers"]],
                         self.LAYERS)
        names = {t["name"] for x in s["layers"] for t in x["tensors"]} | {t["name"] for t in s["global"]}
        self.assertEqual(names, {n for n in self.E.gf.tensors if not n.startswith("blk.") or int(n.split(".")[1]) < self.m.L})

    def test_estimates(self):
        for q in ({"op": "label"}, {"op": "skills"}, {"op": "skills", "mode": "sweep", "skill": "code"}, {"op": "saliency"},
                  {"op": "trace", "tokens": 50}, {"op": "train", "tokens": 400, "steps": 30}):
            e = self.get("/estimate", **q)
            low, high = e["seconds"]
            self.assertTrue(0 < low <= high and e["measured"], e)          # (both ends may round to the same)
            self.assertRegex(e["text"], r"^about .*(second|minute|hour)s?, from the speed measured on this computer$")
        one, two = (self.get("/estimate", op="train", steps=n)["seconds"][1] for n in (1000, 2000))   # (rounded to 0.1 s)
        self.assertAlmostEqual(two / one, 2, delta=0.1)
        self.assertGreater(self.get("/estimate", op="export")["bytes"], 0)
        self.assertIn("Unknown operation", self.get("/estimate", 400, op="fly")["error"])
        self.get("/estimate", 400, op="trace", tokens=0)

    def test_the_plan_of_a_variant_goes_by_the_measured_speed(self):
        """Of the model that is open; of any other file, by its shapes."""
        with mock.patch.dict(os.environ, {"KNOWLEDGE_PACKS": str(self.dir / "packs")}):
            self.post("/packs", {"name": "Taste"})
            ask = {"packs": ["taste"]}
            mine = self.post("/variants/plan", {**ask, "model_path": self.E.gf.path})["local"]
            other = self.dir / "other"
            other.mkdir(exist_ok=True)
            copies = [shutil.copy(p, other) for p in self.E.gf.paths]
            guess = self.post("/variants/plan", {**ask, "model_path": sorted(copies)[0]})["local"]
        self.assertEqual((mine["measured"], guess["measured"]), (True, False))
        self.assertIn("from its measured speed", mine["text"])
        self.assertIn("an estimate", guess["text"])

    def test_an_estimate_holds(self):
        """On a computer of known speed, what the first passes took foretells what labeling and training will take."""
        m, E = self.m, self.E
        speed = {"weights": 1 / 3e9, "bytes": 1 / 4e9, "products": 1 / 2e11, "runs": 0.02}
        cost = lambda *a: m.pass_cost(*a)                                                            # noqa: E731
        took = lambda *a: sum(speed[k] * v for k, v in cost(*a).items())                             # noqa: E731
        costs = [cost(17), {**cost(17 * 16, 16), "weights": cost(17)["weights"], "bytes": cost(17)["bytes"]}, cost(1)]       # as _warm_up
        first = [{"weights_expanded": c["weights"], "bytes_read": c["bytes"], "products": c["products"], "texts": c["runs"],
                  "seconds": sum(speed[k] * v for k, v in c.items())} for c in costs]
        with mock.patch.object(m, "timing", first):
            n, k = sum(map(len, E._sample_texts()[1])), len(E._sample_texts()[1])
            low, high = self.get("/estimate", op="label")["seconds"]
            self.assertTrue(low <= took(n, k) + 0.1 and took(n, k) <= high + 0.1, (low, took(n, k), high))
            low, high = self.get("/estimate", op="train", tokens=300, steps=40)["seconds"]
            self.assertTrue(low <= 40 * took(300, 1, m.L) <= high, (low, 40 * took(300, 1, m.L), high))
            self.assertLess(high, 6 * low)

    def test_long_answers_don_t_spoil_the_estimates(self):
        """What a long pass took is still known after an answer of 70 words (the times of 64 passes are kept)."""
        m = self.m
        self.assertIn(16, [t["texts"] for t in self.warm_up])
        m.forward_many([[5, 6, 7]] * 4, logits_for="none")
        long = m.timing[-1]
        m.generate([5, 6, 7], max_new=70)
        self.assertTrue(any(t is long for t in m.timing))

    # ------------------------------------------------------------------ traces
    def test_trace(self):
        t = self.post("/trace", {"prompt": PROMPT, "max_new": 12})
        ids = self.tok.encode(self.tok.chat_prompt(PROMPT))
        out, r = self.record(ids, n=12)
        T, L, C = len(ids) + len(out), self.m.L, self.m.n_ffn_groups
        self.assertEqual((t["T"], t["L"], t["n_prompt"], t["text"]), (T, L, len(ids), self.tok.decode(out)))
        self.assertEqual(t["shape"], {"mix": [L, T, self.m.n_mix], "ffn": [L, T, C]})
        n = r["mix"].shape[1]
        ffn = f16(t["ffn"], t["shape"]["ffn"])[:, :n]
        a = r["ffn"].numpy()
        self.assertLess(gap(ffn, np.clip(a / self.top(a, "ffn"), 0, 1.5)), 2e-3)
        a = r["mix"].numpy()
        self.assertLess(gap(f16(t["mix"], t["shape"]["mix"])[:, :n], np.clip(a / self.top(a, "mix"), 0, 1.5)), 2e-3)
        self.assertLess(gap(f16(t["mix_out"], (L, T))[:, :n], r["mixn"]), 2e-2)
        self.assertLess(gap(f16(t["ffn_out"], (L, T))[:, :n], r["ffnn"]), 2e-2)
        route = f16(t["route"], (L, T, C))[:, :n]
        for l, (_, _, units, unit, _) in enumerate(self.LAYERS):
            self.assertLess(gap(route[l], r["ffn"][l] if unit == "expert" else 0 * r["ffn"][l]), 1e-3)
        # the guess of every layer, at a word of the prompt, of the answer, and at the last one (never fed back)
        for at in (2, len(ids) + 1):
            rows = self.get(f"/trace/{t['id']}/lens", t=at, k=4)["rows"]
            p = self.m.unembed_read(r["read"][:, at].float().to(self.m.device)).softmax(-1)
            self.assertEqual([x["layer"] for x in rows], list(range(L)))
            for x, q in zip(rows, p[1:]):
                self.assertEqual([y["id"] for y in x["top"]], q.topk(4).indices.tolist())
                self.assertLess(gap([y["p"] for y in x["top"]], q.topk(4).values), 1e-3)
        self.assertEqual(rows[-1]["top"][0]["id"], out[2])                      # the last layer's guess is what came next
        self.get(f"/trace/{t['id']}/lens", t=T - 1)
        stack = self.get(f"/trace/{t['id']}/stack", t=3)
        self.assertLess(gap(stack["mix_out"], r["mixn"][:, 3]), 1e-3)
        self.assertLess(gap(stack["resid_norm"], r["resid"][:, 3].float().norm(dim=-1)), 1e-2)

    def top(self, a, kind):
        """What activity is divided by for the picture."""
        if self.E.stats is not None:
            return np.maximum(self.E.stats[f"{kind}_p99"][:, None, :], 1e-6)
        whole = a.max(axis=(1, 2), keepdims=True)
        return np.maximum(whole, 1e-6)

    def test_what_fired(self):
        t = self.post("/trace", {"prompt": PROMPT, "max_new": 3})
        mix, ffn = f16(t["mix"], t["shape"]["mix"]), f16(t["ffn"], t["shape"]["ffn"])
        got = self.get(f"/trace/{t['id']}/fired", t=5, n=10)
        every = [(float(mix[l, 5, h]), f"L{l}.H{h}") for l in range(self.m.L) for h in range(self.m.n_mix)]
        every += [(float(ffn[l, 5, g]), f"L{l}.G{g}") for l, x in enumerate(self.LAYERS) for g in range(x[2])]
        every.sort(reverse=True)
        self.assertLess(gap([x["act"] for x in got], [a for a, _ in every[:10]]), 1e-3)
        self.assertLessEqual({x["id"] for x in got}, {c for a, c in every if a >= every[9][0] - 1e-3})

    def test_story(self):
        t = self.post("/trace", {"prompt": PROMPT, "max_new": 5})
        s = self.get(f"/trace/{t['id']}/story", j=t["n_prompt"] + 1)
        self.assertEqual((s["j"], s["t"], len(s["layers"])), (t["n_prompt"] + 1, t["n_prompt"], self.m.L))
        self.assertEqual(s["token"], t["pieces"][s["j"]])
        rows = self.get(f"/trace/{t['id']}/lens", t=s["t"], k=1)["rows"]
        self.assertEqual([x["top"] for x in s["layers"]], [x["top"][0]["piece"] for x in rows])
        self.assertEqual(s["layers"][-1]["rank"], 1)
        route = f16(t["route"], (self.m.L, t["T"], self.m.n_ffn_groups))[:, s["t"]]
        for l, (_, _, _, unit, _) in enumerate(self.LAYERS):
            self.assertLessEqual({x["e"] for x in s["experts"][l]}, set(np.flatnonzero(route[l])))
            self.assertEqual(bool(s["experts"][l]), unit == "expert")

    def test_breakpoints(self):
        t = self.post("/trace", {"prompt": PROMPT, "max_new": 8})
        l = self.m.L - 1
        ffn = f16(t["ffn"], t["shape"]["ffn"])[l, :, 2]
        cut = round(float(np.sort(ffn[t["n_prompt"] - 1:])[-2]) - 1e-3, 3)
        got = self.post(f"/trace/{t['id']}/breakpoints", {"breakpoints": [
            {"id": "a", "cond": f"act(L{l}.G2) > {cut}"}, {"id": "b", "cond": "layer == 1 && token == 'zz'"},
            {"id": "c", "cond": "what?"}]})
        want = [x for x in np.flatnonzero(ffn > cut).tolist() if x >= t["n_prompt"] - 1]
        self.assertEqual([h["t"] for h in got[0]["hits"]], want)
        self.assertEqual((got[1]["hits"], got[1]["error"], "Can't parse" in got[2]["error"]), ([], None, True))

    def test_trace_as_a_job(self):
        body = {"prompt": PROMPT, "max_new": 10}
        whole, seen = self.post("/trace", body), []
        job = self.wait(self.post("/trace", {**body, "stream": True}), seen)
        self.assertEqual((job["kind"], job["stopped"], job["eta"], job["error"]), ("trace", False, 0, None))
        for k in ("text", "pieces", "T"):
            self.assertEqual(job["result"][k], whole[k])
        for k in ("ffn", "mix", "ffn_out"):                       # (on a GPU not to the last bit: what is kept expanded differs)
            a, b = (f16(r[k], (self.m.L, whole["T"], -1)) for r in (job["result"], whole))
            self.assertLess(gap(a, b), 1e-2 if self.m.device.type != "cpu" else self.rounding)
        self.assertEqual(job["partial"]["text"], whole["text"])
        self.assertEqual(len(job["partial"]["seconds"]), len(job["partial"]["pieces"]))
        for a, b in zip(seen, seen[1:]):
            self.assertLessEqual(a["progress"], b["progress"])

    def slowly(self, seconds=0.02):
        """Every pass takes a moment longer, so that there is time to press stop."""
        real = self.m.forward

        def forward(*a, **k):
            time.sleep(seconds)
            return real(*a, **k)
        return mock.patch.object(self.m, "forward", forward)

    def test_stopping_a_trace_keeps_its_words(self):
        with self.slowly():
            job = self.post("/trace", {"prompt": PROMPT, "max_new": 1000, "stream": True})
            while len((job := self.get(f"/jobs/{job['id']}")).get("partial", {}).get("pieces", [])) < 3:
                self.assertFalse(job["done"], job)
                time.sleep(0.005)
            self.assertGreater(job["eta"], 0)
            self.post(f"/jobs/{job['id']}/stop")
            job = self.wait(job)
        self.assertTrue(job["stopped"] and job["error"] is None and job["msg"] == "Stopped", job)
        t = job["result"]
        n = t["T"] - t["n_prompt"]
        self.assertTrue(3 <= n < 1000)
        self.assertEqual(t["pieces"][t["n_prompt"]:], job["partial"]["pieces"])
        self.assertEqual(len(self.get(f"/trace/{t['id']}/lens", t=t["T"] - 2)["rows"]), self.m.L)

    def test_stopping_before_the_first_word(self):
        with self.slowly(0.3):
            job = self.post("/trace", {"prompt": PROMPT, "max_new": 5, "stream": True})
            self.post(f"/jobs/{job['id']}/stop")
            job = self.wait(job)
        self.assertEqual((job["stopped"], job["result"], job["error"]), (True, None, None))
        self.post("/trace", {"prompt": PROMPT, "max_new": 1})                   # the model is free again
        self.assertEqual(self.post("/jobs/nope/stop", status=400).keys(), {"error"})

    def test_a_long_prompt_keeps_the_guesses_of_its_end(self):
        with mock.patch.object(engine_module, "READ_ROOM", 1):
            t = self.post("/trace", {"prompt": PROMPT * 4, "max_new": 4})
        self.assertGreater(t["n_prompt"], 100)
        r = self.record(self.tok.encode(self.tok.chat_prompt(PROMPT * 4)))[1]
        at = t["n_prompt"] - 10
        top = self.get(f"/trace/{t['id']}/lens", t=at, k=1)["rows"]
        self.assertEqual([x["top"][0]["id"] for x in top], self.m.unembed_read(r["read"][1:, at].float().to(self.m.device)).argmax(-1).tolist())
        self.assertIn("long prompt", self.get(f"/trace/{t['id']}/lens", 400, t=3)["error"])
        self.get(f"/trace/{t['id']}/stack", t=t["T"] - 3)

    # ------------------------------------------------------------------ freezes, steering, comparing
    def test_freezes(self):
        self.labels()
        ids = self.tok.encode(self.tok.chat_prompt(PROMPT))
        for l, (_, (heads, width), units, unit, _) in enumerate(self.LAYERS):
            for cid in (f"L{l}.H1", f"L{l}.G3"):
                t = self.post("/trace", {"prompt": PROMPT, "max_new": 2, "frozen": {cid: "zero"}})
                self.assertEqual(t["frozen"], {cid: "zero"})
                key = "mix" if ".H" in cid else "ffn"
                a = f16(t[key], t["shape"][key])[l, :-1, int(cid.split(".")[1][1:])]
                self.assertEqual(float(a.max()), 0, cid)
        # with the mean in its place: the head writes what labeling found it to write on average, at every word
        l = self.m.L - 1
        heads, width = self.m.mixer_shape(l)
        ivs = self.E.interventions({f"L{l}.H2": "mean", f"L{l}.H0": {"mode": "clamp", "k": 1}})
        seen = {}
        self.m.forward(ids, self.m.new_state(), None, ivs, "none", {"mixer": lambda i, o: seen.__setitem__(i, o)})
        o = seen[l].view(len(ids), heads, width)
        mean = torch.from_numpy(self.E.stats["mix_mean"][l][:heads * width].reshape(heads, width)).to(o.device)
        mine, other = (self.E.comp_heads(l)[i] for i in (2, 0))
        self.assertLess(gap(o[:, mine], mean[mine].expand(len(ids), -1, -1)), 1e-5)
        k = self.E.stats["mix_p99"][l, 0] / self.E.stats["mix_mu"][l, 0]
        self.assertLess(gap(o[:, other], (mean[other] * k).expand(len(ids), -1, -1)), 1e-4)
        # an expert that is pinned on takes part at every word
        l = [i for i, x in enumerate(self.LAYERS) if x[3] == "expert"][0]
        r = self.record(ids, self.E.interventions({f"L{l}.G1": "clamp"}))[1]
        self.assertGreater(float(r["ffn"][l, :, 1].min()), 0)
        # a whole layer
        self.assertGreater(gap(self.logits(self.E.interventions({"layer:1": "zero"})), self.logits()), 0.01)
        # and one that this model doesn't have (saved for another file of the same name)
        self.assertEqual(self.E.interventions({"L99.H0": "zero", "L0.G9999": "zero"}), [])

    def test_steering(self):
        self.labels()
        ids = self.tok.encode(self.tok.chat_prompt(PROMPT))
        plain = self.record(ids)[1]["resid"][2]
        iv, = self.E.interventions({}, [{"cat": "code", "layer": 1, "k": 4.0}])
        moved = self.record(ids, [iv])[1]["resid"][2]
        self.assertLess(gap(moved - plain, (4 * iv.vec).expand_as(moved)), 2e-2)
        a = self.post("/trace", {"prompt": PROMPT, "max_new": 4, "steer": [{"cat": "code", "layer": 1, "k": 60}]})
        self.assertEqual(a["steer"][0]["k"], 60)

    def test_compare(self):
        ids = self.tok.encode(self.tok.chat_prompt(PROMPT))
        frozen = {f"L{self.m.L - 1}.H0": "zero", "L1.H1": "zero", "L0.G1": "zero"}
        ivs = self.E.interventions(frozen)
        base = self.m.generate(ids, max_new=9, stop_ids=self.tok.stop_ids)
        a, b = (self.logits(v, ids + base)[len(ids) - 1:-1] for v in (None, ivs))
        r = self.post("/compare", {"prompt": PROMPT, "frozen": frozen, "max_new": 9})
        self.assertEqual("".join(r["baseline"]), "".join(self.tok.piece(i) for i in base))
        self.assertEqual("".join(r["patched"]), "".join(self.tok.piece(i) for i in self.m.generate(
            ids, max_new=9, stop_ids=self.tok.stop_ids, ivs=ivs)))
        self.assertAlmostEqual(r["kl"], float((np.exp(b) * (b - a)).sum(-1).mean()), delta=2e-4)
        self.assertAlmostEqual(r["top1_agree"], float((a.argmax(-1) == b.argmax(-1)).mean()), delta=1e-3)
        job = self.wait(self.post("/compare", {"prompt": PROMPT, "frozen": frozen, "max_new": 9, "stream": True}))
        self.assertEqual((job["result"], job["kind"]), (r, "compare"))
        same = self.post("/compare", {"prompt": PROMPT, "max_new": 3})
        self.assertEqual((same["kl"], same["top1_agree"], same["changed"]), (0, 1, 0))

    # ------------------------------------------------------------------ labels
    def test_labels(self):
        """One pass over the weights gives the numbers that running text by text gives."""
        E, m = self.E, self.m
        E.labels = E.stats = None
        real, calls = m.forward_many, []
        with mock.patch.object(m, "forward_many", lambda *a, **k: (calls.append(len(a[0])), real(*a, **k))[1]):
            job = self.wait(self.post("/labels/run"))
        self.assertIsNone(job["error"], job)
        passages, enc, s0 = E._sample_texts()
        self.assertEqual((len(calls), calls[0]), (1, len(enc) + 1))
        L, lab, st = m.L, E.labels["components"], E.stats
        want = [f"L{l}.{k}{i}" for l, x in enumerate(self.LAYERS) for k, n in (("H", m.n_mix), ("G", x[2])) for i in range(n)]
        self.assertEqual((list(lab), job["result"]["n_total"]), (want, len(want)))

        runs, outs = [], []
        for ids in enc:
            got = {}
            rec = Recorder(L, keep_resid=True)
            m.forward(ids, m.new_state(), rec, None, "none", {"mixer": lambda l, o: got.__setitem__(l, o.flatten(1))})
            runs.append(rec.cat())
            outs.append(got)
        scored = [i for i, (c, _) in enumerate(passages) if c != "neutral"]
        cats = np.array([passages[i][0] for i in scored for _ in enc[i][s0:]])
        for key, kind in (("mix", "H"), ("ffn", "G")):
            a = torch.cat([runs[i][key][:, s0:] for i in scored], 1).numpy()
            self.assertLess(gap(st[f"{key}_mu"], a.mean(1)), 2e-3)
            for l in range(L):
                for c in range(m.n_mix if kind == "H" else self.LAYERS[l][2]):
                    v, x = a[l, :, c], lab[f"L{l}.{kind}{c}"]
                    if v.max() == 0:
                        self.assertEqual((x["conf"], x["cat"]), (0, None))
                        continue
                    if kind == "G" and self.LAYERS[l][3] == "expert":
                        self.assertAlmostEqual(x["expert"]["usage"], float((v > 0).mean()), delta=1e-3)
                        v99 = np.percentile(v[v > 0], 99)
                    else:
                        v99 = np.percentile(v, 99)
                    self.assertAlmostEqual(x["p99"] / v99, 1, delta=2e-3)
                    z = [(v[cats == k].mean() - v.mean()) / v.std() for k in CAT_KEYS]
                    self.assertLess(gap([x["z"][k] for k in CAT_KEYS], z), 0.02)
                    if x["cat"] and x["cat"] != "circuit":
                        self.assertEqual(x["cat"], CAT_KEYS[int(np.argmax(z))])
        for i, k in enumerate([*CAT_KEYS, "neutral"]):
            r = torch.stack([runs[j]["resid"][:, s0:].float().mean(1) for j, (c, _) in enumerate(passages) if c == k]).mean(0)
            self.assertLess(gap(st[f"resid_{k}"], r), 5e-3)
        for l in range(L):
            n = math.prod(m.mixer_shape(l))
            o = torch.cat([outs[i][l][s0:] for i in scored]).mean(0)
            self.assertLess(gap(st["mix_mean"][l][:n], o), 1e-3)
        # what an expert promotes: its answer to the average of what it was sent, by the weight it had
        l = [i for i, x in enumerate(self.LAYERS) if x[3] == "expert"][-1]
        e = max(range(self.LAYERS[l][2]), key=lambda i: lab[f"L{l}.G{i}"]["expert"]["usage"])
        got, num, den = {}, 0, 0
        for i in scored:
            m.forward(enc[i], m.new_state(), None, None, "none",
                      {"ffn_in": lambda i, h: got.__setitem__(("h", i), h), "ffn": lambda i, a: got.__setitem__(("a", i), a)})
            w = got["a", l][s0:, e]
            num, den = num + w @ got["h", l][s0:], den + w.sum()
        y = m.unembed_read(m.expert(l, e, (num / den)[None]))[0]
        self.assertEqual(lab[f"L{l}.G{e}"]["promotes"], [self.tok.piece(i) for i in y.topk(6).indices.tolist()])
        self.assertEqual(lab[f"L{l}.G{e}"]["suppresses"], [self.tok.piece(i) for i in (-y).topk(4).indices.tolist()])
        # saved with the project, and what the screens read is whole
        again = json.loads((E.proj_dir() / "labels.json").read_text())
        self.assertEqual(again["components"], lab)
        self.assertEqual(self.get("/structure")["labels"]["components"], again["components"])

    def test_naming(self):
        lab = self.labels()
        cid = next(c for c, x in lab.items() if x["examples"])
        x = self.post("/labels/name", {"id": cid})
        self.assertEqual(x["method"], "LLM-named from top examples")
        self.assertIsInstance(x["label"], str)
        self.assertEqual(self.wait(self.post("/labels/name", {"id": cid, "stream": True}))["result"], x)
        with self.slowly():
            job = self.post("/labels/name", {"id": cid, "stream": True})
            self.post(f"/jobs/{job['id']}/stop")
            self.assertTrue(self.wait(job)["stopped"])

    def test_stopping_the_labels(self):
        self.labels()
        was = self.E.labels
        with self.slowly(0.05):
            job = self.post("/labels/run")
            while self.get(f"/jobs/{job['id']}")["progress"] < 0.1:
                time.sleep(0.005)
            self.post(f"/jobs/{job['id']}/stop")
            job = self.wait(job)
        self.assertEqual((job["stopped"], job["error"]), (True, None))
        self.assertIs(self.E.labels, was)
        self.post("/trace", {"prompt": PROMPT, "max_new": 1})

    # ------------------------------------------------------------------ skills
    def by_hand(self, ivs, keys=SOME):
        """score_skills, one question and option at a time."""
        out = {}
        for k in keys:
            got = [self.E._score_item(*item, ivs) for item in SOME[k]["items"]]
            out[k] = {"acc": np.mean([a for a, _ in got]), "margin": np.mean([b for _, b in got]), "n": len(got)}
        return out

    def same(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            self.assertEqual((a[k]["acc"], a[k]["n"]), (b[k]["acc"], b[k]["n"]), k)
            self.assertAlmostEqual(a[k]["margin"], b[k]["margin"], delta=2e-3)

    def test_skills(self):
        frozen = {f"L{self.m.L - 1}.H0": "zero", "L2.G1": "zero"}
        self.post("/project", {"frozen": frozen})
        real, calls = self.m.forward_many, []
        with mock.patch.object(self.m, "forward_many", lambda *a, **k: (calls.append(1), real(*a, **k))[1]):
            job = self.wait(self.post("/skills/run"))
        self.assertIsNone(job["error"], job)
        self.assertEqual(len(calls), 1)
        got = job["result"]["profile"]
        self.same({k: v["base"] for k, v in got.items()}, self.by_hand([]))
        self.same({k: v["patched"] for k, v in got.items()}, self.by_hand(self.E.interventions(frozen)))
        self.assertEqual(self.get("/skills")["results"], job["result"])

    def test_skills_verify_and_sweep(self):
        job = self.wait(self.post("/skills/run", {"mode": "verify", "components": ["L1.H0", "L2.G0"]}))
        self.same(job["result"]["ablated"], self.by_hand(self.E.interventions({"L1.H0": "zero", "L2.G0": "zero"})))
        with mock.patch.object(self.E, "_batch_tokens", lambda: 400):          # memory for a part of it at a time
            job = self.wait(self.post("/skills/run", {"mode": "sweep", "skill": "math"}))
        self.assertIsNone(job["error"], job)
        sweep = job["result"]["sweeps"]["math"]
        base = self.by_hand([], ["math"])["math"]["margin"]
        self.assertAlmostEqual(sweep["base_margin"], base, delta=2e-3)
        for l, drop in enumerate(sweep["drop"]):
            self.assertAlmostEqual(drop, base - self.by_hand([Intervention(l, "layer")], ["math"])["math"]["margin"], delta=4e-3)
        self.assertIn("Pick a skill", self.post("/skills/run", {"mode": "sweep", "skill": "dance"}, 400)["error"])

    # ------------------------------------------------------------------ weights
    def experts_tensor(self):
        return "blk.2." + ("ffn_down_exps.weight")

    def test_looking_at_weights(self):
        t = self.weights()
        for name, a in t.items():
            v = self.get("/tensor", name=name, w=64, h=32)
            self.assertEqual(v["shape"], list(self.E.gf.tensors[name].shape))
            cols, rows = a.shape[-1], int(np.prod(a.shape[:-1]))
            self.assertEqual(v["vshape"], [cols, rows] if a.ndim > 1 else [cols], name)
            self.assertEqual(v["experts"], a.shape[0] if "_exps." in name else 0)
            self.assertFalse(v["edited"])
            x, y = cols - 1, rows - 1
            self.assertAlmostEqual(self.get("/tensor/value", name=name, x=x, y=y if a.ndim > 1 else 0)["v"],
                                   float(a.reshape(-1, cols)[y, x] if a.ndim > 1 else a[x]), delta=2e-2 * float(np.abs(a).max()))
        name = self.experts_tensor()
        v = self.get("/tensor", name=name, expert=5, w=300, h=300)
        a = t[name][5]
        self.assertEqual((v["vshape"], v["expert"]), ([a.shape[1], a.shape[0]], 5))
        self.assertAlmostEqual(v["stats"]["std"], float(a.std()), delta=1e-2 * float(a.std()))
        self.assertAlmostEqual(self.get("/tensor/value", name=name, x=1, y=2, expert=5)["v"], float(a[2, 1]), delta=1e-2)
        self.assertIn("no number 99", self.get("/tensor", 400, name=name, expert=99)["error"])
        # of what is too big to read for a picture: rows spread over all of it
        with mock.patch.object(engine_module, "VIEW_ROOM", 1 << 12):
            v = self.get("/tensor", name="token_embd.weight", w=64, h=20)
            self.assertEqual(v["vshape"], [32, len(t["token_embd.weight"])])
            self.assertLess(v["sampled"], len(t["token_embd.weight"]))
            self.assertAlmostEqual(v["stats"]["std"], float(t["token_embd.weight"].std()), delta=0.1)
            self.assertEqual(self.get("/tensor", name=name, w=64, h=20)["vshape"][1], a.shape[0] * len(t[name]))

    def changed_by_hand(self, change: dict, ids) -> np.ndarray:
        """The probabilities of the tiny model written with other weights, loaded on its own."""
        t = self.weights()
        for name, f in change.items():
            t[name] = f(t[name].copy())
        gf = GGUFFile.open(str(self.write_tensors(self.dir / "changed.gguf", t)))
        m = type(self.m)(gf, device="cpu", log=lambda *a: None)
        try:
            return m.forward(ids, m.new_state(), logits_for="all")[0].log_softmax(-1).cpu().numpy()
        finally:
            m.store.close()

    def test_edits(self):
        """Every kind of edit does to the answers what the same change in the file does; it survives a restart, and undoing
        it brings the model back to the last bit."""
        plain = self.logits()
        mats = {"blk.1.attn_output.weight": 1, "blk.0.ssm_out.weight": 1, "output_norm.weight": 0, "output_hc_norm.weight": 0,
                "output.weight": 1}
        name = self.experts_tensor()
        a = self.weights()[name]
        out, inp = a.shape[1:]

        def experts(w):
            w[3] = 0                                                              # all of expert 3
            w[1, 2:5, 3:9] *= 3                                                   # a piece of expert 1
            w[4:6].reshape(-1, inp)[out - 2: out + 2] *= -2                       # the end of 4 and the start of 5
            return w
        change = {name: experts}
        self.post("/edits", {"tensor": name, "op": "zero", "expert": 3})
        self.post("/edits", {"tensor": name, "op": "scale", "k": 3, "expert": 1, "x0": 3, "x1": 8, "y0": 2, "y1": 4})
        n = self.post("/edits", {"tensor": name, "op": "scale", "k": -2, "x0": 0, "x1": inp - 1, "y0": 5 * out - 2, "y1": 5 * out + 1})
        self.assertEqual(len(n), 3)
        held = self.E._weight(name).edited
        self.assertEqual(sorted(held), [1, 3, 4, 5])                              # and no other expert is in memory for good
        for mat, two in mats.items():
            if mat in self.E.gf.tensors:
                self.post("/edits", {"tensor": mat, "op": "scale", "k": 0.5, "x0": 1, "x1": 6, **({"y0": 2, "y1": 9} if two else {})})
                change[mat] = lambda w, two=two: (w.__setitem__((slice(2, 10), slice(1, 7)) if two else slice(1, 7), 0.5 * (
                    w[2:10, 1:7] if two else w[1:7])), w)[1]
        words = sorted({int(i) for i in self.ids})[:3]                             # what the model reads of these words
        self.post("/edits", {"tensor": "token_embd.weight", "op": "scale", "k": 0.5, "axis": "y", "idx": words})
        change["token_embd.weight"] = lambda w: (w.__setitem__(words, 0.5 * w[words]), w)[1]
        want, got = self.changed_by_hand(change, self.ids), self.logits()
        self.assertGreater(gap(got, plain), 0.05)
        self.assertLess(gap(got, want), 1e-3)
        v = self.get("/tensor", name=name, expert=3)
        self.assertTrue(v["edited"] and v["stats"]["std"] == 0, v["stats"])
        self.assertFalse(self.get("/tensor", name=name, expert=0)["edited"])
        self.assertEqual(self.get("/tensor/value", name=name, x=0, y=3 * out)["v"], 0)
        self.assertEqual(self.get("/status")["n_edits"], len(self.E.project["edits"]))

        self.load(self.path)                                                      # opened again: the edits are still there
        self.setUpAgain()
        self.assertLess(gap(self.logits(), got), self.rounding)
        first = self.E.project["edits"][0]["id"]
        self.post("/edits/remove", {"id": first})
        self.assertEqual(sorted(self.E._weight(name).edited), [1, 4, 5])
        for t in list(change):
            self.post("/edits/remove", {"tensor": t})
        self.assertEqual(self.E.project["edits"], [])
        self.assertLessEqual(gap(self.logits(), plain), 0 if self.m.device.type == "cpu" else self.rounding)

    def setUpAgain(self):
        self.m, self.tok = self.E.model, self.E.tok

    def test_other_kinds_of_edits(self):
        name = self.experts_tensor()
        a = self.weights()[name]
        out = a.shape[1]
        for op, want in (("mean", lambda w: np.full_like(w, w.mean())), ("prune", lambda w: np.where(
                np.abs(w) < np.quantile(np.abs(w), 0.5), 0, w))):
            self.post("/edits", {"tensor": name, "op": op, "expert": 2})
            self.assertLess(gap(self.E._weight(name).full(2), want(a[2])), 1e-2, op)
            self.post("/edits/remove", {"tensor": name})
        self.post("/edits", {"tensor": name, "op": "noise", "k": 0.5, "x0": 0, "x1": 5, "y0": 0, "y1": 2 * out - 1})
        d = [(self.E._weight(name).full(i).cpu().numpy() - a[i])[:, :6] / (0.5 * a[i][:, :6].std()) for i in (0, 1)]
        self.assertTrue(all(0.7 < x.std() < 1.3 for x in d) and gap(*d) > 0.1)    # other noise for each expert
        self.post("/edits", {"tensor": name, "op": "zero", "idx": [1, out + 2], "axis": "y"})
        self.assertEqual(float(self.E._weight(name).full(1)[2].abs().max()), 0)
        self.assertEqual(float(self.E._weight(name).full(0)[1].abs().max()), 0)
        self.assertGreater(float(self.E._weight(name).full(1)[1].abs().max()), 0)

    def test_edits_that_can_not_be_done(self):
        name = self.experts_tensor()
        sh = self.E.gf.tensors[name].shape
        whole = {"x0": 0, "x1": 1, "y0": 0, "y1": 1}
        self.fails("/edits", {"tensor": "token_embd.weight", "op": "zero", **whole, "y1": self.m.vocab}, "rows 0 to")
        if "per_layer_token_embd.weight" in self.E.gf.tensors and not GRAPH:
            self.fails("/edits", {"tensor": "per_layer_token_embd.weight", "op": "zero", **whole}, "short phrases")
        self.fails("/edits", {"tensor": "blk.77.nothing", "op": "zero", **whole}, "Unknown tensor")
        self.fails("/edits", {"tensor": name, "op": "explode", **whole}, "explode")
        self.fails("/edits", {"tensor": name, "op": "zero", **whole, "y1": sh[1] * sh[2]}, "rows 0 to")
        self.fails("/edits", {"tensor": name, "op": "zero", "expert": sh[2]}, f"{sh[2]} experts")
        self.fails("/edits", {"tensor": name, "op": "zero", "x0": 0}, "x1")
        budget = self.m.store.budget
        with mock.patch.object(self.E, "_edits_room", lambda: (int(5e9), int(1e9))):
            self.fails("/edits", {"tensor": name, "op": "zero", "x0": 0, "x1": 0, "y0": 0, "y1": sh[1] * sh[2] - 1}, "5.0 GB", "1.0 GB")
        self.assertEqual((self.E.project["edits"], self.m.store.budget), ([], budget))
        self.assertEqual(json.loads((self.E.proj_dir() / "project.json").read_text())["edits"], [])

    # ------------------------------------------------------------------ modules
    def test_taking_out_a_head(self):
        """A module scaled to nothing in the weights is the component frozen while it runs."""
        for l in range(self.m.L):
            cid = f"L{l}.H1"
            self.post("/modules", {"name": "one", "components": [cid]})
            r = self.wait(self.post("/transplant/build", {"module": "one", "target": str(self.first_part()), "method": "amplify",
                                                          "k": 0, "out_name": f"no {cid}"}))["result"]
            self.assertNotIn("ollama", r)
            m = type(self.m)(GGUFFile.open(r["path"]), device="cpu", log=lambda *a: None)
            got = m.forward(self.few, m.new_state(), logits_for="all")[0].log_softmax(-1).cpu().numpy()
            m.store.close()
            want = self.logits([Intervention(l, "mixer", 1, "zero")], self.few)
            self.assertGreater(gap(want, self.short()), 0.1)
            self.assertLess(gap(got, want), self.close_enough, cid)

    def first_part(self):
        return self.E.gf.paths[0]

    def test_transplant(self):
        self.write_tensors(self.dir / "models" / "other.gguf", {k: v * 0.9 for k, v in self.weights().items()})
        odd = self.dir / "models" / "gemma.gguf"
        write_tiny_gemma(str(odd))
        self.post("/models/folders", {"add": str(self.dir / "models")})
        e = [i for i, x in enumerate(self.LAYERS) if x[3] == "expert"][0]
        parts = [f"L{e}.G4", f"L{e}.G6", "L0.H2", "L0.G1"]
        self.post("/modules", {"name": "mine", "components": parts})
        ts = {t["name"]: t for t in self.get("/transplant/targets", module="mine")["targets"]}
        mine, there = ts[self.E.model_name], ts["other"]
        self.assertEqual((mine["methods"]["patch"], mine["methods"]["amplify"]), ("ok", "ok"))
        self.assertEqual((there["methods"]["patch"], there["methods"]["amplify"], there["experts"]), ("ok", "no", self.m.n_exp))
        self.assertNotIn("gemma", ts)
        job = self.wait(self.post("/transplant/build", {"module": "mine", "target": "other", "method": "patch",
                                                        "out_name": "both"}))
        self.assertIsNone(job["error"], job)
        r, a = job["result"], self.weights()
        new = GGUFFile.open(r["path"])
        touched = {}
        for c in parts:
            for tn, axis, x, y in self.E.module_slices(c):
                touched.setdefault(tn, np.zeros(a[tn].shape, bool))[(slice(None),) * axis + ((x if y is None else slice(x, y)),)] = True
        self.assertIn(f"blk.{e}.ffn_gate_inp.weight", touched)
        for n, w in a.items():
            want = np.where(touched[n], w, 0.9 * w) if n in touched else 0.9 * w
            self.assertLess(gap(new.load(n), want), 2e-2 * np.abs(w).max(), n)
        self.assertEqual(r["tensors"], len(touched))
        self.assertIn("llama-server", r["serve"])
        for body, word in (({"module": "mine", "target": "nobody"}, "not found"), ({"module": "none", "target": "other"}, "no module")):
            self.assertIn(word, self.wait(self.post("/transplant/build", {**body, "method": "patch", "out_name": "x"}))["error"])

    # ------------------------------------------------------------------ export
    def edit_some(self):
        name = self.experts_tensor()
        self.post("/edits", {"tensor": name, "op": "scale", "k": 2.5, "expert": 1})
        self.post("/edits", {"tensor": name, "op": "zero", "expert": 6})
        mat = "blk.3.attn_output.weight"
        self.post("/edits", {"tensor": mat, "op": "scale", "k": -3, "x0": 0, "x1": self.E.gf.tensors[mat].shape[0] - 1, "y0": 0, "y1": 31})
        return name

    def test_export_a_full_copy(self):
        name = self.edit_some()
        size = self.get("/estimate", op="export")
        job = self.post("/export", {"name": "My model", "form": "full"})
        self.assertRegex(job["msg"], r"GB")
        self.assertEqual((job["form"], job["bytes"]), ("full", size["bytes"]))
        job = self.wait(job)
        self.assertIsNone(job["error"], job)
        r = job["result"]
        self.assertEqual((r["form"], r["bytes"], sorted(r["tensors"])),
                         ("full", os.path.getsize(r["path"]), sorted(["blk.3.attn_output.weight", name])))
        self.assertLessEqual(r["bytes"], size["bytes"])
        self.assertIn(r["path"], r["serve"])
        self.assertNotIn("ollama", r)
        short = self.short()
        a, b = self.E.gf, GGUFFile.open(r["path"])
        self.assertEqual({n: (list(t.shape), a.raw(n).tensor_type) for n, t in a.tensors.items() if n not in r["tensors"]},
                         {n: (list(t.shape), b.raw(n).tensor_type) for n, t in b.tensors.items() if n not in r["tensors"]})
        for n in a.tensors:
            if n not in r["tensors"]:
                self.assertEqual(a.raw(n).data.tobytes(), b.raw(n).data.tobytes(), n)
        if LLAMA:
            self.same_in_llama_cpp(r["path"], short)
        self.load(r["path"])                                                       # Periscope opens what it wrote
        self.setUpAgain()
        self.assertLess(gap(self.short(), short), self.close_enough)
        self.load(self.path)
        self.setUpAgain()
        self.post("/edits/remove", {"tensor": name})
        self.post("/edits/remove", {"tensor": "blk.3.attn_output.weight"})
        self.assertGreater(gap(self.short()[-1], short[-1]), 2 * self.llama_close)       # (they do change the answer)

    def test_exports_that_can_not_be_done(self):
        with mock.patch("shutil.disk_usage", lambda p: mock.Mock(free=1000)):      # and not: make room for it first
            self.fails("/export", {"name": "x"}, "No weight edits")
        self.edit_some()
        self.fails("/export", {"name": "x", "form": "adapter"}, "made by hand", "full copy")
        self.fails("/export", {"name": "x", "form": "pdf"}, "pdf")
        self.fails("/export", {"name": "  "}, "name")
        with mock.patch("shutil.disk_usage", lambda p: mock.Mock(free=1000)):
            self.fails("/export", {"name": "too big"}, "GB")
        self.assertFalse((self.E.proj_dir() / "exports" / "too-big.gguf").exists())
        # stopped half way, nothing is left behind
        real = self.E._write_copy

        def stopped(src, path, replaced, job=None):
            job.stop()
            return real(src, path, replaced, job)
        with mock.patch.object(self.E, "_write_copy", stopped):
            job = self.wait(self.post("/export", {"name": "half"}))
        self.assertEqual((job["stopped"], job["error"], job["result"]), (True, None, None))
        self.assertEqual([p.name for p in (self.E.proj_dir() / "exports").glob("half*")], [])

    def strand(self, seed=0):
        """A strand for this model as training leaves one: random, and strong enough to see."""
        from periscope import strand_jobs as SJ
        from periscope import strands as S
        E, m = self.E, self.m
        names = S.candidate_targets(m)[:4]
        torch.manual_seed(seed)
        lws, s = {}, self.STRONG
        for n in names:
            o, i = m.W[n].shape
            lws[n] = S.LoRAWeight(m.W[n], 2, 4.0, m.device, s * torch.randn(2, i), s * torch.randn(o, 2))
        sig = S.model_signature(m, E.gf, E.model_name, edits=E.project["edits"])
        sig["shapes"].update({n: list(m.W[n].shape) for n in names})
        key, store, sid = S.sig_key(sig), SJ._stores(E)[0], f"test{seed}"
        store.write_examples(sid, [])
        store.save_delta(sid, key, lws)
        store.save({"id": sid, "name": f"Strand {seed}", "created": 1.0, "evidence": {}, "config": {}, "sources": {}, "analysis": {},
                    "fits": {key: {"signature": sig, "targets": names, "rank": 2, "alpha": 4.0, "curve": [], "created": 1.0}}})
        return sid

    def test_with_and_without_a_strand(self):
        """The same as a job, which shows how far it is and can be stopped; what was live before is live again after."""
        plain, sid = self.logits(), self.strand(3)
        self.post(f"/strands/{sid}/apply", {"mode": "live", "k": 0.5})
        try:
            live = self.logits()
            self.assertGreater(gap(live, plain), 0.02)
            ask, seen = {"prompt": PROMPT, "max_new": 6, "k": 1.0}, []
            both = self.post(f"/strands/{sid}/try", ask)
            with self.slowly():
                job = self.wait(self.post(f"/strands/{sid}/try", {**ask, "stream": True}), seen)
            self.assertEqual(job["result"], both)
            self.assertTrue(any(0 < j["progress"] < 1 and j["eta"] > 0 for j in seen), seen)
            with self.slowly():
                job = self.post(f"/strands/{sid}/try", {**ask, "max_new": 1000, "stream": True})
                time.sleep(0.1)
                self.post(f"/jobs/{job['id']}/stop")
                self.assertTrue(self.wait(job)["stopped"])
            self.assertLess(gap(self.logits(), live), self.rounding)
        finally:
            self.post(f"/strands/{sid}/apply", {"mode": "off"})
        self.assertLess(gap(self.logits(), plain), self.rounding)

    def test_a_training_that_was_stopped_is_listed_and_goes_on(self):
        """The Strands screen shows it (also after the app or the computer went down) and starts it again."""
        said = "\n".join(json.dumps({"format": "periscope.trace/1", "chat": "c", "title": "t", "model": "m", "turn": i,
                                     "messages": [{"role": "user", "content": q}], "response": a, "verdict": "accepted"})
                         for i, (q, a) in enumerate([("say it", "yes yes"), ("and again", "yes")]))
        cap = self.post("/strands/captures/import", {"jsonl": said, "name": "said"})["path"]
        with self.slowly():
            job = self.post("/strands/build", {"name": "yes", "captures": [cap], "steps": 12, "rank": 2, "targets": "mixer",
                                               "layers": "all"})
            while "training 3/" not in self.get(f"/jobs/{job['id']}")["msg"]:
                time.sleep(0.01)
            self.post(f"/jobs/{job['id']}/stop")
            first = self.wait(job)["result"]["id"]
        try:
            left, = self.get("/strands")["unfinished"]
            self.assertEqual((left["name"], left["kind"], left["steps"], left["here"]), ("yes", "strand", 12, True))
            done = self.wait(self.post("/strands/resume", {"id": left["id"]}))
            self.assertIsNone(done["error"])
            fit, = self.get(f"/strands/{first}")["fits"].values()
            self.assertEqual((done["result"]["id"], fit["training"]["steps"], fit["training"]["resumed_from"]),
                             (first, 12, left["step"]))
            self.assertEqual(self.get("/strands")["unfinished"], [])
            self.fails("/strands/resume", {"id": left["id"]}, "isn't there any more")
        finally:
            self.post(f"/strands/{first}/apply", {"mode": "off"})

    def test_while_the_model_is_trained_or_tested(self):
        """Nobody changes it by hand, another strand waits its turn, and what waits can be stopped."""
        from periscope.packs import jobs
        sid, go, name = self.strand(5), threading.Event(), "blk.1.ffn_down_exps.weight"
        cap = self.post("/strands/captures/import", {"name": "one", "jsonl": json.dumps({
            "format": "periscope.trace/1", "chat": "c", "title": "t", "model": "m", "turn": 1, "verdict": "accepted",
            "messages": [{"role": "user", "content": "say it"}], "response": "yes"})})["path"]
        build = {"name": "later", "captures": [cap], "steps": 2, "rank": 2, "layers": "all", "hold_out": 0}

        def until(job, msg):
            t = time.time()
            while (j := self.get(f"/jobs/{job['id']}"))["msg"] != msg:
                self.assertLess(time.time() - t, 20, j)
                time.sleep(0.01)
        test = jobs.start(self.E, "pack-compile", lambda job: go.wait(60))        # between two questions of a scorecard
        until(test, "pack-compile started")
        try:
            for path, body in (("/edits", {"tensor": name, "op": "zero", "expert": 1}), ("/edits/remove", {"tensor": name}),
                               (f"/strands/{sid}/apply", {"mode": "live"}), (f"/strands/{sid}/apply", {"mode": "off"})):
                self.fails(path, body, "being trained")
            first, second = self.post("/strands/build", build), self.post("/strands/build", build)
            until(second, "Waiting for another training to finish")
            self.post(f"/jobs/{second['id']}/stop")
            self.assertTrue(self.wait(second)["stopped"])
            self.assertFalse(self.get(f"/jobs/{first['id']}")["done"])
            with self.E.gpu:
                trace = self.post("/trace", {"prompt": PROMPT, "max_new": 2, "stream": True})
                until(trace, "Waiting until the model is free")
                self.post(f"/jobs/{trace['id']}/stop")
                self.assertTrue(self.wait(trace)["stopped"])
        finally:
            go.set()
        done = self.wait(first)
        self.assertIsNone(done["error"])
        self.assertEqual(self.E.strand_live["id"], done["result"]["id"])
        self.post(f"/strands/{sid}/apply", {"mode": "off"})

    def test_a_strand_too_big_to_merge(self):
        """Refused, it leaves nothing behind that would keep the model from opening the next time."""
        self.edit_some()
        edits, sid = list(self.E.project["edits"]), self.strand(4)
        self.post(f"/strands/{sid}/apply", {"mode": "live", "k": 0.5})
        try:
            live = self.logits()
            with mock.patch.object(self.E, "_edits_room", lambda: (int(6e9), int(1e9))):
                self.fails(f"/strands/{sid}/apply", {"mode": "merge"}, "6.0 GB", "1.0 GB", "adapter")
            self.assertEqual((self.E.project["edits"], self.E.strand_live["id"], self.E.strand_live["k"]), (edits, sid, 0.5))
            self.assertLess(gap(self.logits(), live), self.rounding)
        finally:
            self.post(f"/strands/{sid}/apply", {"mode": "off"})

    def test_an_adapter_with_more_than_a_strand_can_hold(self):
        """llama.cpp would apply all of it, so opening it without a part would show another model than the one it makes."""
        from periscope.big import adapter
        gf, r = self.E.gf, np.random.default_rng(0)
        ab = {n: tuple(r.standard_normal(s).astype(np.float32) for s in ((2, i), (o, 2)))
              for n in ("output.weight", f"blk.{self.m.L - 1}.ffn_gate_inp.weight") for o, i in [adapter.shape_of(gf, n)]}
        path = adapter.write_gguf(self.dir / "all.lora.gguf", gf.arch(), ab, 2.0, gf=gf)
        before = len(self.get("/strands")["strands"])
        self.fails("/strands/import", {"path": path}, "output.weight", "1 other of the 2")
        self.assertEqual(len(self.get("/strands")["strands"]), before)

    def test_saved_edits_that_can_not_be_made(self):
        """The model opens without them, says so, and keeps them in a file."""
        plain = self.logits()
        self.edit_some()
        E, edits, d = self.E, list(self.E.project["edits"]), self.E.proj_dir()
        with mock.patch.object(E, "_edits_room", lambda: (int(6e9), int(1e9) if E.project["edits"] else int(7e9))):
            self.assertIn("6.0 GB", E.load_project())
        self.assertLess(gap(self.logits(), plain), self.rounding)
        self.assertEqual((E.project["edits"], json.loads((d / "edits-left-out.json").read_text())), ([], edits))
        self.assertIsNone(E.load_project())                          # they fit again: they are made again
        self.assertEqual(E.project["edits"], edits)
        E.project["edits"].append({**edits[0], "tensor": "blk.0.gone.weight"})
        E.save_project()
        self.assertIn("blk.0.gone.weight", E.load_project())
        self.assertLess(gap(self.logits(), plain), self.rounding)

    def test_export_an_adapter(self):
        """A strand, live or merged, goes out as a LoRA file of llama.cpp's; two merged ones as one file."""
        plain, none, a, b = self.logits(), self.short(), self.strand(1), self.strand(2)
        self.post(f"/strands/{a}/apply", {"mode": "live", "k": 0.7})
        try:
            live, one_short = self.logits(), self.short()
            size = self.E.export_size("adapter")["bytes"]
            self.assertEqual(size, 4 * 2 * sum(sum(self.m.W[n].shape) for n in next(iter(self.get(f"/strands/{a}")["fits"].values()))["targets"]))
            job = self.wait(self.post("/export", {"name": "one strand"}))
            self.assertIsNone(job["error"], job)
            one = job["result"]
            self.assertEqual(one["form"], "adapter")
            self.assertEqual(one["bytes"], os.path.getsize(one["path"]))
            self.assertIn("--lora", one["serve"])
        finally:
            self.post(f"/strands/{a}/apply", {"mode": "off"})
        self.assertLess(gap(self.logits(), plain), self.rounding)
        self.post(f"/strands/{a}/apply", {"mode": "merge", "k": 0.7})
        self.assertLess(gap(self.logits(), live), 1e-3)
        self.fails(f"/strands/{a}/apply", {"mode": "live"}, "merged", "twice")
        self.fails(f"/strands/{a}/try", {"prompt": PROMPT}, "merged")
        self.post(f"/strands/{b}/apply", {"mode": "live", "k": 1.0})          # one merged, the other live: both
        mixed = self.wait(self.post("/export", {"name": "merged and live"}))["result"]
        self.fails("/export", {"name": "x", "form": "full"}, "live", "Merge it")
        self.post(f"/strands/{b}/apply", {"mode": "merge", "k": 1.0})
        merged = self.logits()
        self.assertGreater(gap(merged, live), 0.02)
        two = self.wait(self.post("/export", {"name": "two strands"}))["result"]
        self.assertEqual(two["form"], "adapter")
        both_ways = [{t.name: t.data.copy() for t in import_gguf().GGUFReader(x["path"]).tensors} for x in (two, mixed)]
        self.assertEqual(both_ways[0].keys(), both_ways[1].keys())
        for n, x in both_ways[0].items():
            self.assertTrue(np.array_equal(x, both_ways[1][n]), n)
        full = self.wait(self.post("/export", {"name": "strands in full", "form": "full"}))["result"]
        if LLAMA:
            both = self.short()
            self.assertGreater(gap(both[-1], one_short[-1]), 2 * self.llama_close)
            self.assertGreater(gap(one_short[-1], none[-1]), 2 * self.llama_close)
            self.same_in_llama_cpp(self.first_part(), one_short, one["path"])
            self.same_in_llama_cpp(self.first_part(), both, two["path"])
            self.same_in_llama_cpp(full["path"], both)


class Qwen4(Everything, Env):
    """Split into files, 8-bit, as the big downloads come."""
    LAYERS = [("deltanet", [Q.HV, Q.DS], Q.E, "expert", l == Q.GLAYER) if r else ("attn", [Q.H, Q.HD], Q.E, "expert", False)
              for l, r in enumerate(Q.RECUR)]
    LAYOUT, QUANT, STRONG = "merged", "Q8_0", 0.5
    close_enough = 0.05
    llama_close = 0.45             # with 8-bit weights llama.cpp rounds what they are multiplied with to 8 bits too

    @classmethod
    def write(cls, path):
        Q.write_tiny_qwen4(path, layout=cls.LAYOUT, quant=cls.QUANT, split=50)
        return sorted(path.parent.glob("tiny-*-of-*.gguf"))[0]

    @classmethod
    def write_tensors(cls, path, t):
        """(`arrange` leaves alone what is already merged.)"""
        return Q.write_tiny_qwen4(path, layout=cls.LAYOUT, tensors=t)


class Qwen4Fused(Qwen4):
    """The other layout the converter writes: q, k and v in one matrix, and the experts' gate and up in one."""
    LAYOUT, QUANT = "fused", None
    close_enough, llama_close = 0.03, 2e-3


class Glm(Everything, Env):
    LAYERS = [("mla" if G.MLA[l] else "kda", [G.H, G.V if G.MLA[l] else G.KD], *((24, "cluster") if l < G.DENSE else (G.E, "expert")),
               False) for l in range(G.L)]
    close_enough, llama_close, STRONG = 0.03, 5e-3, 0.2

    @classmethod
    def write(cls, path):
        return Path(G.write_tiny_glm(str(path)))

    @classmethod
    def write_tensors(cls, path, t):
        return G.write_tiny_glm(str(path), t)


class AnOlderFamily(Env):
    """The routes that changed still serve a model held in memory as before."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not GRAPH:
            own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})
            own.start()
            cls.addClassCleanup(own.stop)
        path = cls.dir / "models" / "gemma.gguf"
        write_tiny_gemma(str(path))
        cls.load(path)

    def test_everything_once(self):
        s = self.get("/structure")
        self.assertEqual((s["big"], s["plan"] is None), (GRAPH, not GRAPH))
        self.assertGreater(s["speed"]["tokens_per_second"], 0)
        for op in ("label", "skills", "trace", "saliency", "train"):
            self.assertGreater(self.get("/estimate", op=op)["seconds"][1], 0)
        t = self.post("/trace", {"prompt": PROMPT, "max_new": 4})
        job = self.wait(self.post("/trace", {"prompt": PROMPT, "max_new": 4, "stream": True}))
        self.assertEqual(job["result"]["text"], t["text"])
        self.assertEqual(self.wait(self.post("/labels/run"))["error"], None)
        self.assertEqual(self.wait(self.post("/skills/run"))["error"], None)
        cid = next(iter(self.E.labels["components"]))
        self.assertIn(parse_comp(cid)[1], ("mixer", "ffn"))
        r = self.post("/compare", {"prompt": PROMPT, "frozen": {"L0.H0": "zero"}, "max_new": 3})
        self.assertIn("kl", r)
        name = "blk.0.attn_output.weight"
        self.post("/edits", {"tensor": name, "op": "zero", "x0": 0, "x1": 3, "y0": 0, "y1": 3})
        self.assertEqual(self.get("/tensor/value", name=name, x=0, y=0)["v"], 0)
        r = self.post("/export", {"name": "changed", "register": False})
        r = self.wait(r)["result"] if GRAPH else r
        self.assertEqual((r["form"], r["tensors"]), ("full", [name]))
        self.assertEqual(float(np.abs(GGUFFile.open(r["path"]).load(name)[:4, :4]).max()), 0)


class TimeLeft(unittest.TestCase):
    def left(self, expect, ran, progress):
        job = engine_module.Job("try", expect)
        with mock.patch.object(engine_module.time, "monotonic", return_value=job._t0 + ran):
            job.progress = progress
            return job.eta

    def test_an_estimate_that_was_too_short(self):
        """Once it is used up, how far the work is says how long it still takes, also in the first two seconds."""
        self.assertEqual(self.left(0.1, 0.5, 0.25), 1.5)
        self.assertEqual(self.left(60, 1, 0.03), 59)              # (this early that would say little)
        self.assertEqual(self.left(60, 30, 0.25), 90)
        self.assertIsNone(self.left(None, 1, 0.5))
        self.assertEqual(self.left(None, 3, 0.5), 3)


if __name__ == "__main__":
    unittest.main()
