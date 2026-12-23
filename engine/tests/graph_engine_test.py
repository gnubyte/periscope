"""The whole engine over HTTP on models Periscope has no code of its own for: what each screen of the app asks for, the way it
asks, on llama.cpp's own tiny models of every architecture.

    python native/build.py && python native/build.py tests FOLDER       (once; FOLDER gets 1.4 GB)
    PERISCOPE_TINY=FOLDER LLAMA_SERVER=.../llama-server python tests/graph_engine_test.py      (from engine/)
    EVERY=1 ...                  the tour of `Tour` through all of them (about 12 minutes; PART=1/2 and PART=2/2 halve it)
    MODELS=mamba-dense,...       through these
    DEVICE=mps ...               on Apple's GPU (or cuda)

llama.cpp is the measure where $LLAMA_SERVER names its llama-server: the files Periscope exports are opened there, and it
goes on writing the same words. The weights of these models are made up, so what is tested is that everything works and
fits together, not that what is seen means something.
"""
from __future__ import annotations

import contextlib
import importlib.util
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
sys.path[:0] = [str(HERE.parent), str(HERE)]

import big_engine_test as big  # noqa: E402
import gguf  # noqa: E402
import numpy as np  # noqa: E402
import old_families_test as old  # noqa: E402
import torch  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from periscope import engine as engine_module  # noqa: E402
from periscope import openai_api, server  # noqa: E402
from periscope.big import memory  # noqa: E402
from periscope.engine import Engine, comp_id, parse_comp  # noqa: E402
from periscope.gguf_io import GGUFFile, HeaderOnly  # noqa: E402
from periscope.graph import llama  # noqa: E402
from periscope.graph.general import GraphModel  # noqa: E402
from periscope.qwen35 import Recorder  # noqa: E402

TINY, LLAMA, DEVICE = os.environ.get("PERISCOPE_TINY"), os.environ.get("LLAMA_SERVER"), os.environ.get("DEVICE", "cpu")
FILES = sorted(Path(TINY).glob("*.gguf")) if TINY else []
# One of each kind of thing a model can be made of: other memories, streams, routers, layers without this or that.
SAMPLE = ("llama-dense", "gemma4-dense", "gpt-oss-moe", "deepseek32-moe", "kimi-k3-moe", "hrm_text-dense", "falcon-h1-dense",
          "mamba2-dense", "nemotron_h-dense")
NO_WRITERS = {"dream": "whole text", "llada": "whole text", "llada-moe": "whole text", "rnd1": "whole text", "qwen3tts": "sound",
              "pockettts": "sound", "zonos3": "sound", "moshi": "listens to speech"}
PROMPT, WORDS = "hello world", 128
CHATML = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"


def with_words(source, path, more=None, template=None, without=(), words=True):
    """A copy of one of llama.cpp's tiny models, which have no vocabulary, with one: a word for each plain character, the
    marks of a chat, and words that no text has. `more`: other metadata, `without`: tensors to leave out, `words`: False for a file that says it has none."""
    src = GGUFReader(str(source))
    was = src.fields["general.architecture"].contents()
    w, n = gguf.GGUFWriter(str(path), was), src.fields.get(f"{was}.vocab_size_unpadded")
    n = n.contents() if n else next(t.shape[1] for t in src.tensors if t.name == "token_embd.weight")
    for k, f in src.fields.items():
        if not k.startswith(("GGUF.", "tokenizer.")) and k != "general.architecture" and f.contents() not in ([], None) and k not in (more or {}):
            w.add_key_value(k, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    for k, v in (more or {}).items():
        w.add_bool(k, v) if isinstance(v, bool) else w.add_uint32(k, v) if isinstance(v, int) else w.add_string(k, v)
    vocab = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "Ġ", "Ċ", "Ġt", *map(chr, range(33, 127))]
    vocab += [f"<x{i}>" for i in range(int(n) - len(vocab))]
    w.add_string("tokenizer.ggml.model", "gpt2" if words else "none")
    if words:
        w.add_string("tokenizer.ggml.pre", "qwen2")
        w.add_array("tokenizer.ggml.tokens", vocab)
        w.add_array("tokenizer.ggml.token_type", [3] * 3 + [1] * (len(vocab) - 3))
        w.add_array("tokenizer.ggml.merges", ["Ġ t"])
        w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    if template:
        w.add_chat_template(template)
    for t in src.tensors:
        if t.name not in without:
            w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    return str(path)


@contextlib.contextmanager
def llama_server(path, *more):
    """llama-server on this file: a function that posts to it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "LD_LIBRARY_PATH": str(Path(LLAMA).parent) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(route, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", json.dumps(body).encode() if body else None,
                                     {"Content-Type": "application/json"})
        return json.loads(opener.open(req, timeout=60).read())
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen([LLAMA, "-m", str(path), "--port", str(port), "-t", "1", "-c", "512", "-np", "1", "--no-warmup", "--jinja",
                              "-fa", "off", *more], stdout=log, stderr=log, env=env)
        try:
            for _ in range(400):
                if p.poll() is not None:
                    log.seek(0)
                    raise AssertionError("llama-server can't open it: " + log.read().decode(errors="replace")[-1500:])
                try:
                    ask("/health")
                    break
                except OSError:
                    time.sleep(0.05)
            yield ask
        finally:
            p.terminate()
            p.wait(20)


def helpers() -> int:
    """How many of the general engine's helper programs this process runs now."""
    n = 0
    for p in Path("/proc").glob("[0-9]*/stat") if sys.platform.startswith("linux") else ():
        try:
            name, _, rest = p.read_text().partition("(")[2].rpartition(")")
            n += name.startswith("periscope-graph") and rest.split()[1] == str(os.getpid()) and rest.split()[0] != "Z"
        except OSError:
            pass
    return n


class Env(big.Env):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        for p in (mock.patch.dict(os.environ, {"HF_TOKEN": "", "PERISCOPE_ENGINE": ""}),
                  *(mock.patch.object(m, "pick_device", lambda: torch.device(DEVICE)) for m in (engine_module, server_side()))):
            p.start()
            cls.addClassCleanup(p.stop)

    def model(self, name, file=None, **kw):
        """A tiny model of llama.cpp's with words."""
        source = Path(TINY or "", f"{name}.gguf")
        if not source.exists():
            self.skipTest(f"llama.cpp's tiny models aren't here (PERISCOPE_TINY), or {name} isn't among them")
        return with_words(source, self.dir / f"{file or name}.gguf", **kw)

    def job(self, path, body=None):
        j = self.wait(self.post(path, body))
        self.assertIsNone(j["error"], (path, body, j["error"]))
        return j["result"]

    def logits(self, ids):
        """[tokens, words] on the CPU"""
        m = server.E.model
        with torch.no_grad():
            return m.forward(ids, m.new_state(), logits_for="all")[0].float().cpu()

    def nothing_left(self):
        server.E.close_model()
        self.assertEqual(helpers(), 0)


def server_side():
    from periscope.graph import general
    return general


def apart(a, b) -> float:
    return float((a.log_softmax(-1) - b.log_softmax(-1)).abs().max())


# ------------------------------------------------------------------------------------------------ everything, on each of them
class Tour(Env):
    """Every screen once, on model after model."""

    def structure(self, name):
        s, m = self.get("/structure"), server.E.model
        self.assertEqual((s["engine"], s["big"], s["arch"]), ("graph", True, server.E.gf.arch()))
        self.assertEqual(set(s["family"]), {"name", "kind", "plain"})
        self.assertIn(s["family"]["kind"], ("dense", "moe", "hybrid"))
        self.assertEqual(len(s["layers"]), m.L)
        self.assertGreater(s["limits"]["look"], 100)
        self.assertTrue(s["limits"]["text"] and s["plan"]["text"])
        for t in s["layer_types"].values():
            self.assertRegex(t["short"], r"^.{1,3}$")
            self.assertTrue(t["name"] and t["plain"])
        for l, y in enumerate(s["layers"]):
            what = f"{name} layer {l}: { {k: v for k, v in y.items() if k != 'tensors'} }"
            self.assertIn(y["type"], s["layer_types"], what)
            self.assertTrue(0 <= y["mixer"]["n"] <= s["n_mix"] and 0 <= y["ffn"]["n"] <= s["n_ffn_groups"], what)
            self.assertIn(y["mixer"]["unit"], ("head", "channel", "group"), what)
            self.assertIn(y["ffn"]["kind"], ("cluster", "expert", "none"), what)
            self.assertEqual(y["ffn"]["n"] == 0, y["ffn"]["kind"] == "none", what)
            self.assertTrue(y["mixer"]["n"] or "mixer" in y["why"], what)
            self.assertTrue(y["ffn"]["n"] or "ffn" in y["why"], what)
            self.assertTrue(y["pattern"] or "pattern" in y["why"] or not y["mixer"]["n"], what)
            self.assertGreaterEqual(y["ffn"].get("k", 1), 1, what)
            self.assertTrue(y["tensors"], what)
            if "parts" in y["mixer"]:
                self.assertEqual(sum(p["n"] for p in y["mixer"]["parts"]), y["mixer"]["n"], what)
        self.assertEqual(s["n_mix"], max(y["mixer"]["n"] for y in s["layers"]))
        return s

    def trace(self, s, **body):
        t = self.post("/trace", {"prompt": PROMPT, "raw": True, "max_new": 4, **body})
        T = t["T"]
        for k, n in (("mix", s["n_mix"]), ("ffn", s["n_ffn_groups"])):
            self.assertEqual(t["shape"][k], [len(s["layers"]), T, n])
            t[k] = big.f16(t[k], t["shape"][k])
            self.assertTrue(np.isfinite(t[k]).all(), k)
        for l, y in enumerate(s["layers"]):                # nothing is shown of parts that aren't there
            self.assertFalse(t["mix"][l, :, y["mixer"]["n"]:].any() or t["ffn"][l, :, y["ffn"]["n"]:].any(), l)
        return t

    def look(self, s):
        """A trace, and what the screens ask about it."""
        t = self.trace(s)
        at, L = t["n_prompt"] - 1, len(s["layers"])
        lens = self.get(f"/trace/{t['id']}/lens", t=at, k=3)["rows"]
        self.assertEqual(len(lens), L)
        for x in lens:
            self.assertTrue(len(x["top"]) == 3 and all(0 <= y["p"] <= 1 for y in x["top"]), x)
        if t["T"] > t["n_prompt"]:                         # after the last layer the guess is what it wrote
            self.assertEqual(lens[-1]["top"][0]["piece"], t["pieces"][at + 1])
            story = self.get(f"/trace/{t['id']}/story", j=at + 1)
            self.assertEqual((len(story["layers"]), story["token"]), (L, t["pieces"][at + 1]))
        for x in self.get(f"/trace/{t['id']}/fired", t=at, n=50):
            l, kind, i = parse_comp(x["id"])
            self.assertLess(i, s["layers"][l]["mixer" if kind == "mixer" else "ffn"]["n"], x)
        stack = self.get(f"/trace/{t['id']}/stack", t=at)
        self.assertEqual([len(stack[k]) for k in ("mix_out", "ffn_out", "lens")], [L] * 3)
        r = self.post(f"/trace/{t['id']}/breakpoints", {"breakpoints": [{"id": 1, "cond": "act(L0.H0) >= 0"}, {"id": 2, "cond": "cat(code) > 0"}]})
        self.assertIsNone(r[1]["error"], r)
        self.get(f"/trace/{t['id']}/lens", 400, t=999)

    def step_in(self, s):
        """Freezing a part, steering, turning a layer off: the part is still, and something else comes out."""
        y = max(s["layers"][:-1] or s["layers"], key=lambda y: (y["ffn"]["n"] > 0) + (y["mixer"]["n"] > 0))
        l, n = y["l"], y["mixer"]["n"]
        frozen = {comp_id(l, "mixer", i): "zero" for i in range(min(n, 2))}
        units = y["ffn"]["n"] - y["ffn"].get("k", 0)            # (as many experts as each word goes to are left to pick from)
        frozen.update({comp_id(l, "ffn", i): "zero" for i in range(units)})
        still = self.trace(s, frozen=frozen)
        self.assertFalse(still["mix"][l, :, :min(n, 2)].any() or still["ffn"][l, :, :units].any(), (l, y))
        if y["ffn"].get("k"):                                   # all of them: they are picked, and write nothing
            everyone = {comp_id(l, "ffn", i): "zero" for i in range(y["ffn"]["n"])}
            self.trace(s, frozen=everyone)
            rec = Recorder(len(s["layers"]))
            m = server.E.model
            with torch.no_grad():
                m.forward(server.E.tok.encode(PROMPT), m.new_state(), rec, server.E.interventions(everyone), "none")
            self.assertTrue(all(torch.isfinite(v).all() for v in rec.cat().values() if isinstance(v, torch.Tensor)))
        E, m = server.E, server.E.model
        ids = E.tok.encode(PROMPT)

        def change(frozen=None, steer=None):
            with torch.no_grad():
                a, b = (m.forward(ids, m.new_state(), ivs=v, logits_for="all")[0].float().cpu()
                        for v in (None, E.interventions(frozen, steer)))
            self.assertTrue(torch.isfinite(b).all())
            return apart(a, b)
        self.assertGreater(change(frozen), 1e-5, frozen)
        self.assertGreater(change({f"layer:{l}": "zero"}), 1e-5)
        self.assertGreater(change(None, [{"cat": "code", "layer": len(s["layers"]) // 2, "k": 4}]), 1e-5)
        other = [comp_id(y["l"], kind, i) for y in s["layers"] for kind in ("mixer", "ffn") for i in range(y[kind]["n"])][::3]
        ways = [{"mode": "mean"}, {"mode": "clamp"}, {"mode": "scale", "k": 0.5}, {"mode": "amplify", "k": 2}]
        frozen = {c: ways[i % 4] for i, c in enumerate(other)}
        r = self.post("/compare", {"prompt": PROMPT, "frozen": frozen, "steer": [{"cat": "math", "layer": 0, "k": 2}], "max_new": 3})
        self.assertTrue(math.isfinite(r["kl"]))
        self.assertGreater(change(frozen), 1e-5, frozen)

    def chat(self, name):
        E = server.E
        said = self.post("/trace", {"prompt": "Hi", "system": "Be kind", "max_new": 3})
        text = "".join(said["pieces"])
        if E.gf.arch() not in engine_module.SUPPORTED_ARCHS:          # (those are asked in the way of their family)
            self.assertTrue(text.startswith("<|im_start|>system\nBe kind<|im_end|>\n<|im_start|>user\nHi<|im_end|>"), text)
        r = self.http.post("/v1/chat/completions", json={"model": E.model_name, "max_tokens": 3, "messages": [{"role": "user", "content": "Hi"}]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("content", r.json()["choices"][0]["message"])

    def edit(self, s):
        """Changes a matrix in the middle and the words' table, and sees both in what the model says and in the file."""
        E, m = server.E, server.E.model
        ids = E.tok.encode(PROMPT)
        before = self.logits(ids)
        # (How much a change does depends on the random weights, which every computer makes its own: norms after a part, as in
        # gemma4, can leave little of it. So it has to be more than what asking twice changes.)
        seen = max(1e-6, 10 * apart(before, self.logits(ids)))
        l = len(s["layers"]) // 2
        for at in (l, *range(m.L)):
            name = next((t["name"] for t in s["layers"][at]["tensors"] if len(t["shape"]) == 2 and E._weight(t["name"]) is not None
                         and t["name"].split(".")[2].startswith(("attn_output", "ssm_out", "time_mix_output", "ffn_down", "shortconv_outproj"))), None)
            if name:
                break
        self.assertTrue(name, "no matrix to change")
        cols, rows = E.gf.tensors[name].shape[:2]
        self.post("/edits", {"tensor": name, "op": "scale", "k": 3.0, "x0": 0, "x1": cols - 1, "y0": 0, "y1": rows // 2})
        one = self.logits(ids)
        self.assertGreater(apart(before, one), seen, name)
        was = E.gf.load(name).reshape(rows, cols)
        self.assertAlmostEqual(self.get("/tensor/value", name=name, x=1, y=0)["v"], 3 * float(was[0, 1]), places=4)
        self.assertTrue(self.get("/tensor", name=name)["edited"])
        self.post("/edits", {"tensor": "token_embd.weight", "op": "noise", "k": 0.5, "axis": "y", "idx": sorted(set(ids[:3]))})
        two = self.logits(ids)
        self.assertGreater(apart(one, two), seen, "token_embd.weight")
        made = self.job("/export", {"name": f"changed {E.gf.arch()}", "form": "full"})
        self.assertEqual(sorted(made["tensors"]), sorted([name, "token_embd.weight"]))
        try:
            got = GGUFFile.open(made["path"]).load(name).reshape(rows, cols)
            want = was.copy()
            want[:rows // 2 + 1] *= 3
            off = float(np.abs(got - want).max() / want.std())              # (what is changed is rounded once more)
            self.assertLess(off, 0.02 if self.rounded else 1e-5)
            self.same_in_llama_cpp(made["path"], ids)
        finally:
            os.unlink(made["path"])
        for n in (name, "token_embd.weight"):
            self.post("/edits/remove", {"tensor": n})
        self.assertLess(apart(self.logits(ids), before), 1e-4 if DEVICE == "cpu" else 1e-2)

    def same_in_llama_cpp(self, path, ids, n=5):
        """llama.cpp writes the same words after these, and finds them about as likely."""
        if not LLAMA:
            return
        E = server.E
        with E.gpu:
            mine = E.write(ids, n)
        # (Its server is off by itself with this one when it reads several words at once, not when it reads one at a time;
        # the same code in our helper isn't.)
        with llama_server(path, *(["-ub", "1"] if E.gf.arch() == "cogvlm" else [])) as ask:
            said = ask("/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "cache_prompt": False, "return_tokens": True,
                                       "n_probs": WORDS})
        p = self.logits([*ids, *said["tokens"]]).log_softmax(-1)[len(ids) - 1:]
        for i, step in enumerate(said.get("completion_probabilities") or []):
            theirs = {x["id"]: x["logprob"] for x in step["top_logprobs"]}
            far = max((abs(float(p[i][j]) - v) for j, v in theirs.items() if v > -20), default=0)
            self.assertLess(far, 0.05, f"word {i} after the text")
        # (of two words that are equally likely either may come)
        sure = next((i for i, (a, b) in enumerate(zip(mine, said["tokens"])) if a != b and abs(float(p[i][a] - p[i][b])) < 1e-3), n)
        self.assertEqual(mine[:sure], said["tokens"][:len(mine)][:sure])

    def tour(self, name, quant=None):
        """(The five families with code of their own go the way of all others here.)"""
        arch = name.rpartition("-")[0]
        path = self.model(name)
        if quant:
            whole, path = path, str(Path(path).with_name("small.gguf"))
            env = {**os.environ, "LD_LIBRARY_PATH": str(Path(LLAMA).parent)}
            subprocess.run([Path(LLAMA).with_name("llama-quantize"), "--allow-requantize", whole, path, quant, "1"], check=True, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.unlink(whole)
        self.rounded = bool(quant)
        os.environ["PERISCOPE_ENGINE"] = "graph" if arch in engine_module.SUPPORTED_ARCHS else ""
        try:
            if arch in NO_WRITERS:
                self.assertIn(NO_WRITERS[arch], self.fails("/load", {"name": "x", "path": path}))
                return "refused"
            self.load(path)
            s = self.structure(name)
            self.assertIsInstance(server.E.model, GraphModel)
            self.job("/labels/run")
            comps, m = server.E.labels["components"], server.E.model
            self.assertEqual(len(comps), sum(y["mixer"]["n"] + y["ffn"]["n"] for y in s["layers"]))
            for cid in comps:
                self.assertIsNotNone(parse_comp(cid))
            self.job("/skills/run", {"mode": "profile"})
            self.job("/skills/run", {"mode": "sweep", "skill": "code"})
            skills = self.get("/skills")
            self.assertEqual({len(v) for v in skills["map"].values()}, {len(s["layers"])})
            self.assertTrue(all(math.isfinite(v["base"]["margin"]) for v in skills["results"]["profile"].values()))
            self.assertTrue(all(map(math.isfinite, skills["results"]["sweeps"]["code"]["drop"])))
            for op in ("label", "skills", "trace", "train", "export"):
                self.assertGreater(self.get("/estimate", op=op)["seconds"][1], 0)
            for y in s["layers"]:
                if y["ffn"]["n"]:
                    self.assertEqual(len(self.get("/group", l=y["l"], g=y["ffn"]["n"] - 1)["neurons"]), y["ffn"].get("size", 1))
            self.look(s)
            self.step_in(s)
            self.chat(name)
            self.edit(s)
            self.structure(name)
        finally:
            os.environ["PERISCOPE_ENGINE"] = ""
            os.unlink(path)
            shutil.rmtree(self.dir / "data" / "projects", ignore_errors=True)
        self.nothing_left()

    def test_every_screen(self):
        names = os.environ["MODELS"].split(",") if os.environ.get("MODELS") else [f.stem for f in FILES] if os.environ.get("EVERY") else SAMPLE
        if os.environ.get("PART"):
            i, n = map(int, os.environ["PART"].split("/"))
            names = names[i - 1::n]
        for name in names:
            t = time.time()
            with self.subTest(name):
                self.tour(name)
            if os.environ.get("EVERY") or os.environ.get("MODELS"):
                print(f"{name}: {time.time() - t:.1f} s", flush=True)

    @unittest.skipUnless(LLAMA and Path(LLAMA).with_name("llama-quantize").exists(), "needs llama-quantize next to $LLAMA_SERVER")
    def test_smaller_numbers(self):
        """The same with weights as people have them: rounded to 4 and 8 bits."""
        for name, quant in (("qwen3moe-moe", "Q4_K_M"), ("lfm2-dense", "Q8_0"), ("llama-dense", "Q2_K")):
            with self.subTest(f"{name} {quant}"):
                self.tour(name, quant)


# --------------------------------------------------------------------------------------------- the list of models, and opening
def header(path, arch, **more):
    """A file that says it is a small model of this architecture, and holds next to nothing. (With `_` for the dots in keys.)"""
    w = gguf.GGUFWriter(str(path), arch)
    for k, v in {"block_count": 1, "context_length": 64, "embedding_length": 8, **more}.items():
        w.add_bool(f"{arch}.{k}", v) if isinstance(v, bool) else w.add_uint32(f"{arch}.{k}", v)
    w.add_tensor("token_embd.weight", np.zeros((16, 8), np.float32))
    w.add_tensor("blk.0.attn_output.weight", np.zeros((8, 8), np.float32))
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    return str(path)


def no_helper():
    """As on a computer where the general engine's helper was never built."""
    return mock.patch.multiple(llama, EXE="periscope-graph-that-is-not-there"), mock.patch.dict(os.environ, {"PERISCOPE_GRAPH": ""})


class Picker(Env):
    """What the list says about every file, from the files' first pages alone."""
    ODD = {"bert": ({}, "compare"), "qwen3": ({"pooling_type": 4}, "judge"), "gemma-embedding": ({}, "numbers"),
           "llama": ({"attention.causal": False}, "whole text"), "dream": ({}, "whole text"), "t5": ({}, "half of another model"),
           "wavtokenizer-dec": ({}, "sound"), "never-seen-9": ({}, "newer Periscope")}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.room = cls.dir / "models"
        for arch, (more, _) in cls.ODD.items():
            header(cls.room / f"{arch}-odd.gguf", arch, **more)
        for arch in ("mistral3", "mamba", "rwkv7", "gpt-oss", "qwen3moe", "gemma3"):
            header(cls.room / f"{arch}.gguf", arch)
        old.write(cls.room / "granitemoe.gguf", "granitemoe")

    def rows(self, E=None):
        E = E or Engine(str(self.dir / "data"))
        E.set_model_folder(add=str(self.room))
        return {Path(m["path"]).stem: m for m in E.models()}

    def test_files_that_go_with_a_model_or_are_none(self):
        """They aren't in the list, or say what is wrong with them; opening one by hand says the same."""
        room = self.dir / "others"
        room.mkdir()

        def typed(name, kind, **tensors):
            w = gguf.GGUFWriter(str(room / name), "llama")
            w.add_type(kind)
            for k, shape in tensors.items():
                w.add_tensor(k, np.zeros(shape, np.float32))
            w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
        typed("lora.gguf", "adapter", a=(4, 8)), typed("important.gguf", "imatrix", a=(4, 8)), typed("words.gguf", "model")
        typed("eyes.gguf", "mmproj", a=(4, 8))
        whole = Path(header(room / "whole.gguf", "llama")).read_bytes()
        (room / "half.gguf").write_bytes(whole[:-200]), (room / "page.gguf").write_bytes(b"<html>404</html>" * 20)
        (room / "nothing.gguf").write_bytes(b"")
        E = Engine(str(self.dir / "data"))
        E.set_model_folder(add=str(room))
        rows = {Path(m["path"]).stem: m for m in E.models()}
        for name, said, listed in (("lora", "adapter", False), ("important", "imatrix", False), ("words", "none of its weights", None),
                                   ("eyes", "sees pictures", False), ("half", "is missing. Download or copy it again", True),
                                   ("page", "isn’t a GGUF model", True), ("nothing", "isn’t a GGUF model", True)):
            with self.subTest(name):
                self.fails("/load", {"name": "x", "path": str(room / f"{name}.gguf")}, said)
                if listed is not None:
                    self.assertEqual(name in rows, listed)
                if name in rows:
                    self.assertFalse(rows[name]["supported"])
                    self.assertIn(said, rows[name]["why"])

    def test_every_kind_of_file(self):
        rows = self.rows()
        for arch, (_, word) in self.ODD.items():
            m = rows[f"{arch}-odd"]
            self.assertFalse(m["supported"], m)
            self.assertIn(word, m["why"])
            self.assertIn(word, self.fails("/load", {"name": "x", "path": m["path"]}))
        self.fails("/load", {"name": "x", "path": header(self.dir / "mmproj.gguf", "clip")}, "sees pictures")
        for arch in ("mistral3", "mamba", "rwkv7", "gpt-oss", "qwen3moe"):
            m = rows[arch]
            self.assertTrue(m["supported"] and m["why"] is None and m["big"], m)
            self.assertTrue(m["fits"] and m["plan_text"] and m["family"]["name"] and m["family"]["plain"], m)
            low, high = m["tokens_per_second"]
            self.assertTrue(0 < low <= high)
        self.assertEqual(rows["gpt-oss"]["family"]["name"], "GPT OSS")
        for own in ("", "own"):                                         # these can be held in memory whole too, with their own code
            with mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": own}):
                rows = self.rows()
            for arch in ("gemma3", "granitemoe"):
                m = rows[arch]
                self.assertEqual((m["supported"], m["big"], bool(m["fits"]), bool(m["tokens_per_second"]), bool(m["plan_text"])), (True, *[not own] * 4))
                self.assertEqual(m["family"], engine_module.FAMILY[arch])
        json.dumps(rows, allow_nan=False)

    def test_everything_on_the_general_engine(self):
        with mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "graph"}):
            m = self.rows()["gemma3"]
            self.assertTrue(m["big"] and m["supported"] and m["plan_text"])
            self.assertEqual(m["family"], engine_module.FAMILY["gemma3"])

    def test_more_than_fits_in_memory(self):
        """What is too big to be held in memory whole is read piece by piece."""
        with mock.patch.object(engine_module, "total_memory", lambda: 100):
            m = self.rows()["gemma3"]
            self.assertTrue(m["big"] and m["supported"] and m["plan_text"])
            for p in no_helper():
                p.start()
                self.addCleanup(p.stop)
            m = self.rows()["gemma3"]
            self.assertFalse(m["supported"])
            self.assertRegex(m["why"], "Too big to be held .*build.py")

    def test_without_the_helper(self):
        for p in no_helper():
            p.start()
            self.addCleanup(p.stop)
        rows = self.rows()
        self.assertTrue(rows["gemma3"]["supported"] and rows["granitemoe"]["supported"])
        for arch in ("mistral3", "mamba", "never-seen-9-odd"):
            self.assertRegex(rows[arch]["why"], "In a terminal, run: .*native/build.py")
        self.assertIn("compare", rows["bert-odd"]["why"])             # building it wouldn't help these
        self.fails("/load", {"name": "x", "path": rows["mamba"]["path"]}, "In a terminal, run: ")
        self.load(rows["granitemoe"]["path"])
        self.assertNotIn("engine", self.get("/structure"))

    def test_hundreds_of_files(self):
        """Listed at once, and no program is started for each."""
        room, archs = self.dir / "many", ["mistral3", "mamba", "rwkv7", "gpt-oss", "qwen3moe", "phi3", "falcon", "olmo2"]
        room.mkdir()
        for i in range(400):
            header(room / f"model {i}.gguf", archs[i % 8])
        E, real, n = Engine(str(self.dir / "many data")), engine_module.Llama, []
        E.set_model_folder(add=str(room))
        with mock.patch.object(engine_module, "Llama", lambda *a, **k: n.append(1) or real(*a, **k)):
            engine_module._unknown.cache_clear()
            t = time.time()
            self.assertTrue(all(m["supported"] for m in E.models()))
            first, t = time.time() - t, time.time()
            self.assertEqual(len(n), 8)
            again = Engine(str(self.dir / "many data"))
            with mock.patch.object(memory, "plan", side_effect=AssertionError("worked out again")):
                self.assertEqual(again.models(), E.models())
        second = time.time() - t
        self.assertLess(first, 10)
        self.assertLess(second, 3)

    def test_a_header_is_what_the_file_says(self):
        for f in sorted(self.room.glob("*.gguf")):
            a, b = GGUFFile.open(str(f)), HeaderOnly([f])
            self.assertEqual({n: (list(t.shape), t.n, t.dtype) for n, t in a.tensors.items()},
                             {n: (list(t.shape), t.n, t.dtype) for n, t in b.tensors.items()})
            self.assertEqual(memory.sizes(a), memory.sizes(b))
            self.assertEqual((a.arch(), a.hp("block_count")), (b.arch(), b.hp("block_count")))


class Opening(Env):
    def test_a_family_of_its_own_that_does_something_else(self):
        """Files of the families written out here that their code would compute wrongly, or not at all, go to the general engine:
        no family's own code gives another answer than llama.cpp without a word."""
        for name in ("gemma3-dense", "qwen35-dense", "granitemoe-dense", "granitemoe-moe", "glm5-next-moe", "qwen4exp-moe"):
            with self.subTest(name):
                self.load(self.model(name))
                E, ids = server.E, [3, 17, 50, 81, 22, 9]
                self.assertEqual(self.get("/structure").get("engine") == "graph", name != "glm5-next-moe")
                got, _ = E.model.forward(ids, E.model.new_state())
                with contextlib.closing(GraphModel(GGUFFile.open(str(E.gf.path)), log=lambda s: None)) as m:
                    want, _ = m.forward(ids, m.new_state())
                self.assertLess(float(((got.float().cpu() - want.float().cpu()) ** 2).mean() / want.float().var()), 1e-4)

    def test_one_after_another(self):
        """Switching, closing and failing leave no program behind, no file open and no memory in use."""
        a, b = self.model("llama-dense"), self.model("mamba-dense")
        self.load(a)
        self.assertEqual(helpers() if sys.platform.startswith("linux") else 1, 1)
        first, step, opened = server.E.model, engine_module.Job.step, self.get("/status")["opened"]

        def slow(job, *args):                                       # (as on a model of real size: still at it when the other one comes)
            until = time.time() + 30
            while not job.stopping and time.time() < until:
                time.sleep(0.01)
            step(job, *args)
        with mock.patch.object(engine_module.Job, "step", slow):
            job = self.post("/labels/run")
            self.load(b)
            self.assertTrue(self.wait(job)["stopped"])
        self.assertEqual(self.get("/structure")["arch"], "mamba")
        self.assertEqual(self.get("/status")["opened"], opened + 1)                          # what the app tells another model by
        self.assertEqual(helpers() if sys.platform.startswith("linux") else 1, 1)
        with self.assertRaises(Exception):
            first.forward([5], first.new_state())
        del first
        lost = self.model("llama-dense", "lost", without=("blk.1.ffn_down.weight",))
        said = self.post("/trace", {"prompt": "Hi", "max_new": 2})["text"]
        self.fails("/load", {"name": "x", "path": str(lost)}, "blk.1.ffn_down.weight")      # found out before the open model has to go
        if sys.platform.startswith("linux"):
            self.assertNotIn("lost.gguf", big.Loading.files(self))                                           # (it can be deleted at once)
        st = self.get("/status")
        self.assertEqual((st["model"], st["path"], st["opened"]), (Path(b).stem, str(b), opened + 1))
        web = self.http.get("/status", headers={"Origin": "https://a.page.example"}).json()              # a page in a browser
        self.assertEqual((web["model"], web["path"]), (Path(b).stem, None))                                  # sees no folders of yours
        self.assertEqual(self.post("/trace", {"prompt": "Hi", "max_new": 2})["text"], said)
        with mock.patch.object(engine_module, "llama_says_no", lambda path: None):          # and where only opening it shows it
            st = self.load(lost, ok=False)
        self.assertIn("blk.1.ffn_down.weight", st["msg"])
        self.assertIn(f"{Path(b).stem} was closed to make room for it", st["msg"])
        self.assertIsNone(st["model"])
        self.assertEqual(helpers(), 0)
        self.fails("/trace", {"prompt": "Hi"})
        held = big.Loading.files(self)
        self.assertFalse(held & {"lost.gguf", "llama-dense.gguf", "mamba-dense.gguf"}, held)
        old.write(self.dir / "gemma3.gguf", "gemma3")
        with mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"}):
            self.load(self.dir / "gemma3.gguf")
        self.assertEqual((helpers(), self.get("/structure")["big"]), (0, False))
        self.load(a)
        self.assertEqual(self.get("/structure")["engine"], "graph")
        self.nothing_left()

    def test_the_helper_is_lost(self):
        """A crash of the helper program costs at most the question it was asked."""
        self.load(self.model("llama-dense"))
        want = self.post("/trace", {"prompt": "Hi", "max_new": 3})["text"]
        server.E.model.model.llama._proc.kill()
        self.http.post("/trace", json={"prompt": "Hi", "max_new": 3})
        self.assertEqual(self.post("/trace", {"prompt": "Hi", "max_new": 3})["text"], want)
        self.nothing_left()

    def test_the_model_a_download_is_checked_with(self):
        """app/scripts/check-engine.py asks this of a finished app."""
        script = HERE.parents[1] / "app" / "scripts" / "check-engine.py"
        if not script.exists():
            self.skipTest("the app isn't here")
        spec = importlib.util.spec_from_file_location("check_engine", script)
        check = importlib.util.module_from_spec(spec)
        sys.modules["check_engine"] = check
        spec.loader.exec_module(check)
        check.write_llama(self.dir / "check.gguf")
        self.load(self.dir / "check.gguf")
        s = self.get("/structure")
        self.assertEqual((s["engine"], s["arch"], len(s["layers"])), ("graph", "llama", 2))
        t = self.post("/trace", {"prompt": check.SAID, "max_new": len(check.WROTE), "raw": True})
        self.assertEqual(t["text"], check.WROTE)
        self.assertEqual(len(self.get(f"/trace/{t['id']}/lens", t=1)["rows"]), 2)

    def test_a_variant_the_old_code_refuses(self):
        """Gemma 3 with another way of telling places apart: its own code can't, so the general engine opens it."""
        path = self.dir / "plain.gguf"
        old.write(path, "gemma3")
        own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})
        own.start()
        self.addCleanup(own.stop)
        self.load(path)
        plain = self.get("/structure")
        self.assertNotIn("engine", plain)
        with mock.patch.object(engine_module.IN_MEMORY["gemma3"], "__init__", side_effect=RuntimeError("Periscope can't run this.")):
            self.load(path)
            s = self.get("/structure")
            self.assertEqual((s["engine"], s["big"], s["family"]), ("graph", True, {**server.E.model.describe()}))
            self.assertTrue(self.post("/trace", {"prompt": "Hi", "max_new": 2})["pieces"])
            for p in no_helper():
                p.start()
                self.addCleanup(p.stop)
            st = self.load(path, ok=False)
            self.assertRegex(st["msg"], r"Periscope can't run this\. .*In a terminal, run: ")
        self.load(path)                                             # and with nothing in the way it is as before
        self.assertEqual({k: v for k, v in self.get("/structure").items() if k not in ("speed",)},
                         {k: v for k, v in plain.items() if k not in ("speed",)})

    def test_a_file_without_a_vocabulary(self):
        path = self.model("llama-dense", words=False)
        self.fails("/load", {"name": "x", "path": path}, "without a vocabulary")
        server.E.close_model()
        with mock.patch.object(Engine, "why_not", staticmethod(lambda *a: None)):          # and if it is opened all the same
            st = self.load(path, ok=False)
            self.assertIn("no vocabulary", st["msg"])
            self.assertNotIn("closed to make room", st["msg"])                              # (none was open)
        self.assertEqual(helpers(), 0)

    def test_two_asked_for_at_once(self):
        """Two clicks at the same moment: one model is opened, and the other request is told so."""
        a, b = self.model("llama-dense"), self.model("mamba-dense")
        E, told, ready, one = server.E, [], threading.Barrier(2), engine_module.Engine._load

        def slow(E, *args):
            time.sleep(0.1)
            one(E, *args)

        def ask(path):
            ready.wait()
            try:
                E.load("x", str(path))
            except RuntimeError as e:
                told.append(str(e))
        with mock.patch.object(engine_module.Engine, "_load", slow):
            both = [threading.Thread(target=ask, args=(p,)) for p in (a, b)]
            [t.start() for t in both], [t.join() for t in both]
        self.assertEqual(told, ["A model is already loading"])
        until = time.time() + 60
        while E.status["state"] == "loading" and time.time() < until:
            time.sleep(0.01)
        self.assertEqual(E.status["state"], "ready", E.status)
        self.load(b)                                                                        # and the next one can be opened
        self.nothing_left()

    def test_damaged_files(self):
        """Files of the right size with the wrong things in them: said, instead of opening a model that answers nonsense."""
        good = self.model("llama-dense")
        self.load(good)
        for holes, says in ((0.6, None), (0.1, "only zeros")):
            path = self.model("llama-dense", f"holes-{holes}")
            f = GGUFFile.open(str(path))
            places = [f.where(n) for n, t in f.tensors.items() if len(t.shape) > 1 and int(t.shape[1]) > 1]
            left = holes * sum(p.n_bytes for p in places)
            with open(path, "r+b") as f:
                for p in sorted(places, key=lambda p: -p.offset):                          # from the end, as a download breaks off
                    if left > 0 and (says is None or p.n_bytes <= left):
                        f.seek(p.offset), f.write(bytes(p.n_bytes))
                        left -= p.n_bytes
            if says is None:
                self.fails("/load", {"name": "x", "path": str(path)}, "only zeros where its weights should be", "Download it again")
                self.assertEqual(self.get("/status")["path"], str(good))
            else:
                self.assertIn(says, self.load(path)["msg"])
        for value, says in ((float("nan"), "no number at all"), (0.0, "every word equally likely")):
            path = self.model("llama-dense", f"broken-{value}")
            at = GGUFFile.open(str(path)).where("output_norm.weight")
            self.assertEqual(int(at.ggml_type), 0)
            with open(path, "r+b") as out:
                out.seek(at.offset), out.write(np.full(at.n_bytes // 4, value, np.float32).tobytes())
            self.load(good)
            msg = self.load(path, ok=False)["msg"]
            self.assertIn(says, msg)
            self.assertRegex(msg, r"Download it again\. \S+ was closed to make room for it: open it again to go on\.$")
        self.nothing_left()

    def test_files_of_the_same_name(self):
        """Two files called the same are two models: what is made of one never lands on the other."""
        one, two = self.dir / "one" / "same.gguf", self.dir / "two" / "same.gguf"
        for d, source in ((one, "llama-dense"), (two, "mamba-dense")):
            d.parent.mkdir()
            Path(self.model(source, f"{d.parent.name}-source")).rename(d)
        self.load(one)
        E = server.E
        self.post("/edits", {"tensor": "blk.0.attn_output.weight", "op": "zero", "x0": 0, "x1": 3, "y0": 0, "y1": 3})
        folder = E.proj_dir()
        self.load(two)
        self.assertNotEqual(E.proj_dir(), folder)
        self.assertEqual((E.project["edits"], self.get("/status")["n_edits"]), ([], 0))
        self.load(one)
        self.assertEqual((E.proj_dir(), len(E.project["edits"])), (folder, 1))
        moved = self.dir / "three" / "same.gguf"                                            # a file that is moved keeps what is its own
        moved.parent.mkdir()
        E.close_model()
        one.rename(moved)
        self.load(moved)
        self.assertEqual((E.proj_dir(), len(E.project["edits"])), (folder, 1))
        self.nothing_left()


# ------------------------------------------------------------------------------------------------ texts
class Words(Env):
    """How a conversation is written, where an answer ends, and what is too long."""

    def test_the_files_own_way_to_chat(self):
        think = CHATML.replace("assistant\n", "assistant\n{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}")
        self.load(self.model("llama-dense", "chat", template=think.replace("<|im_start|>{{ m.role }}", "<|im_start|>[{{ m.role }}]")))
        self.assertEqual(self.get("/structure")["chat"], {"own": True, "problem": None, "thinks": True})
        for how, end in ((False, "<think>\n\n</think>\n\n"), (True, "<think>\n")):
            t = self.post("/trace", {"prompt": "Hi", "system": "Be kind", "think": how, "max_new": 1})
            self.assertEqual("".join(t["pieces"][:t["n_prompt"]]),
                             f"<|im_start|>[system]\nBe kind<|im_end|>\n<|im_start|>[user]\nHi<|im_end|>\n<|im_start|>assistant\n{end}")
        E, turns = server.E, [{"role": "system", "content": "S"}, {"role": "user", "content": "A"}, {"role": "assistant", "content": "B"},
                              {"role": "user", "content": "C"}]
        job = openai_api._Job({"messages": turns}, lambda *a: None)
        self.assertEqual("".join(map(E.tok.piece, job.ids)), "<|im_start|>[system]\nS<|im_end|>\n<|im_start|>[user]\nA<|im_end|>\n<|im_start|>"
                         "[assistant]\nB<|im_end|>\n<|im_start|>[user]\nC<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual((openai_api.end_of_turn("llama", E.tok), job.stop_ids), ("<|im_end|>", E.tok.stop_ids))
        self.assertIn(2, job.stop_ids)

    def test_a_template_that_refuses(self):
        """What it says is what the user reads, and the engine goes on."""
        self.load(self.model("llama-dense", "strict", template="{% if messages | length > 1 %}{{ raise_exception('One question only') }}"
                             "{% endif %}" + CHATML))
        turns = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}, {"role": "user", "content": "C"}]
        r = self.http.post("/v1/chat/completions", json={"messages": turns, "max_tokens": 2})
        self.assertEqual(r.status_code, 400)
        self.assertIn("One question only", r.json()["error"]["message"])
        self.assertTrue(self.post("/trace", {"prompt": "Hi", "max_new": 1})["pieces"])

    def test_texts_it_has_no_words_for(self):
        """This vocabulary has plain characters only: sample texts in other scripts are left out, and a question whose answers
        it can't write counts as not known."""
        self.load(self.model("llama-dense", "plain-words"))
        E = server.E
        self.assertEqual(E.tok.encode("\u043c"), [])
        texts, ids, s0 = E._sample_texts()
        self.assertTrue(all(len(x) > s0 for x in ids) and 0 < len(texts) == len(ids))
        self.assertIn("nothing to read", self.http.post("/trace", json={"prompt": "\u043c", "raw": True}).json()["error"])
        self.job("/labels/run", {})
        asked = [(q, ["\u043c", "\u0434"], 0) for q in ("A", "\u043c", "")]
        with mock.patch.dict(engine_module.PROBES, {"lang": {**engine_module.PROBES["lang"], "items": asked}}):
            self.job("/skills/run", {"mode": "profile"})
            r = self.get("/skills")["results"]["profile"]
            self.assertEqual(r["lang"]["base"], {"acc": 0.0, "margin": 0.0, "n": 3})
            self.assertTrue(math.isfinite(r["code"]["base"]["margin"]))
            self.job("/skills/run", {"mode": "sweep", "skill": "lang"})
        keep = engine_module.CORPUS
        with mock.patch.object(engine_module, "CORPUS", {k: ["\u043c"] if k == "lang" else v for k, v in keep.items()}):
            self.job("/labels/run", {})
            r = self.http.post("/trace", json={"prompt": "Hi", "max_new": 1, "steer": [{"cat": "lang", "layer": 0}]})
            self.assertIn("no direction to steer towards", r.json()["error"])
            self.post("/trace", {"prompt": "Hi", "max_new": 1, "steer": [{"cat": "code", "layer": 0}]})
        with mock.patch.object(engine_module, "CORPUS", {k: ["\u043c"] for k in keep}):
            with self.assertRaisesRegex(RuntimeError, "no words for any of the sample texts"):
                E._sample_texts()

    def test_an_answer_ends_where_the_model_ends_it(self):
        self.load(self.model("llama-dense", "ends"))
        E = server.E
        ids = E.tok.encode(E.tok.chat_prompt("Hi"))
        with E.gpu:
            free = E.write(ids, 6)
        self.assertGreater(len(free), 2)
        with mock.patch.object(E.tok, "stop_ids", {free[2]}):
            said = self.post("/trace", {"prompt": "Hi", "max_new": 6})
            self.assertEqual(said["T"] - said["n_prompt"], free.index(free[2]))
            r = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6})
        self.assertEqual(r["choices"][0]["finish_reason"], "length" if free[2] not in E.tok.special else "stop")

    def test_the_other_kind_of_server(self):
        """The OpenAI routes: whole and word by word, the same as in the app and as in llama.cpp."""
        path = self.model("qwen3-dense", "served", template=CHATML)
        self.load(path)
        ask = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 5}
        r = self.post("/v1/chat/completions", ask)
        E = server.E
        with E.gpu:
            mine = E.write(E.tok.encode(E.tok.chat_prompt("Hello")), 5)
        said = r["choices"][0]["message"]["content"]
        self.assertEqual(said, E.tok.decode(mine).strip())
        self.assertEqual(r["usage"]["completion_tokens"], len(mine))
        lines = [json.loads(x[6:]) for x in self.http.post("/v1/chat/completions", json={**ask, "stream": True}).text.split("\n\n")
                 if x.startswith("data: {")]
        self.assertEqual("".join(x["choices"][0]["delta"].get("content", "") for x in lines), said)
        self.assertEqual([m["id"] for m in self.get("/v1/models")["data"]], [E.model_name])
        if LLAMA:
            with llama_server(path) as theirs:
                got = theirs("/v1/chat/completions", {**ask, "temperature": 0})
            self.assertEqual(got["choices"][0]["message"]["content"].strip(), said)

    CHANNELS = ("{% for m in messages %}{% if m.role == 'assistant' %}{% if m.thinking %}<|start|>assistant<|channel|>analysis<|message|>"
                "{{ m.thinking }}<|end|>{% endif %}<|start|>assistant<|channel|>final<|message|>{{ m.content }}<|return|>{% else %}"
                "<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}")
    THINK = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n"
             "{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking %}"
             "<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}")

    def saying(self, text):
        """The open model writes this, whatever it is asked, and then ends its answer."""
        E = server.E
        ids, at = [*E.tok.encode(text), E.tok.eos], []

        def forward(m, new, state, **_):
            at.append(None)
            said = torch.zeros(m.vocab)
            said[ids[len(at) - 1]] = 1
            return said, None
        return mock.patch.object(GraphModel, "forward", forward)

    def test_what_it_thinks_first_comes_apart_from_the_answer(self):
        """As the model's own template marks it; a thought that isn't finished is no answer."""
        gpt = "<|channel|>analysis<|message|>Hm, so.<|end|><|start|>assistant<|channel|>final<|message|>Yes! 1 < 2."
        for name, template, marks, cases in (
                ("channels", self.CHANNELS, ("<|channel|>analysis<|message|>", "<|end|>", "<|start|>assistant<|channel|>final<|message|>"),
                 ((gpt, False, "Hm, so.", "Yes! 1 < 2."), ("<|channel|>final<|message|>Yes!", False, None, "Yes!"), ("Yes!", False, None, "Yes!"),
                  ("<|channel|>analysis<|message|>Hm", False, "Hm", ""))),
                ("think", self.THINK, ("<think>", "</think>", ""),
                 (("Hm.\n\nSo </b>.\n</think>\n\nYes!", True, "Hm.\n\nSo </b>.", "Yes!"), ("Yes! </think>", False, None, "Yes! </think>"),
                  ("<think>Hm</think>Yes!", False, "Hm", "Yes!"))),
                ("plain", CHATML, None, (("<think>Hm</think>Yes!", False, None, "<think>Hm</think>Yes!"),))):
            self.load(self.model("llama-dense", name, template=template))
            E = server.E
            self.assertEqual(E.tok.chat.thinking, marks)
            for text, think, thought, said in cases:
                with self.subTest(name, text=text):
                    ask = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": think}}
                    with self.saying(text):
                        r = self.post("/v1/chat/completions", ask)["choices"][0]
                    self.assertEqual((r["message"].get("reasoning_content"), r["message"]["content"], r["finish_reason"]), (thought, said, "stop"))
                    with self.saying(text):
                        lines = self.http.post("/v1/chat/completions", json={**ask, "stream": True}).text.split("\n\n")
                    got = [json.loads(x[6:])["choices"][0]["delta"] for x in lines if x.startswith("data: {")]
                    self.assertEqual(["".join(x.get(k, "") for x in got) for k in ("reasoning_content", "content")], [thought or "", said])
                    if not think:
                        self.assertEqual(openai_api.reply_text("llama", E.tok, E.tok.encode(text)), said)

    def test_the_templates_people_have(self):
        """llama.cpp keeps a copy of many models' chat templates: how each marks a thought is found in it."""
        folder = Path(os.environ.get("LLAMA_CPP") or (Path(LLAMA).resolve().parents[2] if LLAMA else "none")) / "models" / "templates"
        if not folder.is_dir():
            self.skipTest("llama.cpp's source isn't here (LLAMA_CPP)")
        from graph_native_test import ENDS, Marks
        for name, want in {"openai-gpt-oss-120b": ("<|channel|>analysis<|message|>", "<|end|>", "<|start|>assistant<|channel|>final<|message|>"),
                           "Qwen-Qwen3-0.6B": ("<think>", "</think>", ""), "mistralai-NemoChonk": ("[THINK]", "[/THINK]", ""),
                           "ByteDance-Seed-OSS": ("<seed:think>", "</seed:think>", ""), "GLM-4.6": ("<think>", "</think>", ""),
                           "deepseek-ai-DeepSeek-R1-Distill-Llama-8B": ("<think>", "</think>", ""),
                           "google-gemma-4-31B-it": ("<|channel>thought", "<channel|>", ""),
                           "CohereForAI-c4ai-command-r7b-12-2024-tool_use": ("<|START_THINKING|>", "<|END_THINKING|>", "<|START_RESPONSE|>"),
                           "meta-llama-Llama-3.1-8B-Instruct": None, "Qwen-Qwen2.5-7B-Instruct": None, "google-gemma-2-2b-it": None}.items():
            text = (folder / f"{name}.jinja").read_text(encoding="utf-8")
            self.assertEqual(llama.Chat("x", Marks(text + "<|channel><channel|>" * ("gemma-4" in name), ENDS), text).thinking, want, name)

    def test_long_texts(self):
        """The limit is said in plain words, before anything is computed; an answer stops at it."""
        self.load(self.model("llama-dense", "short", more={"llama.context_length": 256}))
        s, m = self.get("/structure"), server.E.model
        self.assertEqual((m.n_ctx, s["limits"]["look"]), (256, 256))
        self.assertIn("longest text this model was made for", s["limits"]["text"])
        long, near = "a" * 256, "a" * 250
        self.fails("/trace", {"prompt": long, "raw": True}, "256 tokens long", "Shorten it")
        self.fails("/trace", {"prompt": "", "raw": True}, "empty")
        self.fails("/compare", {"prompt": long}, "tokens long")
        r = self.http.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": long}]})
        self.assertEqual((r.status_code, "Shorten it" in r.json()["error"]["message"]), (400, True))
        with mock.patch.object(server.E.tok, "stop_ids", set()):
            self.assertEqual(self.post("/trace", {"prompt": near, "raw": True, "max_new": 100})["T"], 256)
            r = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "a" * 200}], "max_tokens": 500})
        self.assertEqual((r["choices"][0]["finish_reason"], r["usage"]["total_tokens"]), ("length", 256))
        with mock.patch.object(engine_module, "SENT_ROOM", 1):       # and where the records would be too much to send
            self.assertEqual(server.E.limits()["look"], 256)
            with mock.patch.object(m, "n_ctx", 5000):
                self.assertEqual(server.E.limits()["look"], 256)
                self.assertIn("screens", server.E.limits()["text"])
                self.fails("/trace", {"prompt": "a" * 300, "raw": True}, "can record")


# ------------------------------------------------------------------------------------------- parts that can't be had
class Parts(Env):
    def test_two_ways_in_one_layer(self):
        """Falcon-H1's layers have heads that look back beside heads that keep a memory: each says which it is."""
        self.load(self.model("falcon-h1-dense"))
        for x in self.get("/structure")["layers"]:
            parts = x["mixer"]["parts"]
            self.assertEqual([(p["unit"], p["back"]) for p in parts], [("head", True), ("head", False)])
            self.assertEqual(sum(p["n"] for p in parts), x["mixer"]["n"])
        self.load(self.model("llama-dense"))
        self.assertNotIn("parts", self.get("/structure")["layers"][0]["mixer"])

    def test_rows_that_are_no_words(self):
        """An output matrix can have more rows than the model has words. What a part promotes is one of its words all the same."""
        self.load(self.model("inkling2-moe"))
        E = server.E
        rows = E.model.out_w.full(torch.arange(E.model.out_w.shape[0]))
        self.assertGreater(len(rows), E.model.vocab)
        for found in E._top_tokens(rows.cpu(), 6, 4):
            self.assertTrue(all(E.tok.piece(i) is not None for row in found for i in row))
            self.assertLess(max(map(max, found)), E.model.vocab)

    def test_what_can_not_be_cut_out(self):
        """A module of parts whose weights lie mixed with others' is refused; one of a head works as a frozen head does."""
        self.load(self.model("llama-dense"))
        E, m = server.E, server.E.model
        ids = E.tok.encode(PROMPT)
        with torch.no_grad():
            want = m.forward(ids, m.new_state(), ivs=E.interventions({"L1.H1": "zero", "L0.G2": "zero"}), logits_for="all")[0].float().cpu()
        self.post("/modules", {"name": "two", "components": ["L1.H1", "L0.G2"]})
        r = self.job("/transplant/build", {"module": "two", "target": E.gf.path, "method": "amplify", "k": 0, "out_name": "without"})
        path = E.gf.path
        self.load(r["path"])
        self.assertLess(apart(self.logits(ids), want), 1e-3)
        self.load(path)
        with mock.patch.object(type(server.E.model), "mixer_slices", lambda self, l, i: []):
            j = self.wait(self.post("/transplant/build", {"module": "two", "target": path, "method": "amplify", "k": 0, "out_name": "no"}))
        self.assertIn("can't be cut out", j["error"])
        self.assertIn("no part", self.wait(self.post("/transplant/build", {"module": self.save("far", "L0.H99"), "target": path, "method": "amplify",
                                                                           "k": 0, "out_name": "no"}))["error"])

    def save(self, name, *parts):
        self.post("/modules", {"name": name, "components": list(parts)})
        return name

    def test_labels_of_the_other_engine(self):
        """What was found with other parts than this engine shows is not used."""
        path = self.dir / "both.gguf"
        old.write(path, "gemma3")
        own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})
        own.start()
        self.addCleanup(own.stop)
        self.load(path)
        self.job("/labels/run")                             # (its 64 neurons are no 24 equal clusters: some are left over)
        self.assertTrue(self.get("/structure")["labels"])
        with mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "graph"}):
            self.load(path)                                 # here clusters are neighbours, there neurons that do alike
            self.assertIsNone(self.get("/structure")["labels"])
        self.load(path)
        self.assertTrue(self.get("/structure")["labels"])
        E = server.E
        E.stats["mix_p99"] = E.stats["mix_p99"][:, :1]
        np.savez(E.proj_dir() / "stats.npz", **E.stats)
        self.load(path)
        self.assertIsNone(self.get("/structure")["labels"])
        self.post("/trace", {"prompt": "Hi", "max_new": 1})

    def test_a_project_stays_with_the_engine_it_was_made_with(self):
        """Gemma 3 opens in the general engine. Where somebody froze "group 5 of layer 3" with the code of its own, that would be another
        group here, so there it goes on with that. What Periscope found by itself is made anew."""
        path = self.dir / "mine.gguf"
        old.write(path, "gemma3")
        engine = lambda: self.get("/structure").get("engine")                                                            # noqa: E731
        with mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"}):
            self.load(path)
            self.job("/labels/run")
        self.load(path)
        self.assertEqual((engine(), self.get("/structure")["labels"]), ("graph", None))
        file = server.E.proj_dir() / "project.json"
        for made, want in (({"frozen": {"L3.G2": {"mode": "zero"}}}, None), ({"modules": {"mine": {"components": ["L3.G2"]}}, "engine": "own"}, None),
                           ({"frozen": {"L3.G2": {"mode": "zero"}}, "engine": "graph"}, "graph"),
                           ({"frozen": {"L3.H1": {"mode": "zero"}, "layer:2": {}}, "symbols": {"talks": "L1.H0"}}, "graph")):
            file.write_text(json.dumps(made))                                    # (the first is from before the engine was written down)
            said = self.load(path)["msg"]
            self.assertEqual((engine(), "older engine" in said), (want, want is None), made)
            self.post("/trace", {"prompt": "Hi", "max_new": 1})
        with mock.patch.object(engine_module.GraphModel, "__init__", side_effect=RuntimeError("llama.cpp can't open it.")):
            self.load(path)                                                       # and where the general one can't
        self.assertIsNone(engine())

    def test_very_many_parts(self):
        self.load(self.model("gpt-oss-moe"))
        self.job("/labels/run")
        with mock.patch.object(engine_module, "MANY_PARTS", 3):
            labels = self.get("/structure")["labels"]
        self.assertTrue(labels["short"])
        cid = next(c for c, v in server.E.labels["components"].items() if v["examples"])
        self.assertNotIn("examples", labels["components"][cid])
        self.assertEqual(self.get(f"/labels/{cid}"), server.E.labels["components"][cid])
        self.get("/labels/L99.H0", 400)


if __name__ == "__main__":
    unittest.main()
