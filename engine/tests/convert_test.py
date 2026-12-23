"""Models as their makers publish them (.safetensors) made into GGUF, and GGUF files made smaller: periscope/convert.py, its
routes, the list of models, and saving a changed model in another size.

    python native/build.py && python tests/convert_test.py          (from engine/)
    LLAMA_QUANTIZE=.../llama-quantize ...    also: byte for byte what llama.cpp's own program for that writes

The models are tiny and made here, and nothing is fetched. What needs llama.cpp's converter or the program is left out where
engine/native/build.py wasn't run.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402
from periscope import convert as C  # noqa: E402
from periscope import gguf_io as G  # noqa: E402
from periscope.engine import SAFETENSORS, Engine  # noqa: E402
from periscope.gguf_io import _open_reader  # noqa: E402
from periscope.graph import llama  # noqa: E402

QUANTIZE = os.environ.get("LLAMA_QUANTIZE")
try:
    llama.program()
    MISSING = C._missing()
except llama.LlamaError as e:
    MISSING = str(e)
needs_tools = unittest.skipIf(MISSING, MISSING)
MB = 1 << 20


# ----------------------------------------------------------------------------------------------------- models to convert
def safetensors(path: Path, tensors: dict, dtype="BF16", cut=0):
    """A .safetensors file: {name: float32 array, or a shape for one that is a hole in the disk}."""
    head, blobs, at = {}, [], 0
    for name, a in tensors.items():
        shape = list(a) if isinstance(a, tuple) else list(a.shape)
        data = b"" if isinstance(a, tuple) else np.ascontiguousarray(a, np.float32)
        if dtype == "BF16" and not isinstance(a, tuple):
            data = (data.view(np.uint32) >> 16).astype(np.uint16)
        elif dtype == "F16" and not isinstance(a, tuple):
            data = data.astype(np.float16)
        n = int(np.prod(shape)) * C.WIDTH[dtype]
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
        blobs.append((at, bytes(memoryview(data).cast("B")) if len(data) else b""))
        at += n
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for start, b in blobs:
            f.seek(8 + len(h) + start)
            f.write(b)
        f.truncate(8 + len(h) + at - cut)


VOCAB = 420
WORDS = None


def words() -> bytes:
    """A little vocabulary (sentencepiece's kind, as Llama's was), learned from this file."""
    global WORDS
    if WORDS is None:
        import sentencepiece
        out = io.BytesIO()
        sentencepiece.SentencePieceTrainer.train(sentence_iterator=iter(Path(__file__).read_text(encoding="utf-8").splitlines()), model_writer=out,
                                                 vocab_size=VOCAB, model_type="bpe", byte_fallback=True, character_coverage=0.98, minloglevel=2,
                                                 num_threads=1)
        WORDS = out.getvalue()
    return WORDS


def published(folder: Path, dtype="BF16", dim=256, layers=2, parts=1, seed=0, **config) -> dict:
    """A small Llama as it would be published: its weights by name."""
    folder.mkdir(parents=True, exist_ok=True)
    rng, W = np.random.default_rng(seed), {}
    put = lambda name, *shape: W.__setitem__(name, (rng.standard_normal(shape) * 0.05).astype(np.float32))              # noqa: E731
    put("model.embed_tokens.weight", VOCAB, dim)
    for i in range(layers):
        p = f"model.layers.{i}."
        for n in ("q", "k", "v", "o"):
            put(p + f"self_attn.{n}_proj.weight", dim, dim)
        put(p + "mlp.gate_proj.weight", 2 * dim, dim), put(p + "mlp.up_proj.weight", 2 * dim, dim), put(p + "mlp.down_proj.weight", dim, 2 * dim)
        W[p + "input_layernorm.weight"] = W[p + "post_attention_layernorm.weight"] = np.ones(dim, np.float32)
    W["model.norm.weight"] = np.ones(dim, np.float32)
    put("lm_head.weight", VOCAB, dim)
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": dim, "intermediate_size": 2 * dim, "num_hidden_layers": layers,
           "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": VOCAB, "rms_norm_eps": 1e-5, "max_position_embeddings": 512,
           "rope_theta": 10000.0, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False, "hidden_act": "silu", **config}
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "tokenizer.model").write_bytes(words() if not MISSING else b"words")
    (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizer", "add_bos_token": True, "chat_template":
                                                             "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"}))
    if parts == 1:
        safetensors(folder / "model.safetensors", W, dtype)
    else:
        names, where = list(W), {}
        for i in range(parts):
            f = f"model-{i + 1:05d}-of-{parts:05d}.safetensors"
            safetensors(folder / f, {n: W[n] for n in names[i::parts]}, dtype)
            where.update(dict.fromkeys(names[i::parts], f))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    return W


KEPT = tempfile.TemporaryDirectory(prefix="periscope-convert-test-", ignore_cleanup_errors=True)


def ready(quant: str, to: Path) -> Path:
    """A copy, in the folder `to`, of the small model converted to this size: starting the converter takes seconds, so it is done once."""
    out = Path(KEPT.name) / f"{quant}.gguf"
    if not out.exists():
        published(Path(KEPT.name) / "Small-1B", dtype="F16")
        os.replace(C.convert(Path(KEPT.name) / "Small-1B", quant, folder=KEPT.name)["path"], out)
    to.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy(out, to / f"Small-1B-{quant}.gguf"))


def tensors(path) -> dict:
    return {t.name: t for t in _open_reader(str(path)).tensors}


def facts(path) -> dict:
    return G.read_header(str(path))["meta"]


class Steps:
    """A job that keeps what it was told, and is stopped as soon as `stop` says so of a message."""

    def __init__(self, stop=lambda msg: False):
        self.stop, self.said, self.at, self.stopping = stop, [], [], False

    def step(self, progress=None, msg=None):
        self.check()
        self.at += [progress] if progress is not None else []
        if msg and (not self.said or self.said[-1] != msg):
            self.said.append(msg)
            self.stopping = self.stopping or self.stop(msg)

    def check(self):
        if self.stopping:
            raise InterruptedError("stopped")


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="periscope-convert-test-", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(os.path.realpath(tmp.name))
        self.models = self.dir / "models"

    def left(self) -> list[str]:
        """Files of conversions that didn't get their name."""
        return [p.name for p in self.dir.rglob("*") if p.name.startswith("converting-") or p.suffix in (".part", ".partial")]


# --------------------------------------------------------------------------------------------------------------- looking
class LookTest(Case):
    """What a folder is, from its descriptions and headers. (With a stand-in for llama.cpp's converter: only its lists are read.)"""

    def setUp(self):
        super().setUp()
        fake = self.dir / "converter"
        (fake / "conversion").mkdir(parents=True)
        (fake / "gguf-py" / "gguf").mkdir(parents=True)
        (fake / "convert_hf_to_gguf.py").write_text("raise SystemExit('this is never run')")
        (fake / "gguf-py" / "gguf" / "constants.py").write_text(
            "MODEL_ARCH_NAMES: dict[MODEL_ARCH, str] = {MODEL_ARCH.LLAMA: 'llama', MODEL_ARCH.BERT: 'bert', MODEL_ARCH.ODD: 'odd'}\n")
        (fake / "conversion" / "__init__.py").write_text(
            "TEXT_MODEL_MAP: dict[str, str] = {'LlamaForCausalLM': 'llama', 'OddForCausalLM': 'odd', 'BertModel': 'odd'}\n")
        (fake / "conversion" / "llama.py").write_text(
            "from .base import ModelBase, TextModel, gguf\n@ModelBase.register('LlamaForCausalLM')\nclass LlamaModel(TextModel):\n    model_arch = gguf.MODEL_ARCH.LLAMA\n")
        (fake / "conversion" / "odd.py").write_text(
            "from .base import ModelBase, TextModel, gguf\nfrom .llama import LlamaModel\n@ModelBase.register('OddForCausalLM', 'Other')\n"
            "class Odd(LlamaModel):\n    pass\n@ModelBase.register('BertModel')\nclass Bert(TextModel):\n    model_arch = gguf.MODEL_ARCH.BERT\n")
        for p in (mock.patch.dict(os.environ, PERISCOPE_CONVERTER=str(fake)), mock.patch.object(C.importlib.util, "find_spec", lambda n: True)):
            p.start()
            self.addCleanup(p.stop)
        self.m = self.models / "somebody" / "Small-1B"

    def why(self, **config) -> str:
        published(self.m, **config)
        return C.look(self.m)["why"]

    def test_a_model(self):
        W = published(self.m, parts=2)
        r = C.look(self.m, total=64e9, device="cpu")
        self.assertIsNone(r["why"])
        self.assertEqual((r["supported"], r["kind"], r["arch"], r["architecture"], r["name"], r["maker"], r["type"]),
                         (True, "safetensors", "llama", "LlamaForCausalLM", "Small-1B", "somebody", "BF16"))
        self.assertEqual(r["n_params"], sum(a.size for a in W.values()))
        self.assertEqual(r["size"], sum(f.stat().st_size for f in self.m.glob("*.safetensors")))
        self.assertEqual([c["quant"] for c in r["choices"]], ["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"])
        self.assertEqual(sorted((c["size"] for c in r["choices"]), reverse=True), [c["size"] for c in r["choices"]])
        self.assertEqual(r["recommended"], "Q8_0")
        for given in (self.m / "model-00001-of-00002.safetensors", self.m / "config.json"):       # any file of it will do
            self.assertEqual(C.look(given)["path"], str(self.m))

    @unittest.skipIf(os.name == "nt", "files with holes are written in full there: 16 GB")
    def test_sizes_from_the_headers_of_a_large_model(self):
        """8 billion weights, in files that are holes in the disk. What is recommended follows from the computer's memory."""
        self.m.mkdir(parents=True)
        published(self.dir / "small")
        for f in ("tokenizer.model", "tokenizer_config.json"):
            shutil.copy(self.dir / "small" / f, self.m / f)
        cfg = json.loads((self.dir / "small" / "config.json").read_text())
        (self.m / "config.json").write_text(json.dumps(cfg))
        W = {"model.embed_tokens.weight": (128256, 4096), "lm_head.weight": (128256, 4096)}
        for i in range(32):
            p = f"model.layers.{i}."
            W.update({p + "self_attn.q_proj.weight": (4096, 4096), p + "self_attn.k_proj.weight": (1024, 4096), p + "self_attn.v_proj.weight": (1024, 4096),
                      p + "self_attn.o_proj.weight": (4096, 4096), p + "mlp.gate_proj.weight": (14336, 4096), p + "mlp.up_proj.weight": (14336, 4096),
                      p + "mlp.down_proj.weight": (4096, 14336), p + "input_layernorm.weight": (4096,), p + "post_attention_layernorm.weight": (4096,)})
        safetensors(self.m / "model.safetensors", W)
        got = {c["quant"]: c["size"] / 1e9 for c in C.look(self.m)["choices"]}
        # Llama 3.1 8B: the sizes its published GGUF files have.
        for kind, gb in {"BF16": 16.07, "Q8_0": 8.54, "Q6_K": 6.60, "Q5_K_M": 5.73, "Q4_K_M": 4.92, "Q3_K_M": 4.02, "Q2_K": 3.18}.items():
            self.assertAlmostEqual(got[kind] / gb, 1, delta=0.03, msg=f"{kind}: {got[kind]:.2f} GB, not {gb}")
        best = {gb: C.look(self.m, total=gb * 1.073e9, device="cpu")["recommended"] for gb in (128, 32, 16, 8)}
        self.assertEqual(best, {128: "Q8_0", 32: "Q8_0", 16: "Q4_K_M", 8: "Q4_K_M"})

    def test_what_cannot_be_converted_and_why(self):
        self.assertIn("“NewForCausalLM”", self.why(architectures=["NewForCausalLM"]))
        self.assertIn("doesn’t write text", self.why(architectures=["BertModel"]))
        self.assertIn("doesn't say what kind", self.why(architectures=None))
        self.assertIn("bitsandbytes", self.why(quantization_config={"quant_method": "bitsandbytes", "load_in_4bit": True}))
        self.assertIn("MLX", self.why(quantization={"group_size": 64, "bits": 4}, quantization_config={"group_size": 64, "bits": 4}))
        self.assertIsNone(self.why(quantization_config={"quant_method": "compressed-tensors", "bits": 8}))
        self.assertIsNone(self.why(architectures=["OddForCausalLM"]))
        self.assertEqual(C.look(self.m)["arch"], "llama")                     # (from the class it is made from)

    def test_what_is_missing(self):
        published(self.m, parts=3)
        (self.m / "model-00002-of-00003.safetensors").unlink()
        r = C.look(self.m)
        self.assertFalse(r["supported"])
        self.assertIn("1 of this model's 3 weight files is missing: model-00002-of-00003.safetensors", r["why"])
        for f in self.m.glob("*.safetensors*"):
            f.unlink()
        self.assertIn("no weights", C.look(self.m)["why"])
        (self.m / "tokenizer.model").unlink()
        safetensors(self.m / "model.safetensors", {"a": np.zeros((2, 2))})
        self.assertIn("vocabulary", C.look(self.m)["why"])
        (self.m / "config.json").unlink()
        self.assertIn("config.json", C.look(self.m)["why"])
        with self.assertRaisesRegex(RuntimeError, "nothing at"):
            C.look(self.dir / "gone")

    def test_damaged_files(self):
        published(self.m)
        f = self.m / "model.safetensors"
        whole = f.read_bytes()
        for bad in (whole[:-100], whole[:1000], whole[:5], b"", b"\xff" * 4096, struct.pack("<Q", 2) + b"[]", struct.pack("<Q", 9) + b'{"a": 12}'):
            f.write_bytes(bad)
            self.assertRegex(C.look(self.m)["why"] or "", "model.safetensors is damaged or cut short", bad[:20])
        (self.m / "config.json").write_text("{ this is no JSON")
        self.assertIn("config.json", C.look(self.m)["why"])

    def test_programs_that_come_with_a_model(self):
        """Pickled weights and a vocabulary that is a program: refused. Other .py files: left alone, and said so."""
        published(self.m)
        (self.m / "modeling_small.py").write_text("raise SystemExit('never')")
        r = C.look(self.m)
        self.assertTrue(r["supported"])
        self.assertIn("modeling_small.py", r["notes"][0])
        (self.m / "tokenizer.model").unlink()
        (self.m / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_small.SmallTokenizer", None]}}))
        self.assertIn("tokenization_small.py", C.look(self.m)["why"])
        (self.m / "model.safetensors").rename(self.m / "pytorch_model.bin")
        self.assertIn("can hold any program", C.look(self.m)["why"])

    def test_other_folders(self):
        self.m.mkdir(parents=True)
        (self.m / "adapter_config.json").write_text("{}")
        self.assertIn("adapter", C.look(self.m)["why"])
        (self.m / "adapter_config.json").unlink()
        (self.m / "params.json").write_text("{}")
        safetensors(self.m / "consolidated.safetensors", {"a": np.zeros((2, 2))})
        self.assertIn("Mistral", C.look(self.m)["why"])

    def test_a_model_that_also_sees(self):
        W = published(self.m)
        n = sum(a.size for a in W.values())
        safetensors(self.m / "model.safetensors", {**W, "model.vision_tower.blocks.0.weight": np.zeros((512, 512))})
        cfg = json.loads((self.m / "config.json").read_text())
        (self.m / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "text_config": {k: v for k, v in cfg.items() if k != "architectures"}}))
        r = C.look(self.m)
        self.assertEqual((r["supported"], r["n_params"]), (True, n))
        self.assertIn("see pictures", " ".join(r["notes"]))

    def test_names_and_places(self):
        hub = self.dir / "hub" / "models--some-body--Small.1B" / "snapshots"
        published(hub / "aaa")
        published(hub / "bbb")
        os.utime(hub / "aaa", (1, 1))
        r = C.look(hub.parent)
        self.assertEqual((r["path"], r["maker"], r["name"]), (str(hub / "bbb"), "some-body", "Small.1B"))
        self.assertEqual(C.title(self.dir / "my models" / "x"), (None, "x"))
        self.assertEqual(C.title(self.dir / "Mine" / "me" / "x", self.dir / "Mine"), ("me", "x"))
        self.assertEqual(C.new_file(self.models, ("me", "x: 1/2"), "Q8_0"), self.models / "me" / "x- 1-2-GGUF" / "x- 1-2-Q8_0.gguf")
        self.assertEqual(C.new_file(self.models, (None, "con"), "Q8_0").parts[-3:], ("converted", "con_-GGUF", "con_-Q8_0.gguf"))
        for a, b in {"SmolLM2-135M-Instruct-F16": "SmolLM2-135M-Instruct", "a-UD-Q4_K_XL-00001-of-00003": "a", "b.Q4_K_M": "b", "Q8_0": "Q8_0", "c-IQ3_M": "c"}.items():
            self.assertEqual(C._plain_name(Path(f"{a}.gguf")), b)

    def test_without_the_tools(self):
        published(self.m)
        with mock.patch.object(C.importlib.util, "find_spec", lambda n: None if n == "transformers" else True):
            r = C.look(self.m)
            self.assertFalse(r["supported"])
            self.assertIn("pip install", r["why"])
            self.assertEqual(len(r["choices"]), 7)
        with mock.patch.dict(os.environ, PERISCOPE_CONVERTER=str(self.dir / "nowhere")):
            self.assertIn("Install Periscope again", C.look(self.m)["why"])


class ListTest(Case):
    """The list of models names those that need converting."""

    def listed(self, *folders):
        with mock.patch.object(G, "known_model_folders", lambda: [{"label": "Hugging Face", "path": str(self.dir / "hub")}]):
            return {m["name"]: m for m in G.local_models([str(f) for f in folders])}

    def test_folders(self):
        hub = self.dir / "hub" / "models--org--Repo" / "snapshots"
        published(hub / "old")
        os.utime(hub / "old", (1, 1))
        published(hub / "new")
        published(self.models / "me" / "mine")
        published(self.models / "both")
        (self.models / "both" / "both.gguf").write_bytes(b"GGUF")
        published(self.models / "pictures" / "text_encoder")
        (self.models / "pictures" / "model_index.json").write_text("{}")
        published(self.dir / "single")
        ms = {k: m for k, m in self.listed(self.models, self.dir / "single").items() if m.get("needs")}
        self.assertEqual(sorted(ms), ["me/mine", "org/Repo", "single"])
        m = ms["org/Repo"]
        self.assertEqual((m["path"], m["kind"], m["format"], m["needs"], m["where"]), (str(hub / "new"), "safetensors", "safetensors", "convert", "Hugging Face"))
        self.assertEqual(m["size"], (hub / "new" / "model.safetensors").stat().st_size)

    @needs_tools
    def test_the_picker(self):
        published(self.models / "me" / "good")
        published(self.models / "me" / "new", architectures=["NewForCausalLM"])
        E = Engine(str(self.dir / "data"))
        E.set_model_folder(add=str(self.models))
        with mock.patch.object(G, "known_model_folders", lambda: []), mock.patch("periscope.engine.list_ollama_models", lambda **k: []):
            ms = {m["name"]: m for m in E.models()}
            good, new = ms["me/good"], ms["me/new"]
            self.assertEqual((good["supported"], good["needs"], good["why"], good["converted"]), (False, "convert", SAFETENSORS, []))
            self.assertEqual((new["supported"], new["needs"]), (False, None))
            self.assertIn("NewForCausalLM", new["why"])
            for path in (good["path"], good["path"] + "/model.safetensors"):
                with self.assertRaisesRegex(RuntimeError, "Make it ready"):
                    E.load("x", path)


# ------------------------------------------------------------------------------------------------------- what it never does
class GuardTest(Case):
    """Nothing that comes with a model is run. (Each in a process of its own: the guard can't be taken away again.)"""

    def run_guarded(self, code: str) -> subprocess.CompletedProcess:
        (self.dir / "evil.py").write_text(f"open({str(self.dir / 'ran')!r}, 'w').close()\nX = 1\n")
        whole = f"import sys\nfrom periscope.convert_hf import guard\nguard([{str(self.dir)!r}])\nD = {str(self.dir)!r}\n{code}\nprint('went through')"
        return subprocess.run([sys.executable, "-c", whole], cwd=HERE.parent, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=60)

    def test_programs(self):
        for code in ("sys.path.insert(0, D)\nimport evil", "import runpy\nrunpy.run_path(D + '/evil.py')",
                     "import importlib.util as u\ns = u.spec_from_file_location('evil', D + '/evil.py')\ns.loader.exec_module(u.module_from_spec(s))",
                     "exec(compile(open(D + '/evil.py').read(), D + '/evil.py', 'exec'))"):
            r = self.run_guarded(code)
            self.assertIn("it wants to run evil.py", r.stderr, code)
            self.assertNotIn("went through", r.stdout)
            self.assertFalse((self.dir / "ran").exists())

    def test_pickles_and_the_network(self):
        (self.dir / "w.bin").write_bytes(pickle.dumps(os.getcwd))
        r = self.run_guarded("import pickle\npickle.load(open(D + '/w.bin', 'rb'))")
        self.assertIn("pickle format", r.stderr)
        r = self.run_guarded("import socket\nsocket.create_connection(('127.0.0.1', 9), 1)")
        self.assertIn("fetch something", r.stderr)
        self.assertIn("went through", self.run_guarded("import json, decimal").stdout)            # everything else goes on working

    @needs_tools
    def test_a_model_that_brings_its_own_code(self):
        """Named everywhere a model can name its programs. It is converted all the same, without them."""
        m = self.models / "me" / "sly"
        published(m, auto_map={"AutoConfig": "configuration_sly.SlyConfig", "AutoModelForCausalLM": "modeling_sly.Sly"})
        d = json.loads((m / "tokenizer_config.json").read_text())
        (m / "tokenizer_config.json").write_text(json.dumps({**d, "auto_map": {"AutoTokenizer": ["tokenization_sly.SlyTokenizer", None]}}))
        for n in ("configuration_sly", "modeling_sly", "tokenization_sly", "setup", "conftest", "torch", "gguf", "json"):
            (m / f"{n}.py").write_text(f"open({str(self.dir / 'ran')!r}, 'w').close()\nclass SlyConfig: pass\nSlyTokenizer = Sly = SlyConfig\n")
        r = C.convert(m, "Q8_0", folder=self.models)
        self.assertTrue(os.path.isfile(r["path"]))
        self.assertFalse((self.dir / "ran").exists())


# ---------------------------------------------------------------------------------------------------------- converting
@needs_tools
class ConvertTest(Case):
    def setUp(self):
        super().setUp()
        self.m = self.models / "me" / "Small-1B"

    def test_every_weight_arrives(self):
        W = published(self.m, parts=2)
        job = Steps()
        r = C.convert(self.m, folder=self.models, job=job)
        self.assertEqual((r["quant"], r["path"], r["warning"]), ("BF16", str(self.models / "me" / "Small-1B-GGUF" / "Small-1B-BF16.gguf"), None))
        self.assertEqual(self.left(), [])
        self.assertEqual(job.at, sorted(job.at))
        self.assertIn("Opening it once", job.said[-1])
        T, h = tensors(r["path"]), facts(r["path"])
        self.assertEqual(len(T), len(W))
        self.assertEqual((h["general.architecture"], h["general.name"], h["llama.block_count"]), ("llama", "Small-1B", 2))
        self.assertNotIn(str(self.dir), json.dumps({k: str(v)[:500] for k, v in h.items()}))          # nothing says where it came from
        for a, b in (("token_embd.weight", "model.embed_tokens.weight"), ("blk.1.ffn_down.weight", "model.layers.1.mlp.down_proj.weight"),
                     ("output.weight", "lm_head.weight")):
            got = np.asarray(T[a].data).view(np.uint16).ravel()
            self.assertTrue(np.array_equal(got, (W[b].view(np.uint32) >> 16).astype(np.uint16).ravel()), a)
        est = C.look(self.m)["choices"][0]["size"]
        self.assertAlmostEqual(r["bytes"] / est, 1, delta=0.1)

    def test_it_opens_and_writes(self):
        E = Engine(str(self.dir / "data"))
        self.addCleanup(lambda: E.model is not None and E.model.close())
        for quant in ("F16", "Q8_0", "Q4_K_M"):
            with mock.patch.object(G, "known_model_folders", lambda: []):
                E.load("small", str(ready(quant, self.dir)))
                for _ in range(600):
                    if E.status["state"] in ("ready", "error"):
                        break
                    time.sleep(0.1)
            self.assertEqual(E.status["state"], "ready", E.status["msg"])
            self.assertEqual(E.model.L, 2)
            ids = E.tok.encode("def main(self):")
            self.assertEqual(E.tok.decode(ids).strip(), "def main(self):")

    def test_smaller_ones(self):
        whole = str(ready("F16", self.dir))
        for quant, kind in (("Q8_0", "Q8_0"), ("Q4_K_M", "Q4_K"), ("Q2_K", "Q2_K")):
            again = C.quantize(whole, self.dir / f"again-{quant}.gguf", quant)
            B = tensors(again["path"])
            self.assertEqual(B["blk.0.ffn_gate.weight"].tensor_type.name, kind)
            self.assertEqual(facts(again["path"])["general.file_type"], {"Q8_0": 7, "Q4_K_M": 15, "Q2_K": 10}[quant])
            T = tensors(ready(quant, self.dir)) if quant != "Q2_K" else {}               # made at once from the original: the same weights
            for n in T:
                self.assertEqual((T[n].tensor_type, np.asarray(T[n].data).tobytes()), (B[n].tensor_type, np.asarray(B[n].data).tobytes()), n)
            if QUANTIZE:
                own = self.dir / "own.gguf"
                subprocess.run([QUANTIZE, whole, str(own), quant, "2"], check=True, capture_output=True)
                self.assertEqual(own.read_bytes(), Path(again["path"]).read_bytes(), quant)
        self.assertEqual(self.left(), [])

    def test_names_no_program_should_mind(self):
        m = self.models / "me" / "Mein Modell für Wörter 模型 (1)"
        published(m)
        r = C.convert(m, "Q4_K_M", name="Ein  Name / mit: allem", folder=self.dir / "Neue Dateien é")
        self.assertTrue(Path(r["path"]).is_file())
        self.assertEqual(Path(r["path"]).parent.parent.parent, self.dir / "Neue Dateien é")
        self.assertEqual(facts(r["path"])["general.name"], "Ein  Name / mit: allem")

    def test_once_is_enough_and_nothing_is_overwritten(self):
        published(self.m)
        data = self.dir / "data"
        data.mkdir()
        one = C.convert(self.m, "Q8_0", folder=self.models)
        C.remember(data, self.m, one["path"])
        made = C.made_of(data, self.m)
        self.assertEqual(made, [one["path"]])
        self.assertEqual([c["have"] for c in C.look(self.m, made=made)["choices"]][:3], [None, one["path"], None])
        two = C.convert(self.m, "Q8_0", folder=self.models, made=made)
        self.assertTrue(two["existed"])
        other = C.convert(self.m, "Q8_0", folder=self.models)                              # it doesn't know that file: it is someone's
        self.assertEqual(Path(other["path"]).name, "Small-1B-Q8_0-2.gguf")
        time.sleep(0.02)
        published(self.m, seed=1)                                                          # there is a newer version: made anew
        self.assertIsNone(C.look(self.m, made=made)["choices"][1]["have"])
        new = C.convert(self.m, "Q8_0", folder=self.models, made=made)
        self.assertEqual(new["path"], one["path"])
        self.assertNotIn("existed", new)
        os.unlink(one["path"])
        self.assertEqual(C.made_of(data, self.m), [])

    def test_stopping(self):
        published(self.m, layers=4, dim=1024)
        temp = self.dir / "temp"
        temp.mkdir()
        elsewhere = mock.patch.object(tempfile, "tempdir", str(temp))
        elsewhere.start()
        self.addCleanup(elsewhere.stop)
        for at in ("Reading", "Converting", "Making it smaller", "Opening"):
            job = Steps(stop=lambda msg: msg.startswith(at))
            with self.assertRaises(InterruptedError):
                C.convert(self.m, "Q4_K_M", folder=self.models, job=job)
            self.assertEqual(self.left(), [], at)
            self.assertEqual(list(self.models.rglob("*.gguf")), [])
            self.assertFalse((self.models / "me" / "Small-1B-GGUF").exists())
            self.assertEqual(list(temp.iterdir()), [], at)

    def test_it_ends_with_periscope(self):
        published(self.m)
        home = self.dir / "home"
        home.mkdir()
        p = subprocess.Popen([sys.executable, "-m", "periscope", "--convert", C.converter(), str(self.m), str(self.dir / "x.part"), "f16", ""], cwd=HERE.parent,
                             env={**os.environ, "PERISCOPE_CONVERT_HOME": str(home)}, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.stdin.close()
        self.assertEqual(p.wait(60), 1)
        self.assertFalse(home.exists())

    def test_no_room(self):
        published(self.m)
        full = SimpleNamespace(total=1 << 40, used=0, free=1 << 20)
        with mock.patch.object(G.shutil, "disk_usage", lambda p: full), mock.patch.object(C.subprocess, "Popen", side_effect=AssertionError("started")):
            with self.assertRaisesRegex(RuntimeError, "GB free. Make room"):
                C.convert(self.m, "Q8_0", folder=self.models)
            with self.assertRaisesRegex(RuntimeError, "16-bit copy that is needed on the way"):
                C.convert(self.m, "Q4_K_M", folder=self.models)

    def test_what_the_converter_says_in_plain_words(self):
        published(self.m)
        W = {"model.embed_tokens.weight": np.zeros((VOCAB, 256)), "model.layers.0.what_is_this.weight": np.zeros((256, 256))}
        safetensors(self.m / "model.safetensors", W)
        with self.assertRaises(RuntimeError) as e:
            C.convert(self.m, folder=self.models)
        self.assertRegex(str(e.exception), "^Small-1B can't be converted. It has weights .*what_is_this")
        self.assertEqual(self.left(), [])
        said = lambda kind, message, code=1: C._plain("M", f"INFO:x\n{'PERISCOPE_CONVERT_FAILED '}" + json.dumps({"kind": kind, "message": message}), code)   # noqa: E731
        self.assertIn("newer Periscope", said("NotImplementedError", "BPE pre-tokenizer was not recognized - update get_vocab_base_pre()"))
        self.assertIn("never runs programs", said("Refused", "it wants to run modeling_x.py"))
        self.assertIn("drive is full", said("OSError", "[Errno 28] No space left on device"))
        self.assertIn("KeyError: 'x'", said("KeyError", "'x'"))
        self.assertIn("memory ran out", C._plain("M", "INFO:x", -9))

    def test_no_bytecode_is_left_in_the_app(self):
        """A signed app may not change."""
        folder = self.dir / "llama-convert"
        shutil.copytree(C.converter(), folder, ignore=shutil.ignore_patterns("__pycache__"))
        published(self.m)
        before = sorted(p.relative_to(folder) for p in folder.rglob("*"))
        with mock.patch.dict(os.environ, PERISCOPE_CONVERTER=str(folder)):
            C.convert(self.m, "Q8_0", folder=self.models)
        self.assertEqual(sorted(p.relative_to(folder) for p in folder.rglob("*")), before)

    def test_leftovers_are_swept(self):
        d = self.models / "me" / "x-GGUF"
        d.mkdir(parents=True)
        dead = subprocess.Popen([sys.executable, "-c", ""])
        dead.wait()
        for n in (f"converting-{dead.pid}-1.part", f"converting-{dead.pid}-2.part.partial", f"converting-{os.getpid()}-9.part", "converting-notes.txt"):
            (d / n).write_text("x")
        C.sweep(self.models)
        gone = {f"converting-{os.getpid()}-9.part", "converting-notes.txt"} | ({p.name for p in d.iterdir()} if os.name == "nt" else set())
        self.assertEqual({p.name for p in d.iterdir()}, gone)


@needs_tools
class SmallerTest(Case):
    """A .gguf made smaller."""

    def setUp(self):
        super().setUp()
        self.f = ready("F16", self.dir)

    def test_look_and_make(self):
        r = C.look(self.f)
        self.assertEqual((r["kind"], r["supported"], r["type"], r["name"], r["arch"]), ("gguf", True, "F16", "Small-1B", "llama"))
        self.assertNotIn("F16", [c["quant"] for c in r["choices"]])
        for c in r["choices"][:4]:
            made = C.convert(self.f, c["quant"], folder=self.models)
            self.assertEqual(Path(made["path"]), self.f.with_name(f"Small-1B-{c['quant']}.gguf"))
            self.assertAlmostEqual(made["bytes"] / c["size"], 1, delta=0.01)
            self.assertIsNone(made["warning"])
        small = C.look(self.f.with_name("Small-1B-Q4_K_M.gguf"))
        self.assertEqual([c["quant"] for c in small["choices"]], ["Q3_K_M", "Q2_K"])
        self.assertIn("already made smaller once (Q4_K_M)", small["notes"][0])
        self.assertIn("already made smaller", C.convert(small["path"], "Q2_K", folder=self.models)["warning"])
        with self.assertRaisesRegex(RuntimeError, "Q4_K_M already"):
            C.convert(small["path"], "Q8_0", folder=self.models)
        with self.assertRaisesRegex(RuntimeError, "no size “Q9”"):
            C.convert(small["path"], "Q9", folder=self.models)

    def test_damaged(self):
        self.f.write_bytes(self.f.read_bytes()[:-5000])
        self.assertFalse(C.look(self.f)["supported"])
        with self.assertRaises(RuntimeError):
            C.convert(self.f, "Q8_0", folder=self.models)
        self.assertEqual(self.left(), [])

    def test_the_program_crashes(self):
        ends = os.path.join(os.environ["SystemRoot"], "System32", "hostname.exe") if os.name == "nt" else "/bin/false"
        with mock.patch.object(llama, "program", lambda: ends), self.assertRaises(RuntimeError):
            C.quantize(self.f, self.dir / "x.gguf", "Q8_0")
        self.assertFalse((self.dir / "x.gguf").exists())
        self.assertEqual(self.left(), [])


# --------------------------------------------------------------------------------------------------- saving, and the routes
@needs_tools
class ServedTest(Case):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from periscope import server
        self.m = self.models / "me" / "Small-1B"
        self.W = published(self.m, dtype="F16")
        self.E = Engine(str(self.dir / "data"))
        self.E._save_settings({"model_folders": [], "recent_files": [], "download_folder": str(self.models)})
        for p in (mock.patch.object(server, "E", self.E), mock.patch.object(G, "known_model_folders", lambda: []),
                  mock.patch("periscope.engine.ollama_program", lambda: None), mock.patch("periscope.engine.list_ollama_models", lambda **k: [])):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(lambda: self.E.model is not None and self.E.model.close())
        quiet = contextlib.redirect_stderr(io.StringIO())             # (what a person did wrong is told to them, and logged)
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.c = TestClient(server.app, raise_server_exceptions=False, base_url="http://127.0.0.1")

    def wait(self, r) -> dict:
        self.assertEqual(r.status_code, 200, r.text)
        for _ in range(1200):
            j = self.c.get(f"/jobs/{r.json()['id']}").json()
            if j["done"]:
                return j
            time.sleep(0.05)
        self.fail("it never ended")

    def open(self, path):
        self.c.post("/load", json={"name": "small", "path": path})
        for _ in range(600):
            s = self.c.get("/status").json()
            if s["state"] in ("ready", "error"):
                break
            time.sleep(0.05)
        self.assertEqual(s["state"], "ready", s)

    def test_convert(self):
        look = self.c.get("/convert/look", params={"path": str(self.m)}).json()
        self.assertEqual((look["supported"], look["recommended"], look["maker"]), (True, "Q8_0", "me"))
        r = self.c.post("/convert", json={"path": str(self.m), "quant": "Q4_K_M"})
        self.assertEqual((r.json()["kind"], r.json()["quant"], r.json()["stoppable"]), ("convert", "Q4_K_M", True))
        j = self.wait(r)
        self.assertIsNone(j["error"])
        self.assertEqual(j["result"]["path"], str(self.models / "me" / "Small-1B-GGUF" / "Small-1B-Q4_K_M.gguf"))
        look = self.c.get("/convert/look", params={"path": str(self.m)}).json()
        self.assertEqual({c["quant"]: c["have"] for c in look["choices"]}["Q4_K_M"], j["result"]["path"])
        self.assertTrue(self.wait(self.c.post("/convert", json={"path": str(self.m), "quant": "Q4_K_M"}))["result"]["existed"])
        self.E.set_model_folder(add=str(self.models))
        ms = {m["name"]: m for m in self.c.get("/models").json()}
        self.assertEqual(ms["me/Small-1B"]["converted"], [j["result"]["path"]])
        self.assertTrue(ms["Small-1B-Q4_K_M"]["supported"], ms["Small-1B-Q4_K_M"]["why"])

    def test_refusals(self):
        for body, says in (({"path": "relative/x"}, "whole path"), ({"path": str(self.m), "quant": "Q9"}, "no size “Q9”"),
                           ({"path": str(self.dir / "gone")}, "nothing at"), ({}, "path")):
            r = self.c.post("/convert", json=body)
            self.assertGreaterEqual(r.status_code, 400)
            self.assertIn(says, r.text)
        self.assertEqual(self.E.jobs, {})
        evil = {"Origin": "https://example.com"}
        self.assertEqual(self.c.get("/convert/look", params={"path": str(self.m)}, headers=evil).status_code, 403)
        self.assertEqual(self.c.post("/convert", json={"path": str(self.m)}, headers=evil).status_code, 403)
        r = self.c.post("/convert", json={"path": str(self.m), "quant": "Q8_0"}).json()
        self.assertEqual(self.c.get(f"/jobs/{r['id']}", headers=evil).status_code, 403)
        self.c.post(f"/jobs/{r['id']}/stop")
        while not self.E.jobs[r["id"]].done:
            time.sleep(0.05)

    def test_stop(self):
        published(self.m, layers=4, dim=1024)
        r = self.c.post("/convert", json={"path": str(self.m), "quant": "Q4_K_M"})
        while not self.E.jobs[r.json()["id"]].msg:
            time.sleep(0.01)
        self.c.post(f"/jobs/{r.json()['id']}/stop")
        j = self.wait(r)
        self.assertEqual((j["stopped"], j["error"], j["result"]), (True, None, None))
        self.assertEqual(self.left(), [])

    def test_save_in_another_size(self):
        self.open(str(ready("F16", self.dir)))
        name = "blk.1.ffn_down.weight"
        self.E.add_edit(self.edit(name))
        sizes = self.c.get("/export/sizes").json()
        self.assertEqual([c["quant"] for c in sizes["choices"]], ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"])
        self.assertGreater(sizes["same"], sizes["choices"][0]["size"])
        same = self.c.post("/export", json={"name": "mine", "register": False}).json()
        same = same["path"] if "path" in same else self.wait(SimpleNamespace(status_code=200, text="", json=lambda: same))["result"]["path"]
        for quant in ("Q8_0", "Q4_K_M"):
            est = self.c.get("/estimate", params={"op": "export", "form": "full", "quant": quant}).json()
            j = self.wait(self.c.post("/export", json={"name": "mine", "form": "full", "quant": quant, "register": False}))
            self.assertIsNone(j["error"])
            r = j["result"]
            self.assertEqual((Path(r["path"]).name, r["quant"], r["warning"]), (f"mine-{quant}.gguf", quant, None))
            self.assertAlmostEqual(r["bytes"] / est["bytes"], 1, delta=0.02)
            whole = C.quantize(same, self.dir / f"whole-{quant}.gguf", quant, keep=[name])     # what was changed is in it, and nothing else
            A, B = tensors(r["path"]), tensors(whole["path"])
            self.assertEqual(A[name].tensor_type.name, "Q8_0")                       # (in 4 bits it would be rounded away)
            for n in A:
                self.assertEqual(np.asarray(A[n].data).tobytes(), np.asarray(B[n].data).tobytes(), n)
        self.assertEqual(self.left(), [])
        r = self.c.post("/export", json={"name": "mine", "form": "adapter", "quant": "Q8_0"})
        self.assertIn("adapter has no size", r.text)

    def test_save_what_was_taught_in_another_size(self):
        """A strand built into a whole copy: at once in the size of the open model, or in a smaller one, and into Ollama."""
        from periscope.big import adapter
        self.open(str(ready("F16", self.dir)))
        name = "blk.1.ffn_down.weight"
        n_in, n_out = (int(n) for n in self.E.gf.tensors[name].shape)
        r = np.random.default_rng(1)
        d = {name: (r.standard_normal((4, n_in)).astype(np.float32) * .1, r.standard_normal((n_out, 4)).astype(np.float32) * .1)}
        lora = adapter.write_bundle(self.dir / "in", self.E.gf, d, 4.0, name="Café")
        sid = self.c.post("/strands/import", json={"path": lora["path"]}).json()["id"]
        save = lambda **b: self.wait(self.c.post(f"/strands/{sid}/adapter", json={"name": "Café", "form": "full", **b}))   # noqa: E731
        j = save()
        self.assertIsNone(j["error"])
        same = j["result"]
        self.assertEqual((Path(same["path"]).name, "quant" in same), ("Cafe.gguf", False))
        changed = lambda a, b: [n for n in a if np.asarray(a[n].data).tobytes() != np.asarray(b[n].data).tobytes()]        # noqa: E731
        self.assertEqual(changed(tensors(str(self.E.gf.paths[0])), tensors(same["path"])), [name])
        with mock.patch("periscope.engine.ollama_program", lambda: "ollama"), \
                mock.patch("periscope.engine.ollama_create", return_value="success") as create:
            j = save(quant="Q4_K_M", register=True)
        self.assertIsNone(j["error"])
        small = j["result"]
        self.assertEqual((Path(small["path"]).name, small["quant"], small["warning"], small["ollama"]), ("Cafe-Q4_K_M.gguf", "Q4_K_M", None, "Café"))
        self.assertEqual(create.call_args.args[:2], ("Café", small["path"]))
        self.assertLess(small["bytes"], same["bytes"] / 2)
        self.assertEqual(changed(tensors(C.quantize(same["path"], self.dir / "whole.gguf", "Q4_K_M", keep=[name])["path"]), tensors(small["path"])), [])
        self.assertEqual({n for n, x in tensors(small["path"]).items() if x.tensor_type.name == "Q8_0"}, {name})
        self.assertEqual(sorted(p.name for p in Path(small["path"]).parent.iterdir()), ["Cafe-Q4_K_M.gguf", "Cafe.gguf"])
        r = self.c.post(f"/strands/{sid}/adapter", json={"quant": "Q8_0"})
        self.assertIn("adapter has no size", r.text)

    def test_no_model_is_closed_while_it_is_taught(self):
        self.open(str(ready("F16", self.dir)))
        go = threading.Event()
        self.addCleanup(go.set)
        self.E.run_job("strand", lambda job: go.wait(60))
        r = self.c.post("/load", json={"name": "small", "path": str(ready("Q4_K_M", self.dir))})
        self.assertIn("is being trained", r.text)
        go.set()

    def edit(self, name):
        return {"op": "scale", "tensor": name, "k": 4.0, "axis": "y", "idx": [3, 7]}

    def test_save_in_the_size_it_has(self):
        """Of a small model with one change: every other weight stays as it was."""
        path = str(ready("Q4_K_M", self.dir))
        self.open(path)
        name = "blk.1.ffn_down.weight"
        self.E.add_edit(self.edit(name))
        sizes = self.c.get("/export/sizes").json()
        self.assertEqual([(c["quant"], bool(c["warning"])) for c in sizes["choices"]], [("Q4_K_M", False), ("Q3_K_M", True), ("Q2_K", True)])
        j = self.wait(self.c.post("/export", json={"name": "mine", "form": "full", "quant": "Q4_K_M", "register": False}))
        self.assertIsNone(j["error"])
        self.assertIsNone(j["result"]["warning"])
        A, B = tensors(path), tensors(j["result"]["path"])
        self.assertEqual([n for n in A if np.asarray(A[n].data).tobytes() != np.asarray(B[n].data).tobytes()], [name])
        self.assertEqual({n: t.tensor_type.name for n, t in B.items()}, {n: t.tensor_type.name for n, t in A.items()} | {name: "Q8_0"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
