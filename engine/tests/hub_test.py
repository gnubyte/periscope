"""Getting models: search, sizes and downloads (hub.py, downloads.py, routes_hub.py), against stand-ins for Hugging Face and Docker Hub on
127.0.0.1 (stub_hub.py). Nothing here needs the network.

    cd engine && .venv/bin/python -m unittest tests/hub_test.py -v
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import random
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
from gguf import GGMLQuantizationType, GGUFWriter  # noqa: E402

from periscope import downloads as D, hub as H, routes_hub  # noqa: E402
from periscope.gguf_io import local_models  # noqa: E402
from periscope.graph import llama  # noqa: E402
from stub_hub import Repo, Stub, git, sha  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402

try:
    llama.program()
    HELPER = None
except llama.LlamaError as e:
    HELPER = str(e)
needs_helper = unittest.skipIf(HELPER, HELPER or "")         # (which kinds of model open is known by the helper: engine/native/build.py)

GIB = 1 << 30
GONE = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME", "HTTP_PROXY", "http_proxy", "ALL_PROXY",
        "all_proxy", "HTTPS_PROXY", "https_proxy", "no_proxy", "PERISCOPE_CREDENTIALS")


def noise(n: int, seed: int = 0) -> bytes:
    return random.Random(seed).randbytes(n)


def toy(quant: str = "Q8_0", words: int = 20000, layers: int = 2, d: int = 64, first: int = 0, arch: str = "llama", **more) -> bytes:
    """A GGUF file with a vocabulary that makes up most of its header, as in real ones; its weights are noise."""
    kind = getattr(GGMLQuantizationType, quant)
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        w = GGUFWriter(str(Path(t, "x.gguf")), arch=arch)
        w.add_name("Toy")
        w.add_license("mit")
        w.add_file_type(int(kind))
        for k, v in {"block_count": layers + first, "embedding_length": d, "feed_forward_length": 2 * d, "attention.head_count": 4, "context_length": 4096, **more}.items():
            w.add_uint32(f"{arch}.{k}", v)
        w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
        w.add_string("tokenizer.ggml.model", "gpt2")
        w.add_array("tokenizer.ggml.tokens", [f"word{i:07d}" for i in range(words)])
        w.add_array("tokenizer.ggml.token_type", [1] * words)
        w.add_string("tokenizer.chat_template", "{{ messages }}")

        def put(name, rows, cols):
            if kind in (GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
                w.add_tensor(name, rng.integers(0, 255, (rows, cols * 2), dtype=np.uint8), raw_dtype=kind)
            else:
                block, size = {"Q8_0": (32, 34), "Q4_0": (32, 18), "Q2_K": (256, 84)}[quant]
                w.add_tensor(name, rng.integers(0, 255, (rows, cols // block * size), dtype=np.uint8), raw_dtype=kind)
        put("token_embd.weight", 512, d)
        for i in range(first, first + layers):
            for name, rows in (("attn_q", d), ("attn_k", d), ("attn_v", d), ("attn_output", d), ("ffn_gate", 2 * d), ("ffn_up", 2 * d)):
                put(f"blk.{i}.{name}.weight", rows, d)
            w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(d, np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return Path(t, "x.gguf").read_bytes()


def state(file: Path) -> dict:
    """A file that Periscope may just be replacing: Windows refuses to open it for that moment."""
    for _ in range(100):
        try:
            return json.loads(file.read_text())
        except PermissionError:
            time.sleep(0.02)
    return json.loads(file.read_text())


def until(what, seconds: float = 20.0, step: float = 0.02):
    """Wait until `what()` says something true, and return that."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if v := what():
            return v
        time.sleep(step)
    raise AssertionError("it took too long")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-hub-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stub = Stub().start()
        self.addCleanup(self.stub.stop)
        self.home = self.tmp / "home"
        self.home.mkdir()
        env = {"HOME": str(self.home), "USERPROFILE": str(self.home), "LOCALAPPDATA": str(self.home / "local"), "APPDATA": str(self.home / "roaming"),
               "PERISCOPE_DATA": str(self.home / ".periscope"), "HF_ENDPOINT": self.stub.url, "NO_PROXY": "127.0.0.1,127.0.0.2,localhost"}
        kept = mock.patch.dict(os.environ, env)
        kept.start()
        self.addCleanup(kept.stop)
        for name in GONE:
            os.environ.pop(name, None)
        for name, v in (("HUB", self.stub.url), ("REGISTRY", self.stub.url), ("KEYS", self.stub.url)):
            self.patch(H.DockerHub, name, v)
        for name, v in (("PIECE", 1 << 18), ("SHARE", 1 << 16), ("SAVE", 0.05), ("WAITS", (0.05, 0.1)), ("SPARE", 0)):
            self.patch(D, name, v)
        H.fresh_client()
        self.addCleanup(lambda: H._client and H._client.close() or H.fresh_client())
        self.data, self.models = self.home / ".periscope", self.home / ".periscope" / "models"
        self.hub = H.Hub(self.data)
        self.open: list[D.Downloads] = []
        self.addCleanup(lambda: [d.stop(10) for d in self.open])

    def patch(self, *a, **k):
        p = mock.patch.object(*a, **k)
        p.start()
        self.addCleanup(p.stop)

    def downloads(self, **k) -> D.Downloads:
        d = D.Downloads(H.Hub(self.data), self.data, **k)
        self.open.append(d)
        return d

    def get(self, ds: D.Downloads, did: str) -> dict:
        return next(d for d in ds.list() if d["id"] == did)

    def wait(self, ds: D.Downloads, did: str, *states, seconds: float = 20.0) -> dict:
        def there():
            d = self.get(ds, did)
            if d["state"] == "failed" and "failed" not in states:
                raise AssertionError(d["error"])
            return d if d["state"] in states else None
        return until(there, seconds)

    def same(self, path, data: bytes):
        self.assertTrue(Path(path).read_bytes() == data, f"{path} isn't what was sent")     # (assertEqual would print megabytes)

    def left(self) -> list[str]:
        """What lies in the models folder."""
        return sorted(p.relative_to(self.models).as_posix() for p in self.models.rglob("*") if p.is_file())


# ============================================================================================================ names
class Names(unittest.TestCase):
    def test_what_a_pasted_text_names(self):
        for text, want in {
            "https://huggingface.co/unsloth/Qwen3-8B-GGUF": ("hf", "unsloth/Qwen3-8B-GGUF", None, None),
            "  https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main?x=1 ": ("hf", "unsloth/Qwen3-8B-GGUF", None, None),
            "https://huggingface.co/a/b/blob/main/sub/m-Q4_K_M.gguf": ("hf", "a/b", None, "sub/m-Q4_K_M.gguf"),
            "https://huggingface.co/a/b/resolve/main/m-Q4_K_M.gguf?download=true": ("hf", "a/b", None, "m-Q4_K_M.gguf"),
            "hf.co/bartowski/Llama-3.2-1B-GGUF:Q4_K_M": ("hf", "bartowski/Llama-3.2-1B-GGUF", "Q4_K_M", None),
            "ollama run hf.co/a/b:IQ2_XXS": ("hf", "a/b", "IQ2_XXS", None),
            "llama-server -hf ggml-org/gemma-3-1b-it-GGUF:Q8_0": ("hf", "ggml-org/gemma-3-1b-it-GGUF", "Q8_0", None),
            "ggml-org/gemma-3-1b-it-GGUF": ("hf", "ggml-org/gemma-3-1b-it-GGUF", None, None),
            "ai/qwen4:35b-a3b-q4_K_M": ("docker", "ai/qwen4", "35b-a3b-q4_K_M", None),
            "docker model pull ai/smollm2": ("docker", "ai/smollm2", None, None),
            "https://hub.docker.com/r/ai/qwen4": ("docker", "ai/qwen4", None, None),
        }.items():
            got = H.understand(text)
            self.assertEqual((got["source"], got["repo"], got["choice"], got["file"]), want, text)
        got = H.understand("https://example.org/files/m-Q4_K_M.gguf?key=1")
        self.assertEqual((got["source"], got["repo"]), ("url", "https://example.org/files/m-Q4_K_M.gguf?key=1"))
        self.assertEqual(H.understand("https://huggingface.co/a/b/tree/v2")["revision"], "v2")
        for text in ("", "qwen", "small models that can code", "https://huggingface.co/datasets/a/b", "https://example.org/page", "https://hub.docker.com/_/nginx", "a/b/c", "http://["):
            self.assertIsNone(H.understand(text), text)

    def test_names_stay_in_their_folder(self):
        for bad in ("../x.gguf", "a/../../x", "/etc/passwd", "C:\\x.gguf", "c:x", "\\\\server\\x", "a//b", "..", "", "a/./b", "..\\x", " "):
            with self.assertRaises(H.HubError, msg=bad):
                H.safe_path(bad)
        for name, safe in {"m-Q4_K_M.gguf": "m-Q4_K_M.gguf", "sub/m.gguf": "sub/m.gguf", 'ab:c?"<>|*.gguf': "ab_c______.gguf", "CON.gguf": "_CON.gguf", "nul": "_nul", "Lpt1.x": "_Lpt1.x",
                           "console.gguf": "console.gguf", "x. ": "x", "...x": "...x", "tab\there": "tab_here", "sub\\m.gguf": "sub/m.gguf", "模型.gguf": "模型.gguf"}.items():
            self.assertEqual(H.safe_path(name), safe)
        with self.assertRaises(H.HubError):
            H.safe_path("x" * 300)

    def test_the_size_in_a_name(self):
        for name, q in {"Qwen3-8B-Q4_K_M.gguf": "Q4_K_M", "GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf": "UD-Q4_K_XL", "m.i1-IQ3_XXS.gguf": "IQ3_XXS", "m-bf16.gguf": "BF16", "m-fp16.gguf": "F16",
                        "gemma-4-12b.gguf": None, "Ternary-2-9B-PQ2_0-MTP-Q8_0.gguf": "Q8_0", "model.q8_0.gguf": "Q8_0"}.items():
            self.assertEqual(H.quant_of(name), q, name)

    def test_what_files_add_up_to(self):
        f = lambda *names: [H._file(n, 10) for n in names]  # noqa: E731
        got = H.sorted_out(f("b-00002-of-00002.gguf", "b-00001-of-00002.gguf", "a.gguf", "half-00001-of-00003.gguf", "mmproj-F16.gguf", "x-mmproj-f16.gguf", "mtp-a-Q8_0.gguf", "a.imatrix.gguf",
                             "._a.gguf", "README.md", "a-00001-of-00001.gguf"))
        self.assertEqual([[p["name"] for p in g] for g in got["gguf"]], [["a.gguf"], ["a-00001-of-00001.gguf"], ["b-00001-of-00002.gguf", "b-00002-of-00002.gguf"]])
        self.assertEqual(len(got["mmproj"]), 2)
        self.assertEqual(got["safetensors"], [])
        got = H.sorted_out(f("config.json", "model.safetensors", "pytorch_model.bin", "modeling_x.py", "tokenizer.json", "consolidated.safetensors", "training_args.bin", "onnx/model.safetensors", "vae/config.json"))
        self.assertEqual([x["name"] for x in got["safetensors"]], ["config.json", "model.safetensors", "tokenizer.json"])       # no code, and nothing pickled
        self.assertEqual(H.sorted_out(f("adapter_config.json", "adapter_model.safetensors"))["safetensors"], [])

    def test_stretches(self):
        have = []
        for a, b in ((10, 20), (30, 40), (20, 25), (0, 5), (24, 31), (5, 5)):
            D.add(have, a, b)
        self.assertEqual(have, [[0, 5], [10, 40]])
        self.assertEqual((D.gap(have, 50), D.gap(have + [[5, 10]], 50), D.gap([[0, 50]], 50), D.gap([], 0)), ((5, 10), (40, 50), None, None))


# ============================================================================================================ sources
class Sources(Base):
    def test_search_hugging_face(self):
        s = self.stub
        s.hf["acme/Tiny-Qwen-GGUF"] = Repo({"a-Q8_0.gguf": b"x"})
        s.hf["acme/Tiny-Qwen"] = Repo({"model.safetensors": b"x"}, gated="manual")
        s.hf["acme/Bare"] = Repo({"b-Q8_0.gguf": b"x"}, info={k: None for k in ("downloads", "likes", "lastModified", "createdAt", "gated", "author", "cardData", "pipeline_tag")})
        s.hf["acme/Drawing-GGUF"] = Repo({"b-Q8_0.gguf": b"x"}, info={"pipeline_tag": "text-to-image"})
        got = self.hub.search("tiny qwen", "hf")
        self.assertEqual([m["repo"] for m in got["models"]], ["acme/Tiny-Qwen-GGUF"])
        m = got["models"][0]
        self.assertEqual((m["title"], m["kinds"], m["by"], m["likes"], m["gated"], m["source"], got["exact"]), ("Tiny-Qwen", ["gguf"], "acme", 7, False, "hf", False))
        self.assertEqual({m["repo"]: (m["kinds"], m["gated"]) for m in self.hub.search("tiny qwen", "hf", "any")["models"]},
                         {"acme/Tiny-Qwen-GGUF": (["gguf"], False), "acme/Tiny-Qwen": (["safetensors"], True)})
        some = self.hub.search("", "hf")["models"]                           # nothing typed: what the source itself says is popular
        self.assertEqual({m["repo"] for m in some}, {"acme/Tiny-Qwen-GGUF", "acme/Bare"})
        self.assertIn(("sort", "trendingScore"), s.asked("^/api/models$")[-1]["query"])
        self.assertEqual(next(m for m in some if m["repo"] == "acme/Bare")["downloads"], None)
        s.expand = False                                                      # an API that doesn't know one of the fields that are asked for
        self.assertEqual(len(self.hub.search("qwen", "hf")["models"]), 1)
        agents = {r["headers"]["user-agent"] for r in s.seen}
        self.assertEqual(agents, {"Periscope"})

    def test_a_pasted_name_leads_to_one_model(self):
        s = self.stub
        s.hf["acme/Tiny-GGUF"] = Repo({"a-Q8_0.gguf": toy(), "sub/a-Q4_0.gguf": toy("Q4_0")})
        s.push("smol", "1b-q8_0", [("smol-Q8_0.gguf", toy(), "application/vnd.cncf.model.weight.v1.gguf")])
        got = self.hub.search("hf.co/acme/Tiny-GGUF:q4_0", "docker")
        self.assertEqual((got["exact"], got["choice"], [m["repo"] for m in got["models"]]), (True, "Q4_0", ["acme/Tiny-GGUF"]))
        self.assertEqual(self.hub.search("https://huggingface.co/acme/Tiny-GGUF/blob/main/a-Q8_0.gguf")["choice"], "Q8_0")
        got = self.hub.search("ai/smol:1b-q8_0", "hf")
        self.assertEqual((got["models"][0]["source"], got["choice"]), ("docker", "1b-q8_0"))
        self.assertEqual(self.hub.search("hf.co/acme/Tiny-GGUF:Q3_K_M")["choice"], None)
        s.moved["old/Name"] = "acme/Tiny-GGUF"
        self.assertEqual(self.hub.search("old/Name")["models"][0]["repo"], "acme/Tiny-GGUF")
        got = self.hub.search("acme/Tin", "hf")                               # not a model: then it is something to look for
        self.assertEqual((got["exact"], [m["repo"] for m in got["models"]]), (False, ["acme/Tiny-GGUF"]))
        with self.assertRaisesRegex(H.HubError, "has no model"):
            self.hub.search("https://huggingface.co/acme/Nothing")
        with self.assertRaisesRegex(H.HubError, "links to a model"):
            self.hub.search("https://example.org/page")

    @needs_helper
    def test_sizes_come_from_the_files_own_headers(self):
        s, files = self.stub, {f"toy-{q}.gguf": toy(q, words=60000, d=256) for q in ("Q2_K", "Q4_0", "Q8_0", "BF16")}
        s.hf["acme/Toy-GGUF"] = Repo({**files, "mmproj-F16.gguf": b"m" * 99, "imatrix.gguf": b"i", "README.md": b"hello"})
        m = self.hub.model("hf", "acme/Toy-GGUF", total=48 * GIB, device="mps")
        self.assertEqual([c["id"] for c in m["choices"]], ["Q2_K", "Q4_0", "Q8_0", "BF16"])
        for c in m["choices"]:
            f = files[f"toy-{c['id']}.gguf"]
            self.assertEqual((c["size"], c["files"][0]["sha256"], c["fits"], c["supported"], c["estimate"], c["have"], c["arch"]), (len(f), sha(f), "memory", True, False, False, "llama"))
            self.assertIn("this Mac’s 48 GB of memory", c["text"])
        self.assertLess(m["choices"][0]["bits"], 4)
        self.assertEqual((m["license"], m["arch"], m["supported"], m["recommended"], len(m["mmproj"]), m["context"], m["locked"]), ("mit", "llama", True, "Q8_0", 1, 4096, None))
        self.assertIn("room left to train it", m["why_recommended"])
        # The vocabulary (1.5 MB of each header) was fetched once; of the other files only what differs.
        sent = sorted(sum(r["sent"] for r in s.asked("/store/")[i:i + 1]) for i in range(len(s.asked("/store/"))))
        self.assertLess(sum(sent), 2.5 * len(files["toy-Q2_K.gguf"]))
        n = len(s.seen)
        again = H.Hub(self.data).model("hf", "acme/Toy-GGUF", total=2 * GIB, device="cpu")
        self.assertEqual(len(s.seen), n + 1)                                  # only what the source says about the model: the headers are kept
        self.assertEqual([c["n_params"] for c in again["choices"]], [c["n_params"] for c in m["choices"]])

    @needs_helper
    def test_a_header_that_is_laid_out_differently_is_read_whole(self):
        a, b = toy(words=30000), toy("Q4_0", words=52000, layers=3)
        self.stub.hf["acme/Two"] = Repo({"small-1b-Q8_0.gguf": a, "other-Q8_0.gguf": b})
        m = self.hub.model("hf", "acme/Two")
        self.assertEqual({c["id"]: c["estimate"] for c in m["choices"]}, {"small-1b-Q8_0": False, "other-Q8_0": False})
        n = {c["id"]: c["n_params"] for c in m["choices"]}
        self.assertGreater(n["other-Q8_0"], n["small-1b-Q8_0"])
        self.assertEqual(m["recommended"], "other-Q8_0")

    @needs_helper
    def test_what_does_not_work_is_said(self):
        s, whole = self.stub, toy()
        s.hf["acme/Mixed"] = Repo({"future-Q8_0.gguf": toy(arch="martian"), "cut-Q4_0.gguf": whole[:len(whole) // 2], "page-Q2_K.gguf": b"<html>" * 5000, "extra-F16.gguf": toy("F16", first=9)})
        m = {c["id"]: c for c in self.hub.model("hf", "acme/Mixed")["choices"]}
        self.assertEqual({k: c["supported"] for k, c in m.items()}, {"Q8_0": False, "Q4_0": False, "Q2_K": False, "F16": False})
        self.assertIn("martian", m["Q8_0"]["why"])
        self.assertIn("cut short", m["Q4_0"]["why"])
        self.assertIn("isn’t a GGUF", m["Q2_K"]["why"])
        self.assertIn("extra part", m["F16"]["why"])
        s.hf["acme/Papers"] = Repo({"README.md": b"x"})
        m = self.hub.model("hf", "acme/Papers")
        self.assertEqual((m["choices"], m["supported"], m["recommended"]), ([], False, None))
        self.assertIn("no GGUF", m["why"])

    def test_fields_that_are_missing(self):
        s, a = self.stub, toy()
        s.hf["acme/Old"] = Repo({"a-Q8_0.gguf": a, "config.json": b"{}", "b-Q4_0.gguf": toy("Q4_0"), "c.txt": b"1"}, info={
            **{k: None for k in ("author", "downloads", "likes", "gated", "tags", "cardData", "lastModified", "createdAt", "pipeline_tag", "private", "disabled")},
            "siblings": [{"rfilename": "a-Q8_0.gguf"}, {"rfilename": "b-Q4_0.gguf"}]})          # no sizes: then its list of files is asked for, in pages
        m = self.hub.model("hf", "acme/Old")
        self.assertEqual({c["id"]: c["size"] for c in m["choices"]}, {"Q8_0": len(a), "Q4_0": len(toy("Q4_0"))})
        self.assertEqual(m["choices"][1]["files"][0]["sha256"], sha(a))
        self.assertEqual((m["license"], m["gated"], m["downloads"], m["by"]), ("mit", None, None, "acme"))        # the licence from the file itself
        self.assertGreater(len(s.asked("/tree/")), 1)

    def test_a_licence_to_accept(self):
        s = self.stub
        s.hf["acme/Locked"] = Repo({"a-Q8_0.gguf": toy(), "a-Q4_0.gguf": toy("Q4_0")}, gated="manual", info={"gguf": {"total": 8_000_000_000, "architecture": "llama", "context_length": 8192}})
        m = self.hub.model("hf", "acme/Locked", total=16 * GIB)
        self.assertEqual((m["gated"], m["locked"], m["arch"], m["context"], m["params"]), (True, True, "llama", 8192, 8_000_000_000))
        self.assertTrue(all(c["estimate"] for c in m["choices"]))            # from what its page says
        self.assertEqual([x["link"] for x in m["access"]["steps"]], [f"{s.url}/acme/Locked", f"{s.url}/settings/tokens"])
        self.assertIn("accept its licence", m["access"]["steps"][0]["text"])
        H.save_token(s.token)
        self.assertIn("still waiting", self.hub.model("hf", "acme/Locked")["access"]["text"])        # a token, but the licence isn't accepted
        s.hf["acme/Locked"].gated = "accepted"
        m = H.Hub(self.data).model("hf", "acme/Locked")
        self.assertEqual((m["locked"], m["access"], [c["estimate"] for c in m["choices"]]), (False, None, [False, False]))
        self.assertTrue(s.asked("/resolve/", "hub")[-1]["headers"]["authorization"].endswith(s.token))
        self.assertFalse([r for r in s.asked("", "cdn") if "authorization" in r["headers"]])      # never to the storage server
        os.environ["HF_TOKEN"] = "hf_" + "w" * 30
        H.save_token(None)
        with self.assertRaisesRegex(H.HubError, "doesn’t accept the token"):
            H.Hub(self.data).model("hf", "acme/Locked")

    def test_original_weights(self):
        s = self.stub
        cfg = json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "torch_dtype": "bfloat16"}).encode()
        s.hf["acme/Orig"] = Repo({"config.json": cfg, "model.safetensors": noise(200_000), "tokenizer.json": b"{}", "modeling_evil.py": b"x", "pytorch_model.bin": noise(9)})
        s.hf["fan/Orig-GGUF"] = Repo({"o-Q4_K_M.gguf": b"x"}, info={"tags": ["gguf", "base_model:quantized:acme/Orig"]})
        m = self.hub.model("hf", "acme/Orig", total=16 * GIB)
        c, = m["choices"]
        self.assertEqual((c["id"], c["kind"], c["supported"], c["needs"], [f["name"] for f in c["files"]]), ("safetensors", "safetensors", True, "convert", ["config.json", "model.safetensors", "tokenizer.json"]))
        self.assertEqual(c["n_params"], 100_000)
        self.assertEqual((m["recommended"], [r["repo"] for r in m["ready_made"]]), (None, ["fan/Orig-GGUF"]))
        s.hf["acme/Mlx"] = Repo({"config.json": json.dumps({"architectures": ["LlamaForCausalLM"], "quantization": {"bits": 4, "group_size": 64}}).encode(), "model.safetensors": b"x" * 99, "tokenizer.json": b"{}"})
        c, = self.hub.model("hf", "acme/Mlx")["choices"]
        self.assertFalse(c["supported"])
        self.assertIn("MLX", c["why"])

    def test_docker(self):
        s, gg, st = self.stub, "application/vnd.cncf.model.weight.v1.gguf", "application/vnd.cncf.model.weight.v1.safetensors"
        a, b, big = toy(), toy("Q4_0"), noise(5000)
        s.push("smol", "1B-Q8_0", [("smol-1B-Q8_0.gguf", toy(words=10), gg)], age=1)
        s.push("smol", "1b-q8_0", [("smol-1B-Q8_0.gguf", a, gg), ("mmproj-F16.gguf", big, gg)], age=9)       # the same size, uploaded anew
        s.push("smol", "latest", [("smol-1B-Q4_0.gguf", b, gg)], age=8)
        s.push("smol", "1b-q4_0", [("smol-1B-Q4_0.gguf", b, gg)], age=8)
        s.push("smol", "1b-q8_0-mtp", [("mtp-smol-Q8_0.gguf", big, gg)], age=8)                              # only what goes with a model
        s.push("smol", "1b-mlx-4bit", [("model.safetensors", big, st)], age=8)
        s.push("smol", "1b-safetensors", [("config.json", b"{}", st), ("model.safetensors", big, st), ("run.py", b"x", st), ("training_args.bin", b"x", st)], age=8)
        s.push("smol", "odd-f16", [(None, toy("F16"), "application/vnd.docker.ai.gguf.v3"), (None, b"licence", "application/vnd.docker.ai.license")], age=8)
        s.push("draw-diffusion", "latest", [("x-Q8_0.gguf", a, gg)])
        self.assertEqual([m["repo"] for m in self.hub.search("", "docker")["models"]], ["ai/smol"])
        self.assertEqual([m["repo"] for m in self.hub.search("draw", "docker")["models"]], ["ai/draw-diffusion"])
        m = self.hub.model("docker", "ai/smol", total=16 * GIB)
        self.assertEqual({c["id"]: [f["name"] for f in c["files"]] for c in m["choices"]}, {
            "1b-q4_0": ["smol-1B-Q4_0.gguf"], "1b-q8_0": ["smol-1B-Q8_0.gguf"], "odd-f16": ["smol-odd-f16.gguf"], "1b-safetensors": ["config.json", "model.safetensors"]})
        self.assertEqual((m["left_out"], [f["name"] for f in m["mmproj"]], m["about"], m["downloads"]), (["mlx"], ["mmproj-F16.gguf"], "All about smol", 400))
        self.assertEqual(next(c for c in m["choices"] if c["id"] == "1b-q8_0")["files"][0]["sha256"], sha(a))
        self.assertEqual(self.hub.offer("docker", "ai/smol", "latest")[1]["id"], "1b-q4_0")
        n = len(s.asked("/manifests/"))
        H.Hub(self.data).about("docker", "ai/smol")
        self.assertEqual(len(s.asked("/manifests/")), n)                      # what has a digest never changes: it is kept
        for name in ("ai/nothing", "ai/../x", "library/nginx"):
            with self.assertRaises(H.HubError):
                self.hub.model("docker", name)

    def test_a_network_that_does_not_work(self):
        s = self.stub
        s.hf["acme/Toy-GGUF"] = Repo({"a-Q8_0.gguf": toy()})
        s.trouble.append(lambda r, h: r["path"].startswith("/api") and (s.say(h, 429, {}, RateLimit='"api";r=0;t=55', Retry_After="x"), True)[1])
        with self.assertRaisesRegex(H.HubError, "too many requests") as e:
            self.hub.model("hf", "acme/Toy-GGUF")
        self.assertEqual((e.exception.code, e.exception.wait), ("busy", 55))
        s.trouble[:] = [lambda r, h: r["path"].startswith("/api") and (s.say(h, 200, b"<html>log in to the hotel's network", Content_Type="text/html"), True)[1]]
        with self.assertRaisesRegex(H.HubError, "log in first"):
            self.hub.search("x")
        s.trouble[:] = [lambda r, h: r["server"] == "cdn" and (s.say(h, 503), True)[1]]
        m = self.hub.model("hf", "acme/Toy-GGUF", patience=5)                 # the storage is down: then the sizes are estimated
        self.assertEqual([(c["id"], c["estimate"], c["supported"]) for c in m["choices"]], [("Q8_0", True, True)])
        s.stop()
        with self.assertRaisesRegex(H.HubError, "No connection to 127.0.0.1") as e:
            self.hub.search("x")
        self.assertEqual(e.exception.code, "offline")
        s.stop = lambda: None

    def test_proxies_and_certificates(self):
        s, asked = self.stub, []

        class Proxy(threading.Thread):
            """Lets nobody through, and remembers what it was asked."""

            def __init__(self):
                import socket
                super().__init__(daemon=True)
                self.s = socket.create_server(("127.0.0.1", 0))

            def run(self):
                with contextlib.suppress(OSError):
                    while True:
                        c, _ = self.s.accept()
                        asked.append(c.recv(4096).decode())
                        c.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                        c.close()
        p = Proxy()
        p.start()
        self.addCleanup(p.s.close)
        os.environ["HTTPS_PROXY"] = f"http://127.0.0.1:{p.s.getsockname()[1]}"
        os.environ["HF_ENDPOINT"] = "https://hub.invalid"
        H.fresh_client()
        with self.assertRaisesRegex(H.HubError, r"proxy doesn’t let Periscope connect to hub\.invalid \(403\)") as e:
            self.hub.search("x")
        self.assertEqual(e.exception.code, "trust")
        self.assertTrue(asked[0].startswith("CONNECT hub.invalid:443"))
        os.environ["HF_ENDPOINT"] = s.url                                     # this computer itself is reached without it (NO_PROXY)
        self.hub.search("x")
        os.environ["HTTPS_PROXY"] = "socks5://127.0.0.1:1"
        H.fresh_client()
        try:
            import socksio  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(H.HubError, "SOCKS"):
                self.hub.search("x")
        del os.environ["HTTPS_PROXY"]
        # A company's own certificate: the file SSL_CERT_FILE names is the one that counts; one that isn't there doesn't.
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": str(self.tmp / "nothing.pem")}):
            os.environ.pop("SSL_CERT_DIR", None)
            self.assertGreater(len(H._trust().get_ca_certs()), 20)
        said = H.trouble(httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate in certificate chain"), "https://huggingface.co/x")
        self.assertEqual(said.code, "trust")
        self.assertIn("SSL_CERT_FILE", str(said))
        self.assertEqual(H._trust().verify_mode, ssl.CERT_REQUIRED)

    def test_only_safe_addresses(self):
        with self.assertRaisesRegex(H.HubError, "safe connection"):
            H.send("http://example.org/x.gguf")
        with mock.patch.object(H, "client", lambda: types.SimpleNamespace(
                build_request=lambda *a, **k: httpx.Request("GET", a[1]), send=lambda req, stream: httpx.Response(302, headers={"location": "http://169.254.169.254/keys"}, request=req, content=b""))):
            with self.assertRaisesRegex(H.HubError, "inside this network"):   # a server outside mustn't send us to what only we can reach
                H.send("https://example.org/x.gguf")


# ============================================================================================================ what to take
class Recommend(unittest.TestCase):
    def c(self, cid, size, fits, train=False, n=8e9, tps=(2.0, 9.0), **k):
        return {"id": cid, "kind": "gguf", "quant": cid, "size": size * 1e9, "fits": fits, "room_to_train": train, "n_params": n, "bits": 8 * size * 1e9 / n, "supported": True, "disk": None,
                "tokens_per_second": tps, **k}

    def test_the_largest_that_leaves_room(self):
        cs = [self.c("Q2_K", 3, "memory", True), self.c("Q4_K_M", 5, "memory", True), self.c("Q8_0", 8.5, "memory", True), self.c("F16", 16, "memory"), self.c("F32", 32, "drive")]
        self.assertEqual(H.recommend(cs)[0], "Q8_0")
        self.assertEqual(H.recommend(cs[3:])[0], "F16")
        cs[2]["disk"] = "too little"
        self.assertEqual(H.recommend(cs)[0], "Q4_K_M")
        self.assertIn("isn’t enough room on the drive", H.recommend([cs[2]])[1])
        cs[1]["supported"] = False
        self.assertEqual(H.recommend(cs)[0], "F16")                           # bigger than 2 bits, which answers worse

    def test_the_biggest_model_in_one_place(self):
        cs = [self.c("4b-Q8_0", 4.3, "memory", True, n=4e9), self.c("9b-Q6_K", 7.4, "memory", True, n=8.95e9), self.c("9b-mtp-Q6_K", 7.6, "memory", True, n=9.2e9),
              self.c("9b-Q4_K_M", 5.7, "memory", True, n=8.95e9), self.c("9b-Q8_0", 9.5, "memory", n=8.95e9)]
        self.assertEqual(H.recommend(cs)[0], "9b-Q6_K")
        small = [self.c("Q4_K_M", 5, "memory", True), self.c("Q8_0", 8.5, "memory", True), self.c("BF16", 16, "memory", True)]
        self.assertEqual(H.recommend(small)[0], "Q8_0")                       # as good as 16 bits, at half the size
        self.assertIn("answer no better", H.recommend(small)[1])
        self.assertEqual(H.recommend([small[0], small[2]])[0], "BF16")

    def test_from_the_drive(self):
        n = 320e9
        cs = [self.c("IQ1_S", 93, "drive", n=n), self.c("Q4_K_M", 200, "drive", n=n, tps=(0.3, 2.2)), self.c("Q8_0", 340, "drive", n=n, tps=(0.2, 1.1))]
        best, why = H.recommend(cs)
        self.assertEqual(best, "Q4_K_M")
        self.assertIn("read from the drive", why)
        slow = [self.c("Q2_K", 90, "memory", n=n), self.c("Q4_K_M", 200, "drive", n=n, tps=(0.01, 0.2))]
        self.assertEqual(H.recommend(slow)[0], "Q2_K")
        self.assertEqual(H.recommend(slow[1:])[0], "Q4_K_M")
        self.assertEqual(H.recommend([self.c("Q4_K_M", 900, "no", n=n)]), (None, None))
        self.assertEqual(H.recommend([]), (None, None))


# ============================================================================================================ downloads
class Fetching(Base):
    def setUp(self):
        super().setUp()
        self.big = noise(3 << 20)
        self.stub.hf["acme/Big-GGUF"] = Repo({"big-Q8_0.gguf": self.big, "big-Q4_0.gguf": noise(1 << 20, 4)})

    def test_over_several_connections(self):
        s, ds, most = self.stub, self.downloads(), [0]
        s.speed = 4 << 20
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        self.assertEqual(ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"], did)    # pressed twice: once
        seen = set()

        def done():
            d = self.get(ds, did)
            seen.add(d["state"])
            if d["state"] == "running" and d["done"]:
                most[0] = max(most[0], len(ds.runs[did].pieces) if did in ds.runs else 0)
                self.assertEqual([p for p in self.left() if p.endswith(".gguf")], [])       # nobody sees half a model
                self.assertEqual(local_models([str(self.models)]), [])
            return d if d["state"] == "done" else None
        d = until(done)
        self.assertGreaterEqual(most[0], 3)
        self.assertLessEqual(seen, {"running", "checking", "done"})
        self.same(d["path"], self.big)
        self.assertEqual(Path(d["path"]), self.models / "acme" / "Big-GGUF" / "big-Q8_0.gguf")
        self.assertEqual((d["done"], d["size"], d["error"], self.left()), (len(self.big), len(self.big), None, ["acme/Big-GGUF/big-Q8_0.gguf"]))
        self.assertLess(sum(r["sent"] for r in s.asked("/store/")), 1.3 * len(self.big))
        self.assertEqual(len(s.asked("/resolve/")), 1)                        # the storage's address is asked for once, not for every piece
        self.assertEqual({r["headers"]["user-agent"] for r in s.seen}, {"Periscope"})
        about, o = self.hub.offer("hf", "acme/Big-GGUF", "Q8_0")
        self.assertEqual(self.hub.where(about, o), [Path(d["path"])])
        ds.remove(did)                                                        # off the list; the model stays
        self.assertEqual((ds.list(), self.left()), ([], ["acme/Big-GGUF/big-Q8_0.gguf"]))
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]                     # it is here already: nothing is fetched, and nothing that isn't ours deleted
        self.assertEqual((self.get(ds, did)["state"], self.get(ds, did)["ours"]), ("done", False))
        with self.assertRaisesRegex(H.HubError, "here already"):
            ds.remove(did, files=True)

    def test_pause_and_another_start(self):
        s, ds = self.stub, self.downloads()
        s.speed = 1 << 20
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"] > 1 << 20)
        self.assertEqual(ds.pause(did)["state"], "paused")
        until(lambda: did not in ds.runs)
        got = self.get(ds, did)["done"]
        time.sleep(0.2)
        self.assertEqual(self.get(ds, did)["done"], got)
        ds.stop()
        ds = self.downloads()                                                 # Periscope was closed and opened again: paused is paused
        ds.start()
        self.assertEqual((self.get(ds, did)["state"], self.get(ds, did)["done"]), ("paused", got))
        ds.resume(did)
        until(lambda: self.get(ds, did)["done"] > got + (1 << 18))
        ds.stop()                                                             # closed while it ran: then it goes on by itself
        self.assertEqual(state(self.data / "downloads" / f"{did}.json")["state"], "running")
        ds = self.downloads()
        s.speed = 3 << 20
        ds.start()
        d = self.wait(ds, did, "done")
        self.same(d["path"], self.big)
        self.assertLess(sum(r["sent"] for r in s.asked("/store/")), 1.7 * len(self.big))

    def test_the_program_is_killed(self):
        self.stub.speed = 1 << 20
        code = f"""if 1:
            import sys, time
            sys.path.insert(0, {str(HERE.parent)!r})
            from periscope import hub as H, downloads as D
            D.PIECE, D.SHARE, D.SAVE, D.SPARE = 1 << 18, 1 << 16, 0.05, 0
            ds = D.Downloads(H.Hub({str(self.data)!r}), {str(self.data)!r})
            print(ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"], flush=True)
            while True:
                time.sleep(1)"""
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        try:
            did = p.stdout.readline().strip()
            self.assertTrue(did)
            file = self.data / "downloads" / f"{did}.json"
            saved = lambda: D.amount(state(file)["files"][0]["have"])  # noqa: E731
            try:
                until(lambda: saved() > 3 << 18)
                self.stub.speed = 1 << 14                                     # (so that it isn't done before it is killed, on a busy computer)
            except AssertionError as e:
                raise AssertionError(f"{e}: {state(file)}") from e
            other = self.downloads()                                          # a second Periscope at the same time only looks on
            self.assertEqual([d["id"] for d in other.list()], [did])
            with self.assertRaisesRegex(H.HubError, "open a second time"):
                other.pause(did)
        finally:
            p.kill()
            p.wait()
            p.stdout.close()
        kept = state(file)
        part = Path(kept["files"][0]["part"]).read_bytes()
        for a, b in kept["files"][0]["have"]:                                 # it never says that more is here than is
            self.assertTrue(part[a:b] == self.big[a:b])
        before, self.stub.speed = sum(r["sent"] for r in self.stub.asked("/store/")), None
        d = self.wait(other, did, "done")                                     # the first is gone: the second takes over
        self.same(d["path"], self.big)
        self.assertLess(sum(r["sent"] for r in self.stub.asked("/store/")) - before, len(self.big) - (1 << 17))        # (the server was still sending to the first)

    def test_a_bad_connection(self):
        s, ds, n = self.stub, self.downloads(), [0]

        def cut(r, h):
            """Every second answer of the storage breaks off in the middle; one is a 503, one says to wait, one address has run out."""
            if r["server"] != "cdn":
                return False
            with s.lock:
                n[0] += 1
                i = n[0]
            if i in (3, 4):
                s.say(h, 503 if i == 3 else 429, b"", Retry_After="0")
                return True
            if i == 6:
                with s.lock:
                    s.tickets = {k: (b"", 0) for k in s.tickets}
                return False
            if i % 2:
                return False
            data, _ = s.tickets.get(r["path"].split("/")[-1], (b"", 0))
            if not data:
                return False
            a = int(r["headers"]["range"].split("=")[1].split("-")[0])
            h.send_response(206)
            h.send_header("Content-Length", str(1 << 18))
            h.send_header("Content-Range", f"bytes {a}-{a + (1 << 18) - 1}/{len(data)}")
            h.end_headers()
            h.wfile.write(data[a:a + 50_000])
            h.close_connection = True
            return True
        s.trouble.append(cut)
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        d = self.wait(ds, did, "done", seconds=40)
        self.same(d["path"], self.big)
        self.assertGreater(len(s.asked("/resolve/")), 1)

    def test_no_connection_at_all_for_a_while(self):
        s, ds, down = self.stub, self.downloads(), [False]
        s.speed = 2 << 20

        def dead(r, h):
            if down[0]:
                h.connection.close()
                h.close_connection = True
                raise ConnectionResetError
        s.trouble.append(dead)
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"] > 1 << 19)
        down[0] = True
        s.trouble.insert(0, lambda r, h: down[0] and s.say(h, 502) is None)
        note = until(lambda: self.get(ds, did)["note"])
        self.assertIn("Trying again", note)
        self.assertEqual(self.get(ds, did)["state"], "running")
        down[0], s.speed = False, None
        s.trouble.clear()
        self.same(self.wait(ds, did, "done")["path"], self.big)

    def test_no_room(self):
        ds, usage = self.downloads(), namedtuple("usage", "total used free")
        with mock.patch.object(D.shutil, "disk_usage", lambda p: usage(10 << 30, 0, 1 << 20)):
            with self.assertRaisesRegex(H.HubError, r"needs 3\.\d MB; 1\.\d MB are free\. Make 2\.\d MB more room") as e:
                ds.add("hf", "acme/Big-GGUF", "Q8_0")
            self.assertEqual((e.exception.code, ds.list(), self.left()), ("disk", [], []))
            m = self.hub.model("hf", "acme/Big-GGUF")
            self.assertIn("too little", m["choices"][-1]["disk"])
        real, full = open, [True]

        class Full:
            """The drive fills up while it is written to."""

            def __init__(self, fh):
                self.fh = fh

            def __getattr__(self, k):
                return getattr(self.fh, k)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.fh.close()

            def write(self, b):
                if full[0] and self.fh.tell() > 1 << 19:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return self.fh.write(b)
        with mock.patch.object(D, "open", lambda p, m="r", *a, **k: Full(real(p, m, *a, **k)) if m == "r+b" else real(p, m, *a, **k), create=True):
            did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
            d = self.wait(ds, did, "failed")
            self.assertIn("drive is full", d["error"])
            self.assertEqual(d["code"], "disk")
            self.assertGreater(d["done"], 0)
            full[0] = False
            ds.resume(did)
            self.same(self.wait(ds, did, "done")["path"], self.big)
        for number, words in ((errno.EFBIG, "FAT32"), (errno.EACCES, "allowed to write"), (errno.ENODEV, "another drive"), (errno.EINVAL, "failed")):
            self.assertIn(words, str(D._drive_trouble(OSError(number, "x"), Path("x"))))

    def test_changed_at_its_source(self):
        s, ds, new = self.stub, self.downloads(), noise((3 << 20) + 5, 9)
        s.speed = 1 << 20
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"] > 1 << 19)
        ds.pause(did)
        until(lambda: did not in ds.runs)
        repo = s.hf["acme/Big-GGUF"]
        repo.commit, repo.files["big-Q8_0.gguf"] = "d" * 40, new              # the old version is gone, with its storage addresses
        s.tickets.clear()
        s.speed = None
        ds.resume(did)
        self.same(self.wait(ds, did, "done")["path"], new)
        self.assertEqual(self.left(), ["acme/Big-GGUF/big-Q8_0.gguf"])
        # Only the text beside it was changed: what is here is kept.
        did = ds.add("hf", "acme/Big-GGUF", "Q4_0")["id"]
        self.wait(ds, did, "done")
        s.hf["acme/New"] = Repo({"n-Q8_0.gguf": self.big})
        s.speed = 1 << 20
        did = ds.add("hf", "acme/New", "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"] > 1 << 20)
        ds.pause(did)
        until(lambda: did not in ds.runs)
        s.hf["acme/New"].commit, s.speed, before = "e" * 40, None, sum(r["sent"] for r in s.asked("/store/"))
        s.tickets.clear()
        ds.resume(did)
        self.same(self.wait(ds, did, "done")["path"], self.big)
        self.assertLess(sum(r["sent"] for r in s.asked("/store/")) - before, len(self.big) - (1 << 19))
        # It is gone altogether.
        s.hf["acme/Gone"] = Repo({"n-Q8_0.gguf": noise(1 << 19, 3)})
        ds.hub.offer("hf", "acme/Gone", "Q8_0")
        del s.hf["acme/Gone"]
        did = ds.add("hf", "acme/Gone", "Q8_0")["id"]
        d = self.wait(ds, did, "failed")
        self.assertEqual(d["code"], "missing")
        ds.remove(did)
        self.assertFalse([p for p in self.left() if "Gone" in p])

    def test_damaged_on_the_way(self):
        s, ds = self.stub, self.downloads()
        s.damage = 1
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        self.same(self.wait(ds, did, "done")["path"], self.big)
        s.damage = 99
        did = ds.add("hf", "acme/Big-GGUF", "Q4_0")["id"]
        d = self.wait(ds, did, "failed")
        self.assertIn("arrived damaged twice", d["error"])
        self.assertEqual(self.left(), ["acme/Big-GGUF/big-Q8_0.gguf"])
        s.damage = 0
        ds.resume(did)
        self.wait(ds, did, "done")

    def test_two_at_a_time(self):
        s, ds = self.stub, self.downloads()
        s.speed = 1 << 20
        for i in range(3):
            s.hf[f"acme/N{i}"] = Repo({"model-Q8_0.gguf": noise(1 << 20, i)})
        ids = [ds.add("hf", f"acme/N{i}", "Q8_0")["id"] for i in range(3)]
        self.assertEqual([self.get(ds, i)["state"] == "waiting" for i in ids], [False, False, True])
        self.assertEqual([d["id"] for d in ds.list()], ids[::-1])
        ds.pause(ids[0])
        self.wait(ds, ids[2], "running", "done")                              # its turn comes
        ds.resume(ids[0])
        for i, did in enumerate(ids):
            self.same(self.wait(ds, did, "done")["path"], noise(1 << 20, i))

    def test_the_same_name_twice(self):
        s, ds, gg = self.stub, self.downloads(), "application/vnd.cncf.model.weight.v1.gguf"
        s.speed = 2 << 20
        for tag, seed in (("a-q8_0", 1), ("b-q8_0", 2), ("c-q8_0", 3)):
            s.push("same", tag, [("model.gguf", noise(1 << 19, seed), gg)])
        ids = [ds.add("docker", "ai/same", t)["id"] for t in ("a-q8_0", "b-q8_0")]
        a, b = (self.wait(ds, i, "done")["path"] for i in ids)
        self.assertNotEqual(a, b)
        c = self.wait(ds, ds.add("docker", "ai/same", "c-q8_0")["id"], "done")["path"]
        for p, seed in ((a, 1), (b, 2), (c, 3)):
            self.same(p, noise(1 << 19, seed))
        # A file with this name that somebody else put there is never overwritten; the very same one is taken as it is.
        d = self.models / "acme" / "Big-GGUF"
        d.mkdir(parents=True)
        (d / "big-Q8_0.gguf").write_bytes(b"mine")
        (d / "big-Q4_0.gguf").write_bytes(noise(1 << 20, 4))
        s.speed = None
        for q in ("Q8_0", "Q4_0"):
            p = Path(self.wait(ds, ds.add("hf", "acme/Big-GGUF", q)["id"], "done", "failed")["path"] or "")
            if q == "Q8_0":
                self.same(p, self.big)
                self.same(d / "big-Q8_0.gguf", b"mine")
            else:
                self.assertEqual(p.parent, d)

    def test_closed_in_the_middle_of_the_end(self):
        """What has its name already is known again, and what lies in the way isn't touched."""
        s, ds = self.stub, self.downloads()
        parts = {f"m-Q8_0-0000{i}-of-00002.gguf": noise(300_000, i) for i in (1, 2)}
        s.hf["acme/Split"] = Repo({**parts, "config.json": b'{"a": 1}', "model.safetensors": noise(400_000, 7), "tokenizer.json": b"{}"})
        did = ds.add("hf", "acme/Split", "Q8_0")["id"]
        d = self.wait(ds, did, "done")
        ds.stop()
        file, folder = self.data / "downloads" / f"{did}.json", Path(d["path"]).parent
        kept = state(file)
        kept["state"] = "running"
        for f in kept["files"]:
            f["named"] = False                                                # as if the last thing before the power went was a file getting its name
        Path(kept["files"][0]["path"]).rename(kept["files"][0]["part"])
        file.write_text(json.dumps(kept))
        n = len(s.asked("/store/"))
        ds = self.downloads()
        self.assertEqual(self.wait(ds, did, "done")["path"], d["path"])
        self.assertEqual((sorted(p.name for p in folder.iterdir()), len(s.asked("/store/"))), (sorted(parts), n))
        # The same config.json is there already, but another model.safetensors: then all of it goes to a folder of its own.
        there = self.models / "acme" / "Split-original"
        there.mkdir()
        (there / "config.json").write_bytes(b'{"a": 1}')
        (there / "model.safetensors").write_bytes(b"other")
        d = self.wait(ds, ds.add("hf", "acme/Split", "safetensors")["id"], "done")
        self.assertEqual({p.name for p in Path(d["path"]).iterdir()}, {"config.json", "model.safetensors", "tokenizer.json"})
        self.assertNotEqual(Path(d["path"]), there)
        self.same(there / "model.safetensors", b"other")

    def test_names_that_lead_elsewhere(self):
        s, ds = self.stub, self.downloads()
        s.hf["acme/Evil"] = Repo({"../../evil-Q8_0.gguf": noise(999), "config.json": b"{}", "model.safetensors": b"x" * 99, "C:\\evil-Q4_0.gguf": noise(99)})
        s.push("evil", "q8_0", [("..\\..\\evil-Q8_0.gguf", noise(9999), "application/vnd.cncf.model.weight.v1.gguf")])
        about = ds.hub.about("hf", "acme/Evil")
        for o in about["offers"]:
            if o["kind"] == "gguf":
                self.assertTrue(all(p.parent == self.models / "acme" / "Evil" for p in ds.hub.paths(about, o)))      # only its last part counts
        for source, repo in (("hf", "acme/Evil"), ("docker", "ai/evil")):
            for o in ds.hub.about(source, repo)["offers"]:
                with contextlib.suppress(H.HubError):
                    self.wait(ds, ds.add(source, repo, o["id"])["id"], "done", "failed")
        outside = [p for p in self.tmp.rglob("*evil*") if self.models not in p.parents]
        self.assertEqual(outside, [])
        for repo in ("../x", "a/../b", "a/b/c", "a b/c", "/etc/x", "a/..", ".hidden/x"):
            with self.assertRaises(H.HubError, msg=repo):
                ds.add("hf", repo, "Q8_0")

    def test_a_server_that_sends_files_only_whole(self):
        s, ds = self.stub, self.downloads()
        s.ranges, s.speed = False, 8 << 20
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        self.same(self.wait(ds, did, "done")["path"], self.big)

    @needs_helper
    def test_a_link(self):
        s, ds, whole = self.stub, self.downloads(), toy(words=60000)
        s.web["/web/my model-Q8_0.gguf"] = whole, '"v1"'
        url = f"{s.url}/web/my%20model-Q8_0.gguf"
        m = self.hub.model("url", url)
        self.assertEqual([(c["id"], c["size"], c["supported"]) for c in m["choices"]], [("Q8_0", len(whole), True)])
        s.speed = 1 << 20
        did = ds.add("url", url, "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"] > 1 << 18)
        s.web["/web/my model-Q8_0.gguf"] = whole[:-64] + bytes(64), '"v2"'    # another file of the same length: only its mark tells
        s.speed = None
        d = self.wait(ds, did, "done")
        self.assertEqual(Path(d["path"]).read_bytes()[-64:], bytes(64))
        self.assertEqual(Path(d["path"]).name, "my model-Q8_0.gguf")
        s.web["/web/page.gguf"] = noise(4000), None                           # no checksum, so it is looked at whether it is a model at all
        d = self.wait(ds, ds.add("url", f"{s.url}/web/page.gguf", "page")["id"], "failed")
        self.assertIn("damaged", d["error"])
        with self.assertRaisesRegex(H.HubError, "answered 404"):
            self.hub.model("url", f"{s.url}/web/nothing.gguf")

    def test_a_model_in_several_files(self):
        s, ds = self.stub, self.downloads()
        parts = {f"m-Q8_0-0000{i}-of-00003.gguf": noise(700_000, i) for i in (1, 2, 3)}
        orig = {"config.json": b'{"architectures": ["LlamaForCausalLM"]}', "model.safetensors": noise(400_000, 7), "tokenizer.json": b"{}" * 20000, "vocab.json": b""}
        s.hf["acme/Split"] = Repo({**parts, **orig})
        d = self.wait(ds, ds.add("hf", "acme/Split", "Q8_0")["id"], "done")
        there = lambda folder: {p.name: sha(p.read_bytes()) for p in Path(folder).iterdir()}  # noqa: E731
        self.assertEqual(there(Path(d["path"]).parent), {k: sha(v) for k, v in parts.items()})
        self.assertTrue(d["path"].endswith("00001-of-00003.gguf"))
        d = self.wait(ds, ds.add("hf", "acme/Split", "safetensors")["id"], "done")
        self.assertEqual(there(d["path"]), {k: sha(v) for k, v in orig.items()})      # small files without a sha256 are checked by git's checksum
        self.assertEqual(Path(d["path"]).name, "Split-original")              # beside .gguf files the picker wouldn't see it
        self.assertEqual(git(b"what is up, doc?"), "bd9dbf5aae1a3862dd1526723246b20206e5fc37")
        ds.remove(d["id"], files=True)
        self.assertEqual(len(self.left()), 3)
        self.assertFalse(Path(d["path"]).exists())

    def test_removed_while_it_runs(self):
        s, ds = self.stub, self.downloads()
        s.speed = 1 << 20
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"])
        ds.remove(did)
        self.assertEqual(ds.list(), [])
        until(lambda: not self.models.exists() or not list(self.models.iterdir()))       # and nothing is left of it
        until(lambda: not list((self.data / "downloads").glob("*.json")))
        with self.assertRaisesRegex(H.HubError, "isn’t in the list"):
            ds.resume(did)

    def test_a_folder_that_is_gone(self):
        s, ds = self.stub, self.downloads()
        s.speed = 1 << 20
        did = ds.add("hf", "acme/Big-GGUF", "Q8_0")["id"]
        until(lambda: self.get(ds, did)["done"] > 1 << 19)
        ds.pause(did)
        until(lambda: did not in ds.runs)
        away = self.tmp / "away"
        self.models.rename(away)                                              # as when a drive is unplugged
        ds.resume(did)
        self.assertIn("another drive", self.wait(ds, did, "failed")["error"])
        shutil.rmtree(self.models, True)
        away.rename(self.models)
        s.speed = None
        ds.resume(did)
        self.same(self.wait(ds, did, "done")["path"], self.big)

    def test_a_damaged_list(self):
        (self.data / "downloads").mkdir(parents=True)
        for name, text in (("a.json", "{"), ("b.json", "[]"), ("c.json", '{"version": 1, "id": "c", "state": "running", "files": [{}]}')):
            (self.data / "downloads" / name).write_text(text)
        self.assertEqual(self.downloads().list(), [])


# ============================================================================================================ the token
class Tokens(Base):
    def test_where_it_is_from(self):
        self.assertEqual(H.token(), (None, None))
        cache = self.home / ".cache" / "huggingface"
        cache.mkdir(parents=True)
        (cache / "token").write_text("hf_fromthetools\n")
        self.assertEqual(H.token(), ("hf_fromthetools", "huggingface"))
        os.environ["HF_TOKEN"] = "hf_fromtheenvironment"
        self.assertEqual(H.token(), ("hf_fromtheenvironment", "environment"))
        file = self.data / "credentials.json"
        self.data.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"fireworks": {"FIREWORKS_API_KEY": "k" * 20}}))
        H.save_token("  hf_typedbyhand ")
        self.assertEqual(H.token(), ("hf_typedbyhand", "file"))
        self.assertEqual(json.loads(file.read_text())["fireworks"], {"FIREWORKS_API_KEY": "k" * 20})       # the others' keys are still there
        if os.name != "nt":
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        H.save_token(None)
        self.assertEqual(H.token(), ("hf_fromtheenvironment", "environment"))
        self.assertNotIn("hf_typed", file.read_text())
        for bad in ("two words here", "hf_\nx-header: 1", "é" * 20, "x"):
            with self.assertRaises(H.HubError):
                H.save_token(bad)


# ============================================================================================================ the routes
class Routes(Base):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient

        from periscope import server
        from periscope.engine import Engine
        self.E, routes_hub._made = Engine(str(self.data)), {}
        self.patch(server, "E", self.E, create=True)
        self.app = server.app
        self.client = TestClient(server.app, base_url="http://127.0.0.1")
        gemma = self.tmp / "tiny.gguf"
        write_tiny_gemma(str(gemma), name="Tiny")
        self.addCleanup(lambda: [d.stop() for _, d in routes_hub._made.values()])
        self.stub.hf["acme/Tiny-GGUF"] = Repo({"tiny-F32.gguf": gemma.read_bytes(), "big-Q8_0.gguf": noise(2 << 20)})

    def ok(self, r):
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def state(self, did):
        return next(d for d in self.ok(self.client.get("/hub/downloads")) if d["id"] == did)

    def test_from_the_search_to_the_open_model(self):
        with self.client as c:
            self.assertEqual(self.ok(c.get("/hub/search", params={"q": "tiny"}))["models"][0]["repo"], "acme/Tiny-GGUF")
            m = self.ok(c.get("/hub/model", params={"source": "hf", "repo": "acme/Tiny-GGUF"}))
            c1 = next(x for x in m["choices"] if x["id"] == "F32")
            self.assertEqual((c1["supported"], c1["fits"], c1["have"], c1["n_params"] > 10000), (True, "memory", False, True))
            self.assertEqual(self.ok(c.get("/busy")), {"busy": False})
            did = self.ok(c.post("/hub/download", json={"source": "hf", "repo": "acme/Tiny-GGUF", "choice": "F32", "open": True}))["id"]
            d = until(lambda: (d := self.state(did))["state"] in ("done", "failed") and d)
            self.assertEqual(d["error"], None)
            until(lambda: self.E.status["state"] in ("ready", "error"))
            self.assertEqual(self.E.status["state"], "ready", self.E.status)
            self.assertEqual(self.E.model_info["path"], d["path"])
            m = self.ok(c.get("/hub/model", params={"source": "hf", "repo": "acme/Tiny-GGUF"}))
            self.assertEqual([(x["id"], x["path"]) for x in m["choices"] if x["have"]], [("F32", d["path"])])
            mine = [x for x in self.ok(c.get("/models")) if x.get("path") == d["path"]]
            self.assertEqual([x["where"] for x in mine], ["Downloaded"])       # the picker finds it by itself
            r = c.post(f"/hub/downloads/{did}/remove", json={"files": True})
            self.assertEqual((r.status_code, "is open" in r.json()["error"]), (400, True))
            self.ok(c.post(f"/hub/downloads/{did}/remove"))
            self.assertTrue(Path(d["path"]).exists())

    def test_what_was_opened_meanwhile_stays(self):
        calls, d = [], {"id": "1", "kind": "gguf", "path": "x.gguf", "asked": None}
        E = types.SimpleNamespace(opened=3, model=object(), status={"state": "ready"}, load=lambda name, path: calls.append(path))
        asked = routes_hub._now(E)
        routes_hub._open(E, {**d, "asked": asked})
        self.assertEqual(len(calls), 1)
        E.opened = 4                                                          # another model has been opened since
        routes_hub._open(E, {**d, "asked": asked})
        routes_hub._open(E, {**d, "asked": "another start:4"})
        self.assertEqual(len(calls), 1)
        E.model = None
        routes_hub._open(E, {**d, "asked": "another start:4"})
        routes_hub._open(E, {**d, "kind": "safetensors", "asked": routes_hub._now(E)})
        self.assertEqual(len(calls), 2)

    def test_it_goes_on_with_the_server(self):
        self.stub.speed = 1 << 20
        with self.client as c:
            did = self.ok(c.post("/hub/download", json={"repo": "acme/Tiny-GGUF", "choice": "Q8_0"}))["id"]
            until(lambda: self.state(did)["done"] > 1 << 18)
            self.assertEqual(self.ok(c.get("/busy")), {"busy": True})             # the app keeps the computer awake
        file = self.data / "downloads" / f"{did}.json"
        self.assertEqual(state(file)["state"], "running")
        self.stub.speed = None
        with self.client:                                                     # nobody asks for anything
            until(lambda: state(file)["state"] == "done")
        self.same(self.models / "acme" / "Tiny-GGUF" / "big-Q8_0.gguf", noise(2 << 20))

    def test_pages_from_elsewhere_get_nothing(self):
        for method, path in (("GET", "/hub/downloads"), ("GET", "/hub/token"), ("GET", "/hub/search"), ("POST", "/hub/download"), ("POST", "/hub/folder")):
            r = self.client.request(method, path, headers={"Origin": "https://evil.example"}, json={} if method == "POST" else None)
            self.assertEqual(r.status_code, 403, path)
        r = self.client.post("/hub/token", content='{"token": "hf_aaaaaaaaaaaa"}', headers={"Content-Type": "text/plain"})
        self.assertGreaterEqual(r.status_code, 400)
        self.assertEqual(self.stub.seen, [])

    def test_token(self):
        c, t = self.client, self.stub.token
        self.assertEqual(self.ok(c.get("/hub/token"))["set"], False)
        r = c.post("/hub/token", json={"token": "hf_" + "n" * 30})
        self.assertEqual((r.status_code, "doesn’t know this token" in r.text), (400, True))
        self.assertEqual(self.ok(c.get("/hub/token"))["set"], False)          # one that doesn't work isn't kept
        r = c.post("/hub/token", json={"token": f" {t}\n"})
        self.assertEqual({k: self.ok(r)[k] for k in ("set", "from", "works")}, {"set": True, "from": "file", "works": True})
        for text in (r.text, c.get("/hub/token").text, c.get("/hub/downloads").text, c.get("/hub/model", params={"repo": "acme/Tiny-GGUF"}).text):
            self.assertNotIn(t[:12], text)
        self.assertEqual(self.ok(c.post("/hub/token", json={"token": None}))["set"], False)

    def test_folder(self):
        c, other = self.client, self.tmp / "other"
        self.assertEqual(self.ok(c.get("/hub/folder"))["folder"], str(self.models))
        self.assertEqual(c.post("/hub/folder", json={"folder": str(other)}).status_code, 400)
        other.mkdir()
        self.assertEqual(self.ok(c.post("/hub/folder", json={"folder": str(other)}))["folder"], str(other))
        did = self.ok(c.post("/hub/download", json={"repo": "acme/Tiny-GGUF", "choice": "F32"}))["id"]
        d = until(lambda: (d := self.state(did))["state"] in ("done", "failed") and d)
        self.assertEqual(Path(d["path"]), other / "acme" / "Tiny-GGUF" / "tiny-F32.gguf")
        self.assertIn(d["path"], [m.get("path") for m in self.ok(c.get("/models"))])
        self.assertEqual(self.ok(c.post("/hub/folder", json={"folder": None}))["folder"], str(self.models))

    def test_errors_are_plain(self):
        for path, params in (("/hub/model", {"repo": "acme/Nothing"}), ("/hub/model", {"repo": "../x"}), ("/hub/model", {"repo": "a/b", "source": "ftp"}), ("/hub/search", {"q": "x", "source": "y"})):
            r = self.client.get(path, params=params)
            self.assertEqual((r.status_code, list(r.json())), (400, ["error"]), r.text)
        self.assertEqual(self.client.post("/hub/downloads/nothing/pause").status_code, 400)


if __name__ == "__main__":
    unittest.main()
