"""periscope-graph (engine/native), the program that asks llama.cpp what a model computes, and graph/llama.py, which drives it.

Opens small models written here, big ones that are holes in the disk (193 GB, 135 GB and 36 GB, with every weight of
the real shape), split ones, broken ones and hostile ones; crashes and hangs the program on purpose; and compares its
tokens with those of the models' own tokenizers.

    python native/build.py && python tests/graph_native_test.py       (from engine/; or PERISCOPE_GRAPH=the program)
    PERISCOPE_TINY=FOLDER ...  also every one of llama.cpp's tiny models: `python native/build.py tests FOLDER` writes
                               them (1.4 GB)
    LLAMA_CPP=FOLDER ...       llama.cpp's source, for its vocabularies and chat templates (else the one build.py fetched)
    DEVICE=mps ...             run the recordings on Apple's GPU
"""
import gc
import os
import random
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from periscope import tokenizer as own  # noqa: E402
from periscope.gguf_io import GGUFSet, import_gguf  # noqa: E402
from periscope.graph import llama  # noqa: E402
from periscope.graph.llama import Chat, Llama, LlamaError, Tokenizer, why_not  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402

gguf = import_gguf()
Q = gguf.GGMLQuantizationType
DEVICE = os.environ.get("DEVICE", "cpu")
TINY = os.environ.get("PERISCOPE_TINY")
SOURCE = Path(os.environ.get("LLAMA_CPP", HERE.parent / "native" / "build" / "llama.cpp"))
POSIX = os.name != "nt"
torch.set_num_threads(1)
try:
    llama.program()
    MISSING = None
except LlamaError as e:
    MISSING = str(e)
needs_program = unittest.skipIf(MISSING, MISSING)


# ------------------------------------------------------------------------------------------------------ models to open
def put(w, key, v):
    """One key of a GGUF: the kind of number follows from the value (whole numbers are u32, lists of them i32)."""
    if isinstance(v, bool):
        w.add_bool(key, v)
    elif isinstance(v, int):
        w.add_uint32(key, v)
    elif isinstance(v, float):
        w.add_float32(key, v)
    elif isinstance(v, str):
        w.add_string(key, v)
    elif ".ple." in key and "layers" not in key:                       # (llama.cpp wants these as u64)
        w.add_key_value(key, v, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    else:
        w.add_array(key, v)


def write(path, arch, meta, tensors=None, shapes=(), parts=1, whole=True):
    """A GGUF with these keys ("x" is "arch.x"; "tokenizer.x" stays) and weights: `tensors` {name: array}, or `shapes`
    [(name, ggml shape, type)] whose numbers are a hole in the file (nothing of it is written). `parts`: split it."""
    def size(shape, t):
        block, n = gguf.GGML_QUANT_SIZES[t]
        return int(np.prod(shape, dtype=np.int64)) // block * n

    def pad(n):
        return (n + 31) // 32 * 32
    if tensors:
        shapes = [(k, a.shape[::-1], Q.F32) for k, a in tensors.items()]
    total, groups, had = sum(pad(size(s, t)) for _, s, t in shapes), [[]], 0
    for x in shapes:
        if len(groups) < parts and had >= total * len(groups) / parts:
            groups.append([])
        groups[-1].append(x)
        had += pad(size(x[1], x[2]))
    out = []
    for i, group in enumerate(groups):
        p = Path(path) if parts == 1 else Path(path).with_name(f"{Path(path).stem}-{i + 1:05d}-of-{parts:05d}.gguf")
        w = gguf.GGUFWriter(str(p), arch)
        if i == 0:
            for k, v in meta.items():
                put(w, k if k.startswith(("tokenizer.", "general.")) else f"{arch}.{k}", v)
        if parts > 1:
            w.add_uint16("split.no", i)
            w.add_uint16("split.count", parts)
            w.add_int32("split.tensors.count", len(shapes))
        for name, shape, t in group:
            block, n = gguf.GGML_QUANT_SIZES[t]
            row = tuple(shape[::-1])
            w.add_tensor_info(name, row if block == 1 else (*row[:-1], row[-1] // block * n),
                              np.dtype(np.float32 if block == 1 else np.uint8), size(shape, t), raw_dtype=t)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        w.close()
        start = pad(p.stat().st_size)
        if whole:
            os.truncate(p, start + sum(pad(size(s, t)) for _, s, t in group))
        if tensors:
            with open(p, "r+b") as f:
                for name, shape, t in group:
                    f.seek(start)
                    f.write(tensors[name].astype(np.float32).tobytes())
                    start += pad(size(shape, t))
        out.append(p)
    return out if parts > 1 else out[0]


def words(n):
    """A vocabulary of n made-up tokens with as many merges, so that opening takes as long as with a real one."""
    tokens = [chr(0x100 + i) if i < 256 else f"t{i:06d}" for i in range(n)]
    tokens[-1] = "<|im_end|>"
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": [1] * (n - 1) + [3], "tokenizer.ggml.eos_token_id": n - 1,
            "tokenizer.ggml.merges": [f"t{i:06d} {'abcdef'[i % 6]}{i}" for i in range(n)]}


def mamba(path, L=2, D=32, V=64):
    """A small state space model: its memory can't go back."""
    r, inner = np.random.default_rng(0), 2 * D
    t = {"token_embd.weight": r.normal(0, .1, (V, D)), "output_norm.weight": np.ones(D)}
    for i in range(L):
        t |= {f"blk.{i}.{k}": v for k, v in {
            "attn_norm.weight": np.ones(D), "ssm_in.weight": r.normal(0, .1, (2 * inner, D)),
            "ssm_conv1d.weight": r.normal(0, .1, (inner, 4)), "ssm_conv1d.bias": np.zeros(inner),
            "ssm_x.weight": r.normal(0, .1, (4 + 16, inner)), "ssm_dt.weight": r.normal(0, .1, (inner, 4)),
            "ssm_dt.bias": np.zeros(inner), "ssm_a": -np.ones((inner, 8)), "ssm_d": np.ones(inner),
            "ssm_out.weight": r.normal(0, .1, (D, inner))}.items()}
    return write(path, "mamba", {"block_count": L, "context_length": 512, "embedding_length": D, "feed_forward_length": 0,
                                 "attention.head_count": 0, "attention.layer_norm_rms_epsilon": 1e-5, "vocab_size": V,
                                 "ssm.conv_kernel": 4, "ssm.inner_size": inner, "ssm.state_size": 8, "ssm.time_step_rank": 4,
                                 "tokenizer.ggml.model": "none"}, tensors=t)


def layers(groups):
    return [(f"blk.{i}.{name}", shape, t) for where, group in groups for i in where for name, shape, t in group]


def qwen3_235b(path, parts):
    """Qwen3-235B-A22B at Q6_K: 193 GB."""
    D, E, F, V, L, t, f = 4096, 128, 1536, 151936, 94, Q.Q6_K, Q.F32
    each = [("attn_norm.weight", (D,), f), ("attn_q.weight", (D, 8192), t), ("attn_k.weight", (D, 512), t),
            ("attn_v.weight", (D, 512), t), ("attn_output.weight", (8192, D), t), ("attn_q_norm.weight", (128,), f),
            ("attn_k_norm.weight", (128,), f), ("ffn_norm.weight", (D,), f), ("ffn_gate_inp.weight", (D, E), f),
            ("ffn_gate_exps.weight", (D, F, E), t), ("ffn_up_exps.weight", (D, F, E), t), ("ffn_down_exps.weight", (F, D, E), t)]
    return write(path, "qwen3moe", {
        "block_count": L, "embedding_length": D, "context_length": 262144, "feed_forward_length": 12288,
        "attention.head_count": 64, "attention.head_count_kv": 4, "attention.key_length": 128, "attention.value_length": 128,
        "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6, "expert_count": E, "expert_used_count": 8,
        "expert_feed_forward_length": F, **words(V)},
        shapes=[("token_embd.weight", (D, V), t), ("output_norm.weight", (D,), f), ("output.weight", (D, V), t),
                *layers([(range(L), each)])], parts=parts)


def glm(path, parts):
    """GLM-5.3-Flash at Q3_K: 45 layers of linear and compressed attention, 288 experts, 135 GB."""
    D, E, F, V, L, S, t, f = 4096, 288, 2048, 154880, 45, 8192, Q.Q3_K, Q.F32
    full = [i for i in range(L) if i % 4 == 3]
    linear = [i for i in range(L) if i % 4 != 3]
    every = [("attn_norm.weight", (D,), f), ("ffn_norm.weight", (D,), f)]
    for k in ("attn", "ffn"):
        every += [(f"hc_{k}_fn.weight", (4 * D, 24), t), (f"hc_{k}_base.weight", (24,), f), (f"hc_{k}_scale.weight", (3,), f)]
    kda = [(f"ssm_conv1d_{k}.weight", (4, 1, S), f) for k in "qkv"] + [(f"attn_{k}.weight", (D, S), t) for k in "qkv"]
    kda += [("ssm_f_a.weight", (D, 128), f), ("ssm_f_b.weight", (128, S), f), ("ssm_beta.weight", (D, 64), f), ("ssm_a", (64,), f),
            ("ssm_dt.bias", (S,), f), ("ssm_g_a.weight", (D, 128), f), ("ssm_g_b.weight", (128, S), f), ("ssm_norm.weight", (128,), f),
            ("attn_output.weight", (S, D), t)]
    mla = [("attn_q_a_norm.weight", (2048,), f), ("attn_kv_a_norm.weight", (512,), f), ("attn_q_a.weight", (D, 2048), t),
           ("attn_q_b.weight", (2048, 16384), t), ("attn_kv_a_mqa.weight", (D, 512), t), ("attn_k_b.weight", (256, 512, 64), t),
           ("attn_v_b.weight", (512, 192, 64), t), ("attn_output.weight", (12288, D), t), ("indexer.k_norm.weight", (128,), f),
           ("indexer.k_norm.bias", (128,), f), ("indexer.proj.weight", (D, 64), f), ("indexer.attn_k.weight", (D, 128), f),
           ("indexer.attn_q_b.weight", (2048, S), t), ("indexer_compressor_gate.weight", (D, 128), f),
           ("indexer_compressor_ape.weight", (128, 4), f)]
    dense = [("ffn_gate.weight", (D, 12288), t), ("ffn_up.weight", (D, 12288), t), ("ffn_down.weight", (12288, D), t)]
    moe = [("ffn_gate_inp.weight", (D, E), f), ("exp_probs_b.bias", (E,), f), ("ffn_gate_exps.weight", (D, F, E), t),
           ("ffn_up_exps.weight", (D, F, E), t), ("ffn_down_exps.weight", (F, D, E), t), ("ffn_gate_shexp.weight", (D, F), t),
           ("ffn_up_shexp.weight", (D, F), t), ("ffn_down_shexp.weight", (F, D), t)]
    return write(path, "glm5-next", {
        "block_count": L, "embedding_length": D, "context_length": 1048576, "feed_forward_length": 12288,
        "leading_dense_block_count": 3, "expert_count": E, "expert_used_count": 8, "expert_shared_count": 1, "expert_gating_func": 2,
        "expert_feed_forward_length": F, "attention.head_count": 64, "attention.head_count_kv": [int(i % 4 == 3) for i in range(L)],
        "attention.recurrent_layers": [int(i % 4 != 3) for i in range(L)], "attention.key_length": 512, "attention.value_length": 512,
        "attention.layer_norm_epsilon": 1e-5, "attention.layer_norm_rms_epsilon": 1e-5, "attention.q_lora_rank": 2048,
        "attention.kv_lora_rank": 512, "attention.key_length_mla": 256, "attention.value_length_mla": 192, "rope.dimension_count": 0,
        "attention.indexer.head_count": 64, "attention.indexer.key_length": 128, "attention.indexer.top_k": 131072,
        "attention.indexer.kpool": 4, "attention.indexer.kpool_select_tail": True, "attention.indexer.types": [1] * L,
        "hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 2, "hyper_connection.epsilon": 1e-6,
        "ssm.conv_kernel": 4, "kda.head_dim": 128, "kda.gate_lower_bound": -5.0, "token_shift_count": 2, **words(V)},
        shapes=[("token_embd.weight", (D, V), t), ("output_norm.weight", (D,), f), ("output.weight", (D, V), t),
                *layers([(range(L), every), (linear, kda), (full, mla), (range(3), dense), (range(3, L), moe)])], parts=parts)


def qwen4_35b(path, parts):
    """Qwen4 35B-A3B at Q4_K with its table of 208 million word pairs: 36 GB."""
    D, E, F, V, L, t, f = 2048, 256, 512, 248320, 40, Q.Q4_K, Q.F32
    full = [i for i in range(L) if i % 4 == 3]
    linear = [i for i in range(L) if i % 4 != 3]
    every = [("ffn_gate_inp.weight", (D, E), f), ("ffn_gate_exps.weight", (D, F, E), t), ("ffn_up_exps.weight", (D, F, E), t),
             ("ffn_down_exps.weight", (F, D, E), t), ("ffn_gate_inp_shexp.weight", (D,), f), ("ffn_gate_shexp.weight", (D, F), t),
             ("ffn_up_shexp.weight", (D, F), t), ("ffn_down_shexp.weight", (F, D), t)]
    for k in ("attn", "ffn"):
        every += [(f"hc_{k}_norm.weight", (D, 4), f), (f"hc_{k}_up.weight", (320, 4 * D), f), (f"hc_{k}_down.weight", (4 * D, 320), f),
                  (f"hc_{k}_inject.weight", (4 * D, 4), f)]
    delta = [("attn_qkv.weight", (D, 12288), t), ("attn_gate.weight", (D, 4096), t), ("ssm_conv1d.weight", (4, 12288), f),
             ("ssm_dt.bias", (32,), f), ("ssm_a", (32,), f), ("ssm_beta.weight", (D, 32), f), ("ssm_alpha.weight", (D, 32), f),
             ("ssm_norm.weight", (128,), f), ("ssm_out.weight", (4096, D), t)]
    attention = [("attn_q.weight", (D, 8192), t), ("attn_k.weight", (D, 512), t), ("attn_v.weight", (D, 512), t),
                 ("attn_output.weight", (4096, D), t), ("attn_q_norm.weight", (256,), f), ("attn_k_norm.weight", (256,), f),
                 ("indexer.q_proj.weight", (D, 2048), t), ("indexer.k_proj.weight", (D, 128), t), ("indexer.q_norm.weight", (128,), f),
                 ("indexer.k_norm.weight", (128,), f)]
    pairs = [("ple_key.weight", (D, 4 * D), t), ("ple_value.weight", (D, D), t), ("ple_norm_key.weight", (D, 4), f),
             ("ple_norm_query.weight", (D, 4), f), ("ple_norm_conv.weight", (D, 4), f), ("ple_conv1d.weight", (4, 1, 4 * D), f)]
    return write(path, "qwen4exp", {
        "block_count": L, "embedding_length": D, "context_length": 262144, "feed_forward_length": 5632, "expert_count": E,
        "expert_used_count": 10, "expert_feed_forward_length": F, "expert_shared_feed_forward_length": F, "attention.head_count": 16,
        "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
        "attention.layer_norm_rms_epsilon": 1e-5, "attention.recurrent_layers": [int(i % 4 != 3) for i in range(L)],
        "attention.compress_ratios": [4] * L, "attention.indexer.head_count": 16, "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 131072, "rope.dimension_count": 64, "rope.dimension_sections": [11, 11, 10, 0],
        "hyper_connection.count": 4, "hyper_connection.low_rank": 320, "embedding_length_per_layer_input": 128,
        "ple.layers": [0], "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4, "ple.eos_token_id": 0,
        "ple.layer_multipliers": [1, 3, 5], "ple.head_offsets": [i * 13_000_000 for i in range(16)],
        "ple.head_vocab_sizes": [13_000_000 - i for i in range(16)], "token_shift_count": 2, "ssm.conv_kernel": 4,
        "ssm.inner_size": 4096, "ssm.state_size": 128, "ssm.time_step_rank": 32, "ssm.group_count": 32, **words(V)},
        shapes=[("token_embd.weight", (D, V), t), ("output.weight", (D, V), Q.Q6_K), ("output_hc_norm.weight", (D, 4), f),
                ("output_hc_down.weight", (4 * D, 320), f), ("output_hc_up.weight", (320, 4 * D), f),
                ("per_layer_token_embd.weight", (128, 208_000_000), Q.Q4_0),
                *layers([(range(L), every), (linear, delta), (full, attention), ([0], pairs)])], parts=parts)


def alive(pid):
    """Whether a process is there and not just a dead one nobody asked after."""
    p = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(p.stdout.strip()) and not p.stdout.strip().startswith("Z")


def gone(pid, seconds=10):
    end = time.time() + seconds
    while alive(pid) and time.time() < end:
        time.sleep(0.05)
    return not alive(pid)


def weights(path):
    have = {t.name: torch.from_numpy(np.array(t.data)) for t in gguf.GGUFReader(str(path)).tensors}
    return lambda name: have[name].float().to(DEVICE) if have[name].is_floating_point() else have[name].long().to(DEVICE)


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="periscope-graph-test-")
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name).resolve()

    def open(self, path, **kw):
        m = Llama(path, **kw)
        self.addCleanup(m.close)
        return m

    def fails(self, *say):
        """A LlamaError whose text holds each of these and nothing only a programmer would want."""
        case = self

        class Check:
            def __enter__(self):
                self.ctx = case.assertRaises(LlamaError)
                self.ctx.__enter__()
                return self

            def __exit__(self, *exc):
                r = self.ctx.__exit__(*exc)
                self.text = str(self.ctx.exception)
                for s in say:
                    case.assertIn(s, self.text)
                case.assertNotIn("Traceback", self.text)
                return r
        return Check()


class Finding(Case):
    def test_where_the_program_is(self):
        exe = llama.EXE
        with mock.patch.dict(os.environ, {"PERISCOPE_GRAPH": str(self.dir / "nowhere")}), self.fails("PERISCOPE_GRAPH", "nowhere"):
            llama.program()
        (self.dir / exe).write_bytes(b"")
        with mock.patch.dict(os.environ, {"PERISCOPE_GRAPH": str(self.dir / exe)}):
            self.assertEqual(llama.program(), str(self.dir / exe))
        clean = {k: v for k, v in os.environ.items() if k != "PERISCOPE_GRAPH"}
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "executable", str(self.dir / "periscope-engine")):
            self.assertEqual(llama.program(), str(self.dir / exe))                          # next to the packaged engine
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(llama, "__file__", str(self.dir / "p/graph/llama.py")):
            with self.fails("Install Periscope again"):         # the Windows download: the engine's source without build.py
                llama.program()
            (self.dir / "native").mkdir()
            (self.dir / "native" / "build.py").write_text("")
            with self.fails("isn't built yet", "build.py", sys.executable):
                llama.program()
            with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(sys, "executable", str(self.dir / "sub/engine")), \
                    self.fails("Install Periscope again"):
                llama.program()

    @needs_program
    def test_it_says_which_llama_cpp_it_is(self):
        said = re.search(r'^TAG = "(.*)"$.*?^COMMIT = "(.*?)"', (HERE.parent / "native" / "build.py").read_text(encoding="utf-8"), re.M | re.S)
        self.assertEqual(llama.version(), " ".join(said.groups()))

    def test_a_program_that_does_not_start(self):
        write_tiny_gemma(self.dir / "g.gguf", layers=1)
        bad = self.dir / "bad.exe"
        bad.write_bytes(b"not a program")
        with mock.patch.dict(os.environ, {"PERISCOPE_GRAPH": str(bad)}), self.fails("can't start"):
            Llama(self.dir / "g.gguf")
        if POSIX:
            bad.write_text("#!/bin/sh\necho hello\nexit 7\n")
            bad.chmod(0o755)
            with mock.patch.dict(os.environ, {"PERISCOPE_GRAPH": str(bad)}), self.fails("can't open"):
                Llama(self.dir / "g.gguf")

    def test_the_licence_is_there(self):
        text = (HERE.parent / "native" / "LICENSE-llama.cpp.txt").read_text(encoding="utf-8")
        self.assertIn("MIT", text)
        if (SOURCE / "LICENSE").is_file():
            self.assertIn((SOURCE / "LICENSE").read_text(encoding="utf-8").strip(), text)


@needs_program
class Recording(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.gemma = write_tiny_gemma(str(cls.dir / "gemma.gguf"), layers=3)

    def test_what_it_says_about_a_model(self):
        m = self.open(self.gemma)
        i = m.info
        self.assertEqual((i["arch"], i["name"], i["layers"], i["vocab_size"], i["n_embd"], i["n_ctx_train"], i["n_ctx"]),
                         ("gemma3", "tiny-gemma", 3, 262, 64, 2048, 4096))
        self.assertEqual((i["causal"], i["memory"], i["recurrent"], i["diffusion"], i["encoder"], i["writes"], i["why_not"], i["unused"]),
                         (True, True, False, False, False, True, None, []))
        self.assertEqual(i["files"], [str(Path(self.gemma).resolve())])
        file = GGUFSet.open(self.gemma)
        self.assertEqual(set(i["tensors"]), set(file.tensors))
        for name, t in i["tensors"].items():
            self.assertEqual([n for n in t["ne"] if n != 1], [n for n in file.tensors[name].shape if n != 1], name)
        self.assertIsNone(why_not(self.gemma))

    def test_a_step(self):
        m = self.open(self.gemma, n_ctx=64)
        s = m.step([5, 6, 7], "last")
        g = s.graph["tensors"]
        self.assertEqual((s.n_tokens, s.pos, m.pos), (3, 0, 3))
        self.assertEqual([t["i"] for t in g], list(range(len(g))))
        uses = {}
        for t in g:
            self.assertTrue(all(-1 <= j < t["i"] for j in t["src"]), t)                      # made from what came before
            if "view" in t:
                self.assertLess(t["view"], t["i"])
                self.assertNotIn("view", g[t["view"]])                                       # always a root
            elif t["op"] == "NONE":
                uses.setdefault(t["use"], []).append(t)
        self.assertEqual({t["name"] for t in uses["weight"]}, set(m.info["tensors"]))
        self.assertEqual({t["type"] for t in uses["state"]}, {"f32"})
        self.assertEqual(len({t["name"] for t in uses["state"]}), 2 * 3)                     # a k and a v cache for each layer
        at = 0
        for t in uses["input"]:
            self.assertEqual(t["at"], at)
            at += (t["size"] + 63) // 64 * 64
        self.assertEqual(at, len(s.blob))
        read = {t["name"]: np.frombuffer(s.blob, {"i32": np.int32, "i64": np.int64, "f32": np.float32}[t["type"]],
                                         t["size"] // (8 if t["type"] == "i64" else 4), t["at"]) for t in uses["input"]}
        self.assertEqual(read["inp_tokens"].tolist(), [5, 6, 7])
        self.assertEqual(read["inp_pos"].tolist(), [0, 1, 2])
        self.assertEqual(g[s.graph["logits"]]["ne"][:2], [262, 1])                           # the last token's
        patterns = [t for t in g if t["op"] == "SOFT_MAX"]
        self.assertEqual(len(patterns), 3)                                                   # attention can be looked at

        one, two = m.step([8]), m.step([9])
        self.assertIs(one.graph, two.graph)                                                  # the same shape: sent once
        self.assertNotEqual(one.blob, two.blob)
        self.assertEqual((one.pos, two.pos, m.pos), (3, 4, 5))
        self.assertIsNot(one.graph, s.graph)
        every = m.step([1, 2], "all")
        self.assertEqual(every.graph["tensors"][every.graph["logits"]]["ne"][:2], [262, 2])
        self.assertIsNone(m.step([1, 2], "none").graph["logits"])

    def test_back_and_again(self):
        m = self.open(self.gemma, n_ctx=64)
        a, b = m.step([5, 6, 7]), m.step([8])
        self.assertTrue(m.rewind(3))
        self.assertEqual(m.pos, 3)
        again = m.step([8])
        self.assertIs(again.graph, b.graph)
        self.assertEqual(again.blob, b.blob)
        self.assertTrue(m.rewind(100))                                                        # nothing to do
        self.assertEqual(m.pos, 4)
        self.assertTrue(m.rewind(0))
        self.assertEqual(m.step([5, 6, 7]).blob, a.blob)
        m.clear()
        self.assertEqual(m.pos, 0)
        first = m.step([5, 6, 7])
        self.assertIs(first.graph, a.graph)
        self.assertEqual(first.blob, a.blob)
        m.clear()                                                                              # read in one go or in pieces
        for t in (5, 6, 7):
            m.step([t], "none")
        self.assertEqual(m.step([8]).blob, b.blob)
        m.clear()                                                                              # or without being told about it
        m.skip([5, 6]), m.skip([7])
        self.assertEqual(m.pos, 3)
        again = m.step([8])
        self.assertIs(again.graph, b.graph)
        self.assertEqual((again.blob, again.pos), (b.blob, 3))
        for ids, say in (([], "no tokens"), ([262], "token 262 is not in"), ([1] * 253, "longer than the 256")):
            with self.fails(say):
                m.skip(ids)
        self.assertEqual(m.step([8]).pos, 4)

    def test_a_memory_that_cannot_go_back(self):
        m = self.open(mamba(self.dir / "mamba.gguf"), n_ctx=64)
        self.assertTrue(m.info["recurrent"])
        a = m.step([1, 2, 3])
        m.step([4])
        self.assertFalse(m.rewind(3))
        self.assertEqual(m.pos, 4)                                                             # nothing changed
        m.step([5])
        m.clear()
        self.assertEqual(m.step([1, 2, 3]).blob, a.blob)

    def test_old_graphs_are_let_go(self):
        m = self.open(self.gemma, n_ctx=64)
        a = m.step([1, 2])
        with mock.patch.object(llama, "KEEP_TENSORS", 1):
            m.clear()
            m.step([1, 2, 3])
            self.assertEqual(len(m._graphs), 1)
            m.clear()
            b = m.step([1, 2])
        self.assertIsNot(a.graph, b.graph)
        self.assertNotEqual(a.graph["id"], b.graph["id"])                                      # an id never means two graphs
        self.assertEqual({**a.graph, "id": 0}, {**b.graph, "id": 0})
        self.assertEqual(a.blob, b.blob)

    def test_what_it_refuses(self):
        m = self.open(self.gemma, n_ctx=256)
        m.step([1, 2])
        for ids, say in (([], "no tokens"), ([262], "token 262 is not in this model's vocabulary of 262"), ([-1], "token -1"),
                         ([1] * 255, "longer than the 256 tokens"), ([2 ** 40], "no tokens of this model"), (["x"], "no tokens of this model")):
            with self.fails(say):
                m.step(ids)
        with self.fails("last, all or none"):
            m.step([1], "some")
        self.assertEqual(m.step([3]).pos, 2)                                                    # and the text is still there
        m.close()
        with self.fails("closed"):
            m.step([1])

    def test_where_adapters_go(self):
        m = self.open(self.gemma, n_ctx=64)
        m.step([1, 2])
        got = m.lora_targets()
        matrices = {f"blk.{i}.{k}.weight" for i in range(3) for k in
                    ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
        self.assertEqual(got, matrices)                    # not token_embd: Gemma's is its output too, where llama.cpp fails
        self.assertEqual(m.step([3]).pos, 2)                                                    # the text is still there

    def test_numbers(self):
        """What was recorded, computed here, gives llama.cpp's own logits."""
        from periscope.graph.run import Program, run
        for path in (self.gemma, mamba(self.dir / "m.gguf")):
            with Llama(path, n_ctx=64) as m, Llama(path, n_ctx=64, mode="real") as real:
                state, w = {}, weights(path)
                for ids, outputs in (([1, 2, 3, 4, 5], "all"), ([6], "last"), ([7, 8], "last"), ([9], "last")):
                    s, want = m.step(ids, outputs), np.frombuffer(real.step(ids, outputs).blob, np.float32)
                    p = Program(s.graph)
                    got = run(p, w, s.blob, state, DEVICE)[p.logits].float().cpu().numpy().reshape(-1)
                    self.assertLess(float(((got - want) ** 2).mean() / want.var()), 1e-6)     # (llama.cpp's GELU is a coarse table)

    def test_what_llama_cpp_computed_on_the_way(self):
        m, real = self.open(self.gemma, n_ctx=64), self.open(self.gemma, n_ctx=64, mode="real")
        g = m.step([1, 2]).graph["tensors"]
        real.watch(["l_out-1", "kq_soft_max-0"])
        seen = real.step([1, 2]).seen
        self.assertEqual([t["name"] for t in seen], ["kq_soft_max-0", "l_out-1"])
        for t in seen:
            self.assertEqual(t["ne"], next(x["ne"] for x in g if x["name"] == t["name"]))
            self.assertEqual(len(t["data"]), 4 * int(np.prod(t["ne"])))
        pattern = np.frombuffer(seen[0]["data"], np.float32).reshape(seen[0]["ne"][::-1])
        np.testing.assert_allclose(pattern.sum(-1), 1, atol=1e-5)

    def test_odd_names(self):
        for name in ("a b (1).gguf", "Ünï 日本 😀.gguf", "quote'\"$HOME.gguf" if POSIX else "quote'.gguf"):
            p = self.dir / name
            p.write_bytes(Path(self.gemma).read_bytes())
            self.assertIsNone(why_not(p))
        link = self.dir / "link.gguf"
        try:
            link.symlink_to(self.gemma)
        except OSError:
            return
        self.assertIsNone(why_not(link))

    def test_from_many_threads(self):
        m, wrong = self.open(self.gemma, n_ctx=2048), []

        def ask(k):
            for n in range(20):
                text = f"thread {k} says {n} " * (k + 1)
                if b"".join(m.pieces(m.tokenize(text))).decode() != text or m.step([k]).n_tokens != 1:
                    wrong.append((k, n))
        threads = [threading.Thread(target=ask, args=(k,)) for k in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((wrong, m.pos), ([], 120))


@needs_program
class Big(Case):
    """Only holes in the disk, but every weight has the place, the type and the shape of the real model's."""

    @unittest.skipUnless(POSIX, "Windows writes out the holes in a file")
    def test_opens_in_seconds_with_little_memory(self):
        for make, parts, gb, experts in ((qwen3_235b, 4, 193, 94), (glm, 5, 135, 42), (qwen4_35b, 1, 36, 40)):
            with self.subTest(make.__name__):
                files = make(self.dir / f"{make.__name__}.gguf", parts)
                files = files if parts > 1 else [files]
                self.assertEqual(sum(p.stat().st_size for p in files) // 10 ** 9, gb)
                self.assertLess(sum(p.stat().st_blocks for p in files) * 512, 30e6)
                t = time.time()
                m = self.open(files[-1])                                                       # any part will do
                took = time.time() - t
                self.assertAlmostEqual(m.info["n_bytes"] / 1e9, gb, delta=1)
                self.assertEqual((m.info["unused"], len(m.info["files"])), ([], parts))
                t = time.time()
                first, one, two = m.step([1] * 512), m.step([1]), m.step([1])
                steps = time.time() - t
                self.assertIs(one.graph, two.graph)
                self.assertEqual(sum(x["op"] == "MUL_MAT_ID" for x in one.graph["tensors"]), 3 * experts)
                self.assertEqual({x["name"] for x in one.graph["tensors"] if x.get("use") == "weight"}, set(m.info["tensors"]))
                kb = int(subprocess.run(["ps", "-o", "rss=", "-p", str(m._proc.pid)], capture_output=True, text=True).stdout)
                self.assertLess(took, 20)
                self.assertLess(steps, 20)
                self.assertLess(kb, 700_000)
                self.assertIn("blk.5.ffn_down_exps.weight", m.lora_targets())
                print(f"\n  {make.__name__}: {gb} GB opened in {took:.2f} s, 514 tokens in {steps:.2f} s, "
                      f"{len(first.graph['tensors'])} tensors, {kb // 1024} MB", end="", flush=True)
                m.close()
                for p in files:
                    p.unlink()

    def test_a_long_text(self):
        m = self.open(write_tiny_gemma(str(self.dir / "g.gguf")), n_ctx=200_000)
        self.assertEqual(m.info["n_ctx"] % 256, 0)
        self.assertGreaterEqual(m.info["n_ctx"], 200_000)
        m.step([1] * 3000, "none")
        m.step([1] * 3000, "none")
        self.assertEqual(m.step([1]).pos, 6000)


@needs_program
class Files(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.good = write_tiny_gemma(str(cls.dir / "good.gguf"), layers=2)
        cls.bytes = Path(cls.good).read_bytes()

    def save(self, data, name="broken.gguf"):
        p = self.dir / name
        p.write_bytes(data)
        return p

    def split(self, stem="split"):
        t = {x.name: np.array(x.data) for x in gguf.GGUFReader(self.good).tensors}
        meta = {"block_count": 2, "embedding_length": 64, "feed_forward_length": 96, "attention.head_count": 4,
                "attention.head_count_kv": 2, "attention.key_length": 16, "attention.value_length": 16,
                "attention.layer_norm_rms_epsilon": 1e-6, "attention.sliding_window": 32, "context_length": 2048,
                "rope.freq_base": 10000.0, "vocab_size": 262, "tokenizer.ggml.model": "none"}
        return write(self.dir / f"{stem}.gguf", "gemma3", meta, tensors=t, parts=3)

    def test_a_model_in_parts(self):
        parts = self.split()
        want = self.open(self.good, n_ctx=64, mode="real").step([1, 2, 3], "all").blob
        for one in parts:                                                                        # any of them opens it all
            m = self.open(one, n_ctx=64, mode="real")
            self.assertEqual(m.step([1, 2, 3], "all").blob, want)
            self.assertEqual(self.open(one).info["files"], [str(p) for p in parts])
        odd = [p.rename(self.dir / f"{n}.gguf") for p, n in zip(parts, ("first part", "b", "c"))]
        self.assertEqual(len(self.open(odd).info["tensors"]), len(GGUFSet.open(self.good).tensors))   # in names of any kind
        with self.fails("don't belong together"):
            Llama([odd[0], odd[2], odd[1]])
        with self.fails("belong together"):
            Llama(odd[:2])

    def test_a_part_is_missing(self):
        parts = self.split("gap")
        parts[1].unlink()
        with self.fails("3 files, and 1 of them is missing", parts[1].name):
            Llama(parts[0])

    def test_no_model_at_all(self):
        for path, say in ((self.dir / "nothing.gguf", "can't read"), (self.dir, "a folder"), (self.save(b""), "not a GGUF"),
                          (self.save(b"PK\x03\x04" + bytes(100)), "not a GGUF")):
            with self.fails(say):
                Llama(path)
            self.assertIn(say, why_not(path))

    def test_cut_short(self):
        for n in (4, 5, 23, 24, 200, 2000, 5000):
            with self.fails("The file is damaged. Download it again"):
                Llama(self.save(self.bytes[:n]))
        for n in (len(self.bytes) - 1000, len(self.bytes) // 2):
            with self.fails("cut short", "Download it again"):
                Llama(self.save(self.bytes[:n]))

    def test_what_is_wrong_is_said(self):
        def model(arch="gemma3", drop=(), more=None, shape=None, **meta):
            m = {"block_count": 1, "embedding_length": 64, "feed_forward_length": 96, "attention.head_count": 4,
                 "attention.head_count_kv": 2, "attention.key_length": 16, "attention.value_length": 16, "vocab_size": 262,
                 "attention.layer_norm_rms_epsilon": 1e-6, "attention.sliding_window": 32, "context_length": 2048,
                 "tokenizer.ggml.model": "none", **meta}
            t = {x.name: np.zeros(x.data.shape) for x in gguf.GGUFReader(self.good).tensors if "blk.1." not in x.name}
            t |= more or {}
            t = {k: np.zeros(shape[k]) if shape and k in shape else v for k, v in t.items() if k not in drop}
            return write(self.dir / "wrong.gguf", arch, {k: v for k, v in m.items() if k not in drop and v is not None}, tensors=t)
        self.assertIsNone(why_not(model()))
        with self.fails("“llama9”", "doesn't know", "newer Periscope"):
            Llama(model("llama9"))
        with self.fails("sees pictures"):
            Llama(model("clip"))
        with self.fails("no weights called “blk.0.ffn_up.weight”"):
            Llama(model(drop=("blk.0.ffn_up.weight",)))
        with self.fails("“blk.0.attn_q.weight” have the shape 64 × 63, where this kind of model needs 64 × 64", "damaged"):
            Llama(model(shape={"blk.0.attn_q.weight": (63, 64)}))
        with self.fails("lacks “gemma3.embedding_length”"):
            Llama(model(drop=("embedding_length",)))
        with self.fails("(“martian”)", "doesn't know"):
            Llama(model(**{"tokenizer.ggml.model": "martian"}))
        with self.fails("a way (“martian”)"):
            Llama(model(**{**words(262), "tokenizer.ggml.pre": "martian"}))
        with self.fails("can't open wrong.gguf", "check inside llama.cpp failed"):
            Llama(model(block_count=2 ** 31 - 1))
        extra = {f"odd \"name\"\n{i}": np.zeros(8) for i in range(3)}                             # it isn't told what they're for
        with self.fails("It holds", "newer Periscope"):
            Llama(model(more=extra))

    def test_models_that_do_not_write(self):
        for facts, say in (({"arch": "t5", "encoder": True, "writes": True}, "writes with another"),
                           ({"arch": "bert", "encoder": False, "writes": False}, "doesn't write text")):
            self.assertIn(say, llama._unfit(facts))
        self.assertIsNone(llama._unfit({"arch": "llama", "encoder": False, "writes": True}))

    def test_damaged_anywhere(self):
        """Bytes changed at random in the part that is read: it opens, or it says why not; it never hangs or takes Periscope along."""
        r = random.Random(7)
        head = self.bytes.rfind(b"output_norm.weight") + 200
        ends = Counter()
        for k in range(120):
            b, kind, at = bytearray(self.bytes), k % 4, r.randrange(8, head)
            if kind == 0:
                b = b[:at]
            elif kind == 1:
                b[at:at + 8] = struct.pack("<Q", r.choice((0, 1, 2 ** 31, 2 ** 40, 2 ** 63, 2 ** 64 - 1)))
            else:
                for _ in range(1 if kind == 2 else 10):
                    b[r.randrange(8, head)] = r.randrange(256)
            try:
                with Llama(self.save(b), n_ctx=64) as m:
                    m.step([1, 2])
                    m.vocab()
                    Tokenizer(m).chat_prompt("hi")
                    m.lora_targets()
                ends["opens"] += 1
            except LlamaError as e:
                ends["says why"] += 1
                self.assertGreater(len(str(e)), 40)
        self.assertGreater(ends["says why"], 40)


@needs_program
class Trouble(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = write_tiny_gemma(str(cls.dir / "g.gguf"), layers=1)

    def test_a_crash_is_a_sentence(self):
        m = self.open(self.model, n_ctx=64)
        first = m.step([1, 2])
        for kind, say in (("assert", "a check inside llama.cpp failed"), ("memory", "llama.cpp crashed" if POSIX else "ended")):
            pid = m._proc.pid
            with self.fails(say):
                m._ask("crash", kind)
            if POSIX:
                self.assertTrue(gone(pid))
            self.assertEqual(m.pos, 0)
            with self.fails(say, "The text read so far is lost"):                                # not quietly from the middle
                m.step([3])
            self.assertEqual(m.tokenize("a"), m.tokenize("a"))                                   # a new program answers
            m.clear()
            again = m.step([1, 2])
            self.assertEqual((again.pos, again.blob), (0, first.blob))
            self.assertNotEqual(again.graph["id"], first.graph["id"])
            self.assertEqual({**again.graph, "id": 0}, {**first.graph, "id": 0})

    @unittest.skipUnless(POSIX, "stops a program with a signal")
    def test_a_program_that_is_stuck_or_killed(self):
        m = self.open(self.model, n_ctx=64)
        pid = m._proc.pid
        os.kill(pid, signal.SIGSTOP)
        with mock.patch.object(llama, "ANSWER_SECONDS", 2), self.fails("gave no answer for 2 seconds"):
            m.tokenize("hello")
        self.assertTrue(gone(pid))
        self.assertTrue(m.tokenize("hello"))
        said = m.tokenize("hello")

        def end():
            os.kill(m._proc.pid, signal.SIGKILL)
            m._proc.wait()
        end()                                                              # as macOS ends idle programs when memory is short
        self.assertEqual(m.tokenize("hello"), said)
        end()
        self.assertEqual(m.step([1, 2]).pos, 0)                            # nothing was read: nothing is lost
        end()
        with self.fails("memory ran out"):
            m.step([3])
        self.assertTrue(m.lost)
        m.clear()
        m.step([1, 2])
        end()
        self.assertEqual(m.tokenize("hello"), said)                        # and the text it had read isn't taken for read
        self.assertTrue(m.alive and m.lost)
        with self.fails("read again from its start"):
            m.step([3])
        m.clear()
        self.assertEqual((m.lost, m.step([1, 2]).pos), (False, 0))

    @unittest.skipUnless(POSIX, "asks ps")
    def test_nothing_stays_behind(self):
        m = Llama(self.model)
        pid = m._proc.pid
        self.assertTrue(alive(pid))
        m.close()
        m.close()
        self.assertFalse(alive(pid))
        m = Llama(self.model)
        pid = m._proc.pid
        del m                                                                                     # forgotten without a word
        gc.collect()
        self.assertTrue(gone(pid))
        with self.assertRaises(LlamaError):
            Llama(self.save_broken())
        left = subprocess.run(["ps", "-o", "stat=,command=", "--ppid", str(os.getpid())] if sys.platform == "linux" else
                              ["ps", "-ax", "-o", "ppid=,stat=,command="], capture_output=True, text=True).stdout
        if sys.platform != "linux":
            left = "\n".join(x for x in left.splitlines() if x.split()[0] == str(os.getpid()))
        self.assertNotIn("periscope-graph", left)

    def save_broken(self):
        p = self.dir / "broken.gguf"
        p.write_bytes(Path(self.model).read_bytes()[:3000])
        return p

    @unittest.skipUnless(POSIX, "asks ps")
    def test_it_ends_when_periscope_does(self):
        code = ("import sys, os, time; from periscope.graph.llama import Llama; m = Llama(sys.argv[1]); print(m._proc.pid, flush=True)\n"
                "sys.stdin.read()")
        p = subprocess.Popen([sys.executable, "-c", code, self.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             cwd=HERE.parent)
        pid = int(p.stdout.readline())
        self.assertTrue(alive(pid))
        p.kill()                                                                                  # no time to say goodbye
        p.wait()
        p.stdin.close()
        p.stdout.close()
        self.assertTrue(gone(pid))

    def test_settings_of_the_shell_do_not_matter(self):
        want = self.open(self.model, n_ctx=64).step([1, 2])
        with mock.patch.dict(os.environ, {"LLAMA_GRAPH_REUSE_DISABLE": "1", "LLAMA_SET_ROWS": "0", "GGML_SCHED_DEBUG": "2"}):
            got = self.open(self.model, n_ctx=64).step([1, 2])
        self.assertEqual(got.blob, want.blob)

    def test_nonsense_on_the_line(self):
        for said in (b"\n", b"open\n", b"step last -5\n", b"open 0 graph 0\n", b"open x graph 1\nz", b"x" * 9000 + b"\n",
                     b"step last 99999999999999999\n"):
            p = subprocess.run([llama.program()], input=said, capture_output=True, timeout=30)
            self.assertIn(p.returncode, (0, 2, 3), said)
            for line in p.stdout.splitlines()[:1]:
                self.assertTrue(line.startswith(b"error "), line)


TEXTS = ["Hello, world!", "  two  spaces\n\n\ttab", "naïve café — “quotes” … 12345 3.14", "日本語のテスト。한국어 العربية हिन्दी",
         "👩‍👩‍👧‍👦🏳️‍🌈 \U0001F600", "def f(x):\n    return x**2  # comment\n", "a" * 300, "\r\n\r\n x", "' s 'S 'LL don't", " ", "\0", "\ufffd\u200b"]


@needs_program
class Words(Case):
    def test_as_periscopes_own(self):
        path = write_tiny_gemma(str(self.dir / "g.gguf"), layers=1)
        t, old = Tokenizer(path), own.make_tokenizer(GGUFSet.open(path))
        self.addCleanup(t.llama.close)
        for name in ("vocab_size", "tokens", "vocab", "special", "bos_id", "bos_text", "eos", "stop_ids"):
            self.assertEqual(getattr(t, name), getattr(old, name), name)
        for text in [*TEXTS, "<bos><start_of_turn>user\nHi<end_of_turn>\n", ""]:
            self.assertEqual(t.encode(text), old.encode(text), text)
            self.assertEqual(t.doc(text), old.doc(text))
            self.assertEqual(t.decode(t.encode(text)), text)
        self.assertEqual([t.piece(i) for i in range(262)], [old.piece(i) for i in range(262)])
        for args in (("Hi",), ("Hi", "Be brief."), ("Hi", None, True)):
            self.assertEqual(t.chat_prompt(*args), old.chat_prompt(*args))                        # (no template in the file)
        self.assertEqual((t.chat.end_of_turn, t.chat.own, t.chat.problem), ("<end_of_turn>", False, None))
        self.assertEqual(t.llama.pieces([2, 40], special=False)[0], b"")
        self.assertEqual(t.llama.tokenize("<bos>", special=False), old.encode("<bo") + old.encode("s>"))
        m = self.open(path)
        self.assertEqual(Tokenizer(m).encode("a t"), m.tokenize("a t"))                           # on a model that is open
        self.assertEqual(m.tokenize("a", bos=True), [2, *m.tokenize("a")])
        with self.fails("vocabulary of this model was opened"):
            t.llama.step([1])

    def test_no_vocabulary(self):
        with self.fails("no vocabulary"):
            Tokenizer(mamba(self.dir / "m.gguf"))

    @unittest.skipUnless((SOURCE / "models").is_dir(), f"llama.cpp's vocabularies aren't here: {SOURCE}")
    def test_real_vocabularies(self):
        """The tokens the models' own tokenizers gave for llama.cpp's test texts (transformers wrote the .out files)."""
        files = sorted((SOURCE / "models").glob("ggml-vocab-*.gguf"))
        self.assertGreater(len(files), 15)
        checked = 0
        for p in files:
            with self.subTest(p.name):
                t = Tokenizer(p)
                texts, want = p.with_suffix(".gguf.inp"), p.with_suffix(".gguf.out")
                if texts.is_file():
                    for text, ids in zip(texts.read_text(encoding="utf-8").split("\n__ggml_vocab_test__\n"), want.read_text().split("\n")):
                        self.assertEqual(t.encode(text), [int(i) for i in ids.split()], text)
                        checked += 1
                if t.type == "BPE":
                    for text in TEXTS:
                        self.assertEqual(t.decode(t.encode(text)), text)
                self.assertTrue(t.stop_ids)
                self.assertTrue(t.stop_ids <= t.special)
                self.assertLess(max(t.stop_ids), t.vocab_size)
                self.assertTrue(t.chat_prompt("Hi").rstrip())
                t.llama.close()
        self.assertGreater(checked, 600)


class Marks:
    """The part of a Tokenizer that Chat looks at."""

    def __init__(self, text, stops, bos="<s>", eos="</s>", add=False):
        self.marks = set(re.findall(r"<[^<>\s'\"]{2,40}>|\[/?[A-Z_]{3,20}\]", text)) | {bos, eos, *stops}
        self.tokens = sorted(self.marks)
        self.vocab = {x: i for i, x in enumerate(self.tokens)}
        self.special = set(range(len(self.tokens)))
        self.bos_token, self.eos_token, self.eos, self.bos_text = bos, eos, self.vocab[eos], bos if add else ""
        self.stop_ids = {self.vocab[x] for x in stops}


ENDS = ("<|im_end|>", "<|return|>", "<end_of_turn>", "<turn|>", "<|eot_id|>", "<|end_of_msg|>", "<|end_of_text|>", "<|END_OF_TURN_TOKEN|>",
        "<｜end▁of▁sentence｜>", "<|user|>", "</s>")
QWEN = ("{%- if messages[0].role == 'system' %}{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}{%- endif %}"
        "{%- for m in messages %}{%- if m.role != 'system' %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>' + '\\n' }}"
        "{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}%s{%- endif %}")


class Talk(Case):
    """Chat templates. (None of these needs the program.)"""

    def chat(self, template, **kw):
        return Chat("x", Marks((template or "") + "<|im_start|>", ENDS, **kw), template)

    def test_thinking(self):
        switch = "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
        always = "{{- '<think>\\n' }}"
        effort = "{%- if reasoning_effort == 'none' %}{{- 'QUICK' }}{%- endif %}"
        for tail, on, off in ((switch, "assistant\n", "<think>\n\n</think>\n\n"), (always, "<think>\n", "<think>\n\n</think>\n\n"),
                              ("{{- '<|START_THINKING|>' }}", "<|START_THINKING|>", "<|START_THINKING|><|END_THINKING|>"),
                              ("{{- '[THINK]' }}", "[THINK]", "[THINK][/THINK]"), (effort, "assistant\n", "assistant\nQUICK"),
                              ("", "assistant\n", "assistant\n")):
            c = self.chat(QWEN.replace("%s", tail))
            self.assertTrue(c.own)
            self.assertTrue(c.render("Hi", None, True).endswith(on), c.render("Hi", None, True))
            self.assertTrue(c.render("Hi").endswith(off), c.render("Hi"))
            self.assertEqual(c.end_of_turn, "<|im_end|>")

    def test_a_system_message(self):
        c = self.chat(QWEN.replace("%s", ""))
        self.assertEqual(c.render("Hi", "Be brief."), "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")
        c.default_system = "From the Modelfile"
        self.assertIn("From the Modelfile", c.render("Hi"))
        self.assertNotIn("From the Modelfile", c.render("Hi", "Mine"))
        none = self.chat("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}[{{ m.role }}] {{ m.content }}</s>{% endfor %}")
        self.assertEqual(none.render("Hi", "Be brief."), "[user] Be brief.\n\nHi</s>")               # goes into the question
        self.assertEqual(none.end_of_turn, "</s>")

    def test_the_start_token(self):
        for t in (QWEN, "{{ bos_token }}" + QWEN):
            self.assertEqual(self.chat(t.replace("%s", ""), add=True).render("Hi").count("<s>"), 1)

    def test_a_turn_that_ends_in_several_marks(self):
        c = self.chat("{% for m in messages %}<|open|>{{ m.role }}<|sep|>{{ m.content }}<|close|>{{ m.role }}<|sep|><|end_of_msg|>{% endfor %}")
        self.assertEqual(c.end_of_turn, "<|close|>assistant<|sep|><|end_of_msg|>")

    def test_no_template_or_a_bad_one(self):
        c = self.chat(None)
        self.assertEqual((c.own, c.problem), (False, None))
        self.assertIn("<|im_start|>user\nHi", c.render("Hi"))
        for bad in ("{% if %}", "{{ nothing.at.all }}", "{{ raise_exception('never') }}", "{% for x in range(10 ** 12) %}{% endfor %}",
                    "{{ 'x' * 10 ** 12 }}", "{{ [0] * 999999999 }}", "{{ 9 ** 999999999 }}", "{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}",
                    "{{ ''.__class__.__mro__[1].__subclasses__()[0]() }}", "{{ messages.append({}) }}", "{% include '/etc/passwd' %}"):
            t = time.time()
            c = self.chat(bad)
            self.assertLess(time.time() - t, 5)
            self.assertFalse(c.own, bad)
            self.assertIn("own chat template doesn't work", c.problem)
            self.assertIn("<|im_start|>user\nHi", c.render("Hi"))

    def test_as_the_hand_written_ones(self):
        folder = SOURCE / "models" / "templates"
        if not folder.is_dir():
            self.skipTest(f"llama.cpp's chat templates aren't here: {folder}")
        from periscope.strands import render_dialog
        for name, arch, bos in (("Qwen4-35B-A3B", "qwen4exp", ""), ("Qwen3.5-4B", "qwen35", ""), ("google-gemma-2-2b-it", "gemma3", "<bos>")):
            text = (folder / f"{name}.jinja").read_text(encoding="utf-8")
            tok = Marks(text, ENDS, bos=bos or "<s>", add=bool(bos))
            new, tok.chat = Chat(arch, tok, text), own.ChatFormat(arch, tok, text if arch == "qwen4exp" else None, None)
            for system in (None, "Be brief."):
                for turns in ([("user", "Hi")], [("user", "Hi"), ("assistant", "Yo."), ("user", "What?")]):
                    self.assertEqual(new.dialog(system, turns), render_dialog(tok, arch, system, turns), name)
                for think in (True, False):
                    self.assertEqual(new.render("Hi", system, think), tok.chat.render("Hi", system, think), name)

    def test_as_transformers_writes_them(self):
        folder = SOURCE / "models" / "templates"
        if not folder.is_dir():
            self.skipTest(f"llama.cpp's chat templates aren't here: {folder}")
        try:
            from transformers.utils.chat_template_utils import _compile_jinja_template
        except ImportError:
            self.skipTest("transformers isn't installed")
        same = 0
        for p in sorted(folder.glob("*.jinja")):
            text = p.read_text(encoding="utf-8")
            c, theirs = self.chat(text), _compile_jinja_template(text)
            for system, turns in ((None, [("user", "Hi")]), ("Be brief.", [("user", "Hi"), ("assistant", "Yo."), ("user", "What?")])):
                said = [{"role": r, "content": x} for r, x in ([("system", system)] if system else []) + turns]
                try:
                    want = theirs.render(messages=said, tools=None, documents=None, add_generation_prompt=True, bos_token="<s>",
                                         eos_token="</s>", enable_thinking=True, thinking=True)
                except Exception:  # noqa: BLE001 - this one needs something else
                    continue
                with self.subTest(p.name):
                    self.assertEqual(c.dialog(system, turns, think=True), want)
                    self.assertTrue(c.dialog(system, turns))
                    same += 1
        self.assertGreater(same, 140)


@needs_program
@unittest.skipUnless(TINY, "Set PERISCOPE_TINY to the folder of llama.cpp's tiny models: python native/build.py tests FOLDER")
class EveryArchitecture(Case):
    def test_all(self):
        """Every tiny model: steps of all kinds, computed here, give llama.cpp's logits; going back does; adapters are found."""
        from periscope.graph.run import Program, run
        files = sorted(Path(TINY).glob("*.gguf"))
        only = [n for n in os.environ.get("MODELS", "").split(",") if n]
        files = [f for f in files if not only or f.stem in only]
        self.assertGreater(len(files), 0 if only else 150)
        for f in files:
            with self.subTest(f.stem), torch.no_grad(), Llama(f, n_ctx=64) as m, Llama(f, n_ctx=64, mode="real") as real:
                w, state, programs = weights(f), {}, {}

                def feed(n, outputs="last"):
                    ids = [(7 * (m.pos + i) + 3) % 128 for i in range(n)]
                    s, want = m.step(ids, outputs), np.frombuffer(real.step(ids, outputs).blob, np.float32).reshape(-1, 128)
                    p = programs.get(s.graph["id"]) or programs.setdefault(s.graph["id"], Program(s.graph))
                    out = run(p, w, s.blob, state, DEVICE)
                    if outputs != "none":
                        got = out[p.logits].float().cpu().numpy().reshape(-1, 128)[-len(want):]     # (CogVLM gives every token's)
                        self.assertLess(float(((got - want) ** 2).mean() / want.var()), 1e-6 if DEVICE == "cpu" else 1e-4)
                self.assertEqual((m.info["unused"], m.info["why_not"]), ([], None))
                for n, outputs in ((6, "all"), (1, "all"), (1, "all"), (3, "last"), (1, "none"), (2, "last"), (1, "last")):
                    feed(n, outputs)
                back = m.rewind(8)
                self.assertEqual(back, real.rewind(8))
                if back:
                    feed(2)
                m.clear(), real.clear(), state.clear()
                feed(5)
                self.assertLessEqual(len(programs), 6)                                              # sent once for each shape
                self.assertGreater(len(m.lora_targets()), 3)
                self.assertTrue(m.lora_targets() <= set(m.info["tensors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
