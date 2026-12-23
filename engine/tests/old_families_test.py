"""Qwen 3.5, Gemma 3 and Granite MoE in Periscope against llama.cpp, on tiny random models written here.

    cd engine && .venv/bin/python -m unittest tests/old_families_test.py -v

What changes between generations of files, and must not change the answer:

- the order of Qwen 3.5's value heads when there are more of them than key heads (the 4B and larger);
- merged projections: attn_qkv_gate and ssm_beta_alpha (llama.cpp's converter since November 2026), attn_qkv
  (its --fuse-qkv), a draft head behind the last layer, an output matrix of its own;
- four dimensions for every tensor, which is what llama-quantize writes;
- the metadata Ollama's Gemma 3 files leave out.

tests/fixtures/old_families.npz holds llama.cpp's logits for these very models and prompt (its CPU backend at commit
d0a75b3, 32-bit caches, flash attention off), and for each family a file written by its llama-quantize (Q4_0) with
llama.cpp's logits for the same weights as floats. `python tests/old_families_test.py record LLAMA_CPP_BIN QDUMP`
makes it again; QDUMP is a program that writes llama.cpp's logits for a list of tokens. (fingerprint_test.py knows those
three files by what Periscope 0.2.0 recorded for them: keep them, or record that again too.)

Periscope keeps its weights as int8. To compare numbers and not rounding, most tests here put exact matrices in the
place of its int8 ones; `AsInt8` runs it as it is. llama.cpp's CPU backend in turn rounds Gemma's GELU: it looks it up in
a table of 16-bit floats. That moves these logits by up to 3e-3, so for Gemma the comparison uses the same table.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from periscope import qwen35, transformer  # noqa: E402
from periscope import strands as S  # noqa: E402
from periscope.gguf_io import GGUFFile, GGUFSet, import_gguf, write_edited_gguf  # noqa: E402
from tiny_model import _byte_tokens  # noqa: E402

gguf = import_gguf()
FIXTURE = HERE / "fixtures" / "old_families.npz"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
V, D, FF, HD = 264, 32, 64, 16         # 64 neurons are 24 groups of 2 and 16 left over, as on the real 0.8B and 27B
HK, HV, DS = 2, 8, 8                   # Qwen 3.5's DeltaNet layers: key heads, value heads, numbers per head
E, TOP = 6, 2                          # Granite: experts, picked per token
TAIL = 16                              # positions whose logits the fixture keeps
LAYERS = {"qwen35": 4, "gemma3": 6, "granitemoe": 3}
KV = {"qwen35": 1, "gemma3": 2, "granitemoe": 2}
QKV = ("attn_q", "attn_k", "attn_v")
META = {
    "qwen35": {"rope.dimension_count": 8, "rope.dimension_sections": [2, 1, 1, 0], "full_attention_interval": 4,
               "ssm.conv_kernel": 4, "ssm.state_size": DS, "ssm.group_count": HK, "ssm.time_step_rank": HV,
               "ssm.inner_size": HV * DS},
    "gemma3": {"rope.freq_base": 1000000.0, "rope.freq_base_swa": 10000.0, "attention.sliding_window": 12,
               "rope.scaling.type": "linear", "rope.scaling.factor": 8.0},
    "granitemoe": {"rope.dimension_count": HD, "expert_count": E, "expert_used_count": TOP, "embedding_scale": 12.0,
                   "residual_scale": 0.22, "attention.scale": 0.05, "logit_scale": 6.0},
}


def tensors(arch: str, layers: int = 0) -> dict[str, np.ndarray]:
    """The weights, every tensor on its own and value heads tiled. RandomState: the same in every numpy version."""
    rng = np.random.RandomState(3)

    def mat(out, inp, s=1.2):
        return (rng.standard_normal((out, inp)) * s / math.sqrt(inp)).astype(np.float32)

    def norm(n):
        return (1 + 0.3 * rng.standard_normal(n)).astype(np.float32)
    H, C = 4, (2 * HK + HV) * DS
    t = {"token_embd.weight": mat(V, D, 1.0), "output_norm.weight": norm(D), "output.weight": mat(V, D)}
    for l in range(layers or LAYERS[arch]):
        b = {"attn_norm": norm(D)}
        if arch == "qwen35" and (l + 1) % 4:
            b |= {"attn_qkv": mat(C, D), "attn_gate": mat(HV * DS, D), "ssm_beta": mat(HV, D), "ssm_alpha": mat(HV, D),
                  "ssm_conv1d": (np.eye(4)[3] + 0.3 * rng.standard_normal((C, 4))).astype(np.float32),
                  "ssm_norm": norm(DS), "ssm_out": mat(D, HV * DS)}
            t[f"blk.{l}.ssm_a"] = -rng.uniform(0.01, 4, HV).astype(np.float32)
            t[f"blk.{l}.ssm_dt.bias"] = (rng.standard_normal(HV) - 2).astype(np.float32)
        else:
            b |= {"attn_q": mat(H * HD * (2 if arch == "qwen35" else 1), D), "attn_k": mat(KV[arch] * HD, D),
                  "attn_v": mat(KV[arch] * HD, D), "attn_output": mat(D, H * HD)}
            if arch != "granitemoe":
                b |= {"attn_q_norm": norm(HD), "attn_k_norm": norm(HD)}
        if arch != "granitemoe":
            b["post_attention_norm"] = norm(D)
        if arch != "qwen35":
            b["ffn_norm"] = norm(D)
        if arch == "gemma3":
            b["post_ffw_norm"] = norm(D)
        if arch == "granitemoe":
            b |= {"ffn_gate_inp": mat(E, D, 3.0), "ffn_gate_exps": np.stack([mat(FF, D) for _ in range(E)]),
                  "ffn_up_exps": np.stack([mat(FF, D) for _ in range(E)]),
                  "ffn_down_exps": np.stack([mat(D, FF) for _ in range(E)])}
        else:
            b |= {"ffn_gate": mat(FF, D), "ffn_up": mat(FF, D), "ffn_down": mat(D, FF)}
        t |= {f"blk.{l}.{k}.weight": v for k, v in b.items()}
    return t


def merge(t: dict, groups: dict) -> dict:
    t = dict(t)
    for l in range(1 + max(int(n.split(".")[1]) for n in t if n.startswith("blk."))):
        for new, parts in groups.items():
            names = [f"blk.{l}.{p}.weight" for p in parts]
            if all(n in t for n in names):
                t[f"blk.{l}.{new}.weight"] = np.concatenate([t.pop(n) for n in names])
    return t


MERGED = {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}


def write(path, arch: str, t: dict | None = None, four_dims=False, tokens=SPECIAL, **changed) -> str:
    """Write the tiny model as a GGUF. `changed`: metadata to replace (None: leave the key out)."""
    t = t or tensors(arch)
    w = gguf.GGUFWriter(str(path), arch=arch)
    w.add_name(f"tiny-{arch}")
    kv = {"block_count": 1 + max(int(n.split(".")[1]) for n in t if n.startswith("blk.")), "context_length": 2048,
          "embedding_length": D, "feed_forward_length": FF, "attention.head_count": 4,
          "attention.head_count_kv": KV[arch], "attention.key_length": HD, "attention.value_length": HD,
          "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 10000.0, **META[arch]}
    for k, v in {**kv, **{k.replace("__", "."): v for k, v in changed.items()}}.items():
        k = f"{arch}.{k}"
        if isinstance(v, list):
            w.add_array(k, v)
        elif v is not None:
            {bool: w.add_bool, float: w.add_float32, int: w.add_uint32, str: w.add_string}[type(v)](k, v)
    toks = tokens + _byte_tokens() + ["Ġt"]
    toks += [f"<unused{i}>" for i in range(V - len(toks))]
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen35")
    w.add_array("tokenizer.ggml.tokens", toks)
    w.add_array("tokenizer.ggml.token_type", [3] * len(tokens) + [1] * 257 + [5] * (V - 257 - len(tokens)))
    w.add_array("tokenizer.ggml.merges", ["Ġ t"])
    w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    for n, a in t.items():
        w.add_tensor(n, a.reshape((1,) * (4 - a.ndim) + a.shape) if four_dims else a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return str(path)


def prompt(n: int = 48) -> list[int]:
    return np.random.RandomState(5).randint(5, 262, n).tolist()


def table_gelu(x, approximate="none", exact=F.gelu):
    """GELU as llama.cpp's CPU backend looks it up (GGML_GELU_FP16)."""
    y = exact(x.half().float(), approximate=approximate).half().float()
    return torch.where(x <= -10, 0.0, torch.where(x >= 10, x, y))


class Exact:
    """A float matrix (or a stack of them) where Periscope would keep int8."""

    def __init__(self, w, device=None):
        self.set(w)

    def set(self, w, device=None):
        self.t = torch.from_numpy(np.array(w, np.float32))
        self.shape = tuple(self.t.shape)

    def full(self, rows=None):
        return self.t if rows is None else self.t[rows]

    def mm(self, *a):
        return a[-1] @ (self.t if len(a) == 1 else self.t[a[0]]).T


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.ref = np.load(FIXTURE)
        cls.ids = prompt()

    def file(self, arch, *a, **kw):
        return write(Path(self.dir.name) / f"{len(os.listdir(self.dir.name))}.gguf", arch, *a, **kw)

    def model(self, path, exact=True, opener=GGUFFile):
        gf = opener.open(str(path))
        make = qwen35.Qwen35 if gf.arch() == "qwen35" else transformer.Transformer
        quiet = lambda *_: None  # noqa: E731
        if not exact:
            return make(gf, "cpu", log=quiet)
        with mock.patch.object(qwen35, "QW", Exact), mock.patch.object(transformer, "QW", Exact), \
                mock.patch.object(transformer, "QW3", Exact):
            return make(gf, "cpu", log=quiet)

    def logits(self, m, step=0):
        st, step = m.new_state(), step or len(self.ids)
        return torch.cat([m.forward(self.ids[i: i + step], st, logits_for="all")[0]
                          for i in range(0, len(self.ids), step)])

    def near(self, a, b, tol):
        a, b = (torch.as_tensor(np.asarray(x.detach() if isinstance(x, torch.Tensor) else x)) for x in (a, b))
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(float((a - b).abs().max()), tol)

    def as_llama_cpp(self, path, key, tol=None, **kw):
        """In one piece and in pieces of seven tokens. The tolerance is what rounding does to each model: moving the
        embeddings by one unit in the last place moves the logits by up to 1e-4 (Qwen 3.5), 8e-4 (Gemma 3, whose table
        has steps), 3e-7 (Granite); the logits spread over 1.2, 1.2 and 0.2."""
        m = self.model(path, **kw)
        tol = tol or {"qwen35": 2e-4, "gemma3": 1.5e-3, "granitemoe": 2e-6}[m.arch]
        with mock.patch.object(transformer.F, "gelu", table_gelu):
            for step in (0, 7):
                self.near(self.logits(m, step)[-TAIL:], self.ref[key], tol)
        return m


class AgainstLlamaCpp(Case):
    def test_each_family(self):
        for arch in LAYERS:
            with self.subTest(arch):
                self.as_llama_cpp(self.file(arch), arch)

    def test_every_layout_of_qwen35(self):
        """The same model as each generation of converters writes it."""
        t = tensors("qwen35")
        draft = {k.replace("blk.3.", "blk.4."): v[::-1].copy() for k, v in t.items() if k.startswith("blk.3.")}
        ollama = {k.replace("ssm_dt.bias", "ssm_dt"): v for k, v in t.items()}
        for name, (w, kv) in {
            "llama.cpp, February 2026": (t, {}),
            "with a draft head, May 2026": ({**t, **draft}, {"nextn_predict_layers": 1}),
            "merged, November 2026": (merge(t, MERGED), {"attention__recurrent_layers": [True, True, True, False]}),
            "merged, --fuse-qkv": (merge(t, {**MERGED, "attn_qkv": QKV}), {"full_attention_interval": None}),
            "Ollama": (ollama, {"ssm__v_head_reordered": True, "attention__head_count_kv": [0, 0, 0, 1]}),
        }.items():
            with self.subTest(name):
                self.as_llama_cpp(self.file("qwen35", w, **kv), "qwen35")

    def test_value_heads_in_the_other_order(self):
        """A file that says its value heads are grouped by key head gives the same answer once they really are; and the
        order matters: read the wrong way, the answer is another one."""
        t = tensors("qwen35")
        heads = [(j % (HV // HK)) * HK + j // (HV // HK) for j in range(HV)]     # grouped place -> its tiled place

        def regroup(a, n):                                                       # rows of n numbers per head
            return a.reshape(HV, n, *a.shape[1:])[heads].reshape(a.shape)
        for k, v in list(t.items()):
            part = k.split(".")[2] if k.startswith("blk.") else ""
            if part in ("ssm_beta", "ssm_alpha", "ssm_a", "ssm_dt"):
                t[k] = regroup(v, 1)
            elif part == "attn_gate":
                t[k] = regroup(v, DS)
            elif part == "ssm_out":
                t[k] = regroup(v.T, DS).T.copy()
            elif part in ("ssm_conv1d",) or part == "attn_qkv":
                qk = 2 * HK * DS
                t[k] = np.concatenate([v[:qk], regroup(v[qk:], DS)])
        self.as_llama_cpp(self.file("qwen35", t, ssm__v_head_reordered=False), "qwen35")
        wrong = self.logits(self.model(self.file("qwen35", t)))[-TAIL:]
        self.assertGreater(float((wrong - torch.from_numpy(self.ref["qwen35"])).abs().max()), 0.1)

    def test_merged_q_k_v(self):
        for arch in ("gemma3", "granitemoe"):
            with self.subTest(arch):
                self.as_llama_cpp(self.file(arch, merge(tensors(arch), {"attn_qkv": QKV})), arch)

    def test_the_output_matrix(self):
        """A model with a matrix of its own uses it, a tied one reads its logits off the embeddings."""
        t = tensors("qwen35")
        own, tied = self.model(self.file("qwen35", t)), dict(t)
        tied["token_embd.weight"], out = t["output.weight"], tied.pop("output.weight")
        m = self.model(self.file("qwen35", tied))
        r = torch.randn(3, D)
        self.near(own.unembed(r), m.unembed(r), 0.0)
        self.near(own.unembed(r), qwen35.rms(r, torch.from_numpy(t["output_norm.weight"]), 1e-6) @ torch.from_numpy(out).T,
                  1e-6)

    def test_gemma3_as_ollama_wrote_it(self):
        """gemma3:4b and larger say nothing about their positions or the norms' epsilon."""
        t = tensors("gemma3", layers=34)
        gone = {f"rope__{k}": None for k in ("freq_base", "freq_base_swa", "scaling__type", "scaling__factor")}
        a = self.model(self.file("gemma3", t))
        b = self.model(self.file("gemma3", t, attention__layer_norm_rms_epsilon=None, **gone))
        c = self.model(self.file("gemma3", t, **gone, **{"rope__global__freq_base": 1e6, "rope__local__freq_base": 1e4}))
        self.near(self.logits(a), self.logits(b), 0.0)
        self.near(self.logits(a), self.logits(c), 0.0)

    def test_gemma3_27b_scales_its_attention_differently(self):
        """Known by its 62 layers, in llama.cpp and here: nothing in the file says it. (So many layers amplify the
        rounding: one unit in the last place of the embeddings comes out as 3e-3 to 6e-3. With the other sizes' scale
        the logits are off by 4.9.)"""
        m = self.as_llama_cpp(self.file("gemma3", tensors("gemma3", layers=62)), "gemma3_27b", tol=1e-2)
        self.assertEqual(m.attn_scale, 1 / math.sqrt(D // 4))
        self.assertNotEqual(m.attn_scale, 1 / math.sqrt(HD))

    def test_what_periscope_cant_run_is_refused(self):
        for arch, kv, word in (("gemma3", {"rope__scaling__type": "yarn"}, "yarn"),
                               ("granitemoe", {"expert_shared_feed_forward_length": 64}, "shared")):
            with self.subTest(word), self.assertRaisesRegex(RuntimeError, word):
                self.model(self.file(arch, **kv))
        with self.assertRaisesRegex(RuntimeError, "separate scales"):
            self.model(self.file("qwen35", {**tensors("qwen35"), "blk.0.ffn_up.scale": np.ones(1, np.float32)}))
        gf = GGUFFile.open(self.file("qwen35"))
        gf.meta["prism.hadamard.version"] = 1
        with self.assertRaisesRegex(RuntimeError, "rotated"):
            qwen35.Qwen35(gf, "cpu")


class FromLlamaQuantize(Case):
    """Files as llama-quantize writes them: four dimensions for every tensor, Q4_0."""

    def test_they_open_and_compute(self):
        for arch in LAYERS:
            with self.subTest(arch):
                p = Path(self.dir.name) / f"{arch}-Q4_0.gguf"
                p.write_bytes(self.ref[f"{arch}_file"].tobytes())
                raw = gguf.GGUFReader(str(p))
                self.assertEqual({len(t.shape) for t in raw.tensors}, {4})
                self.assertIn("Q4_0", {t.tensor_type.name for t in raw.tensors})
                for opener in (GGUFFile, GGUFSet):
                    gf = opener.open(str(p))
                    self.assertEqual({n: tuple(t.shape) for n, t in gf.tensors.items()},
                                     {n: a.shape[::-1] for n, a in tensors(arch).items()})
                    self.as_llama_cpp(p, f"{arch}_quantized", opener=opener)
                self.assertTrue(torch.isfinite(self.logits(self.model(p, exact=False))).all())

    def test_four_dimensions_change_nothing(self):
        for arch in LAYERS:
            for t in (tensors(arch), merge(tensors(arch), {**MERGED, "attn_qkv": QKV} if arch == "qwen35" else {})):
                with self.subTest(arch):
                    self.as_llama_cpp(self.file(arch, t, four_dims=True), arch)


class AsInt8(Case):
    """Periscope as it runs, and what it does with a merged tensor besides running it."""

    def test_int8_is_the_same_model_with_rounded_weights(self):
        """The int8 kernels give what exact arithmetic gives on the same rounded weights, so the comparisons with
        llama.cpp above hold for Periscope as it runs, up to that rounding of the weights."""
        for arch in LAYERS:
            with self.subTest(arch):
                p = self.file(arch)
                a, b = self.model(p, exact=False), self.model(p)
                for n, w in a.W.items():
                    if not isinstance(w, torch.Tensor):
                        self.assertGreater(float((b.W[n].t - torch.from_numpy(w.numpy())).abs().max()), 0)
                        b.W[n] = Exact(w.numpy())
                self.near(self.logits(a), self.logits(b), 2e-4)

    def test_a_component_is_the_same_weights_in_every_layout(self):
        """Zeroing `mixer_slices` of a head does what freezing that head does, merged or not, and the file written with
        those edits keeps its layout."""
        both = {"qwen35": {**MERGED, "attn_qkv": QKV}, "gemma3": {"attn_qkv": QKV}, "granitemoe": {"attn_qkv": QKV}}
        for arch, groups in both.items():
            t = tensors(arch)
            for w in (t, merge(t, groups)):
                p = self.file(arch, w)
                for l in (1, 3) if arch == "qwen35" else (1,):
                    with self.subTest(arch, merged=w is not t, layer=l):
                        m, new = self.model(p), {}
                        for name, axis, a, b in m.mixer_slices(l, 2):
                            x = new.setdefault(name, m.gf.load(name).copy())
                            self.assertGreater(np.abs(x[a:b] if axis == 0 else x[:, a:b]).min(), 0)
                            x[(slice(a, b),) if axis == 0 else (slice(None), slice(a, b))] = 0
                        out = str(Path(self.dir.name) / "edited.gguf")
                        write_edited_gguf(m.gf, out, new)
                        e = self.model(out)
                        self.assertEqual(set(e.gf.tensors), set(w))
                        frozen = m.forward(self.ids, m.new_state(), None, [qwen35.Intervention(l, "mixer", 2)], "all")[0]
                        self.near(self.logits(e), frozen, 2e-5)
                        self.assertGreater(float((frozen - self.logits(m)).abs().max()), 1e-3)

    def test_recording_and_freezing_with_neurons_left_over(self):
        m = self.model(self.file("qwen35"), exact=False)
        rec = qwen35.Recorder(m.L)
        m.forward(self.ids, m.new_state(), rec)
        self.assertEqual(tuple(rec.cat()["ffn"].shape), (4, len(self.ids), 24))
        self.assertEqual(m.ffn_group * 24, FF - 16)
        m.ffn_perm = [torch.arange(FF).flip(0)] * m.L
        m.forward(self.ids, m.new_state(), rec, [qwen35.Intervention(0, "ffn", 23)])

    def test_numbers_too_large_for_16_bits(self):
        """Gemma 3 multiplies its words' vectors by the root of their length, and the largest pass 65,504 in real files: what is
        recorded of a text is then kept in 32 bits, where 16 would make it infinite and everything read from it no number."""
        t = tensors("gemma3")
        t["token_embd.weight"] = t["token_embd.weight"] * 30000          # (each layer's norms take the size out again)
        m = self.model(self.file("gemma3", t), exact=False)
        rec = qwen35.Recorder(m.L)
        lg = m.forward(self.ids, m.new_state(), rec, logits_for="all")[0]
        resid = rec.cat()["resid"]
        self.assertGreater(float(resid.abs().max()), 65504)
        self.assertTrue(torch.isfinite(resid).all())
        self.near(m.unembed(resid[-1].float()), lg, 1e-3 * float(lg.abs().max()))
        ids, ps = m.lens(resid[:, -1], 3)
        self.assertTrue(np.isfinite(np.asarray(ps)).all())
        self.assertEqual(int(np.asarray(ids)[-1][0]), int(lg[-1].argmax()))
        small = qwen35.Recorder(m.L)                                      # and others stay as small as they were
        m = self.model(self.file("gemma3"), exact=False)
        m.forward(self.ids, m.new_state(), small)
        self.assertEqual(small.cat()["resid"].dtype, torch.float16)

    def test_a_strands_gradients_flow_through_merged_projections(self):
        w = merge(tensors("qwen35"), {**MERGED, "attn_qkv": QKV})
        grads = []
        for t in (tensors("qwen35"), w):
            m = self.model(self.file("qwen35", t), exact=False)
            lw = S.attach(m, ["blk.0.ssm_out.weight", "blk.0.ffn_down.weight"], r=2, alpha=2.0)
            for x in lw.values():
                x.trainable()
            (-S.target_logprob(m, self.ids, 8, grad=True)[0]).backward()
            grads.append([x.B.grad for x in lw.values()])
        for a, b in zip(*grads):
            self.assertGreater(float(a.norm()), 0)
            self.near(a, b, 1e-4 * float(a.abs().max()))


def record(bin_dir: str, qdump: str):
    """Make the fixture again from llama.cpp itself."""
    out = {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def reference(path):
            (d / "ids").write_text(" ".join(map(str, prompt())))
            subprocess.run([qdump, str(path), str(d / "ids"), str(d), "-", "2"], check=True, capture_output=True,
                           env={**os.environ, "QDUMP_KV_F32": "1", "QDUMP_FA": "0"})
            return np.fromfile(d / "logits.f32", np.float32).reshape(-1, V)[-TAIL:]

        def quantize(src, dst, kind):
            subprocess.run([f"{bin_dir}/llama-quantize", "--allow-requantize", str(src), str(dst), kind, "2"], check=True,
                           capture_output=True, env={**os.environ, "LD_LIBRARY_PATH": bin_dir})
        for arch in LAYERS:
            out[arch] = reference(write(d / "f32.gguf", arch))
            quantize(d / "f32.gguf", d / "q4.gguf", "Q4_0")
            quantize(d / "q4.gguf", d / "back.gguf", "F32")
            out[f"{arch}_file"] = np.fromfile(d / "q4.gguf", np.uint8)
            out[f"{arch}_quantized"] = reference(d / "back.gguf")
        out["gemma3_27b"] = reference(write(d / "f32.gguf", "gemma3", tensors("gemma3", layers=62)))
    np.savez_compressed(FIXTURE, **out)
    print({k: v.shape for k, v in out.items()}, FIXTURE.stat().st_size)


if __name__ == "__main__":
    if sys.argv[1:2] == ["record"]:
        record(*sys.argv[2:])
    else:
        unittest.main(verbosity=2)
