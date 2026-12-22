"""Qwen4 (`qwen4exp`) in Periscope against llama.cpp and transformers, on a tiny random model written here.

    cd engine && .venv/bin/python -m unittest tests/big_qwen4_test.py -v

The tiny file has everything the real 35B-A3B has at toy size: 4 residual streams with their mixers, Gated DeltaNet and
sparse full attention (its budget is 16 tokens, the prompts are longer), the n-gram table, experts with a shared
expert. Two references:

- llama.cpp: tests/fixtures/qwen4exp_tiny.npz holds its logits and the residual streams after every layer (the graph's
  `l_last-N`) for this very file and prompt. Recorded from its CPU backend at commit d0a75b3 with 32-bit caches and
  flash attention off (with it on, ggml's CPU attention itself is only good to 1e-3).
- transformers (Qwen4ExpForCausalLM), live, when it's installed: logits, streams, and the gradients strands train on.
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from periscope import strands as S  # noqa: E402
from periscope.big import qwen4exp as Q  # noqa: E402
from periscope.big.common import Intervention, Recorder  # noqa: E402
from periscope.gguf_io import GGUFFile, GGUFSet, import_gguf  # noqa: E402
from tiny_model import _byte_tokens  # noqa: E402

try:
    from transformers.models.qwen4_exp import modeling_qwen4_exp as HF
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
except ImportError:
    HF = None

gguf = import_gguf()                                       # the vendored one: it knows 8-bit floats
GGMLQuantizationType, GGUFReader, GGUFValueType = gguf.GGMLQuantizationType, gguf.GGUFReader, gguf.GGUFValueType
GGUFWriter, quants = gguf.GGUFWriter, gguf.quants
FIXTURE = HERE / "fixtures" / "qwen4exp_tiny.npz"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
EOS = 2
D, L, H, KV, HD, ROPE = 32, 4, 4, 2, 16, 8                 # attention heads of 16 numbers, 8 of them rotated
HK, HV, DS = 2, 4, 8                                       # DeltaNet: key heads, value heads, numbers per head
HC, RANK = 4, 8                                            # residual streams and the rank of their mixers
IH, ID, BUDGET, RATIO = 4, 8, 16, 4                        # sparse attention: indexer heads, their size, budget, block
E, TOP, FF = 8, 3, 16                                      # experts, picked per token, their width
DFF = 72                                                   # neurons of the FFN in the variant without experts
GRAM, GH, GCONV, GLAYER = 3, 2, 4, 1                       # engram: n-gram size, heads per n-gram, taps, layer
SIZES = [101, 103, 107, 109]
MULT = [4295158889763781, 17440218147737327, 1270917961434445]
RECUR = [(l + 1) % 4 != 0 for l in range(L)]
MERGED = {"hc_attn_down_inject": ("hc_attn_down", "hc_attn_inject"),
          "hc_ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject"),
          "attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}
V = 264


def tiny_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    """The weights as llama.cpp's converter would store them with every tensor on its own (norms with their +1 applied,
    DeltaNet value heads in tiled order). RandomState: its numbers don't change between numpy versions."""
    rng = np.random.RandomState(seed)

    def mat(out, inp, s=1.3):
        return (rng.standard_normal((out, inp)) * s / math.sqrt(inp)).astype(np.float32)

    def norm(n):
        return (1 + 0.3 * rng.standard_normal(n)).astype(np.float32)

    t = {"token_embd.weight": mat(V, D, math.sqrt(D)), "output.weight": mat(V, D),
         "output_hc_norm.weight": norm(HC * D), "output_hc_down.weight": mat(RANK, HC * D),
         "output_hc_up.weight": mat(HC * D, RANK),
         "per_layer_token_embd.weight": mat(sum(SIZES) + 4, D // (GH * (GRAM - 1)), 2.0)}
    for l in range(L):
        b = {}
        for w in ("attn", "ffn"):
            b[f"hc_{w}_norm"], b[f"hc_{w}_down"] = norm(HC * D), mat(RANK, HC * D, 3.0)
            b[f"hc_{w}_inject"], b[f"hc_{w}_up"] = mat(HC, HC * D, 3.0), mat(HC * D, RANK, 2.0)
        if RECUR[l]:
            C = (2 * HK + HV) * DS
            b |= {"attn_qkv": mat(C, D), "attn_gate": mat(HV * DS, D), "ssm_beta": mat(HV, D), "ssm_alpha": mat(HV, D),
                  "ssm_norm": norm(DS), "ssm_out": mat(D, HV * DS)}
            b["ssm_conv1d"] = (np.eye(4)[3] + 0.3 * rng.standard_normal((C, 4))).astype(np.float32)
            t[f"blk.{l}.ssm_a"] = -rng.uniform(0.01, 4, HV).astype(np.float32)
            t[f"blk.{l}.ssm_dt.bias"] = (rng.standard_normal(HV) - 2).astype(np.float32)
        else:
            b |= {"attn_q": mat(H * 2 * HD, D), "attn_k": mat(KV * HD, D), "attn_v": mat(KV * HD, D),
                  "attn_output": mat(D, H * HD), "attn_q_norm": norm(HD), "attn_k_norm": norm(HD),
                  "indexer.q_proj": mat(IH * ID, D), "indexer.k_proj": mat(ID, D),
                  "indexer.q_norm": norm(ID), "indexer.k_norm": norm(ID)}
        if l == GLAYER:
            b |= {"ple_key": mat(HC * D, D), "ple_value": mat(D, D), "ple_norm_key": norm(HC * D),
                  "ple_norm_query": norm(HC * D), "ple_norm_conv": norm(HC * D),
                  "ple_conv1d": (0.4 * rng.standard_normal((HC * D, GCONV))).astype(np.float32)}
        b |= {"ffn_gate_inp": mat(E, D, 3.0), "ffn_gate_inp_shexp": mat(1, D), "ffn_gate_shexp": mat(FF, D),
              "ffn_up_shexp": mat(FF, D), "ffn_down_shexp": mat(D, FF),
              "ffn_gate_exps": np.stack([mat(FF, D) for _ in range(E)]),
              "ffn_up_exps": np.stack([mat(FF, D) for _ in range(E)]),
              "ffn_down_exps": np.stack([mat(D, FF, 2.0) for _ in range(E)])}
        t |= {f"blk.{l}.{k}.weight": v for k, v in b.items()}
    return t


def without_experts(t: dict, twins: bool = False) -> dict:
    """The tiny model with a plain FFN of DFF neurons in every layer: the converter writes `qwen4exp` files of that kind
    too. With `twins`, the same function as experts: two equal ones, both always picked, so their weights sum to 1."""
    rng = np.random.RandomState(7)
    t = {k: v for k, v in t.items() if "_exps" not in k and "shexp" not in k and "gate_inp" not in k}
    for l in range(L):
        for n, (out, inp) in (("gate", (DFF, D)), ("up", (DFF, D)), ("down", (D, DFF))):
            w = (rng.standard_normal((out, inp)) * 1.3 / math.sqrt(inp)).astype(np.float32)
            t[f"blk.{l}.ffn_{n}{'_exps' * twins}.weight"] = np.stack([w, w]) if twins else w
        if twins:
            t[f"blk.{l}.ffn_gate_inp.weight"] = np.random.RandomState(l).standard_normal((2, D)).astype(np.float32)
    return t


def arrange(t: dict, layout: str) -> dict:
    """The same weights in another layout the converter can write: 'merged' (its default), 'separate', 'fused' (its
    --fuse-qkv --fuse-gate-up-exps), 'tied' (no output matrix) or 'mtp' (one more block, the draft head)."""
    t = dict(t)
    if layout == "tied":
        del t["output.weight"]
    if layout == "mtp":
        t |= {k.replace("blk.3.", f"blk.{L}."): v[::-1].copy() for k, v in t.items() if k.startswith("blk.3.")}
        t[f"blk.{L}.nextn.eh_proj.weight"] = np.ones((D, 2 * D), np.float32)
    groups = {} if layout == "separate" else dict(MERGED)
    if layout == "fused":
        groups |= {"attn_qkv": ("attn_q", "attn_k", "attn_v"), "ffn_gate_up_exps": ("ffn_gate_exps", "ffn_up_exps")}
    for l in range(L + 1):
        for new, parts in groups.items():
            names = [f"blk.{l}.{p}.weight" for p in parts]
            if all(n in t for n in names):
                a = [t.pop(n) for n in names]
                t[f"blk.{l}.{new}.weight"] = np.concatenate(a, axis=a[0].ndim - 2)
    return t


def write_tiny_qwen4(path, layout: str = "merged", seed: int = 0, tensors: dict | None = None, quant: str | None = None,
                     four_dims: bool = False, split: int = 0, **changed) -> str:
    """Write the tiny model as a GGUF (or, with `split` tensors per file, as a set). `changed`: metadata to replace.
    Tensors given as bytes are 8-bit floats."""
    t = arrange(tensors or tiny_tensors(seed), layout)
    mtp = int(layout == "mtp")
    w = GGUFWriter(str(path), arch="qwen4exp", split_max_tensors=split)
    w.add_name("tiny-qwen4")
    kv = {"block_count": L + mtp, "context_length": 2048, "embedding_length": D, "attention.head_count": H,
          "attention.head_count_kv": KV, "attention.key_length": HD, "attention.value_length": HD,
          "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 10000.0, "rope.dimension_count": ROPE,
          "rope.dimension_sections": [2, 1, 1, 0], "expert_count": E, "expert_used_count": TOP,
          "expert_feed_forward_length": FF, "expert_shared_feed_forward_length": FF, "ssm.conv_kernel": 4,
          "ssm.state_size": DS, "ssm.group_count": HK, "ssm.time_step_rank": HV, "ssm.inner_size": HV * DS,
          "attention.recurrent_layers": RECUR + [False] * mtp, "full_attention_interval": 4,
          "hyper_connection.count": HC, "hyper_connection.low_rank": RANK, "attention.indexer.head_count": IH,
          "attention.indexer.key_length": ID, "attention.indexer.top_k": BUDGET,
          "attention.compress_ratios": [0 if r else RATIO for r in RECUR] + [RATIO] * mtp, "ple.layers": [GLAYER],
          "ple.ngram_size": GRAM, "ple.heads_per_ngram": GH, "ple.conv_kernel": GCONV, "ple.eos_token_id": EOS,
          "embedding_length_per_layer_input": D // (GH * (GRAM - 1)), "ple.layer_multipliers": np.array(MULT, np.uint64),
          "ple.head_offsets": np.array([sum(SIZES[:i]) for i in range(len(SIZES))], np.uint64),
          "ple.head_vocab_sizes": np.array(SIZES, np.uint64)}
    if mtp:
        kv["nextn_predict_layers"] = 1
    for k, v in {**kv, **changed}.items():
        k = f"qwen4exp.{k}"
        if isinstance(v, (list, np.ndarray)):
            sub = GGUFValueType.UINT64 if isinstance(v, np.ndarray) else \
                GGUFValueType.BOOL if isinstance(v[0], bool) else GGUFValueType.INT32
            w.add_key_value(k, [int(x) if sub != GGUFValueType.BOOL else x for x in v], GGUFValueType.ARRAY, sub)
        else:
            (w.add_float32 if isinstance(v, float) else w.add_uint32)(k, v)
    tokens = SPECIAL + _byte_tokens() + ["Ġt"]
    tokens += [f"<unused{i}>" for i in range(V - len(tokens))]
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen35")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [3] * len(SPECIAL) + [1] * 257 + [5] * (V - 257 - len(SPECIAL)))
    w.add_array("tokenizer.ggml.merges", ["Ġ t"])
    w.add_uint32("tokenizer.ggml.eos_token_id", EOS)
    for n, a in t.items():
        if a.dtype == np.uint8:
            w.add_tensor(n, a, raw_dtype=GGMLQuantizationType.F8_E4M3)
        elif quant and a.ndim > 1 and a.shape[-1] % 32 == 0:
            qt = GGMLQuantizationType[quant]
            w.add_tensor(n, quants.quantize(a, qt), raw_dtype=qt)
        else:
            w.add_tensor(n, a.reshape((1,) * (4 - a.ndim) + a.shape) if four_dims else a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return str(path)


def prompt(n: int = 72) -> list[int]:
    """Random tokens with an end-of-turn here and there (n-grams start over behind it)."""
    ids = np.random.RandomState(5).randint(5, 262, n)
    ids[[9, 10, 33]] = EOS
    return ids.tolist()


def hf_head(j: int) -> int:
    """The converter stores value heads tiled (head j uses key head j % HK); transformers keeps them grouped by key
    head. Position there of the head stored at j."""
    return (j % HK) * (HV // HK) + j // HK


def to_transformers(t: dict):
    """The tiny weights in transformers' own Qwen4-Exp."""
    cfg = Qwen4ExpTextConfig(
        vocab_size=V, hidden_size=D, num_hidden_layers=L, num_attention_heads=H, num_key_value_heads=KV, head_dim=HD,
        linear_key_head_dim=DS, linear_value_head_dim=DS, linear_num_key_heads=HK, linear_num_value_heads=HV,
        moe_intermediate_size=FF, shared_expert_intermediate_size=FF, num_experts=E, num_experts_per_tok=TOP,
        hc_count=HC, hc_lowrank=RANK, indexer_n_heads=IH, indexer_kv_heads=1, indexer_head_dim=ID,
        indexer_budget=BUDGET, indexer_compress_ratio=RATIO, eos_token_id=EOS, bos_token_id=None, pad_token_id=0,
        ple_layer_ids=[GLAYER + 1], ple_embed_dim=D, ngram_size=GRAM, heads_per_ngram=GH, ple_conv_kernel_size=GCONV,
        ngram_vocab_size_base=101, make_ngram_vocab_size_divisible_by=8, tie_word_embeddings=False,
        output_gate_type="sigmoid", rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                     "partial_rotary_factor": ROPE / HD, "mrope_section": [2, 1, 1],
                                                     "mrope_interleaved": True})
    model = HF.Qwen4ExpForCausalLM(cfg).eval().requires_grad_(False)
    heads = np.argsort([hf_head(j) for j in range(HV)])

    def by_head(a, axis=0):                              # stored (tiled) value heads -> transformers' (grouped)
        a = np.moveaxis(a, axis, 0)
        a = a.reshape(HV, -1, *a.shape[1:])[heads].reshape(a.shape)
        return np.moveaxis(a, 0, axis)
    sd = {"model.embed_tokens.weight": t["token_embd.weight"], "lm_head.weight": t["output.weight"]}

    def mixer(dst, src, inject=True):
        sd[f"{dst}.hc_norm.weight"] = t[f"{src}_norm.weight"] - 1
        sd[f"{dst}.input_mix_weight_down.weight"] = t[f"{src}_down.weight"]
        sd[f"{dst}.input_mix_weight_up.weight"] = t[f"{src}_up.weight"]
        if inject:
            sd[f"{dst}.block_inject_weight.weight"] = t[f"{src}_inject.weight"]
    mixer("model.hyper_connection_mixer", "output_hc", False)
    for l in range(L):
        p, b = f"model.layers.{l}.", {k[len(f"blk.{l}."):]: v for k, v in t.items() if k.startswith(f"blk.{l}.")}
        mixer(p + "attn_hyper_connection", f"blk.{l}.hc_attn")
        mixer(p + "mlp_hyper_connection", f"blk.{l}.hc_ffn")
        if RECUR[l]:
            a, qk = p + "linear_attn.", 2 * HK * DS
            for k, name in (("attn_qkv", "in_proj_qkv"), ("ssm_conv1d", "conv1d")):
                x = np.concatenate([b[f"{k}.weight"][:qk], by_head(b[f"{k}.weight"][qk:])])
                sd[f"{a}{name}.weight"] = x[:, None] if name == "conv1d" else x
            sd |= {a + "in_proj_z.weight": by_head(b["attn_gate.weight"]),
                   a + "in_proj_b.weight": by_head(b["ssm_beta.weight"]),
                   a + "in_proj_a.weight": by_head(b["ssm_alpha.weight"]), a + "A_log": np.log(-by_head(b["ssm_a"])),
                   a + "dt_bias": by_head(b["ssm_dt.bias"]), a + "norm.weight": b["ssm_norm.weight"],
                   a + "out_proj.weight": by_head(b["ssm_out.weight"], 1)}
        else:
            a = p + "self_attn."
            sd |= {f"{a}{x}_proj.weight": b[f"attn_{y}.weight"] for x, y in zip("qkvo", ("q", "k", "v", "output"))}
            sd |= {a + "q_norm.weight": b["attn_q_norm.weight"] - 1, a + "k_norm.weight": b["attn_k_norm.weight"] - 1,
                   a + "indexer.index_qk_proj.weight": np.concatenate([b[f"indexer.{x}_proj.weight"] for x in "qk"]),
                   a + "indexer.q_layernorm.weight": b["indexer.q_norm.weight"] - 1,
                   a + "indexer.k_layernorm.weight": b["indexer.k_norm.weight"] - 1}
        if l == GLAYER:
            a = p + "ple."
            sd |= {a + "key_proj.weight": b["ple_key.weight"], a + "value_proj.weight": b["ple_value.weight"],
                   a + "conv1d.weight": b["ple_conv1d.weight"][:, None],
                   a + "ple_embedding.ngram_embedding.weight": t["per_layer_token_embd.weight"],
                   a + "ple_embedding.layer_multipliers": np.array(MULT, np.int64)}
            sd |= {f"{a}norm_{x}.weight": b[f"ple_norm_{x}.weight"] - 1 for x in ("key", "query", "conv")}
        m = p + "mlp."
        sd |= {m + "gate.weight": b["ffn_gate_inp.weight"],
               m + "shared_expert_gate.weight": b["ffn_gate_inp_shexp.weight"],
               m + "experts.gate_up_proj": np.concatenate([b["ffn_gate_exps.weight"], b["ffn_up_exps.weight"]], 1),
               m + "experts.down_proj": b["ffn_down_exps.weight"]}
        sd |= {f"{m}shared_expert.{x}_proj.weight": b[f"ffn_{x}_shexp.weight"] for x in ("gate", "up", "down")}
    sd = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}
    missing, extra = model.load_state_dict(sd, strict=False)
    left = [k for k in missing if not k.endswith(("ngram_heads_vocab_sizes", "ngram_heads_offsets"))]
    assert not extra and not left, (extra, left)
    return model


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.path = write_tiny_qwen4(Path(cls.dir.name) / "tiny.gguf")
        cls.ids = prompt()

    def open(self, path=None, **kw):
        return Q.Qwen4Exp(GGUFFile.open(str(path or self.path)), "cpu", log=lambda *a: None, **kw)

    def write(self, name, *a, **kw):
        return write_tiny_qwen4(Path(self.dir.name) / f"{name}.gguf", *a, **kw)

    def logits(self, m, ids=None, step=None, ivs=None, hooks=None, rec=None):
        """Logits [T, V] of a prompt fed `step` tokens at a time (all at once by default)."""
        ids, st = ids or self.ids, m.new_state()
        step = step or len(ids)
        return torch.cat([m.forward(ids[i: i + step], st, rec, ivs, logits_for="all", hooks=hooks)[0]
                          for i in range(0, len(ids), step)])

    def streams(self, m, step=None):
        """(logits [T, V], the streams after each layer [L, T, hc, D])."""
        got, real = [[] for _ in range(m.L)], m.step

        def spy(l, *a, **k):
            r = real(l, *a, **k)
            got[l].append(r[0])
            return r
        m.step = spy
        try:
            lg = self.logits(m, step=step)
        finally:
            del m.step
        return lg, torch.stack([torch.cat(x) for x in got])

    def near(self, a, b, tol):
        a, b = (torch.as_tensor(np.asarray(x.detach() if isinstance(x, torch.Tensor) else x)) for x in (a, b))
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(float((a - b).abs().max()), tol)


class AgainstLlamaCpp(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.ref = np.load(FIXTURE)

    def test_prompt_at_once_in_pieces_and_token_by_token(self):
        self.assertEqual(self.ref["ids"].tolist(), self.ids)
        m = self.open()
        for step in (None, 1, 2, 7, 19, 64):
            with self.subTest(step=step):
                lg, xs = self.streams(m, step)
                self.near(lg, self.ref["logits"], 5e-5)
                self.near(xs, self.ref["streams"], 1e-4)                          # numbers up to 9

    def test_every_layout_the_converter_writes(self):
        for layout in ("separate", "fused", "mtp"):
            with self.subTest(layout=layout):
                m = self.open(self.write(layout, layout))
                self.assertEqual((m.L, m.FF, m.hp_info()["expert_ffn"]), (L, FF, FF))
                self.near(self.logits(m), self.ref["logits"], 5e-5)

    def test_split_file(self):
        self.write("parts", split=20)
        parts = sorted(Path(self.dir.name).glob("parts-*.gguf"))
        self.assertGreater(len(parts), 2)
        m = Q.Qwen4Exp(GGUFSet.open(parts[0]), "cpu", log=lambda *a: None)
        self.near(self.logits(m), self.ref["logits"], 5e-5)

    def test_shapes_as_llama_quantize_writes_them(self):
        """It gives every tensor four dimensions."""
        f = self.write("four", four_dims=True)
        self.assertEqual({len(t.shape) for t in GGUFReader(f).tensors}, {4})
        m = self.open(f)
        self.near(self.logits(m), self.ref["logits"], 5e-5)
        self.assertEqual(S.candidate_targets(m), S.candidate_targets(self.open()))

    def test_tied_output(self):
        t = tiny_tensors()
        t["output.weight"] = t["token_embd.weight"]
        self.near(self.logits(self.open(self.write("tied", "tied"))),
                  self.logits(self.open(self.write("untied", tensors=t))), 0)


@unittest.skipUnless(HF, "transformers with Qwen4-Exp isn't installed")
class AgainstTransformers(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.hf = to_transformers(tiny_tensors())
        # its default top-k leaves equal block scores to torch.topk; `deterministic` takes the earlier block, as here
        real = HF.select_topk_indices
        HF.select_topk_indices = lambda scores, budget, deterministic=True: real(scores, budget, True)
        cls.addClassCleanup(setattr, HF, "select_topk_indices", real)

    def test_logits_and_streams(self):
        got = []
        hooks = [b.register_forward_hook(lambda _m, _i, o: got.append(o)) for b in self.hf.model.layers]
        lg = self.hf(input_ids=torch.tensor([self.ids]), use_cache=False).logits[0]
        for h in hooks:
            h.remove()
        mine, xs = self.streams(self.open())
        self.near(mine, lg, 5e-5)
        self.near(xs, torch.stack([g[0].view(len(self.ids), HC, D) for g in got]), 1e-4)      # numbers up to 9

    def test_strand_gradients_on_every_target(self):
        m = self.open()
        names = S.candidate_targets(m)
        self.assertEqual(names, [f"blk.{l}.{'ssm_out' if RECUR[l] else 'attn_output'}.weight" for l in range(L)])
        rng = np.random.RandomState(1)
        start = {n: (rng.standard_normal((3, m.W[n].shape[1])).astype(np.float32) / 6,
                     rng.standard_normal((D, 3)).astype(np.float32) / 10) for n in names}
        lw = S.attach(m, names, 3, 6.0, start)
        for w in lw.values():
            w.trainable()
        lp, n = S.target_logprob(m, self.ids, 30, True)
        (-lp / n).backward()
        cols = (np.array([hf_head(j) for j in range(HV)])[:, None] * DS + np.arange(DS)).ravel()
        ref, hooks = {}, []
        for name, (A, B) in start.items():
            block = self.hf.model.layers[int(name.split(".")[1])]
            mod = block.linear_attn.out_proj if "ssm" in name else block.self_attn.o_proj
            a = torch.from_numpy(A).clone()
            if "ssm" in name:
                a[:, cols] = torch.from_numpy(A)
            ref[name] = a.requires_grad_(), torch.from_numpy(B).clone().requires_grad_()
            hooks.append(mod.register_forward_hook(
                lambda _m, i, o, p=ref[name]: o + (i[0] @ p[0].T) @ p[1].T * 2.0))
        lg = self.hf(input_ids=torch.tensor([self.ids]), use_cache=False).logits[0]
        for h in hooks:
            h.remove()
        loss = torch.nn.functional.cross_entropy(lg[29:-1], torch.tensor(self.ids[30:]))
        loss.backward()
        self.assertAlmostEqual(float(-lp.detach() / n), float(loss.detach()), places=5)
        for name, w in lw.items():
            a, b = ref[name]
            for mine, theirs in ((w.A.grad, a.grad[:, cols] if "ssm" in name else a.grad), (w.B.grad, b.grad)):
                self.assertGreater(float(theirs.norm()), 1e-3)
                self.assertLess(float((mine - theirs).norm() / theirs.norm()), 2e-4, name)


class Pieces(Case):
    def test_delta_recurrence_in_blocks_is_the_token_loop(self):
        def loop(q, k, v, g, b, S):
            out = []
            for t in range(q.shape[1]):
                S = S * g[:, t, None, None].exp()
                S = S + k[:, t, :, None] @ ((v[:, t] - (k[:, t, None] @ S)[:, 0]) * b[:, t, None])[:, None]
                out.append(q[:, t, None] @ S)
            return torch.cat(out, 1), S
        g0 = torch.Generator().manual_seed(0)
        for T in (1, 2, 3, 63, 64, 65, 150):
            q, k, v = (torch.randn(3, T, 6, generator=g0) for _ in range(3))
            k = k / k.norm(dim=-1, keepdim=True)
            g, b = -torch.rand(3, T, generator=g0) * 0.2, torch.rand(3, T, generator=g0)
            for S0 in (None, torch.randn(3, 6, 6, generator=g0)):
                with self.subTest(T=T, state=S0 is not None):
                    leaves = [x.clone().requires_grad_() for x in (q, k, v, g, b)]
                    other = [x.clone().requires_grad_() for x in (q, k, v, g, b)]
                    y, s = Q.gated_delta(*leaves, S0)
                    y2, s2 = loop(*other, torch.zeros(3, 6, 6) if S0 is None else S0)
                    self.near(y, y2, 1e-4)
                    self.near(s, s2, 1e-4)
                    for a, o in ((y, y2), (s, s2)):
                        a.square().sum().backward(retain_graph=True)
                        o.square().sum().backward(retain_graph=True)
                    for a, o in zip(leaves, other):
                        self.assertLess(float((a.grad - o.grad).norm()), 1e-3 * (1 + float(o.grad.norm())))

    def test_best_blocks_takes_the_earlier_of_equal_scores(self):
        g = torch.Generator().manual_seed(1)
        score = torch.randint(0, 4, (60, 12), generator=g).float()
        visible = torch.arange(12)[None] < torch.randint(0, 13, (60, 1), generator=g)
        got = Q.best_blocks(score, visible, 5)
        for t in range(60):
            n = int(visible[t].sum())
            want = sorted(range(n), key=lambda i: (-float(score[t, i]), i))[:5]
            self.assertEqual(got[t].nonzero()[:, 0].tolist(), sorted(want))

    def test_sparse_attention_only_past_the_budget(self):
        seen = {}
        lg = self.logits(self.open(), hooks={"attn": lambda l, a: seen.__setitem__(l, a)})
        dense = self.logits(self.open(self.write("dense", **{"attention.compress_ratios": [0] * L})))
        first = BUDGET + RATIO - 1                        # the first query with more finished blocks than it may use
        self.near(lg[:first], dense[:first], 1e-5)
        self.assertGreater(float((lg[first:] - dense[first:]).abs().max()), 1e-2)
        self.assertEqual(list(seen), [3])
        a, T = seen[3], len(self.ids)
        self.assertEqual(a.shape, (H, T, T))
        self.near(a.sum(-1), torch.ones(H, T), 1e-5)
        for t in range(T):
            done = (t + 1) // RATIO * RATIO
            blocks = (a[:, t, :done].reshape(H, -1, RATIO) > 0).all(-1)
            self.assertTrue(bool((blocks == blocks[0]).all()))
            self.assertEqual(int(blocks[0].sum()), min(done, BUDGET) // RATIO)
            self.assertTrue(bool((a[:, t, done: t + 1] > 0).all()))        # the unfinished block, always
            self.assertEqual(float(a[:, t, t + 1:].abs().sum()), 0)

    def test_attention_in_parts(self):
        """Long prompts compute the attention a few queries at a time."""
        m, seen = self.open(), []
        want = self.logits(m, hooks={"attn": lambda l, a: seen.append(a)})
        real, Q.ATT_CELLS = Q.ATT_CELLS, H * len(self.ids) * 10
        try:
            self.near(self.logits(m, hooks={"attn": lambda l, a: seen.append(a)}), want, 1e-5)
        finally:
            Q.ATT_CELLS = real
        self.near(seen[1], seen[0], 1e-6)

    def test_long_prompts_choose_blocks_and_recur_in_parts(self):
        """Scoring every query against every block at once would take memory with the square of the prompt."""
        m, scored, ran = self.open(), [], []
        want, real = self.logits(m), (Q.best_blocks, Q.gated_delta, Q.ATT_CELLS, Q.DELTA_ROWS)
        Q.best_blocks = lambda s, *a: scored.append(s.numel() * IH) or real[0](s, *a)
        Q.gated_delta = lambda q, *a: ran.append(q.shape[1]) or real[1](q, *a)
        try:
            Q.ATT_CELLS, Q.DELTA_ROWS = IH * len(self.ids) // RATIO * 10, 16
            self.near(self.logits(m), want, 1e-5)
            self.near(self.logits(m, step=41), want, 5e-5)
        finally:
            Q.best_blocks, Q.gated_delta, Q.ATT_CELLS, Q.DELTA_ROWS = real
        self.assertLessEqual(max(scored), IH * len(self.ids) // RATIO * 10)
        self.assertEqual(max(ran), 16)

    def test_state_holds_no_more_than_it_needs(self):
        """A slice kept on the state would keep all of the tensor it was cut from."""
        for layout in ("merged", "fused", "separate"):
            m, held = self.open(self.write(layout, layout)), {}
            st = m.new_state()
            m.forward(self.ids, st)
            pairs = [t for kept in (st.kv, st.idx) for v in kept.values() for t in v]
            for x in [st.gram, *st.conv.values(), *st.ssm.values(), *pairs]:
                held[x.untyped_storage().data_ptr()] = (x.untyped_storage().nbytes(), x.numel() * x.element_size())
            with self.subTest(layout):
                self.assertEqual(sum(a for a, _ in held.values()), sum(b for _, b in held.values()))

    def test_experts_in_groups(self):
        m, topi = self.open(), torch.randint(0, 40, (50, 6), generator=torch.Generator().manual_seed(0))
        want, real = self.logits(m), (Q.GROUP, Q.GROUP_ROWS)
        try:
            for Q.GROUP, Q.GROUP_ROWS in ((32, 8192), (3, 8192), (8, 40), (4, 1)):
                got, seen = {}, []
                for es, at, rows in Q.group_picks(topi):
                    self.assertTrue(len(es) == 1 or (len(es) <= Q.GROUP and at.numel() <= Q.GROUP_ROWS))
                    seen += es
                    for e, a, r in zip(es, at.tolist(), rows.tolist()):
                        got[e] = [(i, t) for i, t in zip(a, r) if i < topi.numel()]
                flat = topi.flatten().tolist()
                self.assertEqual(sorted(seen), sorted(set(flat)))
                self.assertEqual(got, {e: [(i, i // 6) for i, x in enumerate(flat) if x == e] for e in set(flat)})
                self.near(self.logits(m), want, 1e-5)
        finally:
            Q.GROUP, Q.GROUP_ROWS = real

    def test_a_cloned_state_goes_its_own_way(self):
        m = self.open()
        whole = self.logits(m)
        st = m.new_state()
        m.forward(self.ids[:41], st)
        other = st.clone()
        m.forward([7, 8, 9, 10, 11, 12], other)
        a = m.forward(self.ids[41:], st, logits_for="all")[0]
        self.near(a, whole[41:], 5e-5)
        self.assertEqual((st.pos, other.pos), (72, 47))

    def test_quantized_file_computes_with_the_values_in_it(self):
        t = tiny_tensors()
        mats = {n: a for n, a in t.items() if a.ndim > 1 and a.shape[-1] % 32 == 0}
        for q in ("Q8_0", "Q4_0"):
            qt = GGMLQuantizationType[q]
            same = {n: quants.dequantize(quants.quantize(a, qt), qt) if n in mats else a for n, a in t.items()}
            with self.subTest(q=q):
                f = self.write(q, "separate", quant=q)
                self.assertEqual(GGUFFile.open(f).tensors["blk.0.ssm_out.weight"].dtype, q)
                g = self.write(q + "f", "separate", tensors=same)
                self.near(self.logits(self.open(f)), self.logits(self.open(g)), 1e-5)

    def test_widths_given_per_layer(self):
        """The format allows a list wherever layers may differ."""
        f = self.write("lists", "fused", **{"expert_feed_forward_length": [FF] * L,
                                            "attention.head_count_kv": [0, 0, 0, KV]})
        m = self.open(f)
        self.assertEqual((m.FF, m.KV), (FF, KV))
        self.near(self.logits(m), self.logits(self.open()), 5e-5)

    def test_table_of_8_bit_floats(self):
        """Converted from the FP8 checkpoint the table keeps its bytes, and one scale for all of it."""
        t, name = tiny_tensors(), "per_layer_token_embd"
        b = np.random.RandomState(4).randint(0, 0x60, t[f"{name}.weight"].shape).astype(np.uint8)
        b |= np.random.RandomState(5).randint(0, 2, b.shape).astype(np.uint8) << 7
        t |= {f"{name}.weight": b, f"{name}.scale": np.array([0.37], np.float32)}
        m = self.open(self.write("fp8", tensors=t))
        self.assertEqual(m.gf.tensors[f"{name}.weight"].dtype, "F8_E4M3")
        same = torch.from_numpy(b).view(torch.float8_e4m3fn).float().numpy() * np.float32(0.37)
        plain = {k: v for k, v in t.items() if not k.startswith(name)} | {f"{name}.weight": same}
        self.near(self.logits(m), self.logits(self.open(self.write("fp8f", tensors=plain))), 1e-5)

    def test_refuses_what_it_would_get_wrong(self):
        t = tiny_tensors()
        table = np.zeros(t["per_layer_token_embd.weight"].shape, np.uint8)
        for name, change, why in (
                ("notable", lambda t: t.pop("per_layer_token_embd.weight"), "n-gram table"),
                ("scale", lambda t: t.update({"blk.0.ssm_out.scale": np.ones(1, np.float32)}), "can't apply"),
                ("topscale", lambda t: t.update({"output.scale": np.ones(1, np.float32)}), "can't apply"),
                ("fp8", lambda t: t.update({"per_layer_token_embd.weight": table}), "scale"),
                ("head", lambda t: [t.pop(n) for n in list(t) if n.startswith("blk.0.")], "no main layers")):
            x = dict(t)
            change(x)
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, why):
                self.open(self.write(name, tensors=x))


class WithoutExperts(Case):
    """Files with a plain FFN: its neurons are frozen in clusters, as on Periscope's other models."""
    KW = {"expert_count": 0, "expert_used_count": 0, "expert_feed_forward_length": 0, "feed_forward_length": DFF}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.path = cls.write(cls, "plain", tensors=without_experts(tiny_tensors()), **cls.KW)
        cls.m = cls.open(cls)
        cls.G = DFF // Q.DENSE_GROUPS

    def test_logits(self):
        """llama.cpp's own logits for this file differ by up to 4e-6 (checked when this was written)."""
        twins = self.open(self.write("twins", tensors=without_experts(tiny_tensors(), True), expert_count=2,
                                     expert_used_count=2))
        self.near(self.logits(self.m), self.logits(twins), 2e-5)
        self.assertEqual([n for n in S.candidate_targets(self.m) if "ffn" in n],
                         [f"blk.{l}.ffn_down.weight" for l in range(L)])

    def test_sizes(self):
        self.assertEqual((self.m.FF, self.m.ffn_group, self.m.n_ffn_groups), (DFF, self.G, Q.DENSE_GROUPS))
        self.assertEqual((self.m.hp_info()["ffn"], self.m.ffn_units(0)), (DFF, (Q.DENSE_GROUPS, "cluster")))

    def test_freezing_a_cluster_is_editing_its_columns(self):
        l, g, G, base = 2, 5, self.G, self.logits(self.m)
        order = np.stack([np.random.RandomState(l).permutation(DFF) for l in range(L)])
        W = self.m.W[f"blk.{l}.ffn_down.weight"]
        try:
            for perm in (None, order):
                self.m.ffn_perm = None if perm is None else [torch.from_numpy(p) for p in perm]
                cols = (np.arange(DFF) if perm is None else perm[l])[g * G: (g + 1) * G]
                seen, rec = {}, Recorder(L)
                self.logits(self.m, rec=rec, hooks={"ffn": lambda l, a: seen.__setitem__(l, a)})
                self.near(rec.cat()["ffn"][l][:, g], seen[l][:, cols].abs().mean(-1), 1e-6)
                for mode, k in (("zero", 0.0), ("scale", 2.5), ("clamp", 0.0)):
                    vec = torch.randn(G, generator=torch.Generator().manual_seed(2)) if mode == "clamp" else None
                    got = self.logits(self.m, ivs=[Intervention(l, "ffn", g, mode, k, vec)],
                                      hooks={"ffn": lambda l, a: seen.__setitem__(l, a)})
                    self.assertGreater(float((got - base).abs().max()), 1e-3)
                    if vec is not None:
                        self.near(seen[l][:, cols], vec.expand(len(self.ids), -1), 0)
                        continue
                    w = W.numpy().copy()
                    w[:, cols] *= k
                    W.set(w)
                    try:
                        self.near(got, self.logits(self.m), 1e-5)
                    finally:
                        W.reset()
                mean = np.random.RandomState(3).standard_normal((L, DFF)).astype(np.float32)
                self.near(self.m.ffn_effect(l, g, ffn_mean=mean, idx=cols), W.numpy()[:, cols] @ mean[l, cols], 1e-5)
        finally:
            self.m.ffn_perm = None


class Interventions(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.m = cls.open(cls)
        cls.base = cls.logits(cls, cls.m)

    def edited(self, name, change):
        """Logits with a matrix (or expert tensor) edited in memory."""
        W = self.m.W[name]
        w = W.numpy().copy()
        change(w)
        W.set(w)
        try:
            return self.logits(self.m)
        finally:
            W.reset()

    def test_what_is_recorded(self):
        m, rec, seen, steps = self.m, Recorder(L), {}, []
        real = m.step
        m.step = lambda *a, **k: steps.append(real(*a, **k)) or steps[-1]
        try:
            hooks = {k: (lambda l, x, k=k: seen.__setitem__((k, l), x)) for k in ("mixer", "ffn_in", "ffn", "attn")}
            self.near(self.logits(m, rec=rec, hooks=hooks), self.base, 0)
        finally:
            del m.step
        R, T = rec.cat(), len(self.ids)
        self.assertEqual(R["mix"].shape, (L, T, m.n_mix))
        self.assertEqual(R["ffn"].shape, (L, T, E))
        self.assertEqual(R["resid"].shape, (L + 1, T, D))
        read = torch.cat(rec.read, 1).float()
        self.near(m.unembed_read(read[-1]), self.base, 0.02)                       # `read` is kept in half precision
        ids, p = m.lens(read[:, -1])
        self.assertEqual((ids.shape, int(ids[-1, 0])), ((L + 1, 5), int(self.base[-1].argmax())))
        for l in range(L):
            heads, dim = m.mixer_shape(l)
            o = seen["mixer", l].view(T, heads, dim)
            for c, hs in enumerate(m.comp_heads(l) or [[h] for h in range(heads)]):
                self.near(R["mix"][l, :, c], o[:, hs].flatten(1).norm(dim=-1), 1e-5)
            dense = seen["ffn", l]
            self.assertTrue(bool(((dense > 0).sum(-1) == TOP).all()))
            self.near(dense.sum(-1), torch.ones(T), 1e-5)
            self.near(R["ffn"][l], dense, 0)
            self.near(m.route(l, seen["ffn_in", l])[0], dense, 1e-6)
            x, mo, _, fo, _ = steps[l]
            self.near(R["mixn"][l], mo.norm(dim=-1), 1e-6)
            self.near(R["ffnn"][l], fo.norm(dim=-1), 1e-6)
            if l != GLAYER:                               # there the engram adds something of its own
                self.near(R["resid"][l + 1] - R["resid"][l], mo + fo, 0.02)
        self.assertEqual([k[1] for k in seen if k[0] == "attn"], [3])

    def test_components_of_a_deltanet_layer(self):
        """As many as attention heads, together all value heads, and heads that share a key head side by side."""
        self.assertEqual(self.m.dn_heads, [[0], [2], [1], [3]])
        self.assertEqual(self.m.dn_kgroups, [[0], [0], [1], [1]])
        for changed, want in (({"attention.head_count": 2}, [[0, 2], [1, 3]]), ({"attention.head_count": 8}, None)):
            t = tiny_tensors()                            # (the attention layer's own matrices no longer fit: not run)
            m = self.open(self.write("heads", tensors=t, **changed))
            self.assertEqual(sorted(h for c in m.dn_heads for h in c), list(range(HV)))
            self.assertEqual(len(m.dn_heads), m.n_mix)
            if want:
                self.assertEqual(m.dn_heads, want)

    def test_freezing_and_scaling_a_mixer_component_is_editing_its_columns(self):
        for l in (0, 3):
            heads, dim = self.m.mixer_shape(l)
            hs = (self.m.comp_heads(l) or [[h] for h in range(heads)])[1]
            cols = np.concatenate([np.arange(h * dim, (h + 1) * dim) for h in hs])
            name = f"blk.{l}.{'attn_output' if self.m.is_attn(l) else 'ssm_out'}.weight"
            for mode, k in (("zero", 0.0), ("scale", 2.5)):
                got = self.logits(self.m, ivs=[Intervention(l, "mixer", 1, mode, k)])
                self.assertGreater(float((got - self.base).abs().max()), 1e-3)

                def change(w):
                    w[:, cols] *= k
                self.near(got, self.edited(name, change), 1e-5)

    def test_clamping_a_mixer_component(self):
        for l in (1, 3):
            heads, dim = self.m.mixer_shape(l)
            hs = (self.m.comp_heads(l) or [[h] for h in range(heads)])[2]
            vec, seen = torch.randn(len(hs), dim, generator=torch.Generator().manual_seed(l)), {}
            self.logits(self.m, ivs=[Intervention(l, "mixer", 2, "clamp", 0.0, vec)],
                        hooks={"mixer": lambda l, o: seen.__setitem__(l, o)})
            o = seen[l].view(len(self.ids), heads, dim)
            self.near(o[:, hs], vec[None].expand(len(self.ids), -1, -1), 0)

    def test_experts(self):
        l, e, seen = 2, 5, {}
        hooks = {"ffn": lambda l, w: seen.__setitem__(l, w)}

        def change(w):
            w[e] *= 3.0
        self.near(self.logits(self.m, ivs=[Intervention(l, "ffn", e, "scale", 3.0)]),
                  self.edited(f"blk.{l}.ffn_down_exps.weight", change), 1e-5)
        for step in (None, 1):
            seen.clear()
            got = self.logits(self.m, ivs=[Intervention(l, "ffn", e, "scale", 3.0)], step=step)
            self.near(got, self.edited(f"blk.{l}.ffn_down_exps.weight", change), 5e-5)
        for mode in ("zero", "mean"):
            self.logits(self.m, ivs=[Intervention(l, "ffn", e, mode)], hooks=hooks)
            self.assertEqual(float(seen[l][:, e].abs().sum()), 0)
            self.assertTrue(bool(((seen[l] > 0).sum(-1) == TOP).all()))            # another expert took its place
        self.logits(self.m, ivs=[Intervention(l, "ffn", e, "clamp")], hooks=hooks)
        self.assertTrue(bool((seen[l][:, e] > 0).all()))
        x = torch.randn(2, D, generator=torch.Generator().manual_seed(0))
        g, u, d = (self.m.W[f"blk.{l}.ffn_{n}_exps.weight"].full(e) for n in ("gate", "up", "down"))
        self.near(self.m.expert(l, e, x), (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ d.T, 1e-5)
        self.near(self.m.ffn_effect(l, e, x[0]), self.m.expert(l, e, x)[0], 1e-5)

    def test_steering_moves_the_mean_stream_by_the_vector(self):
        vec = torch.randn(D, generator=torch.Generator().manual_seed(3))
        a, b = Recorder(L), Recorder(L)
        self.logits(self.m, rec=a)
        got = self.logits(self.m, rec=b, ivs=[Intervention(1, "steer", 0, "add", 0.5, vec)])
        a, b = a.cat()["resid"], b.cat()["resid"]
        self.near(b[:2], a[:2], 0)
        self.near(b[2] - a[2], (0.5 * vec).expand(len(self.ids), -1), 0.01)        # recorded in half precision
        self.assertGreater(float((got - self.base).abs().max()), 1e-2)

    def test_a_layer_switched_off_writes_nothing_but_keeps_its_state(self):
        for l in (GLAYER, 3):
            ivs, rec = [Intervention(l, "layer")], Recorder(L)
            whole = self.logits(self.m, ivs=ivs, rec=rec)
            R = rec.cat()
            self.near(R["resid"][l + 1], R["resid"][l], 0)
            self.assertEqual(float(R["mixn"][l].abs().sum() + R["ffn"][l].abs().sum()), 0)
            self.near(self.logits(self.m, ivs=ivs, step=9), whole, 5e-5)
            on, off = self.m.new_state(), self.m.new_state()
            self.m.forward(self.ids, on)
            self.m.forward(self.ids, off, ivs=ivs)
            self.assertEqual((on.pos, on.toks, set(on.ssm), set(on.kv)), (off.pos, off.toks, set(off.ssm), set(off.kv)))
            if l == GLAYER:
                self.near(off.ssm[l], on.ssm[l], 0)
                self.near(off.gram, on.gram, 0)

    def test_generates(self):
        out = self.m.generate(self.ids, 8)
        self.assertEqual(out, self.logits(self.m, self.ids + out)[len(self.ids) - 1: -1].argmax(-1).tolist())


if __name__ == "__main__":
    unittest.main()
