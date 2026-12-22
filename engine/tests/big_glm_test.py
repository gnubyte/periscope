"""GLM-5.3-Flash (`glm5-next`) in Periscope against llama.cpp and transformers.

The model is tiny and random and is written here, by code, into a real GGUF file: 7 layers (KDA, KDA, MLA full, KDA,
MLA shared, MLA shared, MLA full) plus a NextN block, 2 dense layers, 26 experts, SwiGLU clamps tight enough to bite,
and a prompt four times longer than the indexer's budget.

tests/fixtures/big_glm/golden.npz holds what the two reference implementations made of that same file:
- `llama_logits`, `llama_layers` (the four streams after every layer, every 9th token): llama.cpp on the CPU with a
  float32 cache and without flash attention (its defaults round the cache to float16);
- `hf_logits`: transformers 5.27.1, modeling_glm5_next, eager attention, float32;
- `hf_loss`, `hf_grad_*`: the gradient of a loss with respect to a LoRA on every mixer output projection and every dense
  down projection, by autograd in transformers.
- `odd_llama`, `odd_hf`: the logits both make of a second model (ODD below), whose weights have no two dimensions alike.
transformers had one change: a selection is handed on past layers that make none, as llama.cpp does (released
transformers stops with an error when a KDA layer stands between a full and a shared layer).

    python tests/big_glm_test.py            (from engine/)
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))          # tiny_model, when unittest starts this file

from periscope.big.common import DENSE_GROUPS, Intervention, Recorder  # noqa: E402
from periscope.big.glm5next import Glm5Next, kda_scan  # noqa: E402
from periscope.gguf_io import GGUFFile, import_gguf  # noqa: E402
from periscope.strands import attach  # noqa: E402

gguf = import_gguf()
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "big_glm" / "golden.npz"

ARCH = "glm5-next"
MLA = [0, 0, 1, 0, 1, 1, 1]
FULL = [0, 0, 1, 0, 0, 0, 1]
L, NEXTN, DENSE = len(MLA), 1, 2
D, FFD, FFE, H, KD, HDK, V, RANK, QRANK = 32, 56, 12, 4, 8, 16, 16, 12, 20
IH, ID, POOL, BUDGET = 4, 10, 4, 16
E, TOPK, HC, KERNEL, CLAMP, SHARED = 26, 3, 4, 4, 0.5, 1
SPECIAL = ["<pad>", "<eos>", "<bos>", "<|user|>", "<|assistant|>"]
VOCAB = len(SPECIAL) + 257

# A second model whose weights have no two dimensions alike, so that nothing that is transposed, broadcast or reshaped
# wrongly fits by luck. It also starts with attention, has no dense layer, fewer experts than a dense layer has
# clusters, and other constants.
ODD = {"MLA": [1, 0, 0, 1, 1, 0, 1], "FULL": [1, 0, 0, 0, 1, 0, 0], "NEXTN": 0, "DENSE": 0, "D": 44, "FFE": 20, "H": 3,
       "KD": 10, "HDK": 14, "V": 18, "RANK": 22, "QRANK": 34, "IH": 7, "ID": 12, "POOL": 5, "BUDGET": 15, "E": 19,
       "TOPK": 6, "KERNEL": 8, "CLAMP": 0.8, "SHARED": 2}
ODD_KEYS = {"attention__layer_norm_rms_epsilon": 1e-3, "hyper_connection__sinkhorn_iterations": 3,
            "hyper_connection__epsilon": 1e-4, "expert_weights_scale": 1.7, "kda__gate_lower_bound": -10.0}


def odd():
    """While this is entered, the module's sizes are those of the second model."""
    return patch.multiple(sys.modules[__name__], **ODD)


def tiny_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    """Every tensor of the tiny model, float32, numpy order, under llama.cpp's names."""
    rng = np.random.default_rng(seed)

    def r(*shape, s=0.12, at=0.0):
        return (at + rng.standard_normal(shape) * s).astype(np.float32)
    t = {"token_embd.weight": r(VOCAB, D, s=0.5), "output.weight": r(VOCAB, D, s=0.3),
         "output_norm.weight": r(D, s=0.2, at=1)}
    for l in range(L + NEXTN):
        mla, full = (MLA[l], FULL[l]) if l < L else (1, 1)
        b = {"attn_norm.weight": r(D, s=0.2, at=1), "ffn_norm.weight": r(D, s=0.2, at=1)}
        for k in ("attn", "ffn") if l < L else ():                                # the NextN block has a plain residual
            b[f"hc_{k}_fn.weight"] = r(HC * (HC + 2), HC * D, s=0.15)
            b[f"hc_{k}_base.weight"] = r(HC * (HC + 2), s=0.7)
            b[f"hc_{k}_scale.weight"] = r(3, s=0.3, at=1)
        if mla:
            b |= {"attn_q_a.weight": r(QRANK, D), "attn_q_a_norm.weight": r(QRANK, s=0.2, at=1),
                  "attn_q_b.weight": r(H * HDK, QRANK, s=0.2), "attn_kv_a_mqa.weight": r(RANK, D),
                  "attn_kv_a_norm.weight": r(RANK, s=0.2, at=1), "attn_k_b.weight": r(H, RANK, HDK, s=0.3),
                  "attn_v_b.weight": r(H, V, RANK, s=0.2), "attn_output.weight": r(D, H * V)}
            if full:
                b |= {"indexer.attn_k.weight": r(ID, D), "indexer.attn_q_b.weight": r(IH * ID, QRANK),
                      "indexer.proj.weight": r(IH, D), "indexer.k_norm.weight": r(ID, s=0.2, at=1),
                      "indexer.k_norm.bias": r(ID, s=0.2), "indexer_compressor_gate.weight": r(ID, D, s=0.3),
                      "indexer_compressor_ape.weight": r(POOL, ID, s=0.7)}
        else:
            w = H * KD
            b |= {f"attn_{n}.weight": r(w, D) for n in "qkv"}
            b |= {f"ssm_conv1d_{n}.weight": r(1, w, 1, KERNEL, s=0.5) for n in "qkv"}
            b |= {"ssm_f_a.weight": r(KD, D), "ssm_f_b.weight": r(w, KD),
                  "ssm_g_a.weight": r(KD, D), "ssm_g_b.weight": r(w, KD),
                  "ssm_a": -np.exp(r(H, s=0.4)), "ssm_dt.bias": r(w, s=1.0, at=-1), "ssm_beta.weight": r(H, D),
                  "ssm_norm.weight": r(KD, s=0.2, at=1), "attn_output.weight": r(D, w)}
        if l < DENSE:
            b |= {"ffn_gate.weight": r(FFD, D), "ffn_up.weight": r(FFD, D), "ffn_down.weight": r(D, FFD)}
        else:
            b |= {"ffn_gate_inp.weight": r(E, D, s=0.15), "exp_probs_b.bias": r(E, s=0.15),
                  "ffn_gate_exps.weight": r(E, FFE, D), "ffn_up_exps.weight": r(E, FFE, D),
                  "ffn_down_exps.weight": r(E, D, FFE), "ffn_gate_shexp.weight": r(FFE * SHARED, D),
                  "ffn_up_shexp.weight": r(FFE * SHARED, D), "ffn_down_shexp.weight": r(D, FFE * SHARED)}
        if l >= L:
            b |= {"nextn.eh_proj.weight": r(D, 2 * D), "nextn.enorm.weight": r(D, s=0.2, at=1),
                  "nextn.hnorm.weight": r(D, s=0.2, at=1), "nextn.shared_head_norm.weight": r(D, s=0.2, at=1)}
        t |= {f"blk.{l}.{k}": v for k, v in b.items()}
    return t


def write_tiny_glm(path: str, tensors: dict | None = None, quant=None, four_dims=False, drop=(), **kv) -> str:
    """`quant`: a ggml type for every matrix whose rows it fits. `four_dims`: shapes as llama-quantize writes them.
    `drop`: keys to leave out; `kv`: keys (without the prefix, dots as __) to write with another value."""
    from tiny_model import _byte_tokens
    n = L + NEXTN
    w = gguf.GGUFWriter(path, arch=ARCH)
    keys = {
        "block_count": n, "nextn_predict_layers": NEXTN, "context_length": 4096, "embedding_length": D,
        "feed_forward_length": FFD, "vocab_size": VOCAB, "attention.head_count": H,
        "attention.head_count_kv": [int(m) for m in MLA] + [1] * NEXTN,
        "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6, "expert_count": E,
        "expert_used_count": TOPK, "expert_group_count": 1, "expert_group_used_count": 1, "ssm.conv_kernel": KERNEL,
        "kda.head_dim": KD, "kda.gate_lower_bound": -5.0, "attention.q_lora_rank": QRANK,
        "attention.kv_lora_rank": RANK,
        "rope.dimension_count": 0, "attention.key_length": RANK, "attention.value_length": RANK,
        "attention.key_length_mla": HDK, "attention.value_length_mla": V, "attention.indexer.head_count": IH,
        "attention.indexer.key_length": ID, "attention.indexer.top_k": BUDGET, "attention.indexer.kpool": POOL,
        "attention.indexer.kpool_select_tail": True, "attention.indexer.types": [bool(f) for f in FULL],
        "hyper_connection.count": HC, "hyper_connection.sinkhorn_iterations": 20, "hyper_connection.epsilon": 1e-6,
        "leading_dense_block_count": DENSE, "expert_feed_forward_length": FFE, "expert_shared_count": SHARED,
        "expert_weights_scale": 2.5, "expert_weights_norm": True, "swiglu_clamp_exp": [CLAMP] * n,
        "swiglu_clamp_shexp": [CLAMP] * n}
    keys |= {k.replace("__", "."): v for k, v in kv.items()}
    for k, v in keys.items():
        if k in drop:
            continue
        add = (w.add_array if isinstance(v, list) else w.add_bool if isinstance(v, bool) else
               w.add_uint32 if isinstance(v, int) else w.add_float32)
        add(f"{ARCH}.{k}", v)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "default")
    w.add_array("tokenizer.ggml.tokens", SPECIAL + _byte_tokens() + ["Ġt"])
    w.add_array("tokenizer.ggml.token_type", [3] * len(SPECIAL) + [1] * 257)
    w.add_array("tokenizer.ggml.merges", ["Ġ t"])
    w.add_uint32("tokenizer.ggml.bos_token_id", 2)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    for name, a in (tensors or tiny_tensors()).items():
        dt = None
        if quant is not None and quantizes(name, a, quant):
            a, dt = gguf.quants.quantize(a, quant), quant
        if four_dims:
            a = a.reshape((1,) * (4 - a.ndim) + a.shape)
        w.add_tensor(name, a, raw_dtype=dt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


def quantizes(name, a, quant) -> bool:
    """Roughly what llama-quantize leaves alone (norms, convolutions, router, mHC), and rows a block doesn't fit."""
    return (a.ndim >= 2 and a.shape[-1] % gguf.GGML_QUANT_SIZES[quant][0] == 0
            and not any(s in name for s in ("norm", "conv1d", "gate_inp", "hc_", "ssm_", "indexer")))


def prompt(n=64, seed=11):
    return np.random.default_rng(seed).integers(0, VOCAB, n).tolist()


def lora_start(shapes: dict, r=2, seed=5) -> dict:
    """Random A and B (B not zero, so both get a gradient)."""
    rng = np.random.default_rng(seed)
    return {n: ((rng.standard_normal((r, i)) / np.sqrt(i)).astype(np.float32),
                (rng.standard_normal((o, r)) * 0.05).astype(np.float32)) for n, (o, i) in shapes.items()}


def checksum(tensors) -> str:
    """Of all weights but `ssm_a`: numpy's float32 exp differs in the last bit between processors (Intel, Apple)."""
    names = sorted(n for n in tensors if not n.endswith(".ssm_a"))
    return hashlib.sha256(b"".join(n.encode() + tensors[n].tobytes() for n in names)).hexdigest()


def lora_names():
    return [f"blk.{l}.attn_output.weight" for l in range(L)] + [f"blk.{l}.ffn_down.weight" for l in range(DENSE)]


def loss_of(logits, ids):
    a = len(ids) // 2
    return F.cross_entropy(logits[a:-1], torch.tensor(ids[a + 1:]))


def gap(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)      # tensors this small only get slower with more, 100 times on a busy machine
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = write_tiny_glm(f"{cls.dir.name}/tiny.gguf")
        cls.ids = prompt()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def model(self, path=None):
        return Glm5Next(GGUFFile.open(str(path or self.path)), device="cpu", log=lambda *a: None)

    def run_(self, m, ids=None, sizes=None, ivs=None, hooks=None, rec=None, st=None):
        """All logits [T, V], the prompt cut into `sizes`."""
        ids, st = self.ids if ids is None else ids, st or m.new_state()
        out, a = [], 0
        for n in sizes or [len(ids)]:
            out.append(m.forward(ids[a:a + n], st, rec, ivs, "all", hooks)[0])
            a += n
        self.assertEqual(a, len(ids))
        return torch.cat(out).numpy()

    def streams(self, m, **k):
        """logits and the streams [T, hc, D] after every layer."""
        xs, step = {}, m.step

        def spy(l, x, *a, **kw):
            r = step(l, x, *a, **kw)
            xs[l] = r[0]
            return r
        m.step = spy
        lg = self.run_(m, **k)
        del m.step
        return lg, torch.stack([xs[l] for l in range(m.L)]).numpy()


class References(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.gold = np.load(GOLDEN)

    def test_model_and_prompt_are_the_recorded_ones(self):
        """If this fails, numpy's random stream changed, not Periscope: the recorded values belong to other weights."""
        self.assertEqual(self.gold["ids"].tolist(), self.ids)
        self.assertEqual(str(self.gold["weights"]), checksum(tiny_tensors()))

    def test_llama_cpp(self):
        lg, xs = self.streams(self.model())
        self.assertLess(gap(lg, self.gold["llama_logits"]), 2e-4)
        self.assertTrue((lg.argmax(-1) == self.gold["llama_logits"].argmax(-1)).all())
        for l in range(L):
            self.assertLess(gap(xs[l, ::9], self.gold["llama_layers"][l]), 2e-4, f"layer {l}")

    def test_transformers(self):
        lg = self.run_(self.model())
        self.assertLess(gap(lg, self.gold["hf_logits"]), 2e-4)
        self.assertTrue((lg.argmax(-1) == self.gold["hf_logits"].argmax(-1)).all())

    def test_a_model_without_equal_sizes(self):
        ids = prompt(67, 12)
        with odd():
            t = tiny_tensors(1)
            self.assertEqual(str(self.gold["odd_weights"]), checksum(t))
            m = self.model(write_tiny_glm(f"{self.dir.name}/odd.gguf", t, **ODD_KEYS))
        lg = self.run_(m, ids)
        for ref in ("odd_llama", "odd_hf"):
            self.assertLess(gap(lg, self.gold[ref]), 2e-4, ref)
            self.assertTrue((lg.argmax(-1) == self.gold[ref].argmax(-1)).all(), ref)
        self.assertLess(gap(lg, self.run_(m, ids, [1] * 67)), 2e-4)
        rec, act = Recorder(m.L), {}
        self.run_(m, ids, rec=rec, hooks={"ffn": act.__setitem__})
        self.assertEqual((m.n_exp, m.n_ffn_groups), (19, DENSE_GROUPS))
        self.assertEqual(gap(rec.cat()["ffn"][3][:, :19], act[3]), 0)
        self.assertEqual(float(rec.cat()["ffn"][3][:, 19:].abs().max()), 0)

    def test_lora_gradients(self):
        m = self.model()
        names = lora_names()
        lw = attach(m, names, 2, 4.0, lora_start({n: m.W[n].shape for n in names}))
        par = {n: w.trainable() for n, w in lw.items()}
        with torch.enable_grad():
            lg, _ = Glm5Next.forward.__wrapped__(m, self.ids, m.new_state(), None, None, "all")
            loss = loss_of(lg, self.ids)
            loss.backward()
        self.assertAlmostEqual(loss.item(), float(self.gold["hf_loss"]), places=4)
        for n in names:
            for p, ab in zip(par[n], "AB"):
                g = self.gold[f"hf_grad_{ab}_{n}"]
                self.assertGreater(np.linalg.norm(g), 1e-3)
                self.assertLess(np.linalg.norm(p.grad.numpy() - g) / np.linalg.norm(g), 1e-3, f"{n} {ab}")

    def test_training_keeps_layer_inputs_only(self):
        """Autograd holds each layer's input, not what the layer computed on the way; the gradients are still those of
        the plain graph, hooks are called once and may compute, and the state goes on as without gradients."""
        m, calls = self.model(), []
        hooks = {k: lambda l, a, k=k: calls.append((l, k, a.square().sum()))
                 for k in ("attn", "mixer", "ffn_in", "ffn")}
        names = lora_names()
        lw = attach(m, names, 2, 4.0, lora_start({n: m.W[n].shape for n in names}))
        par = [p for w in lw.values() for p in w.trainable()]
        grads, states, held = [], [], []
        for step in (m.step, lambda l, x, st, ivs, hooks, bypass=False: m.layer(l, x, st, ivs, hooks, bypass)):
            kept, st = {}, m.new_state()

            def pack(t):
                kept[t.untyped_storage().data_ptr()] = t
                return t
            m.step = step
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                a, _ = Glm5Next.forward.__wrapped__(m, self.ids[:40], st, None, None, "all")
                b, _ = Glm5Next.forward.__wrapped__(m, self.ids[40:], st, None, None, "all", hooks)
                loss = loss_of(torch.cat([a, b]), self.ids) + 1e-3 * sum(c[2] for c in calls)
            held.append(sum(t.untyped_storage().nbytes() for t in kept.values()))
            grads.append(torch.autograd.grad(loss, par))
            states.append(st)
            self.assertEqual([c[:2] for c in calls], [(l, k) for l in range(L) for k in hooks if k != "attn" or MLA[l]])
            calls.clear()
            del m.step
        self.assertLess(held[0], 0.1 * held[1])
        for a, b in zip(*grads):
            self.assertLess(gap(a, b), 1e-5 * max(1.0, float(b.abs().max())))
        for k in ("kv", "conv", "ssm", "pool", "tail"):
            a, b = (getattr(st, k) for st in states)
            self.assertEqual(sorted(a), sorted(b), k)
            for l in a:
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a[l], b[l])), (k, l))

    def test_the_fixture_covers_what_it_should(self):
        """The clamps and the selection change the result, so agreeing with the references means something."""
        m = self.model()
        base = self.run_(m)
        m.clamp_exp = [0.0] * len(m.clamp_exp)
        no_exp = self.run_(m)
        m.clamp_sh = [0.0] * len(m.clamp_sh)
        self.assertGreater(gap(base, no_exp), 1e-2)
        self.assertGreater(gap(no_exp, self.run_(m)), 1e-2)
        m = self.model()
        m.top_pools = 1000
        self.assertLess(gap(base[:BUDGET], self.run_(m)[:BUDGET]), 1e-4)
        self.assertGreater(gap(base, self.run_(m)), 1e-2)


class Mechanics(Base):
    def test_chunks(self):
        m = self.model()
        whole = self.run_(m)
        for sizes in ([1] * 64, [20, 1, 1, 7, 35], [5] * 12 + [4], [3, 61], [16, 48], [15, 2, 47]):
            self.assertLess(gap(whole, self.run_(m, sizes=sizes)), 2e-4, sizes)

    def test_short_prompts(self):
        m = self.model()
        whole = self.run_(m)
        for n in (1, 2, 3, 4, 5, 16, 17, 21):
            self.assertLess(gap(whole[:n], self.run_(m, self.ids[:n])), 2e-4, n)

    def test_a_clone_goes_its_own_way(self):
        m = self.model()
        st = m.new_state()
        m.forward(self.ids[:30], st)
        a, b = st.clone(), st.clone()
        self.run_(m, prompt(20, 1), [7, 1, 12], st=a)
        x = self.run_(m, self.ids[30:], st=b)
        y = self.run_(m, self.ids[30:], [1] * 34, st=st)
        self.assertEqual((a.pos, b.pos, st.pos), (50, 64, 64))
        self.assertLess(gap(x, y), 2e-4)
        self.assertLess(gap(x, self.run_(m)[30:]), 2e-4)

    def test_blocks(self):
        """Going through a long prompt in small spans and blocks changes nothing, whichever hooks look on."""
        from periscope.big import glm5next
        m, seen = self.model(), {}
        hooks = {k: lambda l, a, k=k: seen.__setitem__((k, l), a) for k in ("attn", "mixer", "ffn_in", "ffn")}
        whole = self.run_(m, hooks=hooks)
        want, seen = seen, {}
        for block, span in ((400, 1024), (1 << 25, 16), (1 << 25, 7), (400, 5)):
            with patch.multiple(glm5next, BLOCK=block, SPAN=span):
                self.assertLess(gap(whole, self.run_(m)), 2e-5)
                self.assertLess(gap(whole[21:], self.run_(m, hooks=hooks, sizes=[21, 43])[21:]), 1e-4)
                self.assertLess(gap(whole, self.run_(m, hooks=hooks)), 2e-5)
            self.assertEqual(sorted(seen), sorted(want))
            for k in want:
                self.assertEqual(seen[k].shape, want[k].shape)
                self.assertLess(gap(seen[k], want[k]), 5e-5, k)

    def test_equal_scores_are_settled_the_same_way_every_time(self):
        """Pools that every indexer head scores 0 are a tie. Whole or token by token, the same ones must win it."""
        m = self.model()
        for l in range(L):
            if FULL[l]:
                m.W[f"blk.{l}.indexer.proj.weight"].set(np.zeros((IH, D), np.float32))
        whole = self.run_(m)
        for sizes in ([1] * 64, [40, 24], [29, 1, 34]):
            self.assertLess(gap(whole, self.run_(m, sizes=sizes)), 2e-4, sizes)

    def test_the_state_keeps_no_selection(self):
        """It is as large as 2,000 numbers per token, and nothing reads it after the call."""
        m, st = self.model(), None
        for ids in (self.ids, [5]):
            st = m.new_state() if st is None else st
            m.forward(ids, st)
            self.assertIsNone(st.sel)

    def test_kda_chunked_equals_step_by_step(self):
        torch.manual_seed(0)
        T, h, d = 45, 3, 8
        q, k, v = (torch.randn(T, h, d, dtype=torch.float64) for _ in range(3))
        k, beta = F.normalize(k, dim=-1), torch.rand(T, h, dtype=torch.float64)
        S = torch.randn(h, d, d, dtype=torch.float64)
        for floor in (-5.0, -0.5):
            g = floor * torch.rand(T, h, d, dtype=torch.float64)
            (a, sa), (b, sb) = kda_scan(q, k, v, g, beta, S), kda_scan(q, k, v, g, beta, S, floor)
            self.assertLess(gap(a, b), 1e-11)
            self.assertLess(gap(sa, sb), 1e-11)

    def test_attention_hook(self):
        m, got = self.model(), {}
        whole = self.run_(m)
        with_hook = self.run_(m, hooks={"attn": lambda l, a: got.__setitem__(l, a)})
        self.assertEqual(gap(whole, with_hook), 0)
        self.assertEqual(sorted(got), [l for l in range(L) if MLA[l]])
        for l, a in got.items():
            self.assertEqual(tuple(a.shape), (H, 64, 64))
            self.assertLess(float((a.sum(-1) - 1).abs().max()), 1e-5)
            self.assertEqual(float(a.triu(1).abs().max()), 0)
            self.assertLessEqual(int((a > 0).any(0).sum(-1).max()), BUDGET + POOL - 1)
        self.run_(m, sizes=[40, 1, 23], hooks={"attn": lambda l, a: got.__setitem__(l, a)})
        self.assertEqual(tuple(got[2].shape), (H, 23, 64))

    def test_quantized_file_with_four_dimensions(self):
        """The same numbers, once quantized and with llama-quantize's 4-dimensional shapes, once as float32."""
        t = tiny_tensors()
        for q in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0):
            back = {n: gguf.quants.dequantize(gguf.quants.quantize(a, q), q) if quantizes(n, a, q) else a
                    for n, a in t.items()}
            self.assertGreater(sum(quantizes(n, a, q) for n, a in t.items()), 40)
            a = self.run_(self.model(write_tiny_glm(f"{self.dir.name}/{q.name}.gguf", t, q, four_dims=True)))
            b = self.run_(self.model(write_tiny_glm(f"{self.dir.name}/{q.name}-f32.gguf", back)))
            self.assertLess(gap(a, b), 1e-4, q.name)

    def test_reads_only_the_picked_experts(self):
        """Watches the bytes that are read from the file: of an expert tensor, only the slices of picked experts."""
        for ids in ([7], [7, 9, 30]):
            m, acts, reads = self.model(), {}, []
            read = m.store._files.read

            def spy(path, offset, out, *a, **k):
                reads.append((offset, offset + len(out)))
                return read(path, offset, out, *a, **k)
            m.store._files.read = spy
            m.forward(ids, m.new_state(), hooks={"ffn": acts.__setitem__})
            for l in range(DENSE, L):
                want = set(acts[l].any(0).nonzero()[:, 0].tolist())
                for part in ("gate", "up", "down"):
                    t = m.gf.raw(f"blk.{l}.ffn_{part}_exps.weight")
                    a, one, got = int(t.data_offset), t.n_bytes // E, set()
                    for x, y in reads:
                        x, y = max(x - a, 0), min(y - a, t.n_bytes)
                        got |= set(range(x // one, -(-y // one))) if x < y else set()
                    self.assertEqual(got, want)
            for name in m.gf.tensors:                                        # and nothing of the NextN block
                if name.startswith(f"blk.{L}."):
                    t = m.gf.raw(name)
                    self.assertFalse([r for r in reads if r[0] < t.data_offset + t.n_bytes and r[1] > t.data_offset])
                    self.assertNotIn(name, m.W)

    def test_generate_lens_and_scores(self):
        m = self.model()
        seq = list(self.ids[:20])
        out = m.generate(seq, max_new=6)
        for t in out:
            self.assertEqual(int(self.run_(m, seq)[-1].argmax()), t)
            seq.append(t)
        rec = Recorder(L)
        lg = self.run_(m, rec=rec)
        top, _ = m.lens(rec.read[0][:, -1])
        self.assertEqual(tuple(top.shape), (L + 1, 5))
        self.assertEqual(int(top[-1, 0]), int(lg[-1].argmax()))
        lp = torch.from_numpy(lg).log_softmax(-1)[torch.arange(63), torch.tensor(self.ids[1:])]
        self.assertLess(gap(m.seq_logprobs(self.ids), lp), 1e-5)

    def test_files_it_can_not_read_say_why(self):
        p = f"{self.dir.name}/bad.gguf"
        for kw, msg in (({"drop": ("attention.indexer.kpool",)}, "no glm5-next.attention.indexer.kpool"),
                        ({"attention__indexer__types": [False] * L}, "no layer before it"),
                        ({"rope__dimension_count": 8}, "rotary"), ({"expert_group_count": 2}, "routing")):
            with self.assertRaisesRegex(RuntimeError, msg):
                self.model(write_tiny_glm(p, **kw))


class Interventions(Base):
    def test_recorder(self):
        m, rec, act = self.model(), Recorder(L), {}
        self.run_(m, sizes=[40, 1, 23], rec=rec, hooks={"ffn": lambda l, a: act.setdefault(l, []).append(a)})
        c = rec.cat()
        self.assertEqual(tuple(c["mix"].shape), (L, 64, m.n_mix))
        self.assertEqual(tuple(c["ffn"].shape), (L, 64, m.n_ffn_groups))
        self.assertEqual((m.n_mix, m.n_ffn_groups), (H, E))
        self.assertEqual([m.ffn_units(l) for l in (0, 1, 2)], [(DENSE_GROUPS, "cluster")] * 2 + [(E, "expert")])
        self.assertEqual([m.mixer_shape(l) for l in (0, 2)], [(H, KD), (H, V)])
        for l in range(L):
            a = torch.cat(act[l])
            if l < DENSE:
                self.assertEqual(tuple(a.shape), (64, FFD))
                self.assertEqual(float(c["ffn"][l][:, DENSE_GROUPS:].abs().max()), 0)
            else:
                self.assertLess(gap(a, c["ffn"][l]), 1e-6)
                self.assertTrue(((a > 0).sum(-1) == TOPK).all())
                self.assertLess(gap(a.sum(-1), np.full(64, 2.5)), 1e-4)
        self.assertEqual(tuple(c["resid"].shape), (L + 1, 64, D))
        self.assertEqual(tuple(torch.cat(rec.read, 1).shape), (L + 1, 64, D))

    def test_what_a_block_writes_is_what_the_stream_mean_gains(self):
        m = self.model()
        x, st = m.start(self.ids, m.new_state()), m.new_state()
        with torch.no_grad():
            for l in range(L):
                y, mo, _, fo, _ = m.step(l, x, st, [], {})
                # the mixing matrix is doubly stochastic up to what 20 Sinkhorn rounds leave
                self.assertLess(gap(m.mean(y), m.mean(x) + mo + fo), 2e-2 * float(m.mean(y).abs().max()), l)
                x = y

    def columns(self, name, cols, k):
        """The model with some input columns of a matrix multiplied by k: what freezing those inputs must equal."""
        m = self.model()
        w = m.W[name].numpy().copy()
        w[:, cols] *= k
        m.W[name].set(w)
        return self.run_(m)

    def test_freeze_heads(self):
        m = self.model()
        base = self.run_(m)
        for l, h in ((0, 1), (2, 3), (4, 0), (6, 2)):
            n, d = m.mixer_shape(l)
            cols = slice(h * d, (h + 1) * d)
            for mode, k in (("zero", 0.0), ("scale", 0.3)):
                got = self.run_(m, ivs=[Intervention(l, "mixer", h, mode, k)])
                self.assertLess(gap(got, self.columns(f"blk.{l}.attn_output.weight", cols, k)), 1e-4)
                self.assertGreater(gap(got, base), 1e-3)
            vec, seen = torch.randn(1, d), {}
            for mode in ("mean", "clamp"):
                self.run_(m, ivs=[Intervention(l, "mixer", h, mode, vec=vec)], hooks={"mixer": seen.__setitem__})
                self.assertEqual(gap(seen[l][:, cols], vec.expand(64, -1)), 0)
        self.assertEqual(gap(base, self.run_(m)), 0)

    def test_freeze_experts(self):
        m, act = self.model(), {}
        hooks = {"ffn": act.__setitem__}
        base = self.run_(m, hooks=hooks)
        l = 3
        e = int((act[l] > 0).sum(0).argmax())
        rare = int((act[l] > 0).sum(0).argmin())
        for mode in ("zero", "mean"):
            got = self.run_(m, ivs=[Intervention(l, "ffn", e, mode)], hooks=hooks)
            self.assertEqual(float(act[l][:, e].abs().max()), 0)
            self.assertTrue(((act[l] > 0).sum(-1) == TOPK).all(), "another expert takes its place")
            self.assertGreater(gap(got, base), 1e-3)
        self.run_(m, ivs=[Intervention(l, "ffn", rare, "clamp")], hooks=hooks)
        self.assertTrue((act[l][:, rare] > 0).all())
        self.assertTrue(((act[l] > 0).sum(-1) == TOPK).all())
        other = self.model()
        other.W[f"blk.{l}.ffn_down_exps.weight"].set(other.W[f"blk.{l}.ffn_down_exps.weight"].numpy(e) * 0.25, e=e)
        want = self.run_(other)
        for sizes in (None, [1] * 64):                                       # one token takes another path than many
            got = self.run_(m, sizes=sizes, ivs=[Intervention(l, "ffn", e, "scale", 0.25)])
            self.assertLess(gap(got, want), 2e-4)

    def test_freeze_dense_clusters(self):
        m = self.model()
        cols = slice(5 * (FFD // DENSE_GROUPS), 6 * (FFD // DENSE_GROUPS))
        for mode, k in (("zero", 0.0), ("scale", 2.0)):
            got = self.run_(m, ivs=[Intervention(1, "ffn", 5, mode, k)])
            self.assertLess(gap(got, self.columns("blk.1.ffn_down.weight", cols, k)), 1e-4)
        seen = {}
        iv = Intervention(1, "ffn", 5, "mean", vec=torch.tensor([0.5, -0.25]))
        self.run_(m, ivs=[iv], hooks={"ffn": seen.__setitem__})
        self.assertEqual(gap(seen[1][:, cols], np.array([[0.5, -0.25]]).repeat(64, 0)), 0)

    def test_steer(self):
        m, a, b = self.model(), Recorder(L), Recorder(L)
        vec = torch.randn(D)
        self.run_(m, rec=a)
        self.run_(m, rec=b, ivs=[Intervention(3, "steer", k=1.5, vec=vec)])
        a, b = a.cat()["resid"].float(), b.cat()["resid"].float()
        self.assertEqual(gap(a[:4], b[:4]), 0)
        self.assertLess(gap(b[4] - a[4], (1.5 * vec).expand(64, -1)), 5e-3)      # recordings are float16

    def test_bypass(self):
        """A skipped layer writes nothing, but its caches, memory and selection go on, so chunks still agree."""
        m = self.model()
        base = self.run_(m)
        for off in ([0], [2], [3], [4], [2, 6], list(range(L))):
            ivs, rec = [Intervention(l, "layer") for l in off], Recorder(L)
            got = self.run_(m, ivs=ivs, rec=rec)
            c = rec.cat()
            for l in off:
                self.assertEqual(gap(c["resid"][l], c["resid"][l + 1]), 0)
                self.assertEqual(float(c["mix"][l].abs().max() + c["ffn"][l].abs().max() + c["mixn"][l].max()), 0)
            self.assertGreater(gap(got, base), 1e-3)
            self.assertLess(gap(got, self.run_(m, ivs=ivs, sizes=[21, 1, 1, 41])), 2e-4)
        emb = m.unembed(m.start(self.ids, m.new_state()))
        self.assertLess(gap(got, emb), 1e-6)

    def test_expert_direction(self):
        m = self.model()
        x = torch.randn(D)
        g, u, d = (m.W[f"blk.4.ffn_{n}_exps.weight"].full(6) for n in ("gate", "up", "down"))
        want = d @ (F.silu((g @ x).clamp(max=CLAMP)) * (u @ x).clamp(-CLAMP, CLAMP))
        self.assertLess(gap(m.ffn_effect(4, 6, mean_in=x), want), 1e-5)


if __name__ == "__main__":
    unittest.main()
