"""Qwen4 35B-A3B (llama.cpp architecture `qwen4exp`) as a hookable model, read from the GGUF in its own quantization.

What a layer does, following llama.cpp's src/models/qwen4exp.cpp (tests/big_qwen4_test.py compares the two):

- The residual is `hc` parallel streams [T, hc, D]. In place of a layer norm, a *mixer* gates the normed streams and
  averages them into the block's input, and gives each stream a weight (0..2) for adding the block's output back.
- Most layers are Gated DeltaNet: a recurrent state per value head that every token decays, corrects and reads.
- Every 4th layer is gated full attention (GQA, rotary position on part of each head). Past the QSA budget (2048
  tokens on the real model) each query sees only the best-scoring blocks of 4 tokens, plus the unfinished block.
- One layer first adds the engram: rows of a huge table picked by a hash of the last few token ids.
- Then a mixture of experts plus one shared expert. A last mixer stands in for the output norm.

The converter writes matrices that read the same input as one tensor ([qkv | gate], [beta | alpha], [down | inject]);
files with separate tensors are read too. The multi-token-prediction block, if the file has one, is not used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from ..packs.engram_addr import EngramSpec, row_ids
from .common import DENSE_GROUPS, BigModel, rms

ENGRAM = "per_layer_token_embd"
CHUNK = 64              # tokens per block of the DeltaNet recurrence (a power of two)
ATT_CELLS = 1 << 25     # attention weights computed at once (heads x queries x keys): bounds memory on long prompts
DELTA_ROWS = 1024       # tokens a DeltaNet layer takes at a time, for the same reason (a multiple of CHUNK)
GROUP = 64              # experts run together, over at most
GROUP_ROWS = 8192       # rows (the ones that fill up an expert's share included)


@dataclass
class State:
    """What a sequence leaves behind. Tensors in here are replaced, never written to, so a clone shares them."""
    pos: int = 0
    kv: dict = field(default_factory=dict)      # layer -> (k [S, KV, HD], v [S, KV, HD])
    conv: dict = field(default_factory=dict)    # layer -> last (kernel - 1) inputs of the DeltaNet's convolution
    ssm: dict = field(default_factory=dict)     # layer -> recurrent state [Hv, d, d]
    idx: dict = field(default_factory=dict)     # layer -> (raw indexer keys of the unfinished block, pooled keys)
    gram: torch.Tensor | None = None            # inputs the engram's dilated convolution still reaches back to
    toks: tuple = ()                            # last (n-gram size - 1) token ids: the next chunk's hashes need them
    rows: object = None                         # engram rows of the tokens being run

    def clone(self):
        return State(self.pos, dict(self.kv), dict(self.conv), dict(self.ssm), dict(self.idx), self.gram, self.toks,
                     self.rows)


def causal_conv(x, w, hist, dil=1):
    """Depthwise causal convolution over time: x [T, C], w [C, K]. `hist` holds the (K - 1) * dil inputs before x
    (None at the start: zeros). Returns (y [T, C], the history the next call needs)."""
    T, K = x.shape[0], w.shape[1]
    n = (K - 1) * dil
    xx = torch.cat([x.new_zeros(n, x.shape[1]) if hist is None else hist, x])
    y = sum(xx[j * dil: j * dil + T] * w[:, j] for j in range(K))
    return y, xx[T:].clone()


class _UnitInverse(torch.autograd.Function):
    """(I + N)^-1 for the strictly lower part of N [..., c, c], c a power of two. Built by doubling the size of the
    solved diagonal blocks, so it needs nothing but matmul (a triangular solve is slow on a GPU), and the backward
    pass needs the inverse only, not the steps that led to it."""

    @staticmethod
    def forward(ctx, N):
        c = N.shape[-1]
        M, at, s = torch.eye(c, device=N.device, dtype=N.dtype), torch.arange(c, device=N.device), 1
        while s < c:
            blk = at // s
            corner = ((blk[:, None] % 2 == 1) & (blk[:, None] - 1 == blk[None])).to(N.dtype)
            M = M - M @ (N * corner) @ M
            s *= 2
        M = M.expand_as(N)
        ctx.save_for_backward(M)
        return M.clone()

    @staticmethod
    def backward(ctx, g):
        Mt = ctx.saved_tensors[0].transpose(-1, -2)
        return -(Mt @ g @ Mt).tril(-1)


def gated_delta(q, k, v, g, b, S, chunk=CHUNK):
    """The Gated DeltaNet recurrence, all heads at once. For every token t:

        S = S * exp(g_t);  S = S + k_t (b_t (v_t - S^T k_t))^T;  out_t = S^T q_t

    q, k, v [H, T, d]; g (log decay) and b (write strength) [H, T]; S [H, d, d] or None. Returns (out [H, T, d], S).

    Within a block of tokens the corrections d_t = b_t (v_t - S^T k_t) solve (I + N) d = b v - (b k decayed) S with N
    strictly lower triangular, so a block needs matrix products only, and the loop runs once per block, not per token.
    That is much faster on a GPU, and training keeps one S per block instead of one per token."""
    H, T, d = v.shape
    if S is None:
        S = v.new_zeros(H, d, d)
    if T == 1:                                           # one token (generating): the definition itself
        S = S * g[..., None].exp()
        S = S + k.transpose(-1, -2) @ ((v - k @ S) * b[..., None])
        return q @ S, S
    c = min(chunk, 1 << (T - 1).bit_length())
    n = -(-T // c)
    if n * c > T:                                        # padding writes nothing: g = b = 0
        p = n * c - T
        q, k, v = (F.pad(a, (0, 0, 0, p)) for a in (q, k, v))
        g, b = F.pad(g, (0, p)), F.pad(b, (0, p))
    q, k, v = (a.reshape(H, n, c, d) for a in (q, k, v))
    g, b = g.reshape(H, n, c), b.reshape(H, n, c)
    low = torch.ones(c, c, device=v.device).tril()
    strict = low.tril(-1)
    # decay between tokens j and i of a block, summed from j on (differences of one running sum would lose digits)
    pair = (g[..., None] * strict).cumsum(-2).exp() * low
    first = g.cumsum(-1).exp()                           # decay from the start of the block
    kb = k * b[..., None]
    N = (kb @ k.transpose(-1, -2)) * pair
    M = _UnitInverse.apply(N)
    d0 = M @ (v * b[..., None])                          # the corrections if S were 0
    dS = M @ (kb * first[..., None])                     # and how they fall with S
    seen = (q @ k.transpose(-1, -2)) * pair
    q0 = q * first[..., None]
    k1 = (k * pair[:, :, -1, :, None]).transpose(-1, -2)
    out = []
    for i in range(n):
        dt = d0[:, i] - dS[:, i] @ S
        out.append(q0[:, i] @ S + seen[:, i] @ dt)
        S = S * first[:, i, -1, None, None] + k1[:, i] @ dt
    return torch.cat(out, 1)[:, :T], S


def best_blocks(score, visible, k):
    """[T, P] bool: each query's k best visible blocks. Exact ties (scores are sums of rectified products, so zeros
    are common) go to the earlier block. The reference leaves ties open: torch.topk and ggml_top_k differ, and
    ggml's own choice changes with the C++ library; transformers' `deterministic` mode takes the earlier block too."""
    score = score.masked_fill(~visible, float("-inf"))
    kth = score.topk(k, -1).values.amin(-1, keepdim=True)
    above, tied = score > kth, score == kth
    room = k - above.sum(-1, keepdim=True, dtype=torch.int32)
    return (above | (tied & (tied.cumsum(-1, dtype=torch.int32) <= room))) & visible


def group_picks(topi):
    """Who goes to which expert, for experts run in groups. topi [T, k], on the CPU: each token's picks. Yields
    (experts, at [n, m], rows [n, m]): where in the flattened picks, and in which token's row, each expert's share is.
    Shares are filled up to the longest of their group with at = T k, row 0; experts are taken by the length of their
    share, and one with less than half of the group's longest starts a new group, so there is little to fill."""
    T, K = topi.shape
    e, order = topi.flatten().sort(stable=True)
    es, n = e.unique_consecutive(return_counts=True)
    start = n.cumsum(0) - n
    by = n.argsort(descending=True, stable=True)
    es, n, start, i = es[by], n[by], start[by], 0
    while i < len(es):
        m = int(n[i])
        j = min(len(es), i + max(1, min(GROUP, GROUP_ROWS // m)))
        if m > 4:
            j = i + int((n[i:j] * 2 >= m).sum())
        a = torch.arange(m)[None]
        real = a < n[i:j, None]
        at = torch.where(real, order[(start[i:j, None] + a).clamp(max=T * K - 1)], T * K)
        yield es[i:j].tolist(), at, torch.where(real, at // K, 0)
        i = j


class Qwen4Exp(BigModel):
    def __init__(self, gf, device=None, log=print, budget: float | None = None):
        super().__init__(gf, device, log, budget)
        if self.arch != "qwen4exp":
            raise RuntimeError(f"Qwen4Exp does not implement {self.arch}")
        hp = gf.hp
        layers = int(hp("block_count"))
        self.L = layers - int(hp("nextn_predict_layers", 0) or 0)     # the last block(s) only predict further ahead
        self.D = int(hp("embedding_length"))
        self.H = int(hp("attention.head_count"))
        kv = hp("attention.head_count_kv")
        self.KV = int(max(kv)) if isinstance(kv, (list, tuple)) else int(kv)
        self.HD = int(hp("attention.key_length"))
        self.eps = float(hp("attention.layer_norm_rms_epsilon"))
        self.att_scale = float(hp("attention.scale", 0) or 0) or 1.0 / math.sqrt(self.HD)
        self.rope_dim = int(hp("rope.dimension_count") or self.HD)
        self.rope_base = float(hp("rope.freq_base", 10000.0))
        self.hc = int(hp("hyper_connection.count"))
        self.hc_rank = int(hp("hyper_connection.low_rank"))
        self.interval = int(hp("full_attention_interval", 4) or 4)
        recur = hp("attention.recurrent_layers")
        if recur is None:
            recur = [(l + 1) % self.interval != 0 for l in range(self.L)]
        elif not isinstance(recur, (list, tuple)):
            recur = [recur] * self.L
        self.recur = [bool(r) for r in recur[: self.L]]
        # DeltaNet
        self.ssm_groups = int(hp("ssm.group_count"))      # key heads
        self.ssm_vheads = int(hp("ssm.time_step_rank"))   # value heads
        self.ssm_state = int(hp("ssm.state_size"))        # numbers per head
        self.key_dim = self.ssm_groups * self.ssm_state
        # QSA: past `qsa_blocks` finished blocks of `qsa_size` tokens a query picks which ones it attends to
        ratios = hp("attention.compress_ratios") or 0
        ratios = list(ratios[: self.L]) if isinstance(ratios, (list, tuple)) else [ratios] * self.L
        self.qsa = [0 if self.recur[l] else int(r) for l, r in enumerate(ratios)]
        self.qsa_heads = int(hp("attention.indexer.head_count", 0) or 0)
        self.qsa_dim = int(hp("attention.indexer.key_length", 0) or 0)
        self.qsa_budget = int(hp("attention.indexer.top_k", 0) or 0)
        # experts
        self.n_exp = int(hp("expert_count", 0) or 0)
        self.top_k = int(hp("expert_used_count", 0) or 0)
        self.exp_scale = float(hp("expert_weights_scale", 0) or 0) or 1.0
        self.moe = self.n_exp > 0
        self.n_ffn_groups = self.n_exp if self.moe else DENSE_GROUPS
        # components: as many per layer as there are attention heads. A DeltaNet layer's value heads are split into the
        # same number, neighbours in key-head order, so heads that share a key stay together. llama.cpp's converter
        # stores the value heads "tiled": head j goes with key head j % Hk.
        Hk, Hv = self.ssm_groups, self.ssm_vheads
        self.n_mix = self.H
        order = sorted(range(Hv), key=lambda j: (j % Hk, j))
        self.dn_heads = [[] for _ in range(self.n_mix)]                     # component -> value heads
        for i, j in enumerate(order):
            self.dn_heads[i * self.n_mix // Hv].append(j)
        self.dn_kgroups = [sorted({j % Hk for j in hs}) for hs in self.dn_heads]   # component -> key heads
        self.dn_member = torch.tensor([[float(j in hs) for hs in self.dn_heads] for j in range(Hv)], device=self.device)
        self.mix_dim = max(self.H * self.HD, Hv * self.ssm_state)
        # weights
        self.check_file()
        self.engram = EngramSpec.from_gguf(getattr(gf, "paths", None) or gf.path) if hp("ple.layers") else None
        top = ("token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight",
               "output_hc_up.weight", f"{ENGRAM}.weight", f"{ENGRAM}.scale")
        for n in gf.tensors:
            if n in top or (n.startswith("blk.") and int(n.split(".")[1]) < self.L):
                sh = self.store.shape(n)
                if len(sh) == 1 or "norm" in n or n.endswith(("conv1d.weight", "ffn_gate_inp_shexp.weight")):
                    self.W[n] = self.store.vector(n)            # small, and used as numbers rather than as a matrix
                else:
                    self.W[n] = self.store.matrix(n) if len(sh) == 2 else self.store.experts(n)
        self.vocab = self.W["token_embd.weight"].shape[0]
        self.out_w = self.W.get("output.weight", self.W["token_embd.weight"])
        ar = torch.arange(0, self.rope_dim, 2, dtype=torch.float32) / self.rope_dim
        self.inv_freq = (1.0 / (self.rope_base ** ar)).to(self.device)
        self.FF = next((self.store.shape(n)[-1] for n in self.W         # (hc_ffn_down belongs to the mixer)
                        if n.endswith((".ffn_down_exps.weight", ".ffn_down.weight"))), 0)
        if self.moe:
            self.ffn_group = 1
        else:
            self.ffn_group = self.FF // DENSE_GROUPS

    def check_file(self):
        """Refuse what the converter can write but this code can't run, rather than compute something else."""
        names = self.gf.tensors
        if self.gf.meta.get("prism.hadamard.version") is not None:
            raise RuntimeError("This GGUF stores its weights Hadamard-rotated, which Periscope can't read yet")
        if "blk.0.hc_attn_norm.weight" not in names or "output_hc_norm.weight" not in names:
            raise RuntimeError("This GGUF has no main layers (it holds only the draft head or a part of the model)")
        if self.gf.hp("ple.layers") and f"{ENGRAM}.weight" not in names:
            raise RuntimeError("This GGUF was made without the model's n-gram table (per_layer_token_embd.weight), and "
                               "Periscope can't read the table from a file of its own yet. Use a GGUF that includes it")
        table = names.get(f"{ENGRAM}.weight")
        if table is not None and table.dtype == "F8_E4M3" and f"{ENGRAM}.scale" not in names:
            raise RuntimeError("This GGUF holds the n-gram table as 8-bit floats without their scale "
                               f"({ENGRAM}.scale). Convert the model again with a current llama.cpp")
        odd = [n for n in names if n != f"{ENGRAM}.scale" and (not n.startswith("blk.") or int(n.split(".")[1]) < self.L)
               and n.endswith((".scale", ".input_scale", "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_qkv.bias"))]
        if odd:
            raise RuntimeError(f"This GGUF has tensors Periscope can't apply yet ({odd[0]} and {len(odd) - 1} more). "
                               "Files quantized with llama-quantize (Q4_K_M, Q8_0, ...) don't")

    # ------------------------------------------------------------------ description
    def is_attn(self, l):
        return not self.recur[l]

    def layer_type(self, l):
        return "deltanet" if self.recur[l] else "attn"

    def mixer_shape(self, l):
        return (self.ssm_vheads, self.ssm_state) if self.recur[l] else (self.H, self.HD)

    def comp_heads(self, l):
        return self.dn_heads if self.recur[l] else None

    def ffn_units(self, l):
        return (self.n_exp, "expert") if self.moe else (DENSE_GROUPS, "cluster")

    def hp_info(self):
        d = {"layers": self.L, "d_model": self.D, "ffn": self.FF, "heads": self.H, "kv_heads": self.KV,
             "head_dim": self.HD, "vocab": self.vocab, "rope_dim": self.rope_dim, "rope_base": self.rope_base,
             "full_attention_interval": self.interval, "streams": self.hc, "stream_rank": self.hc_rank,
             "ssm_key_heads": self.ssm_groups, "ssm_value_heads": self.ssm_vheads, "ssm_state": self.ssm_state}
        if self.moe:
            d.update(experts=self.n_exp, experts_per_token=self.top_k, expert_ffn=self.FF)
        if any(self.qsa):
            d.update(sparse_attention_budget=self.qsa_budget, sparse_attention_block=max(self.qsa))
        if self.engram:
            e = self.engram
            d.update(engram_layer=e.layer, engram_rows=e.table_rows, engram_ngram=e.ngram_size,
                     engram_heads=e.n_heads, engram_width=e.row_width)
        return d

    def new_state(self):
        return State()

    # ------------------------------------------------------------------ pieces
    def vec(self, l, name):
        """A small tensor of layer l, as it is stored on the device."""
        return self.W[f"blk.{l}.{name}"]

    def pair(self, l, merged, a, b, x, n_b):
        """Two projections of the same input: one tensor holding both ([a | b], b has n_b rows), or two."""
        if self.has(l, merged):
            y = self.w(l, merged).mm(x)
            return y[..., : y.shape[-1] - n_b], y[..., y.shape[-1] - n_b:]
        return self.w(l, a).mm(x), self.w(l, b).mm(x)

    def rope(self, x, pos):
        """x [T, heads, dim], pos [T]. The file's interleaved M-RoPE gives every rotated pair the time, height or
        width position; for text all three are the token's position, so it is the plain rotary embedding on the first
        `rope_dim` numbers of each head."""
        ang = pos.to(torch.float32)[:, None] * self.inv_freq[None]
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        h = self.rope_dim // 2
        x1, x2 = x[..., :h], x[..., h: 2 * h]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., 2 * h:]], -1)

    def collapse(self, x, norm, up, down):
        """Streams [T, hc, D] -> the block's input [T, D]: normed, gated number by number, averaged. `down` maps the
        flat normed streams to the low-rank input of the gate, plus whatever else it returns."""
        n = rms(x, norm.view(self.hc, self.D), self.eps)
        lo, rest = down(n.flatten(1))
        gate = torch.sigmoid(up.mm(F.silu(lo / self.hc))).view_as(n)
        return (n * gate).mean(1), rest

    def mix_in(self, l, x, which):
        """Input [T, D] of a layer's mixer ('attn') or FFN ('ffn'), and the weight [T, hc] with which each stream
        takes the block's output back."""
        h, inj = self.collapse(
            x, self.vec(l, f"hc_{which}_norm.weight"), self.w(l, f"hc_{which}_up.weight"),
            lambda f: self.pair(l, f"hc_{which}_down_inject.weight", f"hc_{which}_down.weight",
                                f"hc_{which}_inject.weight", f, self.hc))
        return h, 2 * torch.sigmoid(inj / self.hc)

    def readout(self, x):
        return self.collapse(x, self.W["output_hc_norm.weight"], self.W["output_hc_up.weight"],
                             lambda f: (self.W["output_hc_down.weight"].mm(f), None))[0]

    def mixer_comp(self, l, o):
        """As in BigModel, without a handful of operations per component: this runs for every token written."""
        n = o.detach().pow(2).sum(-1)
        return (n @ self.dn_member if self.recur[l] else n).sqrt()

    # ------------------------------------------------------------------ the engram
    def start(self, ids, st):
        ids = [int(i) for i in ids]
        if self.engram:
            seq = list(st.toks) + ids
            st.rows = row_ids(self.engram, seq)[len(st.toks):]          # [T, engram heads]
            st.toks = tuple(seq[len(seq) - min(len(seq), self.engram.ngram_size - 1):])
        return self.embed(ids)[:, None].expand(-1, self.hc, -1)

    def add_engram(self, l, x, st):
        """x plus what the engram recalls for each token's n-grams: a value gated per stream by how well the stream
        matches the rows' key, and the same through a causal convolution over the last tokens."""
        T, sh = x.shape[0], (self.hc, self.D)
        e = self.W[f"{ENGRAM}.weight"].full(torch.from_numpy(st.rows)).reshape(T, -1)
        if f"{ENGRAM}.scale" in self.W:
            e = e * self.W[f"{ENGRAM}.scale"]
        key = rms(self.w(l, "ple_key.weight").mm(e).view(T, *sh), self.vec(l, "ple_norm_key.weight").view(sh), self.eps)
        val = self.w(l, "ple_value.weight").mm(e)
        s = (key * rms(x, self.vec(l, "ple_norm_query.weight").view(sh), self.eps)).sum(-1) / math.sqrt(self.D)
        got = val[:, None] * torch.sigmoid(s.sign() * s.abs().clamp_min(1e-6).sqrt())[..., None]
        y, st.gram = causal_conv(rms(got, self.vec(l, "ple_norm_conv.weight").view(sh), self.eps).flatten(1),
                                 self.vec(l, "ple_conv1d.weight").reshape(self.hc * self.D, -1), st.gram,
                                 self.engram.ngram_size)
        return x + got + F.silu(y).view_as(x)

    # ------------------------------------------------------------------ mixers
    @torch.no_grad()
    def pick_blocks(self, l, h, st):
        """QSA: which blocks of tokens each query attends to, [T, blocks] bool, and how many are finished at each
        query [T]; None while every finished block fits the budget. A block's key is the mean of its tokens' keys, so
        the keys of the unfinished block wait on the state."""
        r = self.qsa[l]
        raw = self.w(l, "indexer.k_proj.weight").mm(h)
        wait, keys = st.idx.get(l, (raw[:0], raw[:0]))
        raw = torch.cat([wait, raw])
        n = raw.shape[0] // r
        if n:
            k = rms(raw[: n * r].view(n, r, -1).mean(1), self.vec(l, "indexer.k_norm.weight"), self.eps)
            at = (keys.shape[0] + torch.arange(n, device=h.device)) * r          # turned to its first token's position
            keys = torch.cat([keys, self.rope(k[:, None], at)[:, 0]])
        st.idx[l] = (raw[n * r:].clone(), keys)
        T, k = h.shape[0], self.qsa_budget // r
        if keys.shape[0] <= k:
            return None
        pos = torch.arange(st.pos, st.pos + T, device=h.device)
        q = self.w(l, "indexer.q_proj.weight").mm(h).view(T, self.qsa_heads, self.qsa_dim)
        q = self.rope(rms(q, self.vec(l, "indexer.q_norm.weight"), self.eps), pos)
        done, blocks, picks = (pos + 1) // r, torch.arange(keys.shape[0], device=h.device), []
        for some, seen in zip(*(t.split(max(1, ATT_CELLS // (self.qsa_heads * keys.shape[0]))) for t in (q, done))):
            score = (some @ keys.T).relu().sum(1) / math.sqrt(self.qsa_dim)
            picks.append(best_blocks(score, blocks[None] < seen[:, None], k))
        return torch.cat(picks), done

    def attn_block(self, l, h, st, ivs, want_att=False):
        T, H, KV, HD = h.shape[0], self.H, self.KV, self.HD
        fused = self.has(l, "attn_qkv.weight")
        if fused:
            qg, k, v = self.w(l, "attn_qkv.weight").mm(h).split([2 * H * HD, KV * HD, KV * HD], -1)
        else:
            qg, k, v = (self.w(l, f"attn_{n}.weight").mm(h) for n in "qkv")
        qg, k, v = qg.view(T, H, 2 * HD), k.view(T, KV, HD), v.view(T, KV, HD)       # q and its gate, per head
        pos = torch.arange(st.pos, st.pos + T, device=h.device)
        q = self.rope(rms(qg[..., :HD], self.vec(l, "attn_q_norm.weight"), self.eps), pos)
        k = self.rope(rms(k, self.vec(l, "attn_k_norm.weight"), self.eps), pos)
        if l in st.kv:
            k, v = torch.cat([st.kv[l][0], k]), torch.cat([st.kv[l][1], v])
        elif fused:
            v = v.clone()                                # as a slice it would keep the queries on the state too
        st.kv[l] = (k, v)
        S, rep = k.shape[0], H // KV
        pick = self.pick_blocks(l, h, st) if self.qsa[l] else None
        q, k, v = q.transpose(0, 1), k.permute(1, 2, 0), v.transpose(0, 1)       # [H, T, HD], [KV, HD, S], [KV, S, HD]
        kpos = torch.arange(S, device=h.device)
        m = max(1, ATT_CELLS // (H * S))
        outs, atts = [], []
        for a in range(0, T, m):
            e = min(a + m, T)
            s = S - T + e                                                        # nothing after the last query here
            # one matmul per key/value head, over the queries of all the heads that share it
            sc = (q[:, a:e].reshape(KV, rep * (e - a), HD) @ k[..., :s]).view(H, e - a, s) * self.att_scale
            hide = kpos[None, :s] > pos[a:e, None]
            if pick is not None:
                sel, done = pick[0][a:e], pick[1][a:e, None]
                blk = (kpos[:s] // self.qsa[l])[None]
                hide = hide | ((blk < done) & ~sel[:, blk[0].clamp(max=sel.shape[1] - 1)])
            att = sc.masked_fill(hide, float("-inf")).softmax(-1)
            outs.append((att.view(KV, rep * (e - a), s) @ v[:, :s]).view(H, e - a, HD))
            if want_att:
                atts.append(F.pad(att, (0, S - s)))
        o = torch.cat(outs, 1).transpose(0, 1) * torch.sigmoid(qg[..., HD:])     # [T, H, HD]
        o = self.apply_mixer_ivs(l, o, ivs)
        return self.w(l, "attn_output.weight").mm(o.reshape(T, -1)), o, torch.cat(atts, 1) if want_att else None

    def delta_block(self, l, h, st, ivs):
        o = torch.cat([self.delta_heads(l, some, st) for some in h.split(DELTA_ROWS)])
        o = self.apply_mixer_ivs(l, o, ivs)
        return self.w(l, "ssm_out.weight").mm(o.reshape(h.shape[0], -1)), o

    def delta_heads(self, l, h, st):
        """What each value head reads from its state for the tokens h [T, D] -> [T, Hv, d]; moves the state on."""
        T, Hk, Hv, d = h.shape[0], self.ssm_groups, self.ssm_vheads, self.ssm_state
        qkv, z = self.pair(l, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", h, Hv * d)
        b, a = self.pair(l, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", h, Hv)
        y, st.conv[l] = causal_conv(qkv, self.vec(l, "ssm_conv1d.weight"), st.conv.get(l))
        y = F.silu(y)
        q, k = y[:, : 2 * self.key_dim].view(T, 2, Hk, d).permute(1, 2, 0, 3)    # [Hk, T, d] each
        v = y[:, 2 * self.key_dim:].view(T, Hv, d).transpose(0, 1)
        q, k = (u * torch.rsqrt(u.pow(2).sum(-1, keepdim=True) + self.eps) for u in (q, k))
        q, k = (u.repeat(Hv // Hk, 1, 1) for u in (q / math.sqrt(d), k))         # value head j uses key head j % Hk
        g = self.vec(l, "ssm_a") * F.softplus(a + self.vec(l, "ssm_dt.bias"))    # log decay, <= 0
        o, st.ssm[l] = gated_delta(q, k, v, g.T, torch.sigmoid(b).T, st.ssm.get(l))
        return rms(o.transpose(0, 1), self.vec(l, "ssm_norm.weight"), self.eps) * torch.sigmoid(z.view(T, Hv, d))

    # ------------------------------------------------------------------ experts
    def route(self, l, h, ivs=()):
        """Router: dense per-expert weights [T, E] (zero for experts not picked), the picks and their weights."""
        p = self.route_ivs(self.w(l, "ffn_gate_inp.weight").mm(h), ivs).softmax(-1)
        topv, topi = p.topk(self.top_k, -1)
        wts = topv / topv.sum(-1, keepdim=True).clamp_min(6.103515625e-5) * self.exp_scale
        return torch.zeros_like(p).scatter(1, topi, wts), topi, wts

    def expert(self, l, e, x):
        """What expert e of layer l makes of x [n, D]."""
        g, u = self._gate_up(l, lambda W: W.mm(int(e), x))
        return self.w(l, "ffn_down_exps.weight").mm(int(e), F.silu(g) * u)

    def _gate_up(self, l, mm):
        """The gate and up projections, whether the file keeps them apart or as one [gate | up] tensor."""
        if self.has(l, "ffn_gate_up_exps.weight"):
            return mm(self.w(l, "ffn_gate_up_exps.weight")).chunk(2, -1)
        return mm(self.w(l, "ffn_gate_exps.weight")), mm(self.w(l, "ffn_up_exps.weight"))

    def moe_block(self, l, h, ivs):
        """Experts run in groups: they are read, expanded and multiplied together, which is what a GPU is good at."""
        dense, topi, wts = self.route(l, h, ivs)
        scale = {iv.idx: iv.k for iv in ivs if iv.kind == "ffn" and iv.mode == "scale"}
        names = [n for n in ("ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                             "ffn_down_exps.weight") if self.has(l, n)]
        wts, out = F.pad(wts.flatten(), (0, 1)), torch.zeros_like(h)               # [-1]: the weight of filler rows
        groups = list(group_picks(topi.cpu()))                    # the only wait for the device in this layer
        for i, (es, at, rows) in enumerate(groups):
            self.store.prefetch([(f"blk.{l}.{n}", e) for g in groups[i: i + 2] for n in names for e in g[0]])
            at, rows = at.to(h.device), rows.to(h.device)
            x = h[rows]                                                            # [experts, rows, D]
            g, u = self._gate_up(l, lambda W: W.mm_many(es, x))
            y = self.w(l, "ffn_down_exps.weight").mm_many(es, F.silu(g) * u) * wts[at][..., None]
            if any(e in scale for e in es):
                y = y * y.new_tensor([scale.get(e, 1.0) for e in es])[:, None, None]
            out = out.index_add(0, rows.flatten(), y.flatten(0, 1))
        if self.has(l, "ffn_up_shexp.weight"):
            s = F.silu(self.w(l, "ffn_gate_shexp.weight").mm(h)) * self.w(l, "ffn_up_shexp.weight").mm(h)
            gate = torch.sigmoid(h @ self.vec(l, "ffn_gate_inp_shexp.weight").view(-1, 1))
            out = out + self.w(l, "ffn_down_shexp.weight").mm(s) * gate
        return out, dense, dense

    def dense_block(self, l, h, ivs):
        act = F.silu(self.w(l, "ffn_gate.weight").mm(h)) * self.w(l, "ffn_up.weight").mm(h)
        G, perm = self.ffn_group, self.ffn_perm[l] if self.ffn_perm is not None else None
        for iv in ivs:
            if iv.kind != "ffn":
                continue
            sl = slice(iv.idx * G, (iv.idx + 1) * G)
            sl = sl if perm is None else perm[sl]
            act = act.clone()
            if iv.mode == "scale":
                act[:, sl] = act[:, sl] * iv.k
            elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                act[:, sl] = iv.vec.to(act.device)
            else:
                act[:, sl] = 0
        return self.w(l, "ffn_down.weight").mm(act), self.dense_comp(act if perm is None else act[:, perm]), act

    @torch.no_grad()
    def ffn_effect(self, l, g, mean_in=None, ffn_mean=None, idx=None):
        """Direction one FFN component writes into the residual stream, for 'promotes / suppresses'."""
        if self.moe:
            return self.expert(l, g, mean_in[None].to(self.device))[0]
        x = torch.zeros(1, self.FF, device=self.device)
        x[0, torch.from_numpy(idx).to(self.device)] = torch.from_numpy(ffn_mean[l, idx]).to(self.device)
        return self.w(l, "ffn_down.weight").mm(x)[0]

    # ------------------------------------------------------------------ one layer
    def step(self, l, x, st, ivs, hooks, bypass=False):
        """One layer. What the mixer and the FFN "wrote" is measured on the streams' mean: a block's output times the
        average weight with which the streams take it, so resid[l + 1] - resid[l] = mixer + FFN (+ engram, + steer)."""
        T = x.shape[0]
        if self.engram and l == self.engram.layer:
            x = self.add_engram(l, x, st)
        h, w = self.mix_in(l, x, "attn")
        if self.recur[l]:
            out, o = self.delta_block(l, h, st, ivs)
        else:
            out, o, att = self.attn_block(l, h, st, ivs, "attn" in hooks)
            if "attn" in hooks:
                hooks["attn"](l, att)
        if bypass:
            z = torch.zeros_like(h)
            return x, z, x.new_zeros(T, self.n_mix), z, x.new_zeros(T, self.n_ffn_groups)
        if "mixer" in hooks:
            hooks["mixer"](l, o.reshape(T, -1))
        x = x + out[:, None] * w[..., None]
        mo = out * w.mean(1, keepdim=True)
        h2, w = self.mix_in(l, x, "ffn")
        if "ffn_in" in hooks:
            hooks["ffn_in"](l, h2)
        out, fcomp, act = (self.moe_block if self.has(l, "ffn_gate_inp.weight") else self.dense_block)(l, h2, ivs)
        if "ffn" in hooks:
            hooks["ffn"](l, act)
        return x + out[:, None] * w[..., None], mo, self.mixer_comp(l, o), out * w.mean(1, keepdim=True), fcomp
