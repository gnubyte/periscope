"""GLM-5.3-Flash (GGUF architecture `glm5-next`) as a hookable model, following llama.cpp's src/models/glm5-next.cpp.

Four parallel streams (mHC) carry the text. Before a block, the streams are weighed together into one vector; after
it, the block's output goes back into every stream and the streams themselves are mixed by a matrix that Sinkhorn
steps make doubly stochastic. Blocks:

- KDA (most layers): a recurrent mixer. Every head keeps a [128, 128] memory; each number of it fades at its own rate.
- MLA (`attention.head_count_kv` > 0): attention without positions over a compressed copy of the past. Once the text
  is longer than the indexer's budget, a token only looks at the best-scoring pools of 16 tokens plus the unfinished
  pool. A "full" layer does that scoring, the "shared" layers after it reuse its choice.
- FFN: dense in the first layers, then 288 experts of which the router picks 8 (sigmoid scores; a learned bias counts
  for picking but not for weighting), plus one shared expert that always runs.

The NextN (draft) block at the end of the file is not used.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .common import DENSE_GROUPS, BigModel, rms
from .store import Matrix

SPAN = 1024            # tokens of a long prompt that go through a mixer at once: about 1 GB of temporaries
BLOCK = 1 << 25        # numbers per temporary tensor when attention and pool scoring go through a span in blocks
F16_TINY = 2.0 ** -14  # llama.cpp's floor for the sum of the picked experts' scores


class _HeadsMM(torch.autograd.Function):
    """y[h] = x[h] @ W[h].T for all heads, without keeping W for the backward pass."""

    @staticmethod
    def forward(ctx, x, get):
        ctx.get = get
        return x @ get().transpose(1, 2)

    @staticmethod
    def backward(ctx, g):
        return g @ ctx.get(), None


class HeadMatrix(Matrix):
    """One matrix per head, [H, out, in], stored as one tensor (MLA's key and value expansions)."""

    def mm(self, x):
        """x [H, n, in] -> [H, n, out]"""
        if x.requires_grad and torch.is_grad_enabled():
            return _HeadsMM.apply(x.float(), self.full)
        return x.float() @ self.full().transpose(1, 2)


class State:
    """What the model remembers between calls. Every tensor in here is replaced, never written into, so a clone only
    needs its own dictionaries (a real state is ~150 MB before the first word)."""

    def __init__(self, pos=0, kv=None, conv=None, ssm=None, pool=None, tail=None):
        self.pos = pos
        self.kv = kv or {}       # MLA layer -> compressed past [S, rank]
        self.conv = conv or {}   # KDA layer -> last (kernel - 1) q|k|v inputs of the causal convolutions
        self.ssm = ssm or {}     # KDA layer -> memory [H, dk, dk]
        self.pool = pool or {}   # layer with an indexer -> keys of the finished pools [N, di]
        self.tail = tail or {}   # layer with an indexer -> (keys, gates) of the tokens in the unfinished pool
        self.sel = None          # this call's selection, handed from a full indexer layer to the shared ones

    def clone(self):
        return State(self.pos, dict(self.kv), dict(self.conv), dict(self.ssm), dict(self.pool), dict(self.tail))

    def only(self, l):
        """What one layer needs of it: its own entries and the current selection."""
        st = State(self.pos, *({l: d[l]} if l in d else {} for d in self._layers()))
        st.sel = self.sel
        return st

    def take(self, st):
        """Bring back what a layer made of its `only`."""
        for mine, new in zip(self._layers(), st._layers()):
            mine.update(new)
        self.sel = st.sel

    def _layers(self):
        return self.kv, self.conv, self.ssm, self.pool, self.tail


def swiglu(limit: float):
    """SiLU(gate) * up; with a limit, the gate is capped and `up` clamped before the activation."""
    if limit <= 1e-6:
        return lambda g, u: F.silu(g) * u
    return lambda g, u: F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)


def _per_layer(v, n, default):
    if v is None:
        return [default] * n
    return [float(a) for a in v] if isinstance(v, (list, tuple)) else [float(v)] * n


def _inverse_1_plus(N):
    """(I + N)^-1 for strictly lower triangular N [..., c, c], c a power of two: the inverses of two neighbouring
    diagonal blocks and what lies between them give the inverse of the block twice as large."""
    c, s = N.shape[-1], 1
    inv = torch.ones(*N.shape[:-1], 1, 1, dtype=N.dtype, device=N.device)          # [..., c / s, s, s]
    while s < c:
        a, b = inv[..., 0::2, :, :], inv[..., 1::2, :, :]
        mid = torch.stack([N[..., i + s:i + 2 * s, i:i + s] for i in range(0, c, 2 * s)], -3)
        inv = torch.cat([torch.cat([a, torch.zeros_like(a)], -1), torch.cat([-(b @ mid @ a), b], -1)], -2)
        s *= 2
    return inv[..., 0, :, :]


def kda_scan(q, k, v, g, beta, S, floor=None):
    """The KDA recurrence. q, k, v, g [T, H, d], beta [T, H], S [H, d, d] -> (outputs [T, H, d], new S).

        S = exp(g_t)[:, None] * S;   S = S + k_t (beta_t (v_t - k_t S));   o_t = q_t S

    `floor` is the lowest value g can take. With one, a long text goes through in chunks: the tokens of a chunk affect
    each other through a small triangular system, solved for all chunks at once, and only the memory is passed on
    chunk by chunk (a dozen times fewer steps for the GPU). exp() of the summed g stays inside float32 because a
    chunk is short enough for its sum to stay above -80."""
    T, H, d = k.shape
    c = 1
    while floor and c < 16 and 2 * c * abs(floor) <= 80:
        c *= 2
    if T < 8 or c < 8:
        out, e = [], g.exp()
        for t in range(T):
            S = S * e[t][:, :, None]
            u = (v[t] - (k[t][:, None] @ S)[:, 0]) * beta[t][:, None]
            S = S + k[t][:, :, None] * u[:, None]
            out.append((q[t][:, None] @ S)[:, 0])
        return torch.stack(out), S
    n = -(-T // c)

    def chunks(a):                                                                # [T, H, d] -> [H, n, c, d]
        return F.pad(a, (0, 0, 0, 0, 0, n * c - T)).transpose(0, 1).reshape(H, n, c, -1)
    q, k, v, g, beta = chunks(q), chunks(k), chunks(v), chunks(g), chunks(beta[..., None])
    G = g.cumsum(2)
    end, mid = G[:, :, -1:], G[:, :, -1:] / 2                          # e^(G_t - G_j) = e^(G_t - mid) e^(mid - G_j)
    past = (k * (mid - G).exp()).transpose(2, 3)
    now = (G - mid).exp()
    P = _inverse_1_plus(((beta * k * now) @ past).tril(-1))
    fade = G.exp()
    u0, back = P @ (beta * v), P @ (beta * k * fade)
    inside, carry = ((q * now) @ past).tril(), (k * (end - G).exp()).transpose(2, 3)
    qf, ef = q * fade, end.exp().transpose(2, 3)
    out = []
    for i in range(n):
        u = u0[:, i] - back[:, i] @ S
        out.append(qf[:, i] @ S + inside[:, i] @ u)
        S = ef[:, i] * S + carry[:, i] @ u
    return torch.cat(out, 1)[:, :T].transpose(0, 1), S


class Glm5Next(BigModel):
    STREAMED = ("attn_q", "attn_k", "attn_v", "attn_output", "ssm_f_a", "ssm_f_b", "ssm_beta", "ssm_g_a", "ssm_g_b",
                "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "indexer.attn_k", "indexer.attn_q_b", "indexer.proj",
                "indexer_compressor_gate", "ffn_gate_inp", "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")

    def __init__(self, gf, device=None, log=print, budget: float | None = None):
        super().__init__(gf, device, log, budget)
        hp = gf.hp

        def need(key):
            v = hp(key)
            if v is None:
                raise RuntimeError(f"This GLM-5.3-Flash file has no {gf.arch()}.{key}.")
            return v
        n_all = int(need("block_count"))
        self.L = n_all - int(hp("nextn_predict_layers", 0) or 0)
        self.D, self.FF = int(need("embedding_length")), int(need("feed_forward_length"))
        self.H = int(need("attention.head_count"))
        self.eps = float(need("attention.layer_norm_rms_epsilon"))
        self.norm_eps = float(hp("attention.layer_norm_epsilon", 1e-6))          # the indexer's key norm
        kv = hp("attention.head_count_kv")
        kv = list(kv) if isinstance(kv, (list, tuple)) else [kv] * n_all
        self.mla = [int(n) != 0 for n in kv[:self.L]]
        # MLA + indexer
        self.HDK, self.HD = int(need("attention.key_length_mla")), int(need("attention.value_length_mla"))
        self.rank = int(need("attention.kv_lora_rank"))
        if int(hp("rope.dimension_count", 0) or 0):
            raise RuntimeError("This GLM-5.3-Flash file uses rotary positions in MLA: unknown to Periscope.")
        self.ih, self.id = int(need("attention.indexer.head_count")), int(need("attention.indexer.key_length"))
        self.kpool = int(need("attention.indexer.kpool"))
        self.budget_tokens = int(need("attention.indexer.top_k"))
        self.top_pools = self.budget_tokens // self.kpool
        self.sel_tail = bool(hp("attention.indexer.kpool_select_tail", True))
        types = hp("attention.indexer.types")
        types = list(types) if isinstance(types, (list, tuple)) else [True if types is None else types] * self.L
        self.idx_full = [m and bool(t) for m, t in zip(self.mla, types)]
        first = next((l for l in range(self.L) if self.mla[l]), None)
        self.last_mla = max((l for l in range(self.L) if self.mla[l]), default=None)
        if first is not None and not self.idx_full[first]:
            raise RuntimeError(f"Layer {first} reuses an indexer selection, but no layer before it makes one.")
        # KDA
        self.kd, self.kernel = int(need("kda.head_dim")), int(need("ssm.conv_kernel"))
        lb = hp("kda.gate_lower_bound")
        self.gate_floor = float(lb) if lb is not None and math.isfinite(lb) else None
        # mHC
        self.hc = int(need("hyper_connection.count"))
        self.hc_iters = int(need("hyper_connection.sinkhorn_iterations"))
        self.hc_eps = float(need("hyper_connection.epsilon"))
        # The Sinkhorn steps are ~120 tiny operations on [T, 4, 4], twice per layer: too small for a GPU.
        self.hc_device = torch.device("cpu") if self.device.type == "mps" else self.device
        # FFN
        self.dense_lead = int(hp("leading_dense_block_count", 0) or 0)
        self.n_exp, self.top_k = int(need("expert_count")), int(need("expert_used_count"))
        ff = need("expert_feed_forward_length")
        self.FFE = int(ff[-1] if isinstance(ff, (list, tuple)) else ff)
        self.exp_scale = float(hp("expert_weights_scale", 1.0) or 1.0)
        self.exp_norm = bool(hp("expert_weights_norm", False))
        gating = int(hp("expert_gating_func", 0) or 2)
        if gating not in (1, 2) or int(hp("expert_group_count", 1) or 1) > 1:
            raise RuntimeError(f"Unknown expert routing in this GLM-5.3-Flash file (function {gating}, "
                               f"{hp('expert_group_count')} groups).")
        self.gating = (lambda a: a.softmax(-1)) if gating == 1 else torch.sigmoid
        self.clamp_exp = _per_layer(hp("swiglu_clamp_exp"), n_all, 0.0)
        shexp = hp("swiglu_clamp_shexp")
        self.clamp_sh = self.clamp_exp if shexp is None else _per_layer(shexp, n_all, 0.0)
        # components
        self.vocab = int(gf.tensors["token_embd.weight"].shape[1])
        self.n_mix, self.n_ffn_groups = self.H, max(self.n_exp, DENSE_GROUPS)
        self.mix_dim = self.H * max(self.HD, self.kd)      # the widest mixer output; mixer_shape(l) has each layer's
        self._open()

    def _open(self):
        """Handles for the big matrices; the small tensors (norms, biases, convolutions, mHC) are read now and stay."""
        t0, S, W = time.time(), self.store, self.W
        keep = ("token_embd.weight", "output.weight", "output_norm.weight")
        for name in self.gf.tensors:
            p = name.split(".", 2)
            if name in keep:
                W[name] = S.vector(name) if name == "output_norm.weight" else S.matrix(name)
                continue
            if p[0] != "blk" or int(p[1]) >= self.L:
                continue                                                          # the NextN block
            stem = p[2].removesuffix(".weight")
            if stem.endswith("_exps"):
                W[name] = S.experts(name)
            elif stem in ("attn_k_b", "attn_v_b"):
                W[name] = HeadMatrix(S, name)
            elif stem in self.STREAMED:
                W[name] = S.matrix(name)
            elif stem.startswith("ssm_conv1d_"):
                W[name] = S.vector(name).reshape(-1, self.kernel)                 # [H * dk, kernel]
            else:
                W[name] = S.vector(name)
        self.out_w = W.get("output.weight", W["token_embd.weight"])
        self._ahead = [[n for n, w in W.items() if n.startswith(f"blk.{l}.") and isinstance(w, Matrix)]
                       for l in range(self.L)]
        self.log(f"opened {len(W)} tensors in {time.time() - t0:.1f}s on {self.device}")

    # ------------------------------------------------------------------ description
    def is_attn(self, l):
        return self.mla[l]

    def layer_type(self, l):
        return "mla" if self.mla[l] else "kda"

    def is_dense(self, l):
        return l < self.dense_lead

    def mixer_shape(self, l):
        return (self.H, self.HD if self.mla[l] else self.kd)

    def ffn_units(self, l):
        return (DENSE_GROUPS, "cluster") if self.is_dense(l) else (self.n_exp, "expert")

    def hp_info(self):
        return {"layers": self.L, "d_model": self.D, "ffn": self.FF, "heads": self.H, "kv_heads": self.H,
                "head_dim": self.HD, "vocab": self.vocab, "rope_dim": 0, "streams": self.hc,
                "kda_head_dim": self.kd, "kv_rank": self.rank,
                "mla_layers": [l for l in range(self.L) if self.mla[l]],
                "indexer_layers": [l for l in range(self.L) if self.idx_full[l]],
                "attention_budget": self.budget_tokens, "attention_pool": self.kpool,
                "dense_layers": self.dense_lead, "experts": self.n_exp,
                "experts_per_token": self.top_k, "expert_ffn": self.FFE,
                "shared_experts": int(self.gf.hp("expert_shared_count", 1) or 1)}

    def new_state(self):
        return State()

    # ------------------------------------------------------------------ streams
    def start(self, ids, st):
        st.sel = None
        return self.embed(ids)[:, None].expand(-1, self.hc, -1)

    def readout(self, x):
        return rms(self.mean(x), self.W["output_norm.weight"], self.eps)

    def hc_weights(self, l, block, x):
        """mHC weights of one block from the streams x [T, hc, D]: `pre` [T, hc] weighs the streams into the block's
        input, `post` [T, hc] says how much of its output each stream gets, `comb` [T, from, to] mixes the streams."""
        T, n = x.shape[0], self.hc
        if T > SPAN:
            return tuple(torch.cat(p) for p in zip(*(self.hc_weights(l, block, part) for part in x.split(SPAN))))
        f = x.reshape(T, -1)
        f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)
        m = f @ self.w(l, f"hc_{block}_fn.weight").T
        s, b = self.w(l, f"hc_{block}_scale.weight"), self.w(l, f"hc_{block}_base.weight")
        pre = torch.sigmoid(m[:, :n] * s[0] + b[:n]) + self.hc_eps
        post = 2 * torch.sigmoid(m[:, n:2 * n] * s[1] + b[n:2 * n])
        c = (m[:, 2 * n:] * s[2] + b[2 * n:]).view(T, n, n).to(self.hc_device).softmax(-1) + self.hc_eps
        c = c / (c.sum(1, keepdim=True) + self.hc_eps)
        for _ in range(self.hc_iters - 1):
            c = c / (c.sum(2, keepdim=True) + self.hc_eps)
            c = c / (c.sum(1, keepdim=True) + self.hc_eps)
        return pre, post, c.to(x.device)

    # ------------------------------------------------------------------ mixers: h [T, D] -> o [T, heads, dim]
    def kda(self, l, h, st):
        T, H, d, c = h.shape[0], self.H, self.kd, self.kernel - 1
        if T > SPAN:
            return torch.cat([self.kda(l, part, st) for part in h.split(SPAN)])
        x = torch.cat([self.w(l, f"attn_{n}.weight").mm(h) for n in "qkv"], 1)    # [T, 3 * H * d]
        cw = torch.cat([self.w(l, f"ssm_conv1d_{n}.weight") for n in "qkv"])
        prev = st.conv.get(l)
        x = torch.cat([torch.zeros(c, x.shape[1], device=x.device) if prev is None else prev, x])
        st.conv[l] = x[T:].clone()
        y = x[:T] * cw[:, 0]
        for i in range(1, c + 1):
            y = y + x[i:i + T] * cw[:, i]
        q, k, v = F.silu(y).view(T, 3, H, d).unbind(1)
        del x, y
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(d)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        # g: the log of what each number of the memory keeps. ssm_a holds -exp(A_log).
        g = self.w(l, "ssm_f_b.weight").mm(self.w(l, "ssm_f_a.weight").mm(h)) + self.w(l, "ssm_dt.bias")
        g, A = g.view(T, H, d), self.w(l, "ssm_a").view(H, 1)
        g = A * F.softplus(g) if self.gate_floor is None else self.gate_floor * torch.sigmoid(-A * g)
        beta = torch.sigmoid(self.w(l, "ssm_beta.weight").mm(h))
        S = st.ssm.get(l)
        if S is None:
            S = torch.zeros(H, d, d, device=h.device)
        o, st.ssm[l] = kda_scan(q, k, v, g, beta, S, self.gate_floor)
        gate = self.w(l, "ssm_g_b.weight").mm(self.w(l, "ssm_g_a.weight").mm(h)).view(T, H, d)
        return rms(o, self.w(l, "ssm_norm.weight"), self.eps) * torch.sigmoid(gate)

    def attention(self, l, h, st, want_att=False, cache_only=False):
        """MLA. Keys and values are both made from the compressed past, so the scores need only q pulled into its
        space and the values only one expansion afterwards. Returns (o [T, H, v], attention [H, T, S] if wanted)."""
        T = h.shape[0]
        qr = rms(self.w(l, "attn_q_a.weight").mm(h), self.w(l, "attn_q_a_norm.weight"), self.eps)
        c = rms(self.w(l, "attn_kv_a_mqa.weight").mm(h), self.w(l, "attn_kv_a_norm.weight"), self.eps)
        past = st.kv.get(l)
        st.kv[l] = c = c if past is None else torch.cat([past, c])                # [S, rank]
        if self.idx_full[l]:
            st.sel = self.select(l, h, qr, st)
        if cache_only:
            return None, None
        at, os, atts = c.shape[0] - T, [], []
        for a in range(0, T, SPAN):
            sel = None if st.sel is None else [t[a:a + SPAN] for t in st.sel]
            o, att = self.attend(l, qr[a:a + SPAN], c, at + a, sel, want_att)
            os.append(o)
            atts.append(att)
        return torch.cat(os), torch.cat(atts, 1) if want_att else None

    def attend(self, l, qr, c, first, sel, want_att):
        """Attention for a run of tokens, the first of them at position `first`, over the compressed past c [S, rank]:
        over all of it up to each token, or over the positions the indexer picked."""
        (T, _), H, S = qr.shape, self.H, c.shape[0]
        q = self.w(l, "attn_q_b.weight").mm(qr).view(T, H, self.HDK).transpose(0, 1)
        q = self.w(l, "attn_k_b.weight").mm(q) / math.sqrt(self.HDK)              # [H, T, rank]
        at = torch.arange(S, dtype=torch.int32, device=c.device)

        def dense(q, a):                                                          # q [H, r, rank] -> [H, r, rank]
            later = at > at[first + a:first + a + q.shape[1], None]
            att = (q @ c.T).masked_fill(later, float("-inf")).softmax(-1)
            return att @ c, att if want_att else None

        def picked(q, a):
            i, on = (t[a:a + q.shape[1]] for t in sel)
            cc, on = c[i], on[:, None]                                            # [r, picked, rank]
            sc = q.transpose(0, 1) @ cc.transpose(1, 2)                           # [r, H, picked]
            att = sc.masked_fill(~on, float("-inf")).softmax(-1).masked_fill(~on, 0.0)       # nothing picked: zeros
            full = torch.zeros(i.shape[0], H, S, device=c.device).scatter_add(
                2, i[:, None].expand(-1, H, -1), att).transpose(0, 1) if want_att else None
            return (att @ cc).transpose(0, 1), full
        block, n = (dense, H * S) if sel is None else (picked, max(1, sel[0].shape[1]) * self.rank)
        # Training on more tokens than the budget: `cc` alone would be 4 MB per token, so blocks are done again too.
        again = sel is not None and torch.is_grad_enabled()
        ys, atts = zip(*(checkpoint(block, part, a, use_reentrant=False, preserve_rng_state=False) if again
                         else block(part, a) for a, part in self.blocks(q, BLOCK // n)))
        o = self.w(l, "attn_v_b.weight").mm(torch.cat(ys, 1)).transpose(0, 1)     # [T, H, v]
        return o, torch.cat(atts, 1) if want_att else None

    @staticmethod
    def blocks(q, n):
        """q [H, T, ·] cut along T into parts of n, each with its start."""
        n = max(1, n)
        return ((a, q[:, a:a + n]) for a in range(0, q.shape[1], n))

    @torch.no_grad()
    def select(self, l, h, qr, st):
        """The indexer: which past tokens each token may look at. Finished pools of `kpool` tokens have one key each (a
        gated average of their tokens' keys); a token takes the best-scoring `top_pools` it has already passed, plus
        the tokens of the pool it is in. Returns (positions [T, n], live [T, n]), or None when that is everything.

        Pools for which every indexer head says no all score exactly 0. Between those the earlier pool wins, so that
        the choice doesn't depend on how the text was cut into calls (the references leave it to their sort)."""
        T, P, di = h.shape[0], self.kpool, self.id
        k = F.layer_norm(self.w(l, "indexer.attn_k.weight").mm(h), (di,), self.w(l, "indexer.k_norm.weight"),
                         self.w(l, "indexer.k_norm.bias"), self.norm_eps)
        g = self.w(l, "indexer_compressor_gate.weight").mm(h)
        if l in st.tail:
            k, g = torch.cat([st.tail[l][0], k]), torch.cat([st.tail[l][1], g])
        done, pooled = k.shape[0] // P * P, st.pool.get(l, k[:0])
        if done:
            pw = (g[:done].view(-1, P, di) + self.w(l, "indexer_compressor_ape.weight")).softmax(1)
            pooled = torch.cat([pooled, (pw * k[:done].view(-1, P, di)).sum(1)])
        st.pool[l], st.tail[l] = pooled, (k[done:].clone(), g[done:].clone())
        N = pooled.shape[0]
        if N <= self.top_pools and self.sel_tail:
            return None
        seen = torch.arange(st.pos + 1, st.pos + T + 1)                           # tokens up to and including each one
        ready = (seen // P).to(h.device)[:, None]                                 # pools it has passed
        q = self.w(l, "indexer.attn_q_b.weight").mm(qr).view(T, self.ih, di)
        w = self.w(l, "indexer.proj.weight").mm(h) / math.sqrt(di * self.ih)
        pools, top = torch.arange(N, device=h.device), min(N, self.top_pools)
        first = pools * -1e-30                                                    # far below any score that isn't 0
        n, best, live = max(1, BLOCK // (self.ih * max(1, N))), [], []
        for a in range(0, T, n):
            sc = (w[a:a + n, None] @ (q[a:a + n] @ pooled.T).relu())[:, 0] + first
            v, i = sc.masked_fill(pools >= ready[a:a + n], float("-inf")).topk(top, -1)
            best.append(i)
            live.append(v > float("-inf"))
        off = torch.arange(P, device=h.device)
        idx = (torch.cat(best)[..., None] * P + off).flatten(1)
        live = torch.cat(live)[..., None].expand(-1, -1, P).flatten(1)
        if self.sel_tail:
            tail = ready * P + off[:-1]
            idx, live = torch.cat([idx, tail], 1), torch.cat([live, tail < seen.to(h.device)[:, None]], 1)
        return idx.masked_fill(~live, 0), live

    # ------------------------------------------------------------------ FFN
    def dense_ffn(self, l, h, ivs):
        act = swiglu(self.clamp_sh[l])(self.w(l, "ffn_gate.weight").mm(h), self.w(l, "ffn_up.weight").mm(h))
        G = act.shape[1] // DENSE_GROUPS
        for iv in ivs:
            if iv.kind != "ffn" or iv.idx >= DENSE_GROUPS:
                continue
            sl, act = slice(iv.idx * G, (iv.idx + 1) * G), act.clone()
            if iv.mode == "scale":
                act[:, sl] = act[:, sl] * iv.k
            elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                act[:, sl] = iv.vec.to(act.device)
            else:
                act[:, sl] = 0
        return self.w(l, "ffn_down.weight").mm(act), self.dense_comp(act), act

    def route(self, l, h, ivs=()):
        """Router: dense per-expert weights [T, E] (0 where not picked), the picked experts [T, k] and their weights."""
        p = self.gating(self.w(l, "ffn_gate_inp.weight").mm(h))
        score = p + self.w(l, "exp_probs_b.bias") if self.has(l, "exp_probs_b.bias") else p
        topi = self.route_ivs(score, ivs).topk(self.top_k, -1).indices
        wts = p.gather(1, topi)
        if self.exp_norm:
            wts = wts / wts.sum(-1, keepdim=True).clamp_min(F16_TINY)
        wts = wts * self.exp_scale
        return torch.zeros_like(p).scatter(1, topi, wts), topi, wts

    def expert(self, l, e, x):
        """What expert e writes for inputs x [n, D], before the router's weight."""
        g, u = self.w(l, "ffn_gate_exps.weight").mm(e, x), self.w(l, "ffn_up_exps.weight").mm(e, x)
        return self.w(l, "ffn_down_exps.weight").mm(e, swiglu(self.clamp_exp[l])(g, u))

    def run_experts(self, l, h, topi, wts, ivs=(), act=None):
        """Sum over each token's picked experts, reading only those. Who goes to which expert is worked out on the CPU:
        one transfer there and one back for the whole call (each makes the GPU finish first)."""
        act = act or swiglu(self.clamp_exp[l])
        scale = {iv.idx: iv.k for iv in ivs if iv.kind == "ffn" and iv.mode == "scale"}
        names = [f"blk.{l}.ffn_{n}_exps.weight" for n in ("gate", "up", "down")]
        G, U, D = (self.W[n] for n in names)
        pick = topi.cpu()
        if h.shape[0] == 1:
            es = pick[0].tolist()
            self.store.prefetch([(n, e) for e in es for n in names])
            x = h.expand(len(es), 1, -1)
            y = D.mm_many(es, act(G.mm_many(es, x), U.mm_many(es, x)))[:, 0]
            k = wts[0] * torch.tensor([scale.get(e, 1.0) for e in es], device=h.device) if scale else wts[0]
            return (k[:, None] * y).sum(0, keepdim=True)
        es, count = pick.flatten().unique(return_counts=True)
        order = pick.flatten().argsort(stable=True)                               # the picks, expert by expert
        order = torch.stack([order // pick.shape[1], order]).to(h.device).split(count.tolist(), 1)
        out, es, wts = torch.zeros_like(h), es.tolist(), wts.flatten()
        for i, e in enumerate(es):
            self.store.prefetch([(n, f) for f in es[i + 1:i + 3] for n in names])
            rows, slot = order[i]
            x = h[rows]
            y = D.mm(e, act(G.mm(e, x), U.mm(e, x))) * (wts[slot] * scale.get(e, 1.0))[:, None]
            out = out.index_add(0, rows, y) if y.requires_grad else out.index_add_(0, rows, y)
        return out

    def moe_ffn(self, l, h, ivs):
        dense, topi, wts = self.route(l, h, ivs)
        out = self.run_experts(l, h, topi, wts, ivs)
        g, u = self.w(l, "ffn_gate_shexp.weight").mm(h), self.w(l, "ffn_up_shexp.weight").mm(h)
        out = out + self.w(l, "ffn_down_shexp.weight").mm(swiglu(self.clamp_sh[l])(g, u))
        return out, F.pad(dense, (0, self.n_ffn_groups - self.n_exp)), dense

    @torch.no_grad()
    def ffn_effect(self, l, g, mean_in=None, ffn_mean=None, idx=None):
        """The direction one FFN component writes: an expert on its mean input, or a dense layer's neurons `idx`."""
        if not self.is_dense(l):
            return self.expert(l, g, mean_in[None].to(self.device))[0]
        x = torch.zeros(1, self.FF, device=self.device)
        x[0, torch.as_tensor(idx, device=self.device)] = torch.as_tensor(ffn_mean[l, idx], device=self.device).float()
        return self.w(l, "ffn_down.weight").mm(x)[0]

    # ------------------------------------------------------------------ one layer
    def step(self, l, x, st, ivs, hooks, bypass=False):
        """`mo` and `fo` are what the block adds to the mean of the streams: its output times the average `post`.

        With gradients, autograd would keep 2 MB per token of a KDA layer until the way back: 30 GB for 384 tokens. It
        gets the layer's input instead, and the layer is computed again on the way back. What is read from the file for
        that is what the gradients need next, so it is read once for both if the layer's experts fit in the budget."""
        if torch.is_grad_enabled():
            was, again, seen = st.only(l), False, []
            look = {k: lambda l, a, k=k: again or seen.append((k, a)) for k in hooks}

            def run(x):
                nonlocal again
                now = was.only(l)
                out = self.layer(l, x, now, ivs, look, bypass)
                if not again:                                                     # (the second time may stop half-way)
                    st.take(now)
                    again = True
                return out
            out = checkpoint(run, x, use_reentrant=False, preserve_rng_state=False)
            for k, a in seen:                     # only now: both runs must do the same, and a hook may compute things
                hooks[k](l, a)
            seen.clear()
        else:
            out = self.layer(l, x, st, ivs, hooks, bypass)
        if l == self.last_mla:
            st.sel = None                                                         # up to 18 KB per token, and stale now
        return out

    def layer(self, l, x, st, ivs, hooks, bypass):
        T = x.shape[0]
        self.store.prefetch(self._ahead[l] + (self._ahead[l + 1] if l + 1 < self.L else []))
        pre, post, comb = self.hc_weights(l, "attn", x)
        h = rms((pre[..., None] * x).sum(1), self.w(l, "attn_norm.weight"), self.eps)
        if self.mla[l]:
            o, att = self.attention(l, h, st, "attn" in hooks, bypass)
            if "attn" in hooks:
                hooks["attn"](l, att)
        else:
            o = self.kda(l, h, st)
        if bypass:
            return x, None, None, None, None
        o = self.apply_mixer_ivs(l, o, ivs)
        if "mixer" in hooks:
            hooks["mixer"](l, o.reshape(T, -1))
        mo = self.w(l, "attn_output.weight").mm(o.reshape(T, -1))
        x = post[..., None] * mo[:, None] + comb.transpose(1, 2) @ x
        mo = mo * post.mean(1, keepdim=True)
        pre, post, comb = self.hc_weights(l, "ffn", x)
        h = rms((pre[..., None] * x).sum(1), self.w(l, "ffn_norm.weight"), self.eps)
        if "ffn_in" in hooks:
            hooks["ffn_in"](l, h)
        fo, fcomp, act = (self.dense_ffn if self.is_dense(l) else self.moe_ffn)(l, h, ivs)
        if "ffn" in hooks:
            hooks["ffn"](l, act)
        x = post[..., None] * fo[:, None] + comb.transpose(1, 2) @ x
        return x, mo, self.mixer_comp(l, o), fo * post.mean(1, keepdim=True), fcomp
