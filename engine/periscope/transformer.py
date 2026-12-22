"""A hookable PyTorch implementation of standard decoder-only transformers read straight from an Ollama GGUF:

- gemma3      dense; sandwich norms, GELU-tanh FFN, sliding-window/global attention pattern, q/k norm
- granitemoe  mixture of experts; 32 experts per layer, router picks top-8 per token

It exposes the same interface as Qwen35 (forward with Recorder / Intervention / hooks, generate, lens,
seq_logprobs), so every analysis in the engine works on it. For MoE models the FFN "components" are the
experts themselves: the recorder stores the router's weight for every expert at every token, and an
intervention on an expert can block it from the router, force it on, or scale its output.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .qwen35 import (QW, Intervention, Projections, Recorder, State, pick_device, refuse_unreadable,  # noqa: F401
                     rms)                                                          # (re-exported)


class QW3:
    """A stack of expert matrices [E, out, in] stored int8 with one scale per (expert, output row)."""

    def __init__(self, w: np.ndarray, device):
        self.set(w, device)

    def set(self, w: np.ndarray, device=None):
        device = device or self.q.device
        t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        self.shape = tuple(t.shape)
        s = t.abs().amax(2).clamp_min(1e-12) / 127.0
        self.q = torch.round(t / s[..., None]).to(torch.int8).to(device)
        self.s = s.to(device)

    def numpy(self) -> np.ndarray:
        return (self.q.float() * self.s[..., None]).cpu().numpy()

    def mm(self, e: int, x: torch.Tensor) -> torch.Tensor:
        x2 = x.float().contiguous()
        if x2.requires_grad and torch.is_grad_enabled():   # strand training: see QW.mm
            return x2 @ (self.q[e].float() * self.s[e][:, None]).T
        try:
            return torch._weight_int8pack_mm(x2, self.q[e], self.s[e])
        except Exception:
            return x2 @ (self.q[e].float() * self.s[e][:, None]).T


FAMILY = {
    "gemma3": dict(norm="sandwich", act="gelu", rope="neox", moe=False),
    "granitemoe": dict(norm="pre", act="silu", rope="norm", moe=True),
}


class Transformer(Projections):
    def __init__(self, gf, device=None, log=print):
        refuse_unreadable(gf)
        self.gf = gf
        self.arch = gf.arch()
        if self.arch not in FAMILY:
            raise RuntimeError(f"Transformer does not implement {self.arch}")
        fam = FAMILY[self.arch]
        self.device = device or pick_device()
        hp = gf.hp
        self.L = int(hp("block_count"))
        self.D = int(hp("embedding_length"))
        self.FF = int(hp("feed_forward_length"))
        self.H = int(hp("attention.head_count"))
        self.KV = int(hp("attention.head_count_kv"))
        self.HD = int(hp("attention.key_length") or self.D // self.H)
        gemma = self.arch == "gemma3"       # Ollama's own files of the 4B and up leave out what these defaults give
        self.eps = float(hp("attention.layer_norm_rms_epsilon", 1e-6))
        self.rope_dim = int(hp("rope.dimension_count") or self.HD)
        self.rope_base = float(hp("rope.freq_base") or hp("rope.global.freq_base") or (1e6 if gemma else 1e4))
        self.rope_base_swa = float(hp("rope.freq_base_swa") or hp("rope.local.freq_base") or 1e4)
        # Positions count 1/8 in the global layers of Gemma 3's 4B, 12B and 27B, also when the file doesn't say so.
        kind = hp("rope.scaling.type", "linear")
        if kind not in ("linear", "none"):
            raise RuntimeError(f"This model scales its positions the '{kind}' way, which Periscope doesn't have yet.")
        factor = hp("rope.scaling.factor") or (8.0 if gemma and self.L in (34, 48, 62) else 1.0)
        self.rope_scale = 1.0 if kind == "none" else 1.0 / float(factor)
        self.window = hp("attention.sliding_window")
        self.window = int(self.window) if self.window else None
        self.norm_style, self.act, self.rope_mode, self.moe = fam["norm"], fam["act"], fam["rope"], fam["moe"]
        self.vocab = gf.tensors["token_embd.weight"].shape[1]
        # scales (Granite) / conventions (Gemma)
        self.emb_scale = float(hp("embedding_scale", math.sqrt(self.D) if self.arch.startswith("gemma") else 1.0))
        self.res_scale = float(hp("residual_scale", 1.0))
        self.logit_scale = float(hp("logit_scale", 1.0))
        self.attn_scale = float(hp("attention.scale", 1.0 / math.sqrt(self.HD)))
        if gemma and self.L == 62:          # the 27B alone scales by its width per head; no key in the file says so
            self.attn_scale = 1.0 / math.sqrt(self.D // self.H)
        self.n_exp = int(hp("expert_count", 0) or 0)
        self.top_k = int(hp("expert_used_count", 0) or 0)
        if hp("expert_shared_feed_forward_length"):
            raise RuntimeError("This Granite has an expert shared by all tokens, which Periscope doesn't have yet.")
        # components
        self.n_mix = self.H
        self.mix_dim = self.H * self.HD
        if self.moe:
            self.n_ffn_groups, self.ffn_group = self.n_exp, 1
        else:
            self.n_ffn_groups = 24
            self.ffn_group = self.FF // self.n_ffn_groups
        self.every = None
        self.W: dict = {}
        t0 = time.time()
        names = [n for n in gf.tensors if n.startswith("blk.") or n in ("token_embd.weight", "output_norm.weight", "output.weight")]
        for i, n in enumerate(names):
            a = gf.load(n)
            if a.ndim == 3:
                self.W[n] = QW3(a, self.device)
            elif a.ndim == 2 and a.shape[1] > 8 and not n.endswith("ffn_gate_inp.weight"):
                self.W[n] = QW(a, self.device)
            else:
                self.W[n] = torch.from_numpy(a.copy()).float().to(self.device)
            if i % 40 == 0:
                log(f"loading weights {i}/{len(names)}")
        log(f"weights loaded in {time.time() - t0:.1f}s on {self.device}")
        rd = self.rope_dim
        ar = torch.arange(0, rd, 2, dtype=torch.float32) / rd
        self.inv_freq = (self.rope_scale / (self.rope_base ** ar)).to(self.device)
        self.inv_freq_swa = (1.0 / (self.rope_base_swa ** ar)).to(self.device)
        self.means = None
        self.ffn_perm = None

    # ------------------------------------------------------------------ helpers
    def is_attn(self, l):
        return True

    def is_local(self, l):
        """Gemma 3: five sliding-window layers, then one global layer."""
        return self.arch == "gemma3" and bool(self.window) and (l + 1) % 6 != 0

    def layer_type(self, l):
        if self.arch == "gemma3":
            return "local" if self.is_local(l) else "global"
        return "moe" if self.moe else "attn"

    def merges(self, l):
        return [("attn_qkv.weight", ("attn_q.weight", "attn_k.weight", "attn_v.weight"),
                 [self.H * self.HD, self.KV * self.HD, self.KV * self.HD])]

    def mixer_slices(self, l, idx) -> list[tuple[str, int, int, int]]:
        """The weights of one attention head as (tensor, axis, start, stop), by the names this file has."""
        t, r = self.rows_of(l, "attn_q.weight")
        return [(t, 0, r + idx * self.HD, r + (idx + 1) * self.HD),
                (f"blk.{l}.attn_output.weight", 1, idx * self.HD, (idx + 1) * self.HD)]

    def embed(self, ids):
        idx = torch.tensor(ids, device=self.device)
        return self.W["token_embd.weight"].full(idx) * self.emb_scale

    def unembed(self, h):
        hn = rms(h, self.W["output_norm.weight"], self.eps)
        return self.out_w.mm(hn) / self.logit_scale

    def rope(self, x, pos0, inv):
        T = x.shape[0]
        pos = torch.arange(pos0, pos0 + T, device=self.device, dtype=torch.float32)
        ang = pos[:, None] * inv[None]
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        rd = self.rope_dim
        xr, xp = x[..., :rd], x[..., rd:]
        if self.rope_mode == "neox":
            x1, x2 = xr[..., : rd // 2], xr[..., rd // 2:]
            xr = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
        else:  # adjacent pairs (llama.cpp ROPE_TYPE_NORM, q/k rows permuted at conversion)
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            xr = torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).flatten(-2)
        return torch.cat([xr, xp], -1)

    def new_state(self):
        return State()

    def hp_info(self):
        d = {"layers": self.L, "d_model": self.D, "ffn": self.FF, "heads": self.H, "kv_heads": self.KV,
             "head_dim": self.HD, "vocab": self.vocab, "rope_dim": self.rope_dim, "rope_base": self.rope_base}
        if self.window:
            d.update(sliding_window=self.window, rope_base_local=self.rope_base_swa, global_every=6)
        if self.moe:
            d.update(experts=self.n_exp, experts_per_token=self.top_k, expert_ffn=self.FF)
        if self.res_scale != 1.0:
            d.update(residual_scale=round(self.res_scale, 4), embedding_scale=self.emb_scale, logit_scale=self.logit_scale)
        return d

    # ------------------------------------------------------------------ blocks
    def attn_block(self, l, h, st: State, ivs):
        T = h.shape[0]
        q, k, v = self.project(l, h, "attn_qkv.weight")
        q, k, v = q.reshape(T, self.H, self.HD), k.reshape(T, self.KV, self.HD), v.reshape(T, self.KV, self.HD)
        if self.has(l, "attn_q_norm.weight"):
            q = rms(q, self.w(l, "attn_q_norm.weight"), self.eps)
            k = rms(k, self.w(l, "attn_k_norm.weight"), self.eps)
        inv = self.inv_freq_swa if self.is_local(l) else self.inv_freq
        q, k = self.rope(q, st.pos, inv), self.rope(k, st.pos, inv)
        if l in st.kv:
            pk, pv = st.kv[l]
            k, v = torch.cat([pk, k]), torch.cat([pv, v])
        st.kv[l] = (k, v)
        S = k.shape[0]
        rep = self.H // self.KV
        kk = k.repeat_interleave(rep, 1).permute(1, 2, 0)
        vv = v.repeat_interleave(rep, 1).permute(1, 0, 2)
        qq = q.permute(1, 0, 2)
        sc = (qq @ kk) * self.attn_scale
        qpos = torch.arange(S - T, S, device=self.device)[:, None]
        kpos = torch.arange(S, device=self.device)[None]
        mask = kpos > qpos
        if self.is_local(l) and self.window:
            mask = mask | (qpos - kpos >= self.window)
        sc = sc.masked_fill(mask, float("-inf"))
        att = sc.softmax(-1)
        o = (att @ vv).permute(1, 0, 2)                     # [T, H, HD]
        o = self.apply_mixer_ivs(o, ivs)
        comp = o.norm(dim=-1)
        out = self.w(l, "attn_output.weight").mm(o.reshape(T, -1))
        return out, comp, att, o

    @staticmethod
    def apply_mixer_ivs(o, ivs):
        for iv in ivs:
            if iv.kind != "mixer":
                continue
            hh = iv.idx
            if iv.mode == "scale":
                o[:, hh] = o[:, hh] * iv.k
            elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                o[:, hh] = iv.vec[0].to(o.device)
            else:
                o[:, hh] = 0
        return o

    def _act(self, g):
        return F.gelu(g, approximate="tanh") if self.act == "gelu" else F.silu(g)

    def ffn_block(self, l, h, ivs):
        g = self.w(l, "ffn_gate.weight").mm(h)
        u = self.w(l, "ffn_up.weight").mm(h)
        act = self._act(g) * u
        G = self.ffn_group
        perm = self.ffn_perm[l] if self.ffn_perm is not None else None
        for iv in ivs:
            if iv.kind != "ffn":
                continue
            sl = slice(iv.idx * G, (iv.idx + 1) * G) if perm is None else perm[iv.idx * G:(iv.idx + 1) * G]
            if iv.mode == "scale":
                act[:, sl] = act[:, sl] * iv.k
            elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                act[:, sl] = iv.vec.to(act.device)
            else:
                act[:, sl] = 0
        aa = act.abs() if perm is None else act.abs()[:, perm]
        # (on some sizes, such as the 4B, a few neurons are left over: they belong to no group)
        comp = aa[:, : self.n_ffn_groups * G].reshape(act.shape[0], self.n_ffn_groups, G).mean(-1)
        return self.w(l, "ffn_down.weight").mm(act), comp, act

    def route(self, l, h, ivs=()):
        """Router: returns dense per-expert weights [T, E] (zero for experts not picked) and top-k indices."""
        logits = h @ self.w(l, "ffn_gate_inp.weight").T          # [T, E]
        for iv in ivs:
            if iv.kind != "ffn":
                continue
            if iv.mode in ("zero", "mean"):                       # blocked: the router must pick another expert
                logits[:, iv.idx] = float("-inf")
            elif iv.mode == "clamp":                              # forced on: always among the picked experts
                logits[:, iv.idx] = logits.max(-1).values + 1.0
        topv, topi = logits.topk(self.top_k, -1)
        wts = topv.softmax(-1)
        dense = torch.zeros_like(logits).scatter_(1, topi, wts)
        return dense, topi, wts

    def expert(self, l, e, x):
        g = self.w(l, "ffn_gate_exps.weight").mm(e, x)
        u = self.w(l, "ffn_up_exps.weight").mm(e, x)
        return self.w(l, "ffn_down_exps.weight").mm(e, self._act(g) * u)

    def _gather(self, l, name, idx):
        W = self.w(l, name)
        return W.q[idx].float() * W.s[idx][..., None]              # [k, out, in]

    def moe_block(self, l, h, ivs):
        dense, topi, wts = self.route(l, h, ivs)
        scale = {iv.idx: iv.k for iv in ivs if iv.kind == "ffn" and iv.mode == "scale"}
        if h.shape[0] == 1:
            # decoding one token: one host sync for the k chosen experts, then fused int8 matmuls on each
            # (measured ~10x faster on Apple GPUs than gathering and dequantizing the chosen experts)
            out = torch.zeros_like(h)
            for j, e in enumerate(topi[0].tolist()):
                y = self.expert(l, e, h) * wts[0, j]
                out = out + (y * scale[e] if e in scale else y)
            return out, dense, dense
        out = torch.zeros_like(h)
        for e in torch.unique(topi).tolist():
            rows = (topi == e).any(-1).nonzero()[:, 0]
            y = self.expert(l, e, h[rows]) * dense[rows, e:e + 1]
            if e in scale:
                y = y * scale[e]
            out.index_add_(0, rows, y)
        return out, dense, dense

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, ids, st: State, rec: Recorder | None = None, ivs: list[Intervention] | None = None,
                logits_for="last", hooks=None):
        ivs = ivs or []
        hooks = hooks or {}
        by_layer = {}
        for iv in ivs:
            by_layer.setdefault(iv.layer, []).append(iv)
        T = len(ids)
        x = self.embed(ids)
        if rec:
            rec.begin(T)
            if rec.keep_resid:
                rec._cur["resid"].append(x)
        sandwich = self.norm_style == "sandwich"
        for l in range(self.L):
            lv = by_layer.get(l, [])
            if any(iv.kind == "layer" for iv in lv):
                self.attn_block(l, rms(x, self.w(l, "attn_norm.weight"), self.eps), st, [])  # keep the KV cache aligned
                if rec:
                    c = rec._cur
                    c["mix"][l] = torch.zeros(T, self.n_mix, device=self.device)
                    c["ffn"][l] = torch.zeros(T, self.n_ffn_groups, device=self.device)
                    c["mixn"][l] = torch.zeros(T, device=self.device)
                    c["ffnn"][l] = torch.zeros(T, device=self.device)
                    if rec.keep_resid:
                        c["resid"].append(x)
                continue
            h = rms(x, self.w(l, "attn_norm.weight"), self.eps)
            mo, comp, att, o = self.attn_block(l, h, st, lv)
            if "attn" in hooks:
                hooks["attn"](l, att)
            if "mixer" in hooks:
                hooks["mixer"](l, o.reshape(T, -1))
            if sandwich:
                mo = rms(mo, self.w(l, "post_attention_norm.weight"), self.eps)
            mo = mo * self.res_scale
            x = x + mo
            h2 = rms(x, self.w(l, "ffn_norm.weight"), self.eps)
            if "ffn_in" in hooks:
                hooks["ffn_in"](l, h2)
            if self.moe:
                fo, fcomp, act = self.moe_block(l, h2, lv)
            else:
                fo, fcomp, act = self.ffn_block(l, h2, lv)
            if "ffn" in hooks:
                hooks["ffn"](l, act)
            if sandwich:
                fo = rms(fo, self.w(l, "post_ffw_norm.weight"), self.eps)
            fo = fo * self.res_scale
            x = x + fo
            for iv in lv:
                if iv.kind == "steer" and iv.vec is not None:
                    x = x + iv.k * iv.vec.to(x.device)
            if rec:
                c = rec._cur
                c["mix"][l] = comp
                c["ffn"][l] = fcomp
                c["mixn"][l] = mo.norm(dim=-1)
                c["ffnn"][l] = fo.norm(dim=-1)
                if rec.keep_resid:
                    c["resid"].append(x)
        st.pos += T
        if rec:
            rec.end()
        if logits_for == "none":
            return None, x
        if logits_for == "last":
            return self.unembed(x[-1:])[0], x
        return self.unembed(x), x

    # ------------------------------------------------------------------ shared API
    def generate(self, prompt_ids, max_new=200, stop_ids=(), rec=None, ivs=None, temperature=0.0, on_token=None):
        st = self.new_state()
        logits, _ = self.forward(prompt_ids, st, rec, ivs)
        out = []
        for _ in range(max_new):
            if temperature <= 0:
                nxt = int(torch.argmax(logits))
            else:
                nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1))
            if nxt in stop_ids:
                break
            out.append(nxt)
            if on_token:
                on_token(nxt)
            logits, _ = self.forward([nxt], st, rec, ivs)
        return out

    @torch.no_grad()
    def lens(self, resid_tok: torch.Tensor, topk=5):
        p = self.unembed(resid_tok.float().to(self.device)).softmax(-1)
        v, i = p.topk(topk, -1)
        return i.cpu(), v.cpu()

    @torch.no_grad()
    def seq_logprobs(self, ids, ivs=None):
        logits, _ = self.forward(ids, self.new_state(), None, ivs, logits_for="all")
        lp = logits[:-1].log_softmax(-1)
        tgt = torch.tensor(ids[1:], device=lp.device)
        return lp.gather(1, tgt[:, None])[:, 0].cpu()

    @torch.no_grad()
    def ffn_effect(self, l, g, mean_in=None, ffn_mean=None, idx=None):
        """Direction one FFN component writes into the residual stream, for 'promotes / suppresses'."""
        if self.moe:
            return self.expert(l, g, mean_in[None].to(self.device))[0]
        x = torch.zeros(1, self.FF, device=self.device)
        x[0, torch.from_numpy(idx).to(self.device)] = torch.from_numpy(ffn_mean[l, idx]).to(self.device)
        return self.w(l, "ffn_down.weight").mm(x)[0]
