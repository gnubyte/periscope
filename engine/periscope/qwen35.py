"""A hookable PyTorch implementation of the Qwen3.5 hybrid architecture (Gated DeltaNet + gated
full attention every 4th layer), running directly on the weights inside an Ollama GGUF.

Every block exposes its internals to a Recorder (per-head / per-neuron-group activity, residual stream)
and accepts Interventions (zero, scale, mean, clamp, bypass, steering) so components can be frozen
or ablated while generating."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

GROUP = 32  # int8 quantization group size for resident weights


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class QW:
    """A weight matrix [out, in] stored as int8 with one float scale per output row (~1 byte/weight).
    Matmuls use the fused int8 kernel, so weights are never expanded to float in memory."""

    def __init__(self, w: np.ndarray, device):
        self.set(w, device)

    def set(self, w: np.ndarray, device=None):
        device = device or self.q.device
        t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        self.shape = tuple(t.shape)
        s = t.abs().amax(1).clamp_min(1e-12) / 127.0
        self.q = torch.round(t / s[:, None]).to(torch.int8).to(device)
        self.s = s.to(device)

    def full(self, rows=None) -> torch.Tensor:
        q, s = (self.q, self.s) if rows is None else (self.q[rows], self.s[rows])
        return q.float() * s[:, None]

    def numpy(self) -> np.ndarray:
        return self.full().cpu().numpy()

    def mm(self, x: torch.Tensor) -> torch.Tensor:
        """x [..., in] float32 -> [..., out] float32."""
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).float().contiguous()
        if x2.requires_grad and torch.is_grad_enabled():
            # Training a strand: the fused int8 kernel has no backward, so gradients go through a dequantized copy
            # (made per call and freed straight after; the weights themselves stay int8 and frozen).
            return (x2 @ self.full().T).view(*sh[:-1], -1)
        try:
            y = torch._weight_int8pack_mm(x2, self.q, self.s)
        except Exception:
            y = x2 @ self.full().T
        return y.view(*sh[:-1], -1)


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@dataclass
class Intervention:
    layer: int
    kind: str              # 'ffn' | 'mixer' | 'layer' | 'steer'
    idx: int = 0           # group / head index
    mode: str = "zero"     # zero | scale | mean | clamp
    k: float = 0.0
    vec: torch.Tensor | None = None


class Recorder:
    """Collects per-token internals for one forward pass / generation."""

    def __init__(self, n_layers, keep_resid=True):
        self.mix = []    # per call: [L, T, 16]
        self.ffn = []    # per call: [L, T, 24]
        self.resid = []  # per call: [L+1, T, D] (float16, cpu)
        self.mixn = []   # [L, T] norm of mixer output written to residual
        self.ffnn = []   # [L, T]
        self.keep_resid = keep_resid
        self._cur = None
        self.n_layers = n_layers

    def begin(self, T):
        self._cur = {"mix": [None] * self.n_layers, "ffn": [None] * self.n_layers, "resid": [],
                     "mixn": [None] * self.n_layers, "ffnn": [None] * self.n_layers}

    def end(self):
        c = self._cur
        self.mix.append(torch.stack(c["mix"]).cpu())
        self.ffn.append(torch.stack(c["ffn"]).cpu())
        self.mixn.append(torch.stack(c["mixn"]).cpu())
        self.ffnn.append(torch.stack(c["ffnn"]).cpu())
        if self.keep_resid:
            self.resid.append(torch.stack(c["resid"]).to(torch.float16).cpu())
        self._cur = None

    def cat(self):
        out = {"mix": torch.cat(self.mix, 1), "ffn": torch.cat(self.ffn, 1),
               "mixn": torch.cat(self.mixn, 1), "ffnn": torch.cat(self.ffnn, 1)}
        if self.keep_resid and self.resid:
            out["resid"] = torch.cat(self.resid, 1)
        return out


@dataclass
class State:
    def clone(self):
        return State(self.pos, {k: (a.clone(), b.clone()) for k, (a, b) in self.kv.items()},
                     {k: v.clone() for k, v in self.conv.items()}, {k: v.clone() for k, v in self.ssm.items()})

    pos: int = 0
    kv: dict = field(default_factory=dict)     # layer -> (k [T,4,256], v [T,4,256])
    conv: dict = field(default_factory=dict)   # layer -> last (kernel-1) inputs [3, 8192]
    ssm: dict = field(default_factory=dict)    # layer -> S [32,128,128]


class Qwen35:
    def __init__(self, gf, device=None, log=print):
        self.gf = gf
        self.device = device or pick_device()
        hp = gf.hp
        self.L = int(hp("block_count"))
        self.D = int(hp("embedding_length"))
        self.FF = int(hp("feed_forward_length"))
        self.H = int(hp("attention.head_count"))
        kvs = hp("attention.head_count_kv")
        self.KV = int(max(kvs)) if isinstance(kvs, (list, tuple)) else int(kvs)
        self.HD = int(hp("attention.key_length"))
        self.eps = float(hp("attention.layer_norm_rms_epsilon"))
        self.every = int(hp("full_attention_interval"))
        self.rope_dim = int(hp("rope.dimension_count"))
        self.rope_base = float(hp("rope.freq_base"))
        self.ssm_inner = int(hp("ssm.inner_size"))       # value dim total (4096)
        self.ssm_state = int(hp("ssm.state_size"))       # head dim (128)
        self.ssm_groups = int(hp("ssm.group_count"))     # key heads (16)
        self.ssm_vheads = int(hp("ssm.time_step_rank"))  # value heads (32)
        # When there are more value heads than key heads, Ollama's converter stores the value heads "tiled" (v head j
        # reads key head j % Hk) and says so with ssm.v_head_reordered. Without that flag the file keeps Hugging Face's
        # "grouped" order (v head j reads key head j // (Hv/Hk)), as llama.cpp-converted files do.
        self.v_tiled = bool(gf.meta.get(f"{gf.arch()}.ssm.v_head_reordered", False))
        self.ssm_kernel = int(hp("ssm.conv_kernel"))
        self.key_dim = self.ssm_groups * self.ssm_state
        self.vocab = gf.tensors["token_embd.weight"].shape[1]
        self.n_ffn_groups = 24
        self.ffn_group = self.FF // self.n_ffn_groups
        # "Context readers" per layer = the attention head count (16 on the 4B, 8 on the 2B). A DeltaNet layer's value
        # heads are split into the same number of components, keeping heads that share a key group together.
        self.n_mix = self.H
        self.mix_dim = self.H * self.HD   # attention: H heads x head_dim; DeltaNet: value heads x state size (same size)
        Hk, Hv = self.ssm_groups, self.ssm_vheads
        if self.ssm_inner != self.mix_dim:
            raise RuntimeError(f"Unexpected Qwen 3.5 shape: attention output {self.mix_dim} != DeltaNet output {self.ssm_inner}")
        kg = [(j % Hk) if self.v_tiled else (j * Hk // Hv) for j in range(Hv)]       # key group of each value head
        if Hk >= self.n_mix and Hk % self.n_mix == 0:
            comp_of = [kg[j] * self.n_mix // Hk for j in range(Hv)]
        else:
            comp_of = [j * self.n_mix // Hv for j in range(Hv)]
        self.dn_heads = [[j for j in range(Hv) if comp_of[j] == c] for c in range(self.n_mix)]   # component -> value heads
        self.dn_kgroups = [sorted({kg[j] for j in hs}) for hs in self.dn_heads]                 # component -> key groups
        self.dn_comp_of = torch.tensor(comp_of)
        self.moe = False
        self.arch = gf.arch()
        self.W: dict[str, QW | torch.Tensor] = {}
        t0 = time.time()
        names = [n for n in gf.tensors if n.startswith("blk.") or n in ("token_embd.weight", "output_norm.weight")]
        for i, n in enumerate(names):
            a = gf.load(n)
            if a.ndim == 2 and a.shape[1] > 8:
                self.W[n] = QW(a, self.device)
            else:
                self.W[n] = torch.from_numpy(a.copy()).float().to(self.device)
            if i % 60 == 0:
                log(f"loading weights {i}/{len(names)}")
        log(f"weights loaded in {time.time() - t0:.1f}s on {self.device}")
        inv = 1.0 / (self.rope_base ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float32) / self.rope_dim))
        self.inv_freq = inv.to(self.device)
        self.means = None  # optional per-component mean activations for mean-ablation
        self.ffn_perm = None  # optional [L] LongTensor: neuron order that defines the 24 functional FFN clusters

    # ------------------------------------------------------------------ helpers
    def is_attn(self, l):
        return (l + 1) % self.every == 0

    def layer_type(self, l):
        return "attn" if self.is_attn(l) else "deltanet"

    def hp_info(self):
        return {"layers": self.L, "d_model": self.D, "ffn": self.FF, "heads": self.H, "kv_heads": self.KV,
                "head_dim": self.HD, "vocab": self.vocab, "full_attention_interval": self.every,
                "ssm_key_heads": self.ssm_groups, "ssm_value_heads": self.ssm_vheads, "ssm_state": self.ssm_state,
                "rope_dim": self.rope_dim, "rope_base": self.rope_base}

    @torch.no_grad()
    def ffn_effect(self, l, g, mean_in=None, ffn_mean=None, idx=None):
        x = torch.zeros(1, self.FF, device=self.device)
        x[0, torch.from_numpy(idx).to(self.device)] = torch.from_numpy(ffn_mean[l, idx]).to(self.device)
        return self.w(l, "ffn_down.weight").mm(x)[0]

    # llama.cpp's converter names a few tensors differently from Ollama's: accept both spellings.
    ALIASES = {"ssm_dt": "ssm_dt.bias"}

    def w(self, l, name):
        k = f"blk.{l}.{name}"
        if k not in self.W and name in self.ALIASES:
            k = f"blk.{l}.{self.ALIASES[name]}"
        return self.W[k]

    def embed(self, ids):
        E = self.W["token_embd.weight"]
        idx = torch.tensor(ids, device=self.device)
        return E.full(idx)

    def unembed(self, h):
        """h [T, D] -> logits [T, vocab] (vocab processed in chunks to bound memory)."""
        E = self.W["token_embd.weight"]
        hn = rms(h, self.W["output_norm.weight"], self.eps)
        return E.mm(hn)

    def rope(self, x, pos0):
        T = x.shape[0]
        pos = torch.arange(pos0, pos0 + T, device=self.device, dtype=torch.float32)
        ang = pos[:, None] * self.inv_freq[None]  # [T, rd/2]
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        rd = self.rope_dim
        xr, xp = x[..., :rd], x[..., rd:]
        x1, x2 = xr[..., : rd // 2], xr[..., rd // 2:]
        xr = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
        return torch.cat([xr, xp], -1)

    def new_state(self):
        return State()

    # ------------------------------------------------------------------ blocks
    def attn_block(self, l, h, st: State, ivs):
        T = h.shape[0]
        qg = self.w(l, "attn_q.weight").mm(h).view(T, self.H, 2 * self.HD)
        q, gate = qg[..., : self.HD], qg[..., self.HD:]
        k = self.w(l, "attn_k.weight").mm(h).view(T, self.KV, self.HD)
        v = self.w(l, "attn_v.weight").mm(h).view(T, self.KV, self.HD)
        q = rms(q, self.w(l, "attn_q_norm.weight"), self.eps)
        k = rms(k, self.w(l, "attn_k_norm.weight"), self.eps)
        q, k = self.rope(q, st.pos), self.rope(k, st.pos)
        if l in st.kv:
            pk, pv = st.kv[l]
            k, v = torch.cat([pk, k]), torch.cat([pv, v])
        st.kv[l] = (k, v)
        S = k.shape[0]
        rep = self.H // self.KV
        kk = k.repeat_interleave(rep, 1).permute(1, 2, 0)  # [H, HD, S]
        vv = v.repeat_interleave(rep, 1).permute(1, 0, 2)  # [H, S, HD]
        qq = q.permute(1, 0, 2)                             # [H, T, HD]
        sc = (qq @ kk) / math.sqrt(self.HD)                 # [H, T, S]
        qpos = torch.arange(S - T, S, device=self.device)[:, None]
        kpos = torch.arange(S, device=self.device)[None]
        sc = sc.masked_fill(kpos > qpos, float("-inf"))
        att = sc.softmax(-1)
        o = (att @ vv).permute(1, 0, 2)                     # [T, H, HD]
        o = o * torch.sigmoid(gate)
        o = self.apply_mixer_ivs(l, o, ivs, None)
        comp = o.norm(dim=-1)                               # [T, H]
        out = self.w(l, "attn_output.weight").mm(o.reshape(T, -1))
        return out, comp, att, o

    def delta_block(self, l, h, st: State, ivs):
        T = h.shape[0]
        Kd, Hk, Hv, dk = self.key_dim, self.ssm_groups, self.ssm_vheads, self.ssm_state
        qkv = self.w(l, "attn_qkv.weight").mm(h)                 # [T, 8192]
        z = self.w(l, "attn_gate.weight").mm(h).view(T, Hv, dk)   # [T, 32, 128]
        b = self.w(l, "ssm_beta.weight").mm(h)                    # [T, 32]
        a = self.w(l, "ssm_alpha.weight").mm(h)                   # [T, 32]
        # causal depthwise conv (kernel 4) over time, carrying the last 3 inputs between calls
        cw = self.w(l, "ssm_conv1d.weight")                      # [8192, 4]
        prev = st.conv.get(l)
        if prev is None:
            prev = torch.zeros(self.ssm_kernel - 1, qkv.shape[1], device=self.device)
        xx = torch.cat([prev, qkv], 0)                            # [T+3, C]
        st.conv[l] = xx[-(self.ssm_kernel - 1):].clone()
        win = xx.unfold(0, self.ssm_kernel, 1)                    # [T, C, 4]
        y = F.silu((win * cw[None]).sum(-1))
        q = y[:, :Kd].view(T, Hk, dk)
        k = y[:, Kd:2 * Kd].view(T, Hk, dk)
        v = y[:, 2 * Kd:].view(T, Hv, dk)
        q = F.normalize(q, dim=-1, eps=1e-6) / math.sqrt(dk)
        k = F.normalize(k, dim=-1, eps=1e-6)
        rep = Hv // Hk
        if rep > 1:
            if self.v_tiled:
                q, k = q.repeat(1, rep, 1), k.repeat(1, rep, 1)                      # v head j uses k head j % Hk
            else:
                q, k = q.repeat_interleave(rep, 1), k.repeat_interleave(rep, 1)      # v head j uses k head j // rep
        beta = torch.sigmoid(b)
        g = self.w(l, "ssm_a")[None] * F.softplus(a + self.w(l, "ssm_dt")[None])  # [T, 32] (log decay)
        decay = g.exp()
        S = st.ssm.get(l)
        if S is None:
            S = torch.zeros(Hv, dk, dk, device=self.device)
        outs = []
        for t in range(T):
            S = S * decay[t][:, None, None]
            kt, vt = k[t], v[t]
            kv = torch.einsum("hkv,hk->hv", S, kt)
            delta = (vt - kv) * beta[t][:, None]
            S = S + kt[:, :, None] * delta[:, None, :]
            outs.append(torch.einsum("hkv,hk->hv", S, q[t]))
        st.ssm[l] = S
        o = torch.stack(outs)                                     # [T, 32, 128]
        o = rms(o, self.w(l, "ssm_norm.weight"), self.eps) * F.silu(z)
        o = self.apply_mixer_ivs(l, o, ivs, self.dn_heads)
        sq = o.norm(dim=-1).pow(2)                                 # [T, Hv]
        comp = torch.zeros(T, self.n_mix, device=o.device).index_add_(1, self.dn_comp_of.to(o.device), sq).sqrt()
        out = self.w(l, "ssm_out.weight").mm(o.reshape(T, -1))
        return out, comp, o

    def apply_mixer_ivs(self, l, o, ivs, comp_heads):
        """comp_heads: component -> list of head indices in o (None = one head per component)."""
        for iv in ivs:
            if iv.kind != "mixer":
                continue
            heads = [iv.idx] if comp_heads is None else comp_heads[iv.idx]
            for r, hh in enumerate(heads):
                if iv.mode == "zero":
                    o[:, hh] = 0
                elif iv.mode == "scale":
                    o[:, hh] = o[:, hh] * iv.k
                elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                    o[:, hh] = iv.vec[r].to(o.device)
                else:
                    o[:, hh] = 0
        return o

    def ffn_block(self, l, h, ivs):
        g = self.w(l, "ffn_gate.weight").mm(h)
        u = self.w(l, "ffn_up.weight").mm(h)
        act = F.silu(g) * u                                        # [T, 9216]
        G = self.ffn_group
        perm = self.ffn_perm[l] if self.ffn_perm is not None else None
        for iv in ivs:
            if iv.kind != "ffn":
                continue
            sl = slice(iv.idx * G, (iv.idx + 1) * G) if perm is None else perm[iv.idx * G:(iv.idx + 1) * G]
            if iv.mode == "zero":
                act[:, sl] = 0
            elif iv.mode == "scale":
                act[:, sl] = act[:, sl] * iv.k
            elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                act[:, sl] = iv.vec.to(act.device)
            else:
                act[:, sl] = 0
        aa = act.abs() if perm is None else act.abs()[:, perm]
        comp = aa.view(act.shape[0], self.n_ffn_groups, G).mean(-1)  # [T, 24]
        return self.w(l, "ffn_down.weight").mm(act), comp, act

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, ids, st: State, rec: Recorder | None = None, ivs: list[Intervention] | None = None,
                logits_for="last", hooks=None):
        ivs = ivs or []
        by_layer = {}
        for iv in ivs:
            by_layer.setdefault(iv.layer, []).append(iv)
        T = len(ids)
        x = self.embed(ids)
        if rec:
            rec.begin(T)
            if rec.keep_resid:
                rec._cur["resid"].append(x)
        for l in range(self.L):
            lv = by_layer.get(l, [])
            if any(iv.kind == "layer" for iv in lv):
                if rec:
                    z16 = torch.zeros(T, self.n_mix, device=self.device)
                    rec._cur["mix"][l] = z16
                    rec._cur["ffn"][l] = torch.zeros(T, self.n_ffn_groups, device=self.device)
                    rec._cur["mixn"][l] = torch.zeros(T, device=self.device)
                    rec._cur["ffnn"][l] = torch.zeros(T, device=self.device)
                    if rec.keep_resid:
                        rec._cur["resid"].append(x)
                # keep recurrent / kv state consistent by still running the mixer on a dummy pass
                h = rms(x, self.w(l, "attn_norm.weight"), self.eps)
                if self.is_attn(l):
                    self.attn_block(l, h, st, [])
                else:
                    self.delta_block(l, h, st, [])
                continue
            h = rms(x, self.w(l, "attn_norm.weight"), self.eps)
            hooks = hooks or {}
            if self.is_attn(l):
                mo, comp, att, o = self.attn_block(l, h, st, lv)
                if "attn" in hooks:
                    hooks["attn"](l, att)
            else:
                mo, comp, o = self.delta_block(l, h, st, lv)
            if "mixer" in hooks:
                hooks["mixer"](l, o.reshape(T, -1))
            x = x + mo
            h2 = rms(x, self.w(l, "post_attention_norm.weight"), self.eps)
            fo, fcomp, act = self.ffn_block(l, h2, lv)
            if "ffn" in hooks:
                hooks["ffn"](l, act)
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

    # ------------------------------------------------------------------ generation
    def generate(self, prompt_ids, max_new=200, stop_ids=(), rec=None, ivs=None, temperature=0.0, on_token=None):
        st = self.new_state()
        logits, _ = self.forward(prompt_ids, st, rec, ivs)
        out = []
        for _ in range(max_new):
            if temperature <= 0:
                nxt = int(torch.argmax(logits))
            else:
                p = torch.softmax(logits / temperature, -1)
                nxt = int(torch.multinomial(p, 1))
            if nxt in stop_ids:
                break
            out.append(nxt)
            if on_token:
                on_token(nxt)
            logits, _ = self.forward([nxt], st, rec, ivs)
        return out

    @torch.no_grad()
    def lens(self, resid_tok: torch.Tensor, topk=5):
        """Logit lens: resid_tok [L+1, D] -> per layer top-k (ids, probs)."""
        lg = self.unembed(resid_tok.float().to(self.device))
        p = lg.softmax(-1)
        v, i = p.topk(topk, -1)
        return i.cpu(), v.cpu()

    @torch.no_grad()
    def seq_logprobs(self, ids, ivs=None):
        """Log-probabilities of each token in ids given its prefix (for probe scoring)."""
        st = self.new_state()
        logits, _ = self.forward(ids, st, None, ivs, logits_for="all")
        lp = logits[:-1].log_softmax(-1)
        tgt = torch.tensor(ids[1:], device=lp.device)
        return lp.gather(1, tgt[:, None])[:, 0].cpu()
