"""What the two big families share: the hyper-connection residual (hc parallel streams), sparse experts, and the
interface every Periscope screen, trace, freeze, edit and strand uses (the same as `Qwen35` / `Transformer`).

A family subclasses `BigModel` and implements `start`, `step`, `readout`, `new_state` and the description methods.

Conventions (the rest of the engine relies on them):
- streams `x` are [T, hc, D]. `mean(x)` [T, D] is what a Recorder keeps as `resid` and what a steering vector adds to
  (a vector is added to every stream, so the mean moves by exactly that vector).
- `readout(x)` [T, D] is the state the output matrix reads, final norm included, so `logits = out_w.mm(readout(x))`.
  The Recorder keeps it per layer as `read` (so a logit lens at any depth is `unembed_read(read)`).
- mixer components: `mixer_heads(l)` heads of `mixer_shape(l)[1]` numbers each. All layers have `n_mix` components.
- ffn components: one per expert on MoE layers (value: the router's weight, 0 when not picked); on a dense layer
  the first `DENSE_GROUPS` cells hold its neuron clusters and the rest are 0. `ffn_units(l)` says which.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..qwen35 import Intervention, Recorder, pick_device, rms  # noqa: F401
from .store import Store

DENSE_GROUPS = 24


class BigModel:
    big = True
    moe = True
    ffn_group = 1
    every = None

    def __init__(self, gf, device=None, log=print, budget: float | None = None):
        self.gf, self.arch = gf, gf.arch()
        self.device = torch.device(device) if device is not None else pick_device()
        self.log = log
        self.store = Store(gf, self.device, budget=budget, log=log)
        self.W: dict = {}            # tensor name -> Matrix | Experts | float tensor (strands swap LoRAWeight in here)
        self.means = None
        self.ffn_perm = None

    # ------------------------------------------------------------------ a family implements these
    def start(self, ids, st) -> torch.Tensor:
        """Token ids -> streams [T, hc, D] (and whatever else of `ids` later layers need, kept on `st`)."""
        raise NotImplementedError

    def step(self, l, x, st, ivs, hooks, bypass=False):
        """One layer. Returns (x, mo, comp, fo, fcomp): the new streams, what the mixer and the FFN wrote [T, D],
        and their component activities [T, n_mix] / [T, n_ffn_groups]. With `bypass` the layer writes nothing but
        its caches and recurrent state still advance."""
        raise NotImplementedError

    def readout(self, x) -> torch.Tensor:
        raise NotImplementedError

    def new_state(self):
        raise NotImplementedError

    def layer_type(self, l) -> str:
        raise NotImplementedError

    def is_attn(self, l) -> bool:
        raise NotImplementedError

    def mixer_shape(self, l) -> tuple[int, int]:
        """(heads, numbers per head) of the mixer output before its output projection."""
        raise NotImplementedError

    def comp_heads(self, l) -> list[list[int]] | None:
        """Component -> its head indices (None: one head per component)."""
        return None

    def ffn_units(self, l) -> tuple[int, str]:
        return (self.n_exp, "expert")

    def hp_info(self) -> dict:
        raise NotImplementedError

    # ------------------------------------------------------------------ shared
    def w(self, l, name):
        return self.W[f"blk.{l}.{name}"]

    def has(self, l, name) -> bool:
        return f"blk.{l}.{name}" in self.W

    @staticmethod
    def mean(x):
        return x.mean(1)

    def embed(self, ids):
        return self.W["token_embd.weight"].full(torch.as_tensor(ids))

    def unembed_read(self, r):
        return self.out_w.mm(r)

    def unembed(self, x):
        """Streams [T, hc, D] -> logits. (Per-layer recordings: use `lens` with the recorder's `read`.)"""
        return self.unembed_read(self.readout(x))

    def apply_mixer_ivs(self, l, o, ivs):
        """o [T, heads, dim]: the mixer's output per head, before the output projection. Never in place: a strand's
        gradients flow through here."""
        ch = self.comp_heads(l)
        for iv in ivs:
            if iv.kind != "mixer":
                continue
            heads = [iv.idx] if ch is None else ch[iv.idx]
            o = o.clone()
            for r, hh in enumerate(heads):
                if iv.mode == "scale":
                    o[:, hh] = o[:, hh] * iv.k
                elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                    o[:, hh] = iv.vec[r].to(o.device)
                else:
                    o[:, hh] = 0
        return o

    def mixer_comp(self, l, o):
        """Component activity [T, n_mix] of a mixer output [T, heads, dim]."""
        ch = self.comp_heads(l)
        n = o.detach().norm(dim=-1)
        if ch is None:
            return n
        return torch.stack([n[:, hs].pow(2).sum(1).sqrt() for hs in ch], 1)

    @staticmethod
    def route_ivs(logits, ivs, ceil=1.0):
        """Freeze experts at the router: 'zero'/'mean' block one (another is picked), 'clamp' always picks it."""
        for iv in ivs:
            if iv.kind != "ffn":
                continue
            logits = logits.clone()
            if iv.mode in ("zero", "mean"):
                logits[:, iv.idx] = float("-inf")
            elif iv.mode == "clamp":
                logits[:, iv.idx] = logits.max(-1).values + ceil
        return logits

    def run_experts(self, l, h, topi, wts, ivs=(), act=None):
        """Sum over each token's picked experts. topi, wts [T, k]; act(g, u) -> hidden activation (default SwiGLU)."""
        act = act or (lambda g, u: F.silu(g) * u)
        scale = {iv.idx: iv.k for iv in ivs if iv.kind == "ffn" and iv.mode == "scale"}
        G, U, D = self.w(l, "ffn_gate_exps.weight"), self.w(l, "ffn_up_exps.weight"), self.w(l, "ffn_down_exps.weight")
        out = torch.zeros_like(h)
        for e in torch.unique(topi).tolist():
            hit = topi == e
            rows = hit.any(-1).nonzero()[:, 0]
            x = h[rows]
            y = D.mm(e, act(G.mm(e, x), U.mm(e, x))) * (wts * hit)[rows].sum(-1, keepdim=True)
            out = out.index_add(0, rows, y * scale[e] if e in scale else y)
        return out

    def dense_comp(self, act):
        """[T, FF] activations of a dense FFN -> [T, n_ffn_groups] with its clusters in the first cells."""
        g = act.shape[1] // DENSE_GROUPS
        c = act.detach().abs()[:, : g * DENSE_GROUPS].view(act.shape[0], DENSE_GROUPS, g).mean(-1)
        return F.pad(c, (0, self.n_ffn_groups - DENSE_GROUPS))

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, ids, st, rec: Recorder | None = None, ivs=None, logits_for="last", hooks=None):
        hooks = hooks or {}
        by_layer: dict[int, list] = {}
        for iv in ivs or []:
            by_layer.setdefault(iv.layer, []).append(iv)
        T = len(ids)
        x = self.start(ids, st)
        if rec:
            rec.begin(T)
            rec._cur["read"] = []
            if rec.keep_resid:
                rec._cur["resid"].append(self.mean(x))
                rec._cur["read"].append(self.readout(x))
        for l in range(self.L):
            lv = by_layer.get(l, [])
            off = any(iv.kind == "layer" for iv in lv)
            y, mo, comp, fo, fcomp = self.step(l, x, st, [] if off else lv, {} if off else hooks, bypass=off)
            if not off:
                x = y
                for iv in lv:
                    if iv.kind == "steer" and iv.vec is not None:
                        x = x + iv.k * iv.vec.to(x.device)
            if rec:
                c = rec._cur
                z = torch.zeros(T, device=x.device)
                c["mix"][l] = torch.zeros(T, self.n_mix, device=x.device) if off else comp
                c["ffn"][l] = torch.zeros(T, self.n_ffn_groups, device=x.device) if off else fcomp
                c["mixn"][l] = z if off else mo.norm(dim=-1)
                c["ffnn"][l] = z if off else fo.norm(dim=-1)
                if rec.keep_resid:
                    c["resid"].append(self.mean(x))
                    c["read"].append(self.readout(x))
        st.pos += T
        if rec:
            read = rec._cur["read"]
            rec.end()
            if rec.keep_resid:
                rec.__dict__.setdefault("read", []).append(torch.stack(read).to(torch.float16).cpu())
        if logits_for == "none":
            return None, self.mean(x)
        r = self.readout(x if logits_for != "last" else x[-1:])
        lg = self.unembed_read(r)
        return (lg[0] if logits_for == "last" else lg), self.mean(x)

    # ------------------------------------------------------------------ generation, lens, scoring
    def generate(self, prompt_ids, max_new=200, stop_ids=(), rec=None, ivs=None, temperature=0.0, on_token=None):
        st = self.new_state()
        logits, _ = self.forward(prompt_ids, st, rec, ivs)
        out = []
        for _ in range(max_new):
            nxt = int(torch.argmax(logits)) if temperature <= 0 else \
                int(torch.multinomial(torch.softmax(logits / temperature, -1), 1))
            if nxt in stop_ids:
                break
            out.append(nxt)
            if on_token:
                on_token(nxt)
            logits, _ = self.forward([nxt], st, rec, ivs)
        return out

    @torch.no_grad()
    def lens(self, read_tok: torch.Tensor, topk=5):
        """Logit lens over the recorder's `read` [L+1, D] of one token -> per layer top-k (ids, probs)."""
        p = self.unembed_read(read_tok.float().to(self.device)).softmax(-1)
        v, i = p.topk(topk, -1)
        return i.cpu(), v.cpu()

    @torch.no_grad()
    def seq_logprobs(self, ids, ivs=None):
        logits, _ = self.forward(ids, self.new_state(), None, ivs, logits_for="all")
        tgt = torch.tensor(ids[1:], device=logits.device)
        return logits[:-1].log_softmax(-1).gather(1, tgt[:, None])[:, 0].cpu()
