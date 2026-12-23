"""What the two big families share: the hyper-connection residual (hc parallel streams), sparse experts, and the
interface every Periscope screen, trace, freeze, edit and strand uses (the same as `Qwen35` / `Transformer`).

A family subclasses `BigModel` and implements the pieces of a layer (`mix`, `enter`, `leave`, `route`, `gate_up`,
`shared`, `dense_ffn`), `begin`, `readout`, `new_state` and the description methods.

How a pass goes. Reading and expanding weights is what takes the time, so the model is gone through once for all texts
of a call (`forward_many`; `forward` is the same with one text): in each layer the mixers run text by text, each with
its own state, hooks and interventions, at most `span` tokens at a time, and the FFN gets the tokens of all texts as
one batch. Every expert is read and expanded once per pass, and so are the other matrices (`Store.hold`).

With gradients the way back does the same. Autograd keeps the streams that enter each layer and what its experts
wrote, 4 + 1 numbers per width and token, and nothing else: the mixers are computed again, text by text, and the
experts' step back needs one more expansion of each (`_Experts`).

A state only moves on when the whole call has gone well: a pass works on copies, which cost nothing, since the tensors
of a state are replaced and never written to.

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

import copy
import re
import time
from collections import deque

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from ..qwen35 import Intervention, Recorder, pick_device, rms  # noqa: F401
from . import memory
from .store import Matrix, Store

DENSE_GROUPS = 24
PASS = 1 << 30             # bytes of streams that go through the layers together; longer prompts go in pieces
BACK = 1 << 25             # weights of experts kept expanded at once on the way back


class Memory:
    """Base of a family's State: what a text leaves behind for the tokens after it. `LAYERS` names the dictionaries
    layer -> tensors. Tensors in a state are replaced, never written to, so copies share them."""
    LAYERS: tuple = ()
    pos = 0
    at = 0                 # while a layer works on a text: where its run of tokens starts, counted from `pos`
    tape = None            # while a pass runs: what it keeps for the way back

    def _copy(self, pick):
        st = copy.copy(self)
        for k in self.LAYERS:
            setattr(st, k, pick(getattr(self, k)))
        return st

    def clone(self):
        return self._copy(dict)

    def trial(self):
        """What a pass works on, so that this one stays as it is until the pass has gone well."""
        return self.clone()

    def only(self, l):
        """What one layer needs of it: its own entries, and what is not kept by layer."""
        return self._copy(lambda d: {l: d[l]} if l in d else {})

    def take(self, st):
        """Bring back what a layer made of its `only`."""
        for k, v in st.__dict__.items():
            if k in self.LAYERS:
                getattr(self, k).update(v)
            elif k not in ("pos", "at", "tape"):
                setattr(self, k, v)

    def forget(self, l):
        for k in self.LAYERS:
            getattr(self, k).pop(l, None)

    def done(self):
        """A pass is over: drop what only its layers needed."""
        self.at, self.tape = 0, None


class Tape:
    """What a pass with gradients keeps besides the streams entering each layer. It lives as long as the graph does."""

    def __init__(self):
        self.groups: dict = {}       # layer -> (picks, who goes to which expert)
        self.wrote: dict = {}        # layer -> what its experts wrote [T, D]
        self.hold = self.loan = None


class Text:
    """One text in a pass: its rows a:b of the streams, its state, and who steps in or looks on."""

    def __init__(self, a, b, st, ivs=(), hooks=None, off=False, note=True):
        self.a, self.b, self.st, self.ivs, self.hooks, self.off, self.note = a, b, st, ivs, hooks or {}, off, note
        self.ids = self.rec = self.all_hooks = None
        self.by_layer: dict = {}
        self.whole = False           # nobody wants its state afterwards
        self.cur: dict = {}          # what is being recorded


def swiglu(g, u, limit: float = 0.0):
    """SiLU(gate) * up; with a limit, the gate is capped and `up` clamped before the activation."""
    if limit > 1e-6:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return F.silu(g) * u


def swiglu_back(g, u, d, limit: float = 0.0):
    """Gradients at g and u from the gradient d at swiglu(g, u, limit)."""
    dg, du = d, d
    if limit > 1e-6:
        dg, du = d * (g <= limit), d * (u.abs() <= limit)
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    s = torch.sigmoid(g)
    return dg * u * (s * (1 + g * (1 - s))), du * (g * s)


class _Experts(torch.autograd.Function):
    """What a layer's experts write, as one step for autograd. Under a checkpoint `forward` runs twice; the second time
    it hands out what it wrote the first time, and `backward` works out all it needs from one expansion of each
    expert."""

    @staticmethod
    def forward(ctx, h, wts, model, l, groups, tape):
        ctx.save_for_backward(h, wts)
        ctx.where = model, l, groups
        if l not in tape.wrote:
            tape.wrote[l] = model.sum_experts(l, h, groups, wts)
        return tape.wrote[l].detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        model, l, groups = ctx.where
        return *model.back_experts(l, *ctx.saved_tensors, groups, g), None, None, None, None


class _LogProb(torch.autograd.Function):
    """log P(target) of each row, the vocabulary going by in blocks: neither way makes the whole [n, vocabulary]."""

    @staticmethod
    def forward(ctx, r, targets, W):
        sums, got, at = [], 0, 0
        for w in W.blocks():
            y, i = r @ w.T, targets - at
            here = (i >= 0) & (i < len(w))
            got = got + y.gather(1, i.clamp(0, len(w) - 1).long()[:, None])[:, 0] * here
            sums.append(y.logsumexp(-1))
            at += len(w)
        total = torch.stack(sums, 1).logsumexp(1)
        ctx.save_for_backward(r, targets, total)
        ctx.W = W
        return got - total

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        r, targets, total = ctx.saved_tensors
        at, out = 0, torch.zeros_like(r)
        for w in ctx.W.blocks():
            p, i = (r @ w.T - total[:, None]).exp() * -g[:, None], targets - at
            here = (i >= 0) & (i < len(w))
            p.scatter_add_(1, i.clamp(0, len(w) - 1).long()[:, None], (g * here)[:, None])
            out += p @ w
            at += len(w)
        return out, None, None


class BigModel:
    big = True
    moe = True
    ffn_group = 1
    every = None
    span = 1024                      # tokens of a text that go through a mixer at once

    def __init__(self, gf, device=None, log=print, budget: float | None = None):
        self.gf, self.arch = gf, gf.arch()
        self.device = torch.device(device) if device is not None else pick_device()
        self.log = log
        self.store = Store(gf, self.device, budget=budget, log=log)
        self.W: dict = {}            # tensor name -> Matrix | Experts | float tensor (strands swap LoRAWeight in here)
        self.means = None
        self.ffn_perm = None
        self.timing: deque = deque(maxlen=64)          # what each pass cost and took, for `memory.seconds`
        self._in_layer = self._mats = None
        self._last: list = []                          # what this pass needs after its last layer

    # ------------------------------------------------------------------ a family implements these
    def begin(self, ids, st) -> None:
        """Note on `st` what later layers need of the token ids."""

    def mix(self, l, x, st, ivs, hooks, off=False):
        """The first half of layer l for at most `span` tokens of one text, st.pos + st.at being the position of the
        first: (streams with the mixer's output in them [T, hc, D], what it wrote [T, D], component activity [T, n_mix]).
        With `off` only its caches and recurrent state move on; what is returned doesn't matter."""
        raise NotImplementedError

    def enter(self, l, x):
        """What the FFN reads of the streams [T, D], and whatever `leave` needs of them (a tensor or several)."""
        raise NotImplementedError

    def leave(self, x, back, out):
        """Put the FFN's output [T, D] back: (the new streams, what the FFN wrote on their mean [T, D])."""
        raise NotImplementedError

    def route(self, l, h, ivs=(), topi=None):
        """Router: dense per-expert weights [T, E] (0 where not picked), the picks [T, k] and their weights. `ivs`:
        interventions, or [(a, b, interventions)] for the rows of several texts. `topi`: picks made before."""
        raise NotImplementedError

    def gate_up(self, l):
        """The experts' input matrices: (gate, up), or one tensor holding both."""
        return self.w(l, "ffn_gate_exps.weight"), self.w(l, "ffn_up_exps.weight")

    def shared(self, l, h):
        """What the expert that always runs writes, or None."""
        raise NotImplementedError

    def dense_ffn(self, l, h, ivs):
        """An FFN without experts: (what it writes, its component activity, its neurons [T, FF])."""
        raise NotImplementedError

    def is_dense(self, l) -> bool:
        return not self.has(l, "ffn_gate_inp.weight")

    def limit(self, l) -> float:
        """Of the experts' activation, see `swiglu`."""
        return 0.0

    def picks(self, topi):
        """`groups` on the CPU, for more than one token: one expert at a time, in the order of the file."""
        e, order = topi.flatten().sort(stable=True)
        es, n = e.unique_consecutive(return_counts=True)
        return [([e], at[None], (at // topi.shape[1])[None]) for e, at in zip(es.tolist(), order.split(n.tolist()))]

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

    def neurons(self, l) -> int:
        """How many neurons the layer's ordinary FFN has (0: experts instead); a cluster is `neurons(l) // 24` in a row."""
        return self.FF if self.is_dense(l) else 0

    def block(self, l) -> int:
        """The number of layer l in the names of its weights."""
        return l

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
    def by_rows(ivs, n):
        return ivs if ivs and isinstance(ivs[0], tuple) else [(0, n, ivs)]

    def route_ivs(self, logits, ivs, ceil=1.0):
        """Freeze experts at the router: 'zero'/'mean' block one (another is picked), 'clamp' always picks it. `ivs` as
        for `route`."""
        rows = self.by_rows(ivs, len(logits))
        if not any(iv.kind == "ffn" for _, _, some in rows for iv in some):
            return logits
        return torch.cat([self._route_ivs(logits[a:b], some, ceil) for a, b, some in rows])

    @staticmethod
    def _route_ivs(logits, ivs, ceil):
        for iv in ivs:
            if iv.kind != "ffn":
                continue
            logits = logits.clone()
            if iv.mode in ("zero", "mean"):
                logits[:, iv.idx] = float("-inf")
            elif iv.mode == "clamp":
                logits[:, iv.idx] = logits.max(-1).values + ceil
        return logits

    def scale_ivs(self, topi, wts, ivs):
        """'scale' multiplies what an expert writes, which is the same as scaling its weight."""
        for a, b, some in self.by_rows(ivs, len(wts)):
            for iv in some:
                if iv.kind == "ffn" and iv.mode == "scale":
                    k = 1 + (iv.k - 1) * (topi[a:b] == iv.idx)
                    wts = torch.cat([wts[:a], wts[a:b] * k, wts[b:]])
        return wts

    def groups(self, topi):
        """Who goes to which expert. topi [T, k]: each token's picks. A list of (experts, at [n, m], rows [n, m]): for
        each of n experts where in the flattened picks, and in which token's row, its share is. Shares that are shorter
        than the longest of their group are filled up with at = T k and row 0. Waits for the device once and sends one
        tensor back (each of the two makes a GPU finish first); with a single token only the first."""
        T, K = topi.shape
        if T == 1:
            at = torch.arange(K, device=topi.device)[:, None]
            return [(topi[0].tolist(), at, torch.zeros_like(at))]
        gs = self.picks(topi.cpu())
        flat, at, out = torch.cat([t.reshape(-1) for g in gs for t in g[1:]]).to(topi.device), 0, []
        for es, a, _ in gs:
            n = a.numel()
            out.append((es, flat[at:at + n].view(a.shape), flat[at + n:at + 2 * n].view(a.shape)))
            at += 2 * n
        return out

    def expert(self, l, e, x):
        """What expert e of layer l writes for inputs x [n, D], before the router's weight."""
        g, u = self._halves([W.mm(int(e), x) for W in self.gate_up(l)])
        return self.w(l, "ffn_down_exps.weight").mm(int(e), swiglu(g, u, self.limit(l)))

    @staticmethod
    def _halves(ys):
        return ys if len(ys) == 2 else ys[0].chunk(2, -1)

    def run_experts(self, l, h, groups, wts, tape=None):
        """Sum over each token's picked experts [T, D]. groups: see `groups`; wts [T, k]."""
        if torch.is_grad_enabled() and (h.requires_grad or wts.requires_grad):
            return _Experts.apply(h, wts, self, l, groups, tape or Tape())
        return self.sum_experts(l, h, groups, wts)

    def sum_experts(self, l, h, groups, wts):
        wts, out = F.pad(wts.flatten(), (0, 1)), torch.zeros_like(h)                   # [-1]: the weight of filler rows
        ins, D, limit = self.gate_up(l), self.w(l, "ffn_down_exps.weight"), self.limit(l)
        for es, at, rows in groups:
            x = h[rows]                                                                # [experts, rows, D]
            g, u = self._halves([W.mm_many(es, x) for W in ins])
            y = D.mm_many(es, swiglu(g, u, limit)) * wts[at][..., None]
            if len(h) == 1:
                return y.sum(0)
            out.index_add_(0, rows.flatten(), y.flatten(0, 1))
        return out

    def back_experts(self, l, h, wts, groups, g):
        """Gradients at h and wts from the gradient g at `sum_experts`. An expert's gate and up matrices are used twice
        and expanded once; its down matrix is only needed for the way back."""
        ins, D, limit = self.gate_up(l), self.w(l, "ffn_down_exps.weight"), self.limit(l)
        w, dh, most = F.pad(wts.flatten(), (0, 1)), torch.zeros_like(h), max(1, BACK // (2 * D.shape[1] * D.shape[2]))
        dw = torch.zeros_like(w)
        for es, at, rows in groups:
            for i in range(0, len(es), most):
                some, a, r = es[i:i + most], at[i:i + most], rows[i:i + most]
                hold = self.store.hold([W.name for W in ins])
                x = h[r]
                a1, b1 = self._halves([W.mm_many(some, x) for W in ins])
                d = D.back_many(some, g[r])
                dw.index_add_(0, a.flatten(), (d * swiglu(a1, b1, limit)).sum(-1).flatten())
                ds = swiglu_back(a1, b1, d * w[a][..., None], limit)
                ds = ds if len(ins) == 2 else [torch.cat(ds, -1)]
                for W, d in zip(ins, ds):
                    dh.index_add_(0, r.flatten(), W.back_many(some, d).flatten(0, 1))
                del hold
        return dh, dw[:-1].view_as(wts)

    def moe_ffn(self, l, h, ivs=(), tape=None):
        """A mixture of experts for the rows of any number of texts (`ivs` as for `route`): (what it writes, the
        router's weights [T, E])."""
        topi, groups = tape.groups.get(l, (None, None)) if tape is not None else (None, None)
        dense, topi, wts = self.route(l, h, ivs, topi)
        if groups is None:
            groups = self.groups(topi)
            if tape is not None:
                tape.groups[l] = topi, groups
            self.coming(l, groups)
        out = self.run_experts(l, h, groups, self.scale_ivs(topi, wts, ivs), tape)
        both = [self.shared(l, part) for part in h.split(self.span)]
        return out if both[0] is None else out + torch.cat(both), dense

    def dense_comp(self, act):
        """[T, FF] activations of a dense FFN -> [T, n_ffn_groups] with its clusters in the first cells."""
        g = act.shape[1] // DENSE_GROUPS
        c = act.detach().abs()[:, : g * DENSE_GROUPS].view(act.shape[0], DENSE_GROUPS, g).mean(-1)
        return F.pad(c, (0, self.n_ffn_groups - DENSE_GROUPS))

    # ------------------------------------------------------------------ one layer
    def names(self, l) -> list[str]:
        """The names in `W` that belong to layer l."""
        if self._in_layer is None:
            by: dict = {}
            for n in self.W:
                if m := re.match(r"blk\.(\d+)\.", n):
                    by.setdefault(int(m[1]), []).append(n)
            self._in_layer = by
        return self._in_layer.get(l, [])

    def mats(self, l) -> list[str]:
        """Those that every token reads from the store: matrices, not experts and not the small tensors in memory."""
        if self._mats is None:
            self._mats = {i: [n for n in self.names(i) if "_exps." not in n and not isinstance(self.W[n], torch.Tensor)]
                          for i in range(self.L)}
        return self._mats.get(l, [])

    def head(self) -> list[str]:
        """The matrices between the last layer and the logits."""
        return [n for n, w in self.W.items() if n.startswith("output") and not isinstance(w, torch.Tensor)] + \
            (["token_embd.weight"] if "output.weight" not in self.W else [])

    def coming(self, l, groups=None, tape=None):
        """Tell the store what will be needed next, so that reading and computing overlap: what is left of layer l and
        all of the next one that is certain. On the way there those are its matrices, and in a pass over many tokens
        its experts, for nearly all of them will be picked; on the way back (with `tape`) the picks are known."""
        def experts(l, groups):
            if self.is_dense(l):
                return []
            names = [n for n in self.names(l) if "_exps." in n]
            es = [e for g in groups for e in g[0]] if groups is not None else range(self.n_exp) if self.store.scan else ()
            return [(n, e) for e in es for n in names]
        if tape is None:
            self.store.coming((experts(l, groups) + self.mats(l) if groups is not None else self.mats(l) + experts(l, None))
                              + [x for n in range(l + 1, min(l + 3, self.L)) for x in self.mats(n) + experts(n, None)]
                              + (self._last if l + 3 > self.L else []))
        else:
            self.store.coming([x for n in range(l, max(-1, l - 3), -1) if n in tape.groups or n == l
                               for x in self.mats(n) + experts(n, tape.groups.get(n, (0, ()))[1])])

    def again(self, fn, x, sts, l):
        """fn(x, states) under a checkpoint: autograd keeps x, and fn runs once more on the way back, from the states it
        started with. The states move on once."""
        was, sts = [st.only(l) for st in sts], list(sts)

        def run(x):
            now = [st.only(l) for st in was]
            out = fn(x, now)
            for st, new in zip(sts, now):                                         # (the second time there are none)
                st.take(new)
            sts.clear()                          # a state leads to the graph and the graph to `run`: that would never go
            return out
        return checkpoint(run, x, use_reentrant=False, preserve_rng_state=False)

    def learns(self, l, texts=()) -> bool:
        """Whether anything in layer l wants a gradient of its own."""
        def tensors(w):
            return [w] if isinstance(w, torch.Tensor) else [t for t in vars(w).values() if isinstance(t, torch.Tensor)]
        return any(t.requires_grad for n in self.names(l) for t in tensors(self.W[n])) or \
            any(iv.vec is not None and iv.vec.requires_grad for t in texts for iv in t.ivs)

    def step(self, l, x, st, ivs, hooks, bypass=False):
        """One layer for one text. Returns (x, mo, comp, fo, fcomp): the new streams, what the mixer and the FFN wrote on
        the streams' mean [T, D], and their component activities [T, n_mix] / [T, n_ffn_groups]. With `bypass` the layer
        writes nothing (the last four are None) but its caches and recurrent state still advance."""
        x, got = self.steps(l, x, [Text(0, len(x), st, ivs, hooks, bypass)])
        return x, *got[0]

    def layer(self, l, x, st, ivs, hooks, bypass=False):
        """`step` as one plain computation: with gradients, autograd keeps everything."""
        x, got = self.layers(l, x, [Text(0, len(x), st, ivs, hooks, bypass)])
        return x, *got[0]

    def steps(self, l, x, texts, own=False):
        """One layer for all `texts`, x [T, hc, D] being their rows one after the other: (the new x, (mo, comp, fo, fcomp)
        per text). `own`: x may be overwritten."""
        if not torch.is_grad_enabled() or not (x.requires_grad or self.learns(l, texts)):
            with torch.no_grad():
                return self.layers(l, x, texts, own)
        tape, seen, first = texts[0].st.tape or Tape(), [], True
        plain = [(t.a, t.b, t.ivs, list(t.hooks), t.off, t.note) for t in texts]

        def look(i, k):
            return lambda l, a: first and seen.append((i, k, a))

        def run(x, sts):
            nonlocal first
            if not first:                                                         # on the way back
                self.store.scan = self.wide(len(x))
                self.coming(l, tape=tape)
                tape.hold = None
                tape.hold = self.store.hold(self.mats(l))
            now = [Text(a, b, st, ivs, {k: look(i, k) for k in hooks}, off, note)
                   for i, ((a, b, ivs, hooks, off, note), st) in enumerate(zip(plain, sts))]
            out = self.layers(l, x, now, tape=tape)
            first = False
            return out
        out = self.again(run, x, [t.st for t in texts], l)
        for i, k, a in seen:                      # only now: both runs must do the same, and a hook may compute things
            texts[i].hooks[k](l, a)
        seen.clear()
        return out

    def layers(self, l, x, texts, own=False, tape=None):
        """`steps` without a checkpoint around it."""
        runs = [(t, a, min(a + self.span, t.b)) for t in texts for a in range(t.a, t.b, self.span)]
        many, grad = len(runs) > 1, torch.is_grad_enabled()
        own = own and many and not grad
        hold = self.store.hold(self.mats(l)) if many and (tape is None or tape.hold is None) else None
        if tape is None or tape.hold is None:                                     # (else this is the way back)
            self.coming(l)
        mos, ys, hs, backs, notes = [], [], [], [], {}
        for t, a, b in runs:
            t.st.at = a - t.a
            whole, looks = a == t.a and b == t.b, t.hooks
            if not whole:
                parts = notes.setdefault(id(t), {})
                looks = {k: lambda l, o, k=k, parts=parts: parts.setdefault(k, []).append(o) for k in t.hooks}

            def half(x, sts, ivs=t.ivs, looks=looks, off=t.off, note=t.note):
                y, mo, comp = self.mix(l, x, sts[0], ivs, looks, off)
                return (None,) * 5 if off else (y, mo if note else None, comp if note else None, *self.enter(l, y))
            y, mo, comp, h, back = self.again(half, x[a:b], [t.st], l) if grad and many else half(x[a:b], [t.st])
            if not whole and b == t.b:
                parts = notes.pop(id(t))
                for k in [k for k in ("attn", "mixer") if k in parts]:
                    t.hooks[k](l, self._join(k, parts.pop(k)))
            t.st.at = 0
            mos.append((mo, comp))
            if own and not t.off:
                x[a:b] = y
                y = None
            ys.append(y)
            hs.append(h)
            backs.append(back)
        on = [h for h in hs if h is not None]
        if not on:
            return x, [(None,) * 4 for _ in texts]
        h, rows, at = on[0] if len(on) == 1 else torch.cat(on), {}, 0
        del hs, on
        for t in texts:
            if not t.off:
                rows[id(t)] = at, at + t.b - t.a, t.ivs
                at += t.b - t.a
                if "ffn_in" in t.hooks:
                    t.hooks["ffn_in"](l, h[slice(*rows[id(t)][:2])])
        out, fcomp, act = self.ffn(l, h, list(rows.values()), any("ffn" in t.hooks for t in texts), tape)
        del h
        for t in texts:
            if "ffn" in t.hooks and not t.off:
                t.hooks["ffn"](l, act[slice(*rows[id(t)][:2])])
        del act
        new, fos = [], []
        for i, (t, a, b) in enumerate(runs):
            if t.off:
                fos.append(None)
                new.append(None if own else x[a:b])
                continue
            r = rows[id(t)][0] - t.a
            y, fo = self.leave(x[a:b] if own else ys[i], backs[i], out[a + r:b + r])
            ys[i] = None
            fos.append(fo if t.note else None)
            if own:
                x[a:b] = y
            else:
                new.append(y)
        if not own:
            x = new[0] if len(new) == 1 else torch.cat(new)
        got = []
        for t in texts:
            mine = [i for i, r in enumerate(runs) if r[0] is t]
            if t.off or not t.note:
                got.append((None,) * 4)
                continue
            mo, comp, fo = ([mos[i][0] for i in mine], [mos[i][1] for i in mine], [fos[i] for i in mine])
            got.append((*(v[0] if len(v) == 1 else torch.cat(v) for v in (mo, comp, fo)), fcomp[slice(*rows[id(t)][:2])]))
        del hold
        return x, got

    @staticmethod
    def _join(kind, parts):
        """What a hook gets of a text that went through a mixer in several runs. The attention [H, T, S] of an earlier run
        covers fewer tokens of the past."""
        if kind != "attn":
            return torch.cat(parts)
        S = parts[-1].shape[-1]
        return torch.cat([F.pad(p, (0, S - p.shape[-1])) for p in parts], 1)

    def ffn(self, l, h, rows, want_act=False, tape=None):
        """The FFN of layer l for the rows of all texts, rows = [(a, b, interventions)]: (what it writes [T, D], component
        activity [T, n_ffn_groups], what the 'ffn' hook gets)."""
        if not self.is_dense(l):
            out, dense = self.moe_ffn(l, h, rows, tape)
            return out, F.pad(dense, (0, self.n_ffn_groups - self.n_exp)), dense
        cuts, got = [(i, min(i + self.span, b), ivs) for a, b, ivs in rows for i in range(a, b, self.span)], []

        for a, b, ivs in cuts:
            def fn(h, ivs=ivs):
                out, comp, act = self.dense_ffn(l, h, ivs)
                return out, comp, act if want_act else None
            got.append(checkpoint(fn, h[a:b], use_reentrant=False, preserve_rng_state=False)
                       if len(cuts) > 1 and torch.is_grad_enabled() else fn(h[a:b]))
        if len(got) == 1:
            return got[0]
        out, comp, act = zip(*got)
        return torch.cat(out), torch.cat(comp), torch.cat(act) if want_act else None

    # ------------------------------------------------------------------ forward
    def start(self, ids, st) -> torch.Tensor:
        """Token ids -> streams [T, hc, D]; what later layers need of the ids is noted on `st`."""
        self.begin(ids, st)
        return self.embed(ids)[:, None].expand(-1, self.hc, -1)

    def wide(self, tokens) -> bool:
        """Whether this many tokens will want nearly every expert."""
        return tokens * getattr(self, "top_k", 0) >= 4 * getattr(self, "n_exp", 1)

    @torch.no_grad()
    def forward(self, ids, st, rec: Recorder | None = None, ivs=None, logits_for="last", hooks=None):
        """Run the tokens `ids` after what `st` remembers: (logits, the streams' mean after the last layer [T, D]).
        `logits_for`: "last" [V], "all" [T, V], "none" (None), or a list of positions in `ids` [n, V].

        `hooks`: "attn" (l, attention [H, T, S]), "mixer" (l, what the heads hand to the output matrix [T, ...]), "ffn_in"
        (l, what the FFN reads [T, D]), "ffn" (l, its experts' weights or its neurons), "streams" (l, the streams after
        layer l; -1: before the first).

        A long prompt goes through the layers in pieces (`PASS`), unless hooks look on: a hook sees each layer once,
        with all tokens. If anything goes wrong, a hook that raises included, `st` and `rec` are left as they were."""
        return self._run([ids], [st], [rec], [ivs], [logits_for], [hooks])[0]

    @torch.no_grad()
    def forward_many(self, batch, states=None, recs=None, ivs=None, logits_for="last", hooks=None):
        """`forward` for several texts at once, the layers and their experts being read and expanded once for all: a list
        of (logits, resid), one per text. `states`, `recs` and `hooks` are lists with one entry per text (or None).
        `ivs`: interventions for every text, or a list with one list (or None) per text. `logits_for`: as in `forward`, or
        a list with one entry per text, each "last", "all", "none" or a list of positions.

        Batches larger than there is room for are cut into several passes, except with gradients or hooks: then all texts
        go through together, and `batch_tokens` says how many tokens that may be. Without `states` what a text leaves
        behind is thrown away layer by layer (4 MB per layer and text for GLM)."""
        n = len(batch)
        own = isinstance(ivs, (list, tuple)) and any(v is None or isinstance(v, (list, tuple)) for v in ivs)
        want = list(logits_for) if isinstance(logits_for, (list, tuple)) else [logits_for] * n
        return self._run(batch, states, recs or [None] * n, list(ivs) if own else [ivs] * n, want, hooks or [None] * n)

    @torch.no_grad()
    def logprobs_many(self, batch, starts=None, states=None, ivs=None, hooks=None):
        """How likely the model finds each text's own tokens: for text i the log-probabilities of its tokens from
        starts[i] on (at least 1; None: all but the first) [T - start]. What `forward_many`'s logits would give, without
        ever making them: one row of logits is 1 MB. Differentiable like `forward_many`."""
        starts = [max(1, s) for s in starts] if starts is not None else [1] * len(batch)
        own = isinstance(ivs, (list, tuple)) and any(v is None or isinstance(v, (list, tuple)) for v in ivs)
        n, targets = len(batch), [list(ids[s:]) for ids, s in zip(batch, starts)]
        got = self._run(batch, states, [None] * n, list(ivs) if own else [ivs] * n,
                        [range(s - 1, len(ids) - 1) for ids, s in zip(batch, starts)], hooks or [None] * n, targets)
        return [lp for lp, _ in got]

    def _run(self, batch, *how):
        """`_run_once`, which leaves everything as it was when it fails. When it ran out of memory it is tried again, with
        less at a time and less of the model kept there. Not with gradients (a training makes its own room: strands.Room),
        and not under a hook that adds up what it sees."""
        from ..strands import _empty, _settle, out_of_memory
        left = 0 if any(set(h or ()) - {"streams"} for h in how[4]) else 3
        while True:
            try:
                got = self._run_once(batch, *how)
                if not torch.is_grad_enabled():
                    _settle(self)
                return got
            except Exception as e:
                if torch.is_grad_enabled() or not out_of_memory(e):
                    raise
                said = str(e) or "out of memory"
            _empty(self)                                                # (here, where the failed pass's own frames are gone)
            if not left:
                raise RuntimeError("There isn't enough free memory on this computer for this, though Periscope keeps only "
                                   f"{self.store.budget / 1e9:.1f} GB of the model there. Close other programs, or ask something "
                                   f"shorter. (What the computer said: {said[:200]})")
            left = left - 1 if self.store.budget > memory.FLOOR else 0  # (once more: another program may have had it just then)
            known = self.__dict__.setdefault("ran_out", {})
            known["budget"] = self.store.budget = min(self.store.budget, max(memory.FLOOR, self.store.budget / 2))
            known[False] = max(self.span, min(known.get(False, float("inf")), sum(map(len, batch))) / 2)

    def _run_once(self, batch, states, recs, ivs, want, hooks, targets=None):
        batch = [[int(i) for i in ids] for ids in batch]
        if not batch:
            return []
        if not all(batch):
            raise ValueError("There are no tokens to run.")
        for what, v in (("states", states), ("recorders", recs), ("interventions", ivs), ("logits_for", want), ("hooks", hooks)):
            if v is not None and len(v) != len(batch):
                raise ValueError(f"{len(batch)} texts came with {len(v)} {what}.")
        grad = torch.is_grad_enabled()
        sts = [st.trial() for st in states] if states is not None else [self.new_state() for _ in batch]
        marks = [(r, {k: len(v) for k, v in vars(r).items() if isinstance(v, list)}) for r in recs if r is not None]
        asked = [None if w == "none" else [len(ids) - 1] if w == "last" else range(len(ids)) if w == "all" else
                 [p + len(ids) if p < 0 else p for p in w] for ids, w in zip(batch, want)]
        for ids, w in zip(batch, asked):
            if w and not 0 <= min(w) <= max(w) < len(ids):
                raise IndexError(f"Logits were asked for position {min(w) if min(w) < 0 else max(w)} of a text of {len(ids)} tokens.")
        got = [([], [], []) for _ in batch]                                       # logits, for which of `asked`, streams' mean
        limit = float("inf") if grad or any(hooks) else \
            int(max(self.span, min(PASS // (4 * self.hc * self.D), self.batch_tokens(),
                                   self.__dict__.get("ran_out", {}).get(False, float("inf")))))
        try:
            for job in self._cut([len(ids) for ids in batch], limit):
                texts, at = [], 0
                for i, a, b in job:
                    t = Text(at, at + b - a, sts[i], hooks=hooks[i], note=recs[i] is not None)
                    t.ids, t.rec, t.all_hooks, at = batch[i][a:b], recs[i], hooks[i] or {}, t.b
                    t.whole = states is None and b - a == len(batch[i])
                    for iv in ivs[i] or []:
                        t.by_layer.setdefault(iv.layer, []).append(iv)
                    texts.append(t)
                self._last = self.head() if any(w and any(i == j and a <= p < b for j, a, b in job for p in w)
                                                for i, w in enumerate(asked)) else []
                x = self._pass(texts, grad)
                sel, tgt, n = [], [], []
                for (i, a, b), t in zip(job, texts):
                    mine = [(j, p) for j, p in enumerate(asked[i]) if a <= p < b] if asked[i] is not None else []
                    got[i][1].append([j for j, _ in mine])
                    got[i][2].append(self.mean(x[t.a:t.b]))
                    sel += [t.a + p - a for _, p in mine]
                    tgt += [targets[i][j] for j, _ in mine] if targets is not None else []
                    n.append(len(mine))
                if sel:
                    for (i, _, _), y in zip(job, self._logits(x, sel, tgt if targets is not None else None).split(n)):
                        got[i][0].append(y)
        except BaseException:
            for r, n in marks:                    # the states are copies; the recorders forget what this call added
                r._cur = None
                for k, v in list(vars(r).items()):
                    if isinstance(v, list):
                        del v[n.get(k, 0):]
            raise
        for st, new in zip(states or (), sts):
            st.__dict__.update(new.__dict__)
        out = []
        for w, a, (lgs, js, means) in zip(want, asked, got):
            lg = None
            if a is not None:
                js = [j for some in js for j in some]
                lg = torch.cat(lgs) if len(lgs) > 1 else lgs[0] if lgs else \
                    torch.zeros(0, *([self.vocab] if targets is None else []), device=self.device)
                if js != sorted(js):
                    lg = lg[torch.tensor(sorted(range(len(js)), key=js.__getitem__), device=lg.device)]
                lg = lg[0] if isinstance(w, str) and w == "last" else lg
            out.append((lg, means[0] if len(means) == 1 else torch.cat(means)))
        return out

    @staticmethod
    def _cut(sizes, limit):
        """Texts -> passes of at most `limit` tokens, each a list of (text, from, to). Only a text that is longer than
        that itself is cut."""
        jobs, job, room = [], [], limit
        for i, n in enumerate(sizes):
            a = 0
            if job and n > room and n <= limit:
                jobs, job, room = jobs + [job], [], limit
            while a < n:
                if not room:
                    jobs, job, room = jobs + [job], [], limit
                b = min(n, a + room)
                job.append((i, a, b))
                a, room = b, room - (b - a)
        return jobs + [job]

    def _logits(self, x, sel, targets):
        """Logits (or the log-probabilities of `targets`) of the rows `sel` of the streams x."""
        lo, hi = sel[0], sel[-1] + 1
        x = x[lo:hi] if sel == list(range(lo, hi)) else x[torch.tensor(sel, device=x.device)]
        r = self.read(x)
        if targets is None:
            return self.unembed_read(r)
        targets = torch.tensor(targets, dtype=torch.int32, device=r.device)
        if isinstance(self.out_w, Matrix):
            return _LogProb.apply(r, targets, self.out_w)

        def some(r, t):                           # a strand on the output matrix: a few rows at a time, all logits of each
            return self.unembed_read(r).log_softmax(-1).gather(1, t.long()[:, None])[:, 0]
        return torch.cat([checkpoint(some, a, b, use_reentrant=False, preserve_rng_state=False)
                          for a, b in zip(r.split(256), targets.split(256))])

    def read(self, x):
        """`readout` for any number of tokens."""
        if len(x) <= self.span:
            return self.readout(x)
        return torch.cat([checkpoint(self.readout, p, use_reentrant=False, preserve_rng_state=False) for p in x.split(self.span)])

    def _pass(self, texts, grad):
        """The tokens of `texts` through all layers: the streams that come out."""
        T, t0, was = texts[-1].b, time.monotonic(), self.store.stats()
        tape = Tape() if grad else None
        keep = self.L - next((l for l in range(self.L) if self.learns(l)), self.L) if grad else 0
        need = self.pass_bytes(T, keep) - memory.PASS
        loan = self.store.lend(need) if need > 0 else None
        if tape is not None:
            tape.loan = loan
        self.store.scan = self.wide(T)
        try:
            one = len(texts) == 1 and T <= self.span
            if tape is None:
                self.coming(0)
            for t in texts:
                t.st.tape = tape
                self.begin(t.ids, t.st)
            x = self.embed([i for t in texts for i in t.ids])[:, None].expand(-1, self.hc, -1)
            if not one:
                x = x.contiguous()                                                # of our own, to write to
            for t in texts:
                if t.rec is not None:
                    t.cur = {k: [] for k in ("mix", "ffn", "mixn", "ffnn", "resid", "read")}
                    self._note(t, x)
            x = self._show(-1, x, texts, one)
            for l in range(self.L):
                for t in texts:
                    lv = t.by_layer.get(l, [])
                    t.off = any(iv.kind == "layer" for iv in lv)
                    t.ivs, t.hooks = ([], {}) if t.off else (lv, t.all_hooks)
                if one:
                    t = texts[0]
                    x, *got = self.step(l, x, t.st, t.ivs, t.hooks, bypass=t.off)
                    got = [got]
                else:
                    x, got = self.steps(l, x, texts, own=True)
                push = [[iv.k * iv.vec.to(x.device) for iv in t.ivs if iv.kind == "steer" and iv.vec is not None] for t in texts]
                if any(push):
                    x = torch.cat([sum(p, x[t.a:t.b]) for t, p in zip(texts, push)])
                x = self._show(l, x, texts, one)
                for t, g in zip(texts, got):
                    if t.rec is not None:
                        self._note(t, x, g)
                    if t.whole:
                        t.st.forget(l)
            for t in texts:
                t.st.pos += len(t.ids)
                t.st.done()
                if t.rec is not None:
                    self._write(t)
        finally:
            self.store.scan = False
            if tape is None and loan is not None:
                loan.back()
        now = self.store.stats()
        if T == 1 and [t["tokens"] for t in list(self.timing)[-3:]] == [1, 1, 1]:
            del self.timing[-3]                        # the words of an answer don't push out what longer passes took
        self.timing.append({"tokens": T, "texts": len(texts), "layers": keep, "seconds": time.monotonic() - t0,
                            "products": self.pass_cost(T)["products"],
                            **{k: now[k] - was[k] for k in ("bytes_read", "weights_expanded", "read_seconds")}})
        return x

    @staticmethod
    def _show(l, x, texts, one):
        """Call the hooks that want a text's streams after layer l (-1: before the first). With gradients what they get
        lies on the way back, so that a hook put on it runs then."""
        looks = [t.all_hooks.get("streams") for t in texts]
        if not any(looks):
            return x
        parts = [x] if one else [x[t.a:t.b] for t in texts]
        for see, part in zip(looks, parts):
            if see:
                see(l, part if one or x.requires_grad else part.clone())          # (x itself is written over)
        return torch.cat(parts) if x.requires_grad and not one else x

    def _note(self, t, x, got=None):
        """Add a layer to what is recorded of a text (None: the embeddings). In a long pass it leaves the GPU at once."""
        def put(k, v):
            t.cur[k].append(v.to(torch.float16).cpu() if k in ("resid", "read") and t.b - t.a > 256 else v)
        x, n = x[t.a:t.b], t.b - t.a
        if got is not None:
            mo, comp, fo, fcomp = got
            z = torch.zeros(n, device=x.device) if mo is None else None
            put("mix", torch.zeros(n, self.n_mix, device=x.device) if mo is None else comp)
            put("ffn", torch.zeros(n, self.n_ffn_groups, device=x.device) if mo is None else fcomp)
            put("mixn", z if mo is None else mo.norm(dim=-1))
            put("ffnn", z if mo is None else fo.norm(dim=-1))
        if t.rec.keep_resid:
            put("resid", self.mean(x))
            put("read", self.read(x))

    @staticmethod
    def _write(t):
        rec, read = t.rec, t.cur.pop("read")
        rec.begin(t.b - t.a)
        rec._cur.update(t.cur)
        rec.end()
        if rec.keep_resid:
            rec.__dict__.setdefault("read", []).append(torch.stack(read).to(torch.float16).cpu())
        t.cur = {}

    # ------------------------------------------------------------------ what a pass costs
    def pass_bytes(self, tokens: int, layers: int = 0) -> float:
        """Memory a pass over `tokens` tokens takes besides the store's budget: the streams and what the FFN reads and
        writes; with gradients also what is kept for the way back through `layers` layers."""
        return memory.pass_bytes(self.D, self.hc, tokens, layers)

    def batch_tokens(self, layers: int = 0) -> int:
        """The most tokens `forward_many` should get in one call on this computer; with `layers`, in a call with gradients
        in which that many layers lie after the first one that learns (all: `L`)."""
        return memory.batch_tokens(self.D, self.hc, self.store.budget, layers)

    def pass_cost(self, tokens: int, texts: int = 1, layers: int = 0, together: bool = True) -> dict:
        """What a pass over `tokens` tokens of `texts` texts comes to: `memory.pass_cost`. layers: as in `pass_bytes`."""
        s, room = self.store.sizes, self.store.budget - memory.ahead(self.store.budget)
        return memory.pass_cost(s, tokens, texts, (getattr(self, "n_exp", 0), getattr(self, "top_k", 0)), layers / self.L,
                                room, together)

    def seconds(self, tokens: int, texts: int = 1, layers: int = 0, passes: int = 1, drive=None) -> tuple[float, float] | None:
        """(low, high) seconds for `passes` passes like that, from how long the latest passes on this computer took; None
        before the first."""
        did = [({"weights": t["weights_expanded"], "bytes": t["bytes_read"], "products": t["products"], "runs": t["texts"]},
                t["seconds"]) for t in self.timing]
        got = memory.seconds(did[-3:] + sorted(did[:-3], key=lambda s: -s[1])[:3], self.pass_cost(tokens, texts, layers), drive,
                             slowest=memory.SLOWEST_GPU if self.device.type == "mps" else memory.SLOWEST)
        return got and (passes * got[0], passes * got[1])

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
        return self.logprobs_many([ids], ivs=[ivs])[0].cpu()
