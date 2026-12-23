"""Any model llama.cpp opens, with the face every Periscope screen, trace, freeze, edit and strand knows.

`GraphModel` means by each method and each number what the hand-written models (`Qwen35`, `Transformer` and the families in
periscope/big) mean by it, so nothing that works with a model asks which architecture it is. model.py says what llama.cpp
would compute and which part of the model each number belongs to; this file goes through that layer by layer for any number
of texts, steps in where a part is frozen, scaled or steered, notes what the screens show, and goes back for training.

Where a model lacks something the answer is 0 or None, and `why(l)` says it in a sentence. Conventions beyond those in
big/common.py:

- Layers are counted as they run. A model that goes through its layers several times has as many layers here as it runs;
  `block(l)` is the number in the file, and `w(l, name)`, `has(l, name)` and `names(l)` go by it.
- The streams `x` after layer l are what the logit lens reads: for nearly all models the state that layer leaves. A model
  whose layers choose among the results of all earlier ones has no such state; there it is what the next layer read.
- A mixer works with heads, or with channels: many numbers side by side with no heads. Neighbouring channels then make one
  component, and `mixer_units(l)` says which it is. All layers have `n_mix` components; one with fewer has nothing in the
  rest (`comp_heads(l)` is empty there), one with more has several heads in each. A layer that reads the text in two ways
  has the heads of both, one after the other, filled up with zeros to the same width.
- A feed-forward part is shown as its experts where it has any (a shared one always works and isn't among them), else as 24
  clusters of neighbouring neurons.
- `state.rewind(n)` cuts a text back where the model's memory allows it."""
from __future__ import annotations

import re
import time
from collections import deque
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from ..big import memory
from ..big.common import DENSE_GROUPS, BigModel, _LogProb
from ..big.store import HOLD, Matrix
from ..qwen35 import pick_device
from . import ops
from .anatomy import looks, shares
from .llama import LlamaError
from .model import PIECE, ROOM, Model
from .run import VIEWS, Live, Program, Step, run, run_many

LONGEST = 32768            # tokens of a text, at most: llama.cpp is told once, when the model is opened
ROWS = 64                  # rows that go through the end of the model at once
PROBE = 7                  # words of the text the layers are described from: a number no model has streams or heads of
GROUPS = 32                # components of a mixer without heads
TEXT = 384                 # words of an ordinary text to learn from (strands.py cuts them to that)

LAYER_TYPES = {
    "attn": ("A", "Full attention", "Looks directly at any earlier word it finds useful."),
    "moe": ("A", "Attention + mixture of experts", "Looks directly at any earlier word, then sends each word to a few of many "
            "small expert networks."),
    "global": ("G", "Global attention", "Looks directly at any earlier word it finds useful, however far back."),
    "local": ("S", "Sliding-window attention", "Looks back at the most recent words only."),
    "mla": ("M", "Multi-head latent attention (MLA)", "Looks at the earlier words themselves, through a compressed copy of them."),
    "deltanet": ("Δ", "Gated DeltaNet", "Keeps a compressed running memory of the text instead of reading it again."),
    "kda": ("K", "Kimi Delta Attention (KDA)", "Keeps a small running memory for each of its heads instead of reading the text again."),
    "linear": ("L", "Linear attention", "Keeps a running memory of the text instead of reading it again."),
    "ssm": ("SSM", "State space (Mamba)", "Keeps a running summary of the text and updates it with every word."),
    "rwkv": ("R", "RWKV time mixing", "Keeps a running summary of the text that fades with time."),
    "conv": ("C", "Short convolution", "Blends each word with the few words just before it."),
    "none": ("–", "No mixer", "Works on each word by itself, without looking at the others."),
}

# llama.cpp runs these as if they wrote text, but the numbers they end in aren't words, or they need sound to begin with.
SOUNDS = {**dict.fromkeys(("qwen3tts", "pockettts", "zonos3"), "speaks: what it writes are pieces of sound, not words"),
          "moshi": "listens to speech and has nothing to say to a text"}


# ---------------------------------------------------------------------- how streams lie in a tensor
class _Streams:
    """Where the words, the streams and the width are in a state: "plain", or the axes in torch's order, as "TSD"."""

    def __init__(self, ne, words, width):
        n = ne[0] * ne[1] * ne[2] * ne[3]
        self.hc, self.width = n // (words * width), width
        dims = [d for d in ne if d != 1]
        self.way = "plain" if self.hc == 1 and dims in ([width, words], [width]) else \
            {(width, self.hc, words): "TSD", (width * self.hc, words): "TSD", (width, words, self.hc): "STD",
             (self.hc, width, words): "TDS"}.get(tuple(dims))
        if self.way is None or n != self.hc * words * width:
            raise LlamaError("Periscope can't tell the words of this model apart inside its layers.")

    def rows(self, x):
        """As [T, hc, D]."""
        if self.way == "STD":
            return x.reshape(self.hc, -1, self.width).transpose(0, 1)
        if self.way == "TDS":
            return x.reshape(-1, self.width, self.hc).transpose(1, 2)
        return x.reshape(-1, self.hc, self.width)

    def back(self, y, shape):
        return (y.transpose(0, 1) if self.way == "STD" else y.transpose(1, 2) if self.way == "TDS" else y).reshape(shape)


# ---------------------------------------------------------------------- a text's memory
class State:
    """What a text leaves behind for the tokens after it. Copies share their tensors until one of them goes on."""

    def __init__(self, model):
        self.model, self.ids, self.mem = model, [], {}
        self.own = set()                 # of the memory: what no copy shares, so that new tokens can be written into it
        self.fresh = set()               # of a pass: what it has its own copy of
        self.at, self.tape = 0, None

    @property
    def pos(self) -> int:
        return len(self.ids)

    def __len__(self):
        return len(self.ids)

    def __bool__(self):
        return True                      # (`state or new_state()`: one without words is a state too)

    def trial(self):
        """What a pass works on. Where a memory only grows it may write behind the tokens that count: nobody looks there."""
        st = State(self.model)
        st.ids, st.mem, st.own = list(self.ids), dict(self.mem), set(self.own)
        return st

    def clone(self):
        st = self.trial()
        self.own, st.own = set(), set()
        return st

    def rewind(self, n: int) -> int:
        """Forgets all but the first n tokens, where the model's memory allows it, else everything. Returns how many are
        left: go on from there."""
        n = max(0, min(int(n), len(self.ids)))
        if n < len(self.ids) and not (n and self.model.model._back(self, n)):
            self.ids, self.mem, self.own = [], {}, set()
        del self.ids[n:]
        return len(self.ids)

    def ready(self, keys, grows):
        """Before operations write to these memories: a copy of what is shared, or is written over."""
        for k in keys:
            x = self.mem.get(k)
            if x is not None and k not in self.fresh and not (k in self.own and k in grows):
                self.mem[k] = x.clone()
            self.own.add(k)
            self.fresh.add(k)


# ---------------------------------------------------------------------- pieces cut out of a program
class _Part:
    """Some operations of a recorded step on their own: from the values `given` to the value `wanted`. What else is in the
    recording (the memories, the other layers) is not computed."""

    def __init__(self, plan, blob, given, wanted, device):
        p, T = plan.program, []
        self.given = [p.root[i] for i in given]
        for t in p.tensors:
            if t["i"] in self.given:
                t = {"i": t["i"], "op": "NONE", "name": t["name"], "type": t["type"], "ne": t["ne"], "nb": t["nb"], "src": [],
                     "p": [], "use": "input", "at": 0, "size": 0}
            elif t["op"] not in VIEWS and p.is_state(p.root[t["i"]]):
                t = {**t, "op": "NONE", "src": []}
            T.append(t)
        self.wanted, self.blob = wanted, blob
        self.program = Program({**{k: v for k, v in p.graph.items() if k != "id"}, "tensors": T, "logits": wanted}, trim=False)
        self.shapes = [p.memory(r)[0] for r in self.given]
        self.device = device

    def __call__(self, W, *values, grad=False):
        live = Live()
        live.step = step = Step(self.program, W, self.blob, {}, self.device)
        for r, shape, x in zip(self.given, self.shapes, values):
            step.sent[r] = x.expand(shape) if x.dim() == 0 else x.reshape(shape)
        return run(self.program, W, self.blob, {}, self.device, live=live, grad=grad)[self.wanted]


class _End:
    """The end of the model for some rows of streams at a time: from the last layer's state to what the output matrix reads,
    and from there to the logits."""

    def __init__(self, model, rows):
        read = model.model._start(None, [0] * rows, "all", [])
        p, a = read.program, read.parts
        self.rows, self.program, self.blob, self.device = rows, p, read.step.blob, model.device
        self.top = p.root[a.lens_at]
        self.start = min(p.at[i] for i in a.readout if i in p.at)
        self.product = [i for i in a.readout if i in p.at and p.tensors[i]["op"] == "MUL_MAT"][-1]
        self.reads = p.tensors[self.product]["src"][1]
        self.weight = p.tensors[p.root[p.tensors[self.product]["src"][0]]]["name"]
        self.step = None
        self.after = self._after(p, a)

    def _after(self, p, a):
        """What happens to the logits after the product, as a function of (some of them, the number of the first), or None when
        it isn't the same for each on its own."""
        T, fns, x = p.tensors, [], self.product
        for i in p.order[p.at[self.product] + 1:]:
            t = T[i]
            if p.root[t["src"][0]] != x or p.view(t["src"][0])[1] not in ("same", "reshape") or t["ne"][0] != T[self.product]["ne"][0]:
                return None
            if t["op"] in ("SCALE", "TANH", "SIGMOID", "CONT", "DUP"):
                f = ops.build(p.node(i))
                fns.append(lambda y, at, W, f=f: f(y))
            elif t["op"] == "ADD" and p.use[t["src"][1]] == "weight" and T[t["src"][1]]["ne"][:2] == [t["ne"][0], 1]:
                fns.append(lambda y, at, W, n=T[t["src"][1]]["name"]: y + W(n).reshape(-1)[at:at + y.shape[-1]].to(y.dtype))
            else:
                return None
            x = i
        if p.root[p.logits] != x or p.view(p.logits)[1] not in ("same", "reshape"):
            return None

        def after(y, at, W):
            for f in fns:
                y = f(y, at, W)
            return y
        after.plain = not fns
        return after

    def _go(self, W, start, stop, root, x, wanted):
        """x [n, ...] in, a row each; at most `rows` of them."""
        live = Live()
        live.step = self.step = self.step or Step(self.program, W, self.blob, {}, self.device)
        live[root] = x
        out = run(self.program, W, self.blob, {}, self.device, start, stop, live, grad=torch.is_grad_enabled())
        self.step.new, self.step.picked = {}, None
        how = self.program.view(wanted)[0]
        y = out[self.program.root[wanted]] if wanted not in out else out[wanted]
        return (y if how is None or wanted in out else how(y)).reshape(self.rows, -1)

    def fill(self, x):
        return x if len(x) == self.rows else torch.cat((x, x[-1:].expand(self.rows - len(x), *x.shape[1:])))

    def readout(self, W, x, streams):
        y = streams.back(self.fill(x), self.program.memory(self.top)[0])
        return self._go(W, self.start, self.program.at[self.product], self.top, y, self.reads)[:len(x)]

    def logits(self, W, r):
        root = self.program.root[self.reads]
        y = self.fill(r).reshape(self.program.memory(root)[0])
        return self._go(W, self.program.at[self.product], None, root, y, self.program.logits)[:len(r)]


class _LogProbs(torch.autograd.Function):
    """big/common.py's `_LogProb` for models that do something to each logit after the product (scale it, cap it)."""

    @staticmethod
    def forward(ctx, r, targets, W, after, weights):
        sums, got, at = [], 0, 0
        for w in W.blocks():
            y, i = after(r @ w.T, at, weights), targets - at
            here = (i >= 0) & (i < len(w))
            got = got + y.gather(1, i.clamp(0, len(w) - 1).long()[:, None])[:, 0] * here
            sums.append(y.logsumexp(-1))
            at += len(w)
        total = torch.stack(sums, 1).logsumexp(1)
        ctx.save_for_backward(r, targets, total)
        ctx.how = W, after, weights
        return got - total

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        r, targets, total = ctx.saved_tensors
        W, after, weights = ctx.how
        at, out = 0, torch.zeros_like(r)
        for w in W.blocks():
            with torch.enable_grad():
                raw = (r @ w.T).detach().requires_grad_()
                y = after(raw, at, weights)
            p, i = (y.detach() - total[:, None]).exp() * -g[:, None], targets - at
            here = (i >= 0) & (i < len(w))
            p.scatter_add_(1, i.clamp(0, len(w) - 1).long()[:, None], (g * here)[:, None])
            out += torch.autograd.grad(y, raw, p)[0] @ w
            at += len(w)
        return out, None, None, None, None


# ---------------------------------------------------------------------- one text on its way
class _Look:
    """Some words of one text in a pass: what is computed for them, where to step in, what to note."""

    def __init__(self, text, a, b, program, parts, blob):
        self.text, self.a, self.b = text, a, b                       # its words, counted from the first of this pass
        self.program, self.parts, self.blob = program, parts, blob
        self.live, self.got = None, {}                               # got: layer -> {what: values}


class GraphModel(BigModel):
    """An open model of any architecture. gf: the opened GGUF (gguf_io's GGUFFile or GGUFSet), closed by who opened it.
    n_ctx: the longest text it will be given (None: what it was made for, at most 32,768 tokens). Raises LlamaError, in plain
    words, for a model that can't be opened or doesn't write text word by word."""
    ffn_perm = means = None

    def __init__(self, gf, device=None, log=print, budget: float | None = None, n_ctx: int | None = None):
        self.gf, self.arch, self.log = gf, gf.arch(), log
        self.device = torch.device(device) if device is not None else pick_device()
        if self.arch in SOUNDS:
            raise LlamaError(f"This model ({self.arch}) {SOUNDS[self.arch]}. Periscope works with models that read and write text.")
        if gf.meta.get(f"{self.arch}.pooling_type") in (1, 2, 3, 4):                               # (mean, first, last, judge)
            raise LlamaError(f"This model ({self.arch}) was made to turn a text into numbers, to compare or to judge it, and doesn't "
                             "write text. Periscope works with models that write.")
        made_for = gf.meta.get(f"{self.arch}.context_length")
        made_for = max(made_for) if isinstance(made_for, (list, tuple)) else made_for
        n_ctx = int(n_ctx or min(int(made_for or LONGEST), LONGEST))
        self.model = m = Model(list(getattr(gf, "paths", None) or [gf.path]), self.device, n_ctx, budget, log, gguf=gf)
        try:
            self.store, self.W, self.n_ctx, self.info = m.store, m.W, m.n_ctx, m.info
            self.timing: deque = deque(maxlen=64)
            if not m.info["causal"]:
                raise LlamaError(f"This model ({self.arch}) fills in a whole text at once instead of writing one word after the other. "
                                 "Periscope works with models that write word by word.")
            self._cut_out, self._named = {}, None                    # (what `expert` runs; names of the weights by layer)
            self._takes = None                                       # (what each piece takes with gradients)
            layer = gf.hp("ple.layers", None) if self.arch == "qwen4exp" else None                  # who reads its word tables
            self.engram = SimpleNamespace(layer=layer[0]) if layer else None
            self._describe(m.plan(PROBE, "all"))
            self._ends = {n: _End(self, n) for n in (1, ROWS)}
        except BaseException:
            self.close()
            raise

    def close(self):
        self.model.close()

    # ------------------------------------------------------------------ what it is made of
    def _describe(self, plan):
        """What each layer has, once and for all, from a short text."""
        g, parts, n, m = plan.parts.g, plan.parts, PROBE, self.model
        self.parts = ls = parts.layers
        self.L, self.D, self.vocab = len(ls), parts.width, g.ne[parts.logits][0]
        self._out = [_Streams(g.ne[a["residual_out"]], n, self.D) for a in ls]
        self._lens = [_Streams(g.ne[a["lens"]], n, self.D) for a in ls]
        self._apart = any(a["lens"] != a["residual_out"] for a in ls)
        self._words = _Streams(g.ne[self._first(parts)], n, self.D)
        self.hc = max(s.hc for s in self._lens)
        self.streams = max([a["streams"] for a in ls], default=1)
        # mixers
        most = max([x["heads"]["n"] for a in ls for x in a["mixers"] if x["heads"] and x["kind"] == "attention"] or
                   [x["heads"]["n"] for a in ls for x in a["mixers"] if x["heads"]] or [GROUPS])
        self._mixers, self.dn_kgroups = [], []
        for a in ls:
            mine = []
            for x in a["mixers"]:
                if x["heads"]:
                    mine.append((x["heads"]["n"], x["heads"]["dim"], "head"))
                elif x["channels"]:
                    c = x["channels"]["n"]
                    k = next(k for k in range(min(most, c), 0, -1) if c % k == 0)
                    mine.append((k, c // k, "group" if c > k else "channel"))
                else:
                    mine.append((0, 0, "none"))
            self._mixers.append(mine)
        # Two mixers side by side in a layer (few models): their parts are counted on, attention heads first.
        self.n_mix = max([most] + [sum(k for k, _, _ in mine) for mine in self._mixers if len(mine) > 1])
        self._comps = [self._components(a, sum(k for k, _, _ in mine)) for a, mine in zip(ls, self._mixers)]
        heads = [(x["kind"] != "attention", *part[:2]) for a, mine in zip(ls, self._mixers) for x, part in zip(a["mixers"], mine)
                 if part[2] == "head"]
        hp = lambda k, default=0: self.gf.hp(k, default)                                                          # noqa: E731
        one = lambda v: max(v) if isinstance(v, (list, tuple)) and v else v or 0                                  # noqa: E731
        self.H, self.HD = min(heads, key=lambda h: h[0])[1:] if heads else (0, 0)
        self.KV = self.H if any(a["type"] == "mla" for a in ls) else int(one(hp("attention.head_count_kv")) or self.H)
        self.mix_dim = max([s[0] * s[1] for s in map(self.mixer_shape, range(self.L))], default=0)
        # feed-forward parts
        pools = [a["experts"] for a in ls if a["experts"]]
        self.moe = bool(pools)
        self.n_exp, self.top_k = max([e["n"] for e in pools], default=0), max([e["k"] for e in pools], default=0)
        plain = [a["neurons"]["n"] for a in ls if a["neurons"] and not a["experts"]]
        self.FF = max(plain or [e["units"]["n"] for e in pools if e.get("units")] or [0])
        self.n_ffn_groups = max(self.n_exp, DENSE_GROUPS if plain or not pools else 0)
        self.ffn_group = 1 if pools else self.FF // DENSE_GROUPS
        self._soft = [bool(a["experts"]) and self._softmax(g, a["experts"]) for a in ls]
        kinds = {a["type"] for a in ls}
        self._types = ["moe" if kinds == {"attn"} and a["experts"] else a["type"] for a in ls]

    def _first(self, parts):
        """The value that stands for the words before the first layer, as `lens` does for the state after each."""
        a = parts.layers[0]
        return (a["mixer_reads"] or a["ffn_reads"] or parts.embed) if self._apart else parts.embed

    @staticmethod
    def _softmax(g, e) -> bool:
        """Whether the router's numbers go through a softmax before they weigh the picks: then one expert's number counts for
        the others too."""
        for top in (e["scores"], e["weights"]):
            seen, todo = {top}, [top] if top is not None else []
            for i in todo:
                if g.op[i] == "SOFT_MAX":
                    return True
                if i == e["logits"]:
                    continue
                for s in g.src[i][:1] if g.op[i] == "GET_ROWS" else g.src[i]:
                    if s >= 0 and s not in seen and g.weight[s] is None:
                        seen.add(s)
                        todo.append(s)
        return False

    def _components(self, a, heads) -> list[list[int]] | None:
        """Component -> its heads; None: one each."""
        n, keys = self.n_mix, self._key_heads(a)
        if keys and heads >= n and self.arch == "qwen4exp":         # (numbered as Periscope's own code for it does)
            order = sorted(range(heads), key=lambda j: (j % keys, j))
            to = {j: i * n // heads for i, j in enumerate(order)}
        elif heads > n and keys >= n and keys % n == 0:             # heads that share a key belong together
            to = {j: (j % keys) * n // keys for j in range(heads)}
        else:
            to = {j: j * n // heads if heads > n else j for j in range(heads)}
        out = [[j for j in range(heads) if to[j] == c] for c in range(n)]
        self.dn_kgroups.append([sorted({j % keys for j in hs}) for hs in out] if keys else None)
        return None if out == [[j] for j in range(heads)] else out

    def _key_heads(self, a) -> int:
        """Of a DeltaNet layer: how many heads its keys have (its values can have more)."""
        return int(self.gf.hp("ssm.group_count", 0) or 0) if a["type"] == "deltanet" else 0

    def block(self, l) -> int:
        """The number in the file of the layer that runs l-th."""
        return self.parts[l]["block"]

    def w(self, l, name):
        return self.W[f"blk.{self.block(l)}.{name}"]

    def has(self, l, name) -> bool:
        return f"blk.{self.block(l)}.{name}" in self.W

    def names(self, l) -> list[str]:
        if self._named is None:
            self._named = {}
            for n in self.W:
                if m := re.match(r"blk\.(\d+)\.", n):
                    self._named.setdefault(int(m[1]), []).append(n)
        return self._named.get(self.block(l), [])

    def is_dense(self, l) -> bool:
        return not self.parts[l]["experts"]

    def layer_type(self, l) -> str:
        return self._types[l]

    @property
    def layer_types(self) -> dict:
        """{code: {"short", "name", "plain"}} for the kinds of layers this model has."""
        return {c: dict(zip(("short", "name", "plain"), LAYER_TYPES[c])) for c in dict.fromkeys(self._types)}

    def is_attn(self, l) -> bool:
        """Whether the layer looks back at the words themselves."""
        return any(x["kind"] == "attention" for x in self.parts[l]["mixers"])

    def window(self, l) -> int | None:
        """How many words back it looks; 0: all of them; None: it doesn't look back, or llama.cpp hasn't said yet."""
        b = self.block(l)
        return self.model.windows[b] if self.is_attn(l) and b < len(self.model.windows) else None

    def mixer_shape(self, l) -> tuple[int, int]:
        mine = self._mixers[l]
        return sum(k for k, _, _ in mine), max([d for _, d, _ in mine], default=0)

    def comp_heads(self, l):
        return self._comps[l]

    def mixer_units(self, l) -> dict:
        """What a component of this layer's mixer is, for the screens: {"n": how many the layer has, "dim": numbers in each,
        "unit": "head", "channel" or "group" (of channels)}. Where two mixers work side by side also "parts": the same for each of
        them, in the order they are counted, with its "kind" in words."""
        n, dim = self.mixer_shape(l)
        out = {"n": n, "dim": dim, "unit": next((u for _, _, u in self._mixers[l] if u != "none"), "head")}
        if len(self._mixers[l]) > 1:
            out["parts"] = [{"n": k, "dim": d, "unit": u, "kind": x["kind"]}
                            for x, (k, d, u) in zip(self.parts[l]["mixers"], self._mixers[l])]
        return out

    def ffn_units(self, l) -> tuple[int, str]:
        a = self.parts[l]
        return (a["experts"]["n"], "expert") if a["experts"] else (DENSE_GROUPS, "cluster") if a["neurons"] else (0, "none")

    def neurons(self, l) -> int:
        """How many neurons the layer's ordinary feed-forward part has; its clusters are `neurons(l) // 24` in a row each."""
        a = self.parts[l]
        return a["neurons"]["n"] if a["neurons"] else 0

    def pattern(self, l) -> bool:
        """Whether there is a picture of which word looks at which (the "attn" hook)."""
        return self.parts[l]["pattern"] is not None

    def why(self, l) -> dict:
        """{"mixer", "pattern", "ffn", "experts": why this layer has none}, in plain words."""
        a, out = self.parts[l], {}
        name = self.layer_types[self.layer_type(l)]["name"]
        if not self.mixer_shape(l)[0]:
            out["mixer"] = "This layer has no part that looks at other words: it works on each word by itself." if a["kind"] is None \
                else f"This layer ({name}) has no separate heads or channels that Periscope could show one by one."
        if not self.pattern(l):
            out["pattern"] = "This layer doesn't look at other words." if a["kind"] is None else \
                f"This layer ({name}) keeps a summary of the text and never looks back at single words, so there is no picture of " \
                "which word looked at which." if not self.is_attn(l) else "Which word looked at which can't be read out of this layer."
        if not self.ffn_units(l)[0]:
            out["ffn"] = "This layer has no feed-forward network of its own."
        if not a["experts"]:
            out["experts"] = "This layer has no experts: every word goes through all of it."
        return out

    def describe(self) -> dict:
        """{"name", "kind", "plain"}: what kind of model this is, for a person who has never heard of any of it."""
        return self.model.describe()

    def lora_targets(self) -> set[str]:
        """The weights an adapter reaches in llama.cpp."""
        return self.model.lora_targets()

    @property
    def tokenizer(self):
        return self.model.tokenizer

    def hp_info(self) -> dict:
        hp, one = lambda k: self.gf.hp(k, None), lambda v: max(v) if isinstance(v, (list, tuple)) and v else v
        turned = one(hp("rope.dimension_count")) or (self.HD if hp("rope.freq_base") else 0)
        d = {"layers": self.L, "d_model": self.D, "ffn": self.FF, "heads": self.H, "kv_heads": self.KV, "head_dim": self.HD,
             "vocab": self.vocab, "rope_dim": turned, "rope_base": hp("rope.freq_base"),
             "full_attention_interval": hp("full_attention_interval")}
        window = sorted({w for l in range(self.L) if (w := self.window(l))})
        if window:
            d["sliding_window"] = window[-1]
        if self.streams > 1:
            d["streams"] = self.streams
        if self.model.L != self.L:
            d["file_layers"] = len({self.block(l) for l in range(self.L)})
        if self.moe:
            sizes = [a["experts"]["units"]["n"] for a in self.parts if a["experts"] and a["experts"].get("units")]
            d.update(experts=self.n_exp, experts_per_token=self.top_k, expert_ffn=max(sizes, default=0))
            dense = sum(1 for a in self.parts if not a["experts"])
            if dense:
                d["dense_layers"] = dense
        if "deltanet" in self._types:
            d.update(ssm_key_heads=hp("ssm.group_count"), ssm_value_heads=hp("ssm.time_step_rank"), ssm_state=hp("ssm.state_size"))
        elif "ssm" in self._types:
            d.update(ssm_state=hp("ssm.state_size"))
        return {k: v for k, v in d.items() if v is not None}

    # ------------------------------------------------------------------ the parts of a component in the weights
    def mixer_slices(self, l, idx) -> list[tuple[str, int, int, int]]:
        """The weights of one mixer component as (tensor, axis, start, stop): what it asks with, where that is laid out head by
        head, and what it writes with. Empty when it can't be cut out of the weights."""
        heads, p = (self._comps[l] or [[idx]] * (idx + 1))[idx], f"blk.{self.block(l)}."
        size = lambda n: self.store.shape(p + n) if p + n in self.W else ()                                       # noqa: E731
        out, at = [], 0
        for x, (n, dim, unit) in zip(self.parts[l]["mixers"], self._mixers[l]):
            mine = [j - at for j in heads if at <= j < at + n]
            at += n
            if not mine or not n:
                continue
            down, writes = x["weight"], None
            if size("attn_output_a.weight") == (n, size("attn_output_a.weight")[1:2] and size("attn_output_a.weight")[1], dim):
                writes = [(p + "attn_output_a.weight", 0, j, j + 1) for j in mine]         # (each head has a matrix of its own)
            elif self.store.shape(down)[1] != n * dim:
                continue
            keys = self._key_heads(self.parts[l]) if unit == "head" else 0
            if keys:                                                # qwen's gated DeltaNet: q, k, v rows and an output gate
                qkv, inner = next((t for t in ("attn_qkv_gate.weight", "attn_qkv.weight") if size(t)), None), n * dim
                if qkv:
                    gate, z = (qkv, 2 * keys * dim + inner) if qkv == "attn_qkv_gate.weight" else ("attn_gate.weight", 0)
                    groups = self.dn_kgroups[l] or [[c % keys] for c in range(self.n_mix)]
                    others = {k for c, ks in enumerate(groups) if c != idx for k in ks}
                    out += [(p + qkv, 0, s + k * dim, s + (k + 1) * dim) for k in groups[idx] if k not in others for s in (0, keys * dim)]
                    for j in mine:
                        s = 2 * keys * dim
                        out += [(p + qkv, 0, s + j * dim, s + (j + 1) * dim), (p + gate, 0, z + j * dim, z + (j + 1) * dim)]
            elif unit == "head":
                kda = self.parts[l]["type"] == "kda"
                rows = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_b.weight", "ssm_g_b.weight") if kda else \
                    ("attn_q_b.weight",) if size("attn_q_b.weight") else ("attn_q.weight",) if x["kind"] == "attention" else ()
                for t in rows:
                    if size(t) and size(t)[0] % n == 0:
                        r = size(t)[0] // n
                        out += [(p + t, 0, j * r, (j + 1) * r) for j in mine]
                if x["kind"] == "attention" and size("attn_qkv.weight") and not size("attn_q.weight"):
                    total, r = size("attn_qkv.weight")[0], dim
                    kv = self.KV if self.KV <= n else n
                    r = 2 * dim if total == 2 * n * dim + 2 * kv * dim else dim     # (its gate lies with the queries)
                    out += [(p + "attn_qkv.weight", 0, j * r, (j + 1) * r) for j in mine]
                for t in ("attn_k_b.weight", "attn_v_b.weight"):
                    if len(size(t)) == 3 and size(t)[0] == n:
                        out += [(p + t, 0, j, j + 1) for j in mine]
            out += writes or [(down, 1, j * dim, (j + 1) * dim) for j in mine]
        return out

    def ffn_slices(self, l, idx) -> list[tuple[str, int, int, int]]:
        """The same for one feed-forward component: an expert's own matrices with its row of the router, or a cluster's neurons."""
        a, p = self.parts[l], f"blk.{self.block(l)}."
        size = lambda n: self.store.shape(p + n) if p + n in self.W else ()                                       # noqa: E731
        if a["experts"]:
            stem = a["experts"]["weight"].rsplit("_", 1)[1]                                  # "exps.weight"
            names = [n[len(p):] for n in self.names(l) if n.endswith("_" + stem) and n.startswith(p + "ffn_")]
            return [(p + t, 0, idx, idx + 1) for t in (*names, "ffn_gate_inp.weight", "exp_probs_b.bias")
                    if size(t) and size(t)[0] == a["experts"]["n"]]
        if not a["neurons"]:
            return []
        n, down = a["neurons"]["n"], a["neurons"]["weight"]
        G = n // DENSE_GROUPS
        out = []
        for t in ("ffn_gate.weight", "ffn_up.weight", "channel_mix_key.weight"):
            if size(t) and size(t)[1] == self.D and size(t)[0] % n == 0:                     # (gate and up can be one matrix)
                out += [(p + t, 0, s + idx * G, s + (idx + 1) * G) for s in range(0, size(t)[0], n)]
        return out + [(down, 1, idx * G, (idx + 1) * G)]

    @torch.no_grad()
    def expert(self, l, e, x):
        """What expert e of layer l writes for inputs x [n, D], before the router's weight. (Where a model evens out what all its
        experts write together: what this one would write alone.)"""
        a, out = self.parts[l], []
        x = x.to(self.device).float()
        for some in x.split(ROWS):
            part = self._expert_part(l, 1 if len(x) == 1 else ROWS)
            n, full = len(some), some if len(some) in (1, ROWS) and len(x) == len(some) else \
                torch.cat((some, some.new_zeros(ROWS - len(some), some.shape[1])))
            given = [full, torch.tensor(int(e), device=self.device)] + ([torch.ones((), device=self.device)] if len(part.given) > 2 else [])
            y = part(self.W, *given)
            y = y.reshape(len(full), a["experts"]["k"], -1)[:, 0]
            up = self._cut_out[l, len(full), "up"]
            if up is not None:
                y = up(self.W, y, *[y.new_zeros(()) for _ in up.given[1:]]).reshape(len(full), -1)
            out.append(y[:n])
        return torch.cat(out)

    def _expert_part(self, l, rows):
        parts = self._cut_out
        if (l, rows) not in parts:
            read = self.model._start(None, [0] * rows, "all", [])
            e = read.parts.layers[l]["experts"]
            given = [e["in"], e["ids"]] + ([e["weights"]] if e["weighed"] == "before" else [])
            parts[l, rows] = _Part(read, read.step.blob, given, e["out"], self.device)
            # Where experts work in a smaller space, what they write together is brought back from there.
            g, i, up, others = read.parts.g, e["total"], None, []
            if i is not None and g.ne[i][0] != self.D:
                j, seen = i, {i}
                while up is None and j is not None:
                    j = next((u for u in g.users[j] if g.op[u] in ("RMS_NORM", "NORM", "MUL_MAT", "MUL", "ADD", "SCALE", "RESHAPE")), None)
                    if j is not None and g.op[j] == "ADD":          # (what the shared experts write is none of this one's)
                        others += [s for s in g.src[j] if s >= 0 and s not in seen and not g.weight[g.under(s)]]
                    seen.add(j)
                    up = j if j is not None and g.op[j] == "MUL_MAT" and g.ne[j][0] == self.D else None
            parts[l, rows, "up"] = _Part(read, read.step.blob, [i, *others], up, self.device) if up is not None else None
        return parts[l, rows]

    @torch.no_grad()
    def ffn_effect(self, l, g, mean_in=None, ffn_mean=None, idx=None):
        """The direction one feed-forward component writes [D]: an expert on its mean input, or the neurons `idx` as active as
        ffn_mean[l] says."""
        a = self.parts[l]
        if a["experts"]:
            return self.expert(l, g, torch.as_tensor(mean_in)[None])[0]
        if not a["neurons"]:
            return torch.zeros(self.D, device=self.device)
        x = torch.zeros(1, a["neurons"]["n"], device=self.device)
        x[0, torch.as_tensor(idx, device=self.device)] = torch.as_tensor(ffn_mean[l, idx], device=self.device).float()
        return self.W[a["neurons"]["weight"]].mm(x)[0]

    # ------------------------------------------------------------------ states, words in, words out
    def new_state(self) -> State:
        return State(self)

    def embed(self, ids):
        """The table's rows for these tokens. (What the first layer gets of them is `streams` with l = -1.)"""
        return self.W["token_embd.weight"].full(torch.as_tensor(ids))

    @property
    def out_w(self):
        """The matrix that makes the logits: the output matrix, or the table of tokens where they share one."""
        return self.W[self._ends[1].weight]

    def _by_rows(self, x, one):
        """`one`(end, some rows) for any number of rows."""
        if len(x) == 0:
            return x.new_zeros(0, self.D)
        out = [one(self._ends[1 if len(x) == 1 else ROWS], some) for some in x.split(ROWS)]
        return out[0] if len(out) == 1 else torch.cat(out)

    def readout(self, x):
        if x.shape[1] != self._lens[-1].hc:
            x = x.expand(-1, self._lens[-1].hc, -1)
        return self._by_rows(x.float(), lambda end, some: end.readout(self.W, some, self._lens[-1]))

    def unembed_read(self, r):
        after = self._ends[1].after
        if after is not None:                                       # one product for all rows
            return after(self.out_w.mm(r), 0, self.W)
        hold = self.W.hold([self._ends[1].weight])
        y = self._by_rows(r, lambda end, some: end.logits(self.W, some)) if len(r) else r.new_zeros(0, self.vocab)
        del hold
        return y

    def read(self, x):
        return self.readout(x) if len(x) else x.new_zeros(0, self.D)

    def _logits(self, x, sel, targets):
        lo, hi = sel[0], sel[-1] + 1
        x = x[lo:hi] if sel == list(range(lo, hi)) else x[torch.tensor(sel, device=x.device)]
        after, out_w = self._ends[1].after, self.out_w
        r = checkpoint(self.read, x, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else self.read(x)
        if targets is None:
            return self.unembed_read(r)
        targets = torch.tensor(targets, dtype=torch.int32, device=r.device)
        if isinstance(out_w, Matrix) and after is not None:
            return _LogProb.apply(r, targets, out_w) if after.plain else _LogProbs.apply(r, targets, out_w, after, self.W)

        def some(r, t):
            return self.unembed_read(r).log_softmax(-1).gather(1, t.long()[:, None])[:, 0]
        return torch.cat([checkpoint(some, a, b, use_reentrant=False, preserve_rng_state=False)
                          for a, b in zip(r.split(256), targets.split(256))])

    def _cut(self, sizes, limit):
        """As BigModel's. Where a later layer's memory is part of an earlier layer's (few models), the pieces of a long text
        can't go through the layers side by side: each goes through all of them on its own."""
        if limit == float("inf") or self.model._follows:
            return BigModel._cut(sizes, limit)
        return [job for i, n in enumerate(sizes) for job in ([(i, a, min(n, a + 4 * PIECE))] for a in range(0, n, 4 * PIECE))]

    def head(self):
        return [self._ends[1].weight]

    def wide(self, tokens):
        return self.moe and super().wide(tokens)

    # ------------------------------------------------------------------ what a pass costs
    def _way_back(self, layers, words) -> tuple[float, float]:
        """What going back through the last `layers` layers takes: (bytes while a text of this many words is in the largest of
        them, bytes per word of what is kept from each until then), from what llama.cpp computes for two lengths."""
        if self._takes is None:
            n = max(2, min(512, self.n_ctx) // 2)
            a, b = (memory.recorded(self.model.plan(k, "all").program) for k in (n, 2 * n))
            self._takes = []
            for x, y in zip(a, b):
                square = max(0.0, (y[0] - 2 * x[0]) / (2 * n * n))
                self._takes.append((square, y[0] / (2 * n) - square * 2 * n, y[1] / (2 * n), y[2]))
        some = self._takes[max(0, len(self._takes) - 1 - layers):]
        kept = [x[2] for x in some]
        return max(square * words ** 2 + once * words for square, once, _, _ in some), sum(kept) + 2 * max(kept)   # (2: gradients)

    def pass_bytes(self, tokens, layers=0, texts=None):
        """As BigModel's. With gradients it depends on how long the texts are, since most models look from every word at every other:
        texts, their lengths (None: ordinary ones, `TEXT` words). Where there are experts all texts go back through a
        layer together, else one after the other."""
        if not layers:
            return super().pass_bytes(tokens)
        texts = texts or [TEXT] * (tokens // TEXT) + [tokens % TEXT] * bool(tokens % TEXT)
        parts = [self._way_back(layers, n) for n in texts]
        held = min(HOLD, max(x[3] for x in self._takes))            # its matrices stay expanded meanwhile
        return held + (sum if self.moe else max)(x[0] for x in parts) + tokens * parts[0][1]

    def batch_tokens(self, layers=0, longest=None):
        """As BigModel's; longest: words of the longest text there will be (with gradients)."""
        if not layers:
            return super().batch_tokens()
        n = int(longest or TEXT)
        room, (inside, kept) = 0.75 * self.store.budget + memory.PASS - self.pass_bytes(n, layers, [n]), self._way_back(layers, n)
        return max(1, int(n + max(0.0, room) / (kept + (inside / n if self.moe else 0))))

    def text_bytes(self, words) -> float:
        """Memory that a text of this many words takes while it goes on: what its layers remember of it."""
        p = self.model.plan().program
        cells = {r: c for c in p.cells for r in c.roots}
        room = 256 * -(-words // 256)                              # (it grows in steps of so many)
        return sum(4.0 * torch.Size(p.shape(r)).numel() * (min(1.0, room / cells[r].size) if r in cells else 1.0)
                   for r in range(len(p.tensors)) if p.root[r] == r and p.is_state(r))

    def pass_cost(self, tokens, texts=1, layers=0, together=True):
        c = super().pass_cost(tokens, texts, layers, together)
        if self.moe and layers:                                     # on the way back each expert is expanded twice
            there = super().pass_cost(tokens, texts, 0, together)
            s, share = self.store.sizes, layers / self.L
            part = s["experts"] / max(1.0, s["always"] + s["experts"])
            c = {**c, **{k: c[k] + there[k] * share * part for k in ("weights", "bytes")}}
        return c

    # ------------------------------------------------------------------ through the layers
    def _asks(self, w) -> bool:
        return any(isinstance(t, torch.Tensor) and t.requires_grad for t in ([w] if isinstance(w, torch.Tensor) else vars(w).values()))

    def learns(self, l, texts=()) -> bool:
        return any(self._asks(w) for n in self.names(l) if (w := self.W.over.get(n, self.W.have.get(n))) is not None) or \
            any(iv.layer == l and iv.vec is not None and iv.vec.requires_grad for t in texts for iv in t.by_layer.get(l, ()))

    def _pass(self, texts, grad):
        T, t0, was = texts[-1].b, time.monotonic(), self.store.stats()
        keep = self.L - next((l for l in range(self.L) if self.learns(l, texts)), self.L) if grad else 0
        need = self.pass_bytes(T, keep, [len(t.st.ids) + len(t.ids) for t in texts]) - memory.PASS
        loan = self.store.lend(need) if need > 0 else None
        tape = _Tape(loan, self.wide(T)) if grad else None
        all_looks = []
        try:
            for t in texts:
                t.keep, t.wants, t.cur = {}, set(t.all_hooks), {k: [] for k in ("mix", "ffn", "mixn", "ffnn", "resid", "read")}
                t.off = {l for l, ivs in t.by_layer.items() if any(iv.kind == "layer" for iv in ivs)}
                t.looks = self._looks(t, grad)
                all_looks += t.looks
            x = self._layers(texts, all_looks, tape)
            for t in texts:
                t.st.ids += t.ids
                t.st.fresh = set()
                if t.rec is not None:
                    self._write(t)
        finally:
            for look in all_looks:
                look.got, look.live = {}, None
            for t in texts:
                t.looks = t.keep = None
            self.store.scan = False
            if tape is None and loan is not None:
                loan.back()
        now = self.store.stats()
        if T == 1 and [t["tokens"] for t in list(self.timing)[-3:]] == [1, 1, 1]:
            del self.timing[-3]
        self.timing.append({"tokens": T, "texts": len(texts), "layers": keep, "seconds": time.monotonic() - t0,
                            "products": self.pass_cost(T)["products"],
                            **{k: now[k] - was[k] for k in ("bytes_read", "weights_expanded", "read_seconds")}})
        return x

    def _looks(self, t, grad) -> list[_Look]:
        """What llama.cpp would compute for the words of a text, in pieces when there are thousands."""
        before, n = t.st.ids, len(t.ids)
        if len(before) + n > self.n_ctx:
            raise LlamaError(f"This text is longer than the {self.n_ctx:,} tokens this model was opened for.")
        heads = max(1, self.n_mix)
        most = n if grad or not self.model._follows else PIECE * max(1, ROOM // (heads * (len(before) + n)) // PIECE)
        out = []
        for a in range(0, n, most):
            b = min(n, a + most)
            read = self.model._start(None, t.ids[a:b], "all", before + t.ids[:a])
            self._places(read)
            out.append(_Look(t, a, b, read.program, read.parts, read.step.blob))
        least = None
        for look in reversed(out):                                  # (the last words know how large the memory will be)
            look.live = Live()
            look.live.step = Step(look.program, self.W, look.blob, t.st.mem, self.device, least)
            least = least or look.live.step.cells()
        return out

    # what is asked of a value, in the order it is done where one value is several things
    def _places(self, read):
        """Notes on a plan: [(piece of the program, layer, what it is, the value, which of several)], the piece after which all
        of a layer is known, how far to go in the last piece, which memories only grow, and where each is used last."""
        plan, p = read.parts, read.program
        if getattr(plan, "places", None) is not None:
            return
        g, starts, out = plan.g, [s.start for s in p.segments], []

        wrote = {}
        for j in p.order:
            wrote.setdefault(p.root[j], []).append(j)

        def at(i):
            """The operation after which value i is there."""
            return p.at[i] if i in p.at else max((p.at[j] for j in wrote.get(p.root[i], ()) if j < i), default=None)

        def add(l, what, i, which=0):
            if i is not None and (n := at(i)) is not None:
                out.append((max(k for k, s in enumerate(starts) if s <= n), l, what, i, which))
        many = lambda v: v if isinstance(v, list) else [v] if v is not None else []                                # noqa: E731
        add(-1, "x", self._first(plan))
        for l, a in enumerate(plan.layers):
            add(l, "came", a["residual_in"])
            for j, x in enumerate(a["mixers"]):
                add(l, "heads", (x["heads"] or x["channels"] or {}).get("node"), j)
            add(l, "attn", a["pattern"])
            add(l, "ffn_in", a["ffn_in"])
            if a["experts"]:
                e = a["experts"]
                for what, i in (("logits", e["logits"]), ("scores", e["scores"]), ("pick", e["scores"] and g.under(e["ids"])),
                                ("ids", e["ids"]), ("weights", e["weights"]), ("kept", e["kept"]), ("out", e["out"])):
                    add(l, "e_" + what, i)
            elif a["neurons"]:
                add(l, "act", a["neurons"]["shown"])
            hyper = [plan.steps[k] for k in a["steps"] if plan.steps[k]["how"] == "hyper"]
            for s in hyper:
                for _, part in s["wrote"]:
                    if g.op[s["to"]] == "DSV4_HC_POST":
                        add(l, part + "_wrote", g.src[s["to"]][0])
                        add(l, part + "_share", g.src[s["to"]][2])
                    else:
                        add(l, part + "_to", s["to"])
                        add(l, part + "_from", s["kept"])
            for part in ("mixer", "ffn", "extra"):
                for i in many(a[part + "_add"]):
                    if not hyper or "restarted" in a["not_plain"]:
                        add(l, part + "_add", i)
            add(l, "left", a["residual_out"])
            add(l, "x", a["lens"])
        plan.places = [[x for x in out if x[0] == k] for k in range(len(starts))]
        plan.ends = {l2: k for k, l2, what, *_ in out if what == "left"}
        plan.done = [max(k for k, l2, *_ in out if l2 == l) for l in range(-1, self.L)]
        plan.stop = max(starts[-1], at(plan.lens_at) + 1)
        plan.grows = {p.keys[r] for c in p.cells if not c.whole for r in c.roots}
        plan.last_use = {key: k for k, s in enumerate(p.segments) for key in s.states}

    def _layers(self, texts, all_looks, tape):
        """All looks through all layers: the streams that come out."""
        told, last = -1, len(all_looks[0].program.segments) - 1
        if len({len(x.program.segments) for x in all_looks}) != 1:
            raise RuntimeError("These texts don't go through the same layers")
        going = [x.parts.stop for x in all_looks]
        for k in range(last + 1):
            if k == last and all(s == x.program.segments[-1].start for s, x in zip(going, all_looks)):
                break
            names = list(dict.fromkeys(w for x in all_looks for w in x.program.segments[k].weights))
            learns = tape is not None and (any(self._asks(w) for n in names if (w := self.W.over.get(n, self.W.have.get(n))) is not None)
                                           or any(v.requires_grad for x in all_looks for v in x.live.values())
                                           or any(iv.vec is not None and iv.vec.requires_grad for x in all_looks
                                                  for _, l, *_ in x.parts.places[k] for iv in x.text.by_layer.get(l, ())))
            hold = self.W.hold(names) if len(all_looks) > 1 or learns else None
            if learns:
                experts = any(x.program.tensors[i]["op"] == "MUL_MAT_ID" for x in all_looks[:1]
                              for i in x.program.order[x.program.segments[k].start:x.program.segments[k].stop])
                for some in [all_looks] if experts else [[x] for x in all_looks]:
                    self._learn(k, some, names, tape)
            else:
                rounds = max(len(t.looks) for t in texts)
                for t in texts:
                    keys = dict.fromkeys(key for x in t.looks for key in x.program.segments[k].states)
                    t.st.ready(keys, t.looks[0].parts.grows)
                for r in range(rounds):
                    now = [t.looks[r] for t in texts if r < len(t.looks)]
                    outs = self._go(k, [(x, x.live, x.text.st.mem, x.got) for x in now], False)
                    for x, live in zip(now, outs):
                        x.live = live
            for t in texts:
                if t.whole:
                    for key in t.looks[0].program.segments[k].states:
                        if t.looks[0].parts.last_use[key] == k:
                            t.st.mem.pop(key, None)
            del hold
            while told < self.L and all(x.parts.done[told + 1] <= k for x in all_looks):
                self._tell(told, texts)
                told += 1
                if told == self.L:
                    break
        return torch.cat([t.keep["x"] for t in texts]) if len(texts) > 1 else texts[0].keep["x"]

    def _go(self, k, some, grad):
        """Piece k for some = [(look, what is alive, its memory, where values are noted or None on the way back)]: what is
        alive after it. ("came", l) in there is what came into a layer that is to be taken out and ends in a later piece."""
        jobs, carry = [], []
        for look, live, mem, got in some:
            p, here = look.program, {key: live.pop(key) for key in [key for key in live if isinstance(key, tuple)]}
            s = p.segments[k]
            stop = min(s.stop, look.parts.stop) if k == len(p.segments) - 1 else s.stop
            jobs.append((p, look.blob, mem, s.start, stop, live, self._hooks(k, look, live, here, got, grad) or None))
            carry.append(here)
        outs = run_many(jobs, self.W, self.device, grad)
        for (look, *_), live, here in zip(some, outs, carry):
            live.update((key, v) for key, v in here.items() if key[0] == "came" and look.parts.ends.get(key[1], -1) > k)
        return outs

    def _learn(self, k, some, names, tape):
        """Piece k with a way back: autograd keeps what goes in, and the piece is computed once more when its turn comes."""
        ids = [list(x.live) for x in some]
        steps, seg = [x.live.step for x in some], some[0].program.segments[k]
        mems = [{key: x.text.st.mem[key] for key in seg.states if key in x.text.st.mem} for x in some]
        plain = [_Look(_Plain(x.text), x.a, x.b, x.program, x.parts, x.blob) for x in some]
        got, kept, first = [x.got for x in some], [(x.text.st, x.live.step) for x in some if not x.text.whole], [True]

        def go(*values):
            values = iter(values)
            if not first[0]:
                tape.back(self, k, names)
            lives = []
            for at, step in zip(ids, steps):
                live = Live((i, next(values)) for i in at)
                live.step, step.back = step, not first[0]
                lives.append(live)
            try:
                outs = self._go(k, [(x, live, mem, got[n] if first[0] else None)
                                    for n, (x, live, mem) in enumerate(zip(plain, lives, mems))], True)
                if first[0]:
                    for st, step in kept:
                        st.mem.update((key, v.detach()) for key, v in step.new.items())
                        st.own -= set(step.new)
                    kept.clear()
                first[0] = False
                return outs
            finally:
                for step in steps:
                    step.new, step.picked = {}, None
        outs = checkpoint(go, *[v for x in some for v in x.live.values()], use_reentrant=False, preserve_rng_state=False)
        got.clear()
        for x, live in zip(some, outs):
            x.live = live

    # ------------------------------------------------------------------ stepping in and looking on
    def _hooks(self, k, look, live, here, got, grad) -> dict:
        """{value: function} for the values of piece k that somebody changes or wants to see. here: values one function leaves
        for another."""
        t, p, parts, fns, T = look.text, look.program, look.parts, {}, look.b - look.a

        def early(i):
            """A value from before this piece, or from inside it."""
            for key in [("from", i)] + [("came", l) for l, a in enumerate(parts.layers) if a["residual_in"] == i]:
                if key in here:
                    return here[key]
            r, how = p.root[i], p.view(i)[0]
            if live is None or r not in live:
                raise RuntimeError("This layer can't be taken out: what came into it is gone.")
            return live[r] if how is None else how(live[r])

        def note(l, what, x, detach=True):
            if got is not None:
                got.setdefault(l, {}).setdefault(what, []).append(x.detach() if detach else x)
        for _, l, what, i, j in parts.places[k]:
            f = self._place(l, what, i, j, t, parts, T, early, here, note, grad, p)
            if f is not None:
                fns.setdefault(i, []).append(f)
        return {i: _chain(fs) for i, fs in fns.items()}

    def _place(self, l, what, i, j, t, parts, T, early, here, note, grad, p):
        ivs = t.by_layer.get(l, ()) if l not in t.off else ()
        a, rec, hooks = parts.layers[l] if l >= 0 else None, t.note, t.wants
        off = l in t.off
        if what == "came":
            if off and "restarted" not in a["not_plain"]:
                return lambda x: here.__setitem__(("came", l), x)
        elif what == "left":
            push = [iv for iv in ivs if iv.kind == "steer" and iv.vec is not None]
            if off and "restarted" not in a["not_plain"]:
                return lambda x: early(a["residual_in"]).reshape(x.shape)
            if push:
                def steer(x, s=self._out[l]):
                    y = s.rows(x)
                    for iv in push:
                        y = y + iv.k * iv.vec.to(x.device).to(x.dtype)
                    return s.back(y, x.shape)
                return steer
        elif what.endswith("_add"):
            if off and "restarted" in a["not_plain"]:
                return torch.zeros_like
            if rec and not off and what[:2] != "ex":
                return lambda x: note(l, what[:-4], x)
        elif what.endswith(("_wrote", "_share", "_to", "_from")):
            if rec and not off and not what.startswith("extra"):
                if what.endswith("_from"):                          # (it can be from before this piece: then it is alive)
                    return lambda x: here.__setitem__(("from", i), x)
                if what.endswith("_to"):
                    s = next(s for s in (parts.steps[k] for k in a["steps"]) if s["to"] == i)

                    def wrote(x, kept=s["kept"], s=self._out[l]):
                        note(l, what[:-3], (s.rows(x) - s.rows(early(kept))).mean(1))
                    return wrote
                return lambda x: note(l, what, x)
        elif what == "x":
            s = self._lens[l] if l >= 0 else self._words
            if grad and "streams" in hooks:                         # what the hook gets has to lie on the way back
                def see(x):
                    y = s.rows(x)
                    note(l, "x", y, False)
                    return s.back(y, x.shape)
                return see
            if rec or "streams" in hooks or l == self.L - 1:
                return lambda x: note(l, "x", s.rows(x), False)
        elif off:
            return None
        elif what == "heads":
            n, dim, _ = self._mixers[l][j]
            at = sum(k for k, _, _ in self._mixers[l][:j])
            ivs = [iv for iv in ivs if iv.kind == "mixer"]
            if not n or not (ivs or rec or "mixer" in hooks):
                return None

            def heads(x):
                o = x.reshape(-1, n, dim)
                y = self._step_in(l, o, ivs, at) if ivs else o
                if rec or "mixer" in hooks:
                    note(l, f"o{j}", y, False)
                return None if y is o else y.reshape(x.shape)
            return heads
        elif what == "attn":
            if "attn" in hooks:
                return lambda x: note(l, "attn", x, False)
        elif what == "ffn_in":
            if "ffn_in" in hooks:
                return lambda x: note(l, "ffn_in", x.reshape(T, -1), False)
        elif what == "act":
            ivs = [iv for iv in ivs if iv.kind == "ffn"]
            if ivs or rec or "ffn" in hooks:
                def act(x):
                    o = y = x.reshape(T, -1)
                    G = o.shape[1] // DENSE_GROUPS
                    for iv in ivs:
                        y, sl = y.clone(), slice(iv.idx * G, (iv.idx + 1) * G)
                        y[:, sl] = y[:, sl] * iv.k if iv.mode == "scale" else iv.vec.to(y.device).to(y.dtype) \
                            if iv.mode in ("mean", "clamp") and iv.vec is not None else 0
                    if rec or "ffn" in hooks:
                        note(l, "act", y, False)
                    return None if y is o else y.reshape(x.shape)
                return act
        elif what.startswith("e_"):
            return self._expert_place(l, what[2:], [iv for iv in ivs if iv.kind == "ffn"], a["experts"], rec or "ffn" in hooks, here,
                                      note, p, parts)
        return None

    def _expert_place(self, l, what, ivs, e, see, here, note, p, parts):
        route = [iv for iv in ivs if iv.mode != "scale"]
        blocked = [iv.idx for iv in route if iv.mode != "clamp"]
        if what == "logits" and route and self._soft[l]:
            return lambda x: self._route_ivs(x.reshape(-1, x.shape[-1]), route, 1.0).reshape(x.shape)
        if what == "scores" and route:
            return lambda x: here.__setitem__("scores", self._route_ivs(x.detach().reshape(-1, x.shape[-1]), route, 1.0).reshape(x.shape))
        if what == "pick" and route and e["scores"] is not None:
            again = ops.build(p.node(parts.g.under(e["ids"])))
            return lambda x: again(here.pop("scores")).reshape(x.shape)
        if what == "ids" and (ivs or see):
            def ids(x):
                here["ids"] = x.reshape(-1, e["k"])
                if see:
                    note(l, "ids", x)
            return ids
        if what == "kept" and len(blocked) < len(route):            # (who is always asked is asked by words that skip them all, too)
            always = [iv.idx for iv in route if iv.mode == "clamp"]

            def kept(x):
                on = torch.stack([(here["ids"] == e).any(1) for e in always]).any(0).reshape(x.shape)
                x = torch.where(on, 1.0, x)
                if see:
                    note(l, what, x, False)
                return x
            return kept
        if what in ("weights", "kept") and see:
            return lambda x: note(l, what, x, False)
        if what == "out" and (blocked or any(iv.mode == "scale" for iv in ivs)):
            def out(x):
                k = torch.ones_like(here["ids"], dtype=x.dtype)
                for iv in ivs:
                    if iv.mode == "scale" or iv.idx in blocked:
                        k = torch.where(here["ids"] == iv.idx, k * (iv.k if iv.mode == "scale" else 0.0), k)
                return x * k.reshape(*x.shape[:-1], 1)
            return out
        return None

    def _step_in(self, l, o, ivs, at):
        """`apply_mixer_ivs` for one of a layer's mixers, whose first head is the layer's head number `at`."""
        comps, n = self._comps[l], o.shape[1]
        for iv in ivs:
            for r, h in enumerate([iv.idx] if comps is None else comps[iv.idx] if iv.idx < len(comps) else []):
                h -= at
                if not 0 <= h < n:
                    continue
                o = o.clone()
                if iv.mode == "scale":
                    o[:, h] = o[:, h] * iv.k
                elif iv.mode in ("mean", "clamp") and iv.vec is not None:
                    o[:, h] = iv.vec[r][..., :o.shape[2]].to(o.device).to(o.dtype)
                else:
                    o[:, h] = 0
        return o

    def _tell(self, l, texts):
        """Everything about layer l is known: hand it to the hooks and the recorders."""
        info = []
        for t in texts:
            on, got = l not in t.off, {}
            for look in t.looks:
                for what, v in look.got.pop(l, {}).items():
                    got.setdefault(what, []).extend((look, x) for x in v)
            info.append((t, on and l >= 0, got))
        cat = lambda v: v[0][1] if len(v) == 1 else torch.cat([x for _, x in v])                                   # noqa: E731
        mixed, comps = {}, {}
        for n, (t, on, got) in enumerate(info):
            if not on:
                continue
            if "attn" in t.wants and "attn" in got:
                t.all_hooks["attn"](l, self._who_looks(l, t, got["attn"]))
            os = [cat(got[f"o{j}"]) for j in range(len(self._mixers[l])) if f"o{j}" in got]
            if "mixer" in t.wants:
                size, T = self.mixer_shape(l), len(t.ids)
                full = os[0] if len(os) == 1 else torch.cat([F.pad(o, (0, size[1] - o.shape[2])) for o in os], 1) if os else None
                t.all_hooks["mixer"](l, full.reshape(T, -1) if full is not None else torch.zeros(T, 0, device=self.device))
            mixed[n] = os
        for t, on, got in info:
            if on and "ffn_in" in t.wants:
                t.all_hooks["ffn_in"](l, cat(got["ffn_in"]) if "ffn_in" in got else torch.zeros(len(t.ids), 0, device=self.device))
        for n, (t, on, got) in enumerate(info):
            if on and ("ffn" in t.wants or t.note):
                comps[n] = self._activity(l, t, got, cat)
                if "ffn" in t.wants:
                    t.all_hooks["ffn"](l, comps[n])
        for n, (t, on, got) in enumerate(info):
            x = cat(got["x"]) if "x" in got else None
            if "streams" in t.wants:
                t.all_hooks["streams"](l, x)
            if t.note:
                self._add_note(l, t, x, on, got, mixed.get(n), comps.get(n))
            if l == self.L - 1:
                t.keep["x"] = x

    def _who_looks(self, l, t, parts):
        """[heads, words of this pass, words so far] from the patterns of its pieces."""
        out, total = [], len(t.st.ids) + len(t.ids)
        for look, x in parts:
            a, pos = look.parts.layers[l], len(t.st.ids) + look.a
            x = x.reshape(-1, *x.shape[-2:])
            if a["slots"] is None:                                  # no memory: its columns are these words
                y = F.pad(x, (pos, 0)) if pos and x.shape[-1] == look.b - look.a else x
            else:
                at = look.live.step.host(a["slots"]).reshape(-1)[-(look.b - look.a):] if look.live is not None else None
                y = looks(x, pos + look.b - look.a) if at is None or list(at) == list(range(pos, pos + len(at))) else None
                if y is None:
                    raise RuntimeError("Periscope can't tell which word is which in this layer's memory.")
            out.append(F.pad(y, (0, total - y.shape[-1])))
        return out[0] if len(out) == 1 else torch.cat(out, 1)

    def _activity(self, l, t, got, cat):
        """What the "ffn" hook gets: the experts' shares [T, experts], or the neurons [T, FF]."""
        e = self.parts[l]["experts"]
        if not e:
            return cat(got["act"]) if "act" in got else torch.zeros(len(t.ids), 0, device=self.device)
        flat = lambda k: cat([(None, x.reshape(look.b - look.a, -1)) for look, x in got[k]]) if k in got else None  # noqa: E731
        ids, w = flat("ids"), flat("weights")
        s = shares(e, ids, torch.ones_like(ids[:, :1]).float() if w is None else w, flat("kept"))
        out = [iv.idx for iv in t.by_layer.get(l, ()) if iv.kind == "ffn" and iv.mode in ("zero", "mean")]
        return s.index_fill(1, torch.tensor(out, device=s.device), 0.0) if out else s

    def mixer_comp(self, l, o):
        """Component activity [T, n_mix] of a mixer output [T, heads, dim]."""
        ch, n = self._comps[l], o.detach().float().norm(dim=-1)
        if ch is None:
            return n
        zero = n.new_zeros(len(n))
        return torch.stack([n[:, hs].pow(2).sum(1).sqrt() if len(hs) > 1 else n[:, hs[0]] if hs else zero for hs in ch], 1)

    def dense_comp(self, act):
        """[T, FF] activations of an ordinary feed-forward part -> [T, n_ffn_groups], its clusters in the first cells."""
        g = act.shape[1] // DENSE_GROUPS
        if not g:
            return act.new_zeros(len(act), self.n_ffn_groups)
        c = act.detach().abs()[:, :g * DENSE_GROUPS].reshape(len(act), DENSE_GROUPS, g).mean(-1)
        return F.pad(c, (0, self.n_ffn_groups - DENSE_GROUPS))

    def _add_note(self, l, t, x, on, got, os, act):
        """Layer l in a recorder's words."""
        T = len(t.ids)

        def put(k, v):
            t.cur[k].append(v.detach().to(torch.float16).cpu() if k in ("resid", "read") and T > 256 else v.detach())
        zeros = lambda *n: torch.zeros(T, *n, device=self.device)                                                  # noqa: E731
        if l >= 0:
            comp = None
            if on and os:
                n = [o.detach().float().norm(dim=-1)[..., None] for o in os]
                comp = self.mixer_comp(l, torch.cat(n, 1))
            put("mix", zeros(self.n_mix) if comp is None else comp)
            put("ffn", zeros(self.n_ffn_groups) if not on or not act.shape[1] else self.dense_comp(act) if self.is_dense(l) else
                F.pad(act, (0, self.n_ffn_groups - act.shape[1])))
            for k, part in (("mixn", "mixer"), ("ffnn", "ffn")):
                w = self._wrote(l, part, got, T) if on else None
                put(k, zeros() if w is None else w.norm(dim=-1))
        if t.rec.keep_resid:
            put("resid", self.mean(x))
            put("read", self.read(x))

    def _wrote(self, l, part, got, T):
        """What a part of the layer added to the streams' mean [T, D]."""
        pieces = {}
        for look, x in got.get(part, ()):                           # (several in one layer add up)
            x = x.reshape(-1, self.D) if x.numel() == (look.b - look.a) * self.D else self._out[l].rows(x).mean(1)
            pieces[look.a] = pieces[look.a] + x if look.a in pieces else x
        for (look, x), (_, w) in zip(got.get(part + "_wrote", ()), got.get(part + "_share", ())):
            x = x.reshape(-1, self.D) * w.reshape(look.b - look.a, -1).mean(1, keepdim=True)
            pieces[look.a] = pieces[look.a] + x if look.a in pieces else x
        return torch.cat([pieces[a] for a in sorted(pieces)]).float() if pieces else None


class _Tape:
    """What a pass with gradients keeps for the way back besides the values between the layers."""

    def __init__(self, loan, wide):
        self.loan, self.wide, self.at, self.hold = loan, wide, None, None

    def back(self, model, k, names):
        """On the way back piece k begins (for its first text): its matrices stay expanded until the next one does."""
        model.store.scan = self.wide
        if self.at != k:
            self.at, self.hold = k, None
            self.hold = model.W.hold(names)


class _Plain:
    """What a text's look needs on the way back, without what would lead to the graph."""

    def __init__(self, t):
        self.by_layer, self.off, self.note, self.wants = t.by_layer, t.off, t.note, t.wants


def _chain(fs):
    def f(_, x):
        was = x
        for g in fs:
            y = g(x)
            x = x if y is None else y
        return None if x is was else x
    return f
