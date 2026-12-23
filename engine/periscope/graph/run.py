"""Runs a graph that llama.cpp recorded, in PyTorch.

    program = Program(step.graph)                                    # once per topology
    out = run(program, weights, step.blob, state, device)            # {tensor id: value}: the logits
    logits = out[program.logits]

What ggml means: every tensor lives in the memory of a root (itself, or the tensor it is a view of), operations run in
order, and one whose result is a view writes into its root. `Program` works out once what that comes to: which operations
the result needs, how each view is had from its root (a reshape, a permutation, a slice), when a value is last used, and
where one layer ends and the next begins. `run` then only calls prepared functions, one per operation.

Segments. `program.segments` is the whole program in pieces: what comes before the layers, each layer, what comes after.
Between two of them few values are alive (the residual stream, or several). `run(..., start=seg.start, stop=seg.stop,
live=...)` runs a piece: `live` is what the piece before it returned. The values that all layers share (masks, positions)
are worked out in the first piece.

Gradients. With grad=True nothing is written in place and every result can be differentiated: with respect to the live
values that go in and to weights that learn (a wrapper with trainable parts, or a plain tensor). `state` is then left as it
was. `walk_back` goes back through a whole text piece by piece, so only one layer's graph is ever in memory.

Caches. llama.cpp works with all the room its caches have. Where it can be shown that empty cells have no influence they are
left out: caches, masks and attention patterns are then only as long as the text needs (32, 64, 128, 256 or all cells) and grow
with it.

Weights are asked for by name. `FileWeights` reads them from the model's file, a little ahead of the work."""
from __future__ import annotations

import math
import re
from collections.abc import MutableMapping

import numpy as np
import torch

from . import ops
from .ops import DTYPES, INT, SIZES, Node, whole

VIEWS = {"VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "NONE"}
NUMPY = {"f32": np.float32, "f16": np.float16, "f64": np.float64, "i32": np.int32, "i64": np.int64, "i8": np.int8,
         "i16": np.int16}
LAYER = re.compile(r"(?:^|\.)blk\.(\d+)\.")       # the layer in a weight's name, and in a cache's
CACHE = re.compile(r"_l(\d+)$")
TURN = re.compile(r"^cache_.*rot_l\d+$")          # a fixed rotation llama.cpp makes itself, next to the weights


def hadamard(n):
    """llama.cpp's rotation for compressed caches: +-1 / sqrt(n), its own inverse."""
    h = torch.full((1, 1), 1 / math.sqrt(n))
    while len(h) < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h


# ---------------------------------------------------------------------- views
def natural(ne, size):
    nb = [size]
    for n in ne[:3]:
        nb.append(nb[-1] * n)
    return nb


def is_natural(t):
    """Whether a tensor's numbers follow each other in memory in the order of its shape."""
    if t["type"] not in SIZES:                     # quantized: only weights are, as they are in the file
        return True
    at = SIZES[t["type"]]
    for n, b in zip(t["ne"], t["nb"]):
        if n != 1 and b != at:
            return False
        at *= n
    return True


def view_of(root, shape, stride, off):
    """How to get a view from its root: (function or None when it is the root itself, how: "same", "reshape", "slices" or
    "strides"). root and shape: torch shapes; stride and off count numbers. Except for "strides" the function is made of
    reshape, narrow and permute only, which every device does without copying."""
    shape, total = tuple(shape), math.prod(root)
    if math.prod(shape) == 0:
        return (lambda t: t.reshape(-1)[:0].reshape(shape)), "reshape"
    dims = [(n, s, d) for d, (n, s) in enumerate(zip(shape, stride)) if n > 1]
    at, plain = 1, off == 0 and math.prod(shape) == total
    for n, s, _ in reversed(dims):
        plain = plain and s == at
        at *= n
    if plain:
        return (None, "same") if shape == tuple(root) else ((lambda t: t.reshape(shape)), "reshape")
    dims.sort(key=lambda x: -x[1])
    steps = [s for _, s, _ in dims]
    if any(a % b or a == b for a, b in zip(steps, steps[1:])) or (steps and steps[-1] < 1):
        return _strides(shape, stride, off), "strides"
    # the root as a block of factors, so that each axis of the view is a slice of one of them
    top = steps[0] if steps else total
    first, span = 0, total // top * top
    sizes = [span // top] + [a // b for a, b in zip(steps, steps[1:])] + ([steps[-1]] if steps else [])
    digits, rest = [], off
    for s in steps:
        digits.append(rest // s)
        rest %= s
    digits.append(rest)
    want = [n for n, _, _ in dims] + [1]
    if not steps:
        sizes, digits = [1, total], [0, off]
        want, dims = [1, 1], []
    if any(d + w > n for d, w, n in zip(digits, want, sizes)):                      # starts in the middle of a row
        if not steps or off + dims[0][0] * top > total:
            return _strides(shape, stride, off), "strides"
        first, span = off, dims[0][0] * top
        sizes[0], digits = dims[0][0], [0] * len(digits)
        if any(w > n for w, n in zip(want, sizes)):
            return _strides(shape, stride, off), "strides"
    if sizes[-1] == 1 and len(sizes) > 1:                                           # numbers next to each other
        sizes, digits, want = sizes[:-1], digits[:-1], want[:-1]
    where = {d: k for k, (_, _, d) in enumerate(dims)}
    spare = [k for k in range(len(sizes)) if k >= len(dims)]
    while len(sizes) < 4:
        spare.append(len(sizes))
        sizes, digits, want = sizes + [1], digits + [0], want + [1]
    order = [where[d] if d in where else spare.pop(0) for d in range(4)]
    cuts = [(k, d, w) for k, (d, w, n) in enumerate(zip(digits, want, sizes)) if w != n]
    order = None if order == list(range(len(sizes))) else order
    part = None if first == 0 and span == total else (first, span)
    shaped = part is None and tuple(sizes) == tuple(root)
    last = len(sizes) == 5                                                          # one number of each row: drop that axis

    def f(t):
        if part is not None:
            t = t.reshape(-1).narrow(0, *part)
        if not shaped:
            t = t.reshape(sizes)
        for c in cuts:
            t = t.narrow(*c)
        if last:
            t = t.select(4, 0)
        return t if order is None else t.permute(order)
    return f, "slices"


def _strides(shape, stride, off):
    def f(t):                                      # as_strided counts from the start of the memory, not of the tensor
        t = t.contiguous()
        return t.as_strided(shape, stride, off + t.storage_offset())
    return f


# ---------------------------------------------------------------------- one step
class Step:
    """What belongs to one step and to no layer: the inputs on the device, tables worked out from them, who goes to which
    expert. It travels from piece to piece inside `Live`."""

    def __init__(self, program, weights, blob, state, device, least=None):
        """least: {cache: how many cells it has at least}, for a step whose text goes on before it is over."""
        self.base = self.program = program
        self.least = least or {}
        self.weights, self.blob, self.state = weights, blob, state
        self.device = torch.device(device)
        self.made, self.sent, self.picked, self.new, self.back = {}, {}, None, {}, False
        self.meets, self.met = False, None         # see run_many
        self.program = program.fit(self, state)

    def cells(self):
        """{cache: how many cells it has in this step}, for `least`."""
        p = self.program
        return {p.keys[r]: ne[axis] for r, (_, ne, axis) in p.kept.items()}

    def host(self, i):
        """Input i as it came, but for the cells that are left out."""
        t = self.base.tensors[i]
        n = math.prod(t["ne"])
        if not n or not t.get("size", 1):          # nothing in it, or nothing that counts
            a = np.zeros(t["ne"][::-1], NUMPY[t["type"]])
        else:
            a = np.frombuffer(self.blob, NUMPY[t["type"]], n, t["at"]).reshape(t["ne"][::-1])
        k = self.program.known.get(i)
        if k is None:
            return a
        size, keep, spare = k
        if keep is None:                           # a mask: its first cells
            return a if a.shape[-1] == size else np.ascontiguousarray(a[..., :size])
        if size == keep:
            return a
        cell = a % size
        return a // size * keep + (np.where(cell == size - 1, keep - 1, cell) if spare else cell)

    def input(self, i):
        x = self.sent.get(i)
        if x is None:
            t = self.program.tensors[i]
            a = self.host(i)
            x = torch.from_numpy(a.astype(np.int64) if t["type"] in INT else np.array(a)).to(self.device, DTYPES[t["type"]])
            self.sent[i] = x
        return x

    def numpy(self, i, value):
        """Tensor i on the CPU. Inputs are there already, so asking for one doesn't make a GPU finish its work."""
        t = self.program.tensors[i]
        r = t.get("view", i)
        if self.program.use[r] == "input" and r not in self.program.written:
            a = self.host(r)
            return np.lib.stride_tricks.as_strided(a.reshape(-1)[t.get("offs", 0) // a.itemsize:], t["ne"][::-1],
                                                   t["nb"][::-1], writeable=False)
        return value.detach().cpu().numpy()

    def once(self, key, make):
        r = self.made.get(key)
        if r is None:
            r = self.made[key] = make()
        return r

    def groups(self, i, ids, shape):
        p = self.picked
        if p is None or p[0] != i or p[1] is not ids:
            p = self.picked = i, ids, ops.group(ids.reshape(shape))
            self.ahead(None, i, [e for es, _ in p[2].parts for e in es])
        return p[2]

    def ahead(self, p, ids=None, picks=()):
        """Tells weights that are read from a file what operation p and those after it will want, or the first one that
        goes by `ids`, now that the picks are known: reading and computing then overlap."""
        tell = getattr(self.weights, "coming", None)
        if tell is not None:
            tell(self.base.coming(p, self.back, ids, picks), self.base.wide)

    def load(self, i):
        t = self.program.tensors[i]
        x = self.state.get(self.program.keys[i])
        shape = t["ne"][::-1]
        if x is None:
            return torch.zeros(shape, dtype=DTYPES[t["type"]], device=self.device)
        if x.numel() != math.prod(shape):          # a cache that has to grow
            _, ne, axis = self.program.kept.get(i) or self.base.longest(i)
            old = [-1 if d == axis else n for d, n in enumerate(ne)][::-1]
            y = torch.zeros(ne[::-1], dtype=x.dtype, device=x.device)
            x = x.reshape(old)
            y.narrow(3 - axis, 0, x.shape[3 - axis]).copy_(x)
            x = y.reshape(shape)
        return x


class Live(dict):
    """{tensor id: value}: what is alive between two operations. `step`: what the step's pieces share."""
    step: Step | None = None

    def cut(self, grad=True):
        """The same values with no history; with `grad` they collect gradients."""
        r = Live({k: v.detach().requires_grad_(grad and v.is_floating_point()) for k, v in self.items()})
        r.step = self.step
        return r


class Segment:
    """A piece of a program: operations [start, stop) of `program.order`. weights: the names it needs. live_in: values made
    before it that it uses. live_out: values it makes that are used after it. layer: its number in the file, or None."""
    __slots__ = ("start", "stop", "layer", "weights", "states", "live_in", "live_out")

    def __init__(self, start, stop, layer=None):
        self.start, self.stop, self.layer = start, stop, layer

    def __repr__(self):
        return f"Segment({self.start}, {self.stop}, layer={self.layer}, in={self.live_in}, out={self.live_out})"


# ---------------------------------------------------------------------- the program
class Program:
    """A recorded graph, prepared.

    tensors   the recording's tensors, by id
    order     ids of the operations that run, in order (views are no operations; what the results don't need is left out)
    at        {id: its place in `order`}
    outputs   ids of what a whole run returns; logits: the one with the logits (None when there is none)
    segments  the pieces: [before the layers, *layers, after them]; layers: only the layers
    cuts      where the pieces meet: the first operation of every piece after the first
    weights   names of all weights it reads; states: keys of what lives on from step to step"""

    def __init__(self, graph, keep=(), trim=True):
        self.graph, self.tensors, self.id = graph, graph["tensors"], graph.get("id")
        T = self.tensors
        self.root = [t.get("view", t["i"]) for t in T]
        self.use = [self._use(t) for t in T]
        self.keys = self._keys()
        self.leaf = [t["op"] == "NONE" and "view" not in t for t in T]
        real = [t["i"] for t in T if t["op"] not in VIEWS]
        self.logits = graph["logits"] if "logits" in graph else \
            next((t["i"] for t in reversed(T) if t["name"] == "result_output"), None)
        last = self.logits if self.logits is not None else (real[-1] if real else None)
        self.outputs = [i for i in dict.fromkeys([last, *keep]) if i is not None]
        self._uses(real)
        self._arrange()
        self.at = {i: p for p, i in enumerate(self.order)}
        self._views, self._units, self._last, self._spans, self._need = {}, {}, self._ends(), None, None
        self._touched = {self.root[i]: p for p, i in enumerate(self.order) if "view" in T[i]}     # last written to
        self._cut()
        # caches: only the part a text fills is kept and looked at, where it can be shown that the rest has no influence
        self.base, self.fits, self.known, self.kept = self, {}, {}, {}
        self.cells = find_cells(self) if trim else []
        self.cells += find_ends(self, {r for c in self.cells for r in (*c.roots, *c.slots)}) if trim else []
        if self.cells:
            self.within = {r: [] for c in self.cells for r in (*c.roots, *c.parts)}
            for t in T:
                if "view" in t and self.root[t["i"]] in self.within:
                    self.within[self.root[t["i"]]].append(t["i"])

    def fit(self, step, state):
        """This program for caches as long as this step needs them (itself when there is nothing to leave out)."""
        if not self.cells:
            return self
        sizes = tuple(c.needed(self, step, state) for c in self.cells)
        p = self.fits.get(sizes)
        if p is None:
            p = self.fits[sizes] = shorten(self, sizes)
        return p

    # ---- what the leaves are
    def _use(self, t):
        if t["op"] != "NONE" or "view" in t:
            return None
        if t.get("use") == "input":
            return "input"
        if TURN.match(t["name"]) and t["ne"][0] == t["ne"][1]:
            return "turn"
        return "weight" if t.get("use") == "weight" else "state"

    def _keys(self):
        """{id: the name a state goes by}. Models with several caches give them the same names, so the size is part of it."""
        keys, have = {}, {}
        for t in self.tensors:
            if self.use[t["i"]] == "state":
                k = f"{t['name']} [{', '.join(str(n) for n in t['ne'][:2])}]"
                have[k] = have.get(k, 0) + 1
                keys[t["i"]] = k if have[k] == 1 else f"{k} #{have[k]}"
        return keys

    def is_state(self, i):
        return self.use[i] == "state"

    # ---- which operations run

    def _nothing(self, i):
        """Writes that write no number (llama.cpp mixes embeddings into the tokens' this way: usually none)."""
        t = self.tensors[i]
        return "view" in t and 0 in self.tensors[t["src"][0]]["ne"]

    def _uses(self, real):
        T, root = self.tensors, self.root
        need = {root[i] for i in self.outputs}
        alive = []
        for i in reversed(real):
            r = root[i]
            if (r in need or self.is_state(r)) and not self._nothing(i):
                alive.append(i)
                need.add(r)
                need.update(root[j] for j in self.reads(i))
        self.order = alive[::-1]
        self.dead = set(real) - set(alive)
        self.written = {root[i] for i in self.order if "view" in T[i]}

    def sources(self, i):
        """The ids operation i reads, -1 for one it leaves out. A target it only writes to doesn't count."""
        t = self.tensors[i]
        return t["src"][:{"CPY": 1, "SET_ROWS": 2, "FILL": 0}.get(t["op"])]

    def reads(self, i):
        return [j for j in self.sources(i) if j >= 0]

    # ---- layers
    def _number(self, r):
        """The layer in the name of a weight or a cache."""
        m = {"weight": LAYER, "state": CACHE}[self.use[r]].search(self.tensors[r]["name"]) if self.use[r] in ("weight", "state") else None
        return int(m[1]) if m else None

    def _owners(self):
        """{operation: the number of the layer it belongs to}: whose weights it reads or whose cache it writes. None for
        most. (Models that run a layer several times number their caches by the times: those say nothing.)"""
        def number(roots, use):
            return max((n for r in roots if self.use[r] == use and (n := self._number(r)) is not None), default=None)
        own = {i: number([self.root[j] for j in self.reads(i)], "weight") for i in self.order}
        kept = {i: number([self.root[i]], "state") for i in self.order}
        if {n for n in kept.values() if n is not None} <= set(own.values()):
            own = {i: kept[i] if own[i] is None else own[i] for i in own}
        return own

    def _arrange(self):
        """Puts the operations in the order of the layers. llama.cpp works some things out early (what a later layer looks
        up, an empty memory for each layer): they move to the layer they belong to. What no layer had a part in and several
        use (masks, positions, an embedding for all layers) comes first, with the token embedding. A layer that runs more
        than once has a place for every time."""
        root, own = self.root, self._owners()
        layers = sorted({l for l in own.values() if l is not None})
        level, made, touched, users = {}, {}, {}, {}        # of operations; of roots: made at, last touched at, used by
        for i in self.order:
            reads, r = {root[j] for j in self.reads(i)}, root[i]
            after = [made.get(x) for x in reads] + [touched.get(x) for x in {*reads, r} & self.written]
            at = max((x for x in after if x is not None), default=None)
            if own[i] is not None:
                k = at or 0
                while k < len(layers) and layers[k] != own[i]:
                    k += 1
                if k == len(layers):
                    layers.append(own[i])
                at = k
            level[i] = at
            if at is not None:
                made[r] = at
                for x in {*reads, r} & self.written:
                    touched[x] = at
            for x in reads:
                users.setdefault(x, []).append(i)
        self.shared = set()
        for i in reversed(self.order):
            if level[i] is None:
                to = {level[u] for u in users.get(i, ())}
                if len(to - {-1}) > 1:
                    self.shared.add(i)
                level[i] = to.pop() if len(to) == 1 and not self._general(i) and root[i] not in self.written else -1
        self.order.sort(key=level.get)
        self.own, self.level, self.names = own, level, layers

    def _general(self, i):
        """Whether operation i reads a weight that belongs to no layer."""
        return any(self.use[self.root[j]] == "weight" and not LAYER.search(self.tensors[self.root[j]]["name"])
                   for j in self.reads(i))

    def longest(self, r):
        """What `kept` says about cache r, at its full length: for a state that a shorter program left behind."""
        for c in find_cells(self) if not self.cells else self.cells:
            if r in c.roots:
                return c.size, *c.roots[r]
        raise ValueError(f"The memory {self.keys[r]} has another size than this graph's")

    def _ends(self):
        """The place in `order` of the last operation that uses each root's value (made by an operation)."""
        last = {}
        for p, i in enumerate(self.order):
            for j in (*self.reads(i), i):
                last[self.root[j]] = p
        for i in self.outputs:
            last[self.root[i]] = len(self.order)
        return last

    def _kept(self, r):
        """Whether a root's value has to be handed on from piece to piece: not when it can be had again (weights, inputs,
        state), unless an operation wrote to it."""
        return not self.leaf[r] or r in self.written

    def live(self, p):
        """Ids of the values alive in front of operation number p."""
        if self._spans is None:
            first = {}
            for k, i in enumerate(self.order):
                first.setdefault(self.root[i], k)
            self._spans = [(k, self._last[r], r) for r, k in first.items() if self._kept(r)]
        return [r for a, b, r in self._spans if a < p <= b]

    def bytes(self, i):
        t = self.tensors[i]
        return math.prod(t["ne"]) * SIZES[t["type"]]

    def _cut(self):
        """Where one layer ends and the next begins: between the last operation with something of the one and the first with
        something of the other, where the fewest numbers are alive (the residual stream, before the next layer's norm)."""
        N, spans = len(self.order), {}
        for p, i in enumerate(self.order):
            if self.own[i] is not None:
                spans.setdefault(self.level[i], [p, p])[1] = p
        spans = sorted((a, b, self.names[k]) for k, (a, b) in spans.items())
        size = [0] * (N + 2)                       # alive in front of each operation, without what all layers share
        first = {}
        for p, i in enumerate(self.order):
            first.setdefault(self.root[i], p)
        for r, p in first.items():
            if self._kept(r) and r not in self.shared:
                size[p + 1] += self.bytes(r) + 1
                size[min(self._last[r], N) + 1] -= self.bytes(r) + 1
        for p in range(1, N + 1):
            size[p] += size[p - 1]
        cuts = [N]
        if spans:
            head = sum(self.level[i] == -1 for i in self.order)
            tail = min((p for p, i in enumerate(self.order) if p > spans[-1][1] and self._general(i)), default=N)
            gaps = [(head, spans[0][0])] + [(x[1] + 1, y[0]) for x, y in zip(spans, spans[1:])] + [(spans[-1][1] + 1, tail)]
            cuts = [min(range(lo, hi + 1), key=lambda p: (size[p], p)) for lo, hi in gaps]
        at = [0] + cuts + [N]
        self.segments = [Segment(a, b, l) for a, b, l in zip(at, at[1:], [None] + [l for _, _, l in spans] + [None])]
        self.layers = self.segments[1:-1]
        for s in self.segments:
            self._about(s)
        self.weights = list(dict.fromkeys(w for s in self.segments for w in s.weights))
        self.states = list(dict.fromkeys(w for s in self.segments for w in s.states))

    def _about(self, s):
        T, root, names, states, used, made = self.tensors, self.root, {}, {}, {}, {}
        for i in self.order[s.start:s.stop]:
            for j in (*self.reads(i), i):
                r = root[j]
                if self.use[r] == "weight":
                    names[T[r]["name"]] = 1
                elif self.use[r] == "state":
                    states[self.keys[r]] = 1
                if self._kept(r):
                    used[r] = 1
            made[root[i]] = 1
        before = set(self.live(s.start))
        s.weights, s.states = list(names), list(states)
        s.live_in = [r for r in used if r in before]
        s.live_out = [r for r in made if self._kept(r) and self._last[r] >= s.stop]

    def plain(self):
        """Names of the weights that no operation takes as a matrix, but only as numbers."""
        T = self.tensors
        return set(self.weights) - {T[T[i]["src"][0]]["name"] for i in self.order if T[i]["op"] in ops.WEIGHTY}

    def follows(self):
        """Whether a layer can take the words of one step and then those of the next before the layer after it has seen any:
        no piece needs what a later one leaves behind. (Layers may share a cache, where each step sees its own cells.)"""
        used, wrote = {}, {}
        for k, s in enumerate(self.segments):
            for i in self.order[s.start:s.stop]:
                if self.is_state(self.root[i]):
                    wrote[self.root[i]] = k
                for r in (self.root[i], *(self.root[j] for j in self.reads(i))):
                    if self.is_state(r):
                        used.setdefault(r, set()).add(k)
        shared = {r for c in self.cells if not c.whole for r in c.roots}
        return all(len(at) == 1 or r in shared and min(at) >= wrote.get(r, 0) for r, at in used.items())

    @property
    def cuts(self):
        return [s.start for s in self.segments[1:]]

    # ---- what is multiplied with, for weights that are read from a file while the program runs
    def _products(self):
        """For each piece [(operation, weight, how many experts, the ids they are picked by, whether nearly all will be)]."""
        T, out = self.tensors, []
        for s in self.segments:
            out.append([])
            for p in range(s.start, s.stop):
                t = T[self.order[p]]
                if t["op"] not in ("MUL_MAT", "MUL_MAT_ID") or self.use[self.root[t["src"][0]]] != "weight":
                    continue
                w = T[self.root[t["src"][0]]]
                if t["op"] == "MUL_MAT":           # (three axes: a matrix for each head, read one by one)
                    out[-1].append((p, w["name"], w["ne"][2] if w["ne"][2] > 1 else 0, None, True))
                else:
                    picks = T[t["src"][2]]["ne"]
                    out[-1].append((p, w["name"], w["ne"][2], t["src"][2], picks[0] * picks[1] >= 4 * w["ne"][2]))
        self._ahead = {}
        self.wide = any(x[4] and x[3] is not None for piece in out for x in piece)
        return out

    def coming(self, p, back=False, ids=None, picks=()):
        """The matrices that operations p and after multiply with, in this piece and the next two (`back`: the two before
        it): names, and (name, expert) for each expert that is certain, or nearly so because there are many tokens. With
        `ids` it begins at the first operation that goes by these picks."""
        base, key = self.base, (p, back)
        if base._need is None:
            base._need = base._products()
        if ids is None and key in base._ahead:
            return base._ahead[key]
        if ids is not None:
            p = next(x[0] for piece in base._need for x in piece if x[3] == ids)
        k = max(i for i, s in enumerate(base.segments) if s.start <= p)
        names = []
        for j in range(k, max(-1, k - 3), -1) if back else range(k, min(k + 3, len(base._need))):
            for at, name, experts, by, many in base._need[j]:
                if j == k and at < p:
                    continue
                if not experts:
                    names.append(name)
                elif j == k and ids is not None and by == ids:
                    names += [(name, e) for e in picks]
                elif many:
                    names += [(name, e) for e in range(experts)]
        if ids is None:
            base._ahead[key] = names
        return names

    # ---- how a tensor is had from its root
    def shape(self, i):
        """torch's shape of tensor i."""
        return tuple(self.tensors[i]["ne"][::-1])

    def memory(self, r):
        """The shape a root is kept in: its own, or with the axes in the order they have in memory (a few operations
        lay their result out differently)."""
        t = self.tensors[r]
        if is_natural(t):
            return self.shape(r), None
        order = sorted(range(4), key=lambda d: (-t["nb"][3 - d], d))
        return tuple(self.shape(r)[d] for d in order), order

    def view(self, i):
        """(function or None, how) for tensor i, from its root."""
        v = self._views.get(i)
        if v is None:
            t, r = self.tensors[i], self.root[i]
            w = self.tensors[r]
            n, z = (1, SIZES[w["type"]]) if w["type"] in SIZES else (w["ne"][0], w["nb"][1])     # n numbers are z bytes
            nb = [b * n // z for b in t["nb"][:0:-1]] + [t["nb"][0] * n // z if n == 1 else 1]
            v = self._views[i] = view_of(self.memory(r)[0], self.shape(i), nb, t.get("offs", 0) * n // z)
        return v

    # ---- turning operations into steps
    def node(self, i, own=False):
        T = self.tensors
        t = T[i]

        def about(j):
            if j < 0:
                return None
            s = T[j]
            return Node(j, s["op"], s["name"], s["type"], self.shape(j), weight=s["name"] if self.use[j] == "weight" else None)
        return Node(i, t["op"], t["name"], t["type"], self.shape(i), t.get("p", ()), [about(j) for j in t["src"]], own)

    def unit(self, a, b, grad):
        """Operations [a, b) as a list of steps, each a function of (values, step) and the values nobody needs after it."""
        u = self._units.get((a, b, grad))
        if u is None:
            u = self._units[a, b, grad] = _Unit(self, a, b, grad)
        return u

    def check(self):
        """Builds everything once: raises `ops.Unsupported` now rather than in the middle of a text."""
        for s in self.segments:
            self.unit(s.start, s.stop, False)
        return self


class _Unit:
    def __init__(self, g, a, b, grad):
        self.steps, self.place = [], {}
        T, root = g.tensors, g.root
        self.have = set(g.live(a))                 # slots that hold a value now
        self.g, self.grad, self.uses = g, grad, []
        later = g._touched
        for p in range(a, b):
            i = g.order[p]
            t, r = T[i], root[i]
            own = not grad and (r in g.written or any(later.get(root[j], -1) > p for j in g.reads(i)))
            node = g.node(i, own)
            if "view" not in t:
                self.compute(node, i)
                self.have.add(i)
            else:
                self.write(node, i, r, t)
            self.place[i] = len(self.steps) - 1
        self.free(b)

    # each step: (function, slots it uses); when a slot is used for the last time it is emptied
    def add(self, fn, uses):
        self.steps.append(fn)
        self.uses.append(uses)

    def read(self, j, raw=False):
        """The slot that holds tensor j, filling it first if need be. raw: a weight as its object, not as numbers."""
        if j < 0:
            return -1
        g, T = self.g, self.g.tensors
        r, n = g.root[j], len(T)
        if r not in self.have:
            t = T[r]
            use = g.use[r]
            if not g.leaf[r]:
                raise RuntimeError(f"{t['name']} is used before it is made")
            if use == "weight":
                name = t["name"]

                def fn(v, s):
                    v[r] = s.weights(name)
            elif use == "input":
                copy = r in g.written

                def fn(v, s):
                    x = s.input(r)
                    v[r] = x.clone() if copy else x
            elif use == "turn":
                size, shape = t["ne"][0], g.shape(r)

                def fn(v, s):
                    v[r] = s.once(("turn", size), lambda: hadamard(size).to(s.device)).view(shape)
            else:
                fn = self.state(r)
            self.add(fn, (r,))
            self.have.add(r)
        if g.use[r] == "weight":
            if raw and r == j:
                return r
            w = n + r
            if w not in self.have:
                shape = g.shape(r)

                def fn(v, s):
                    v[w] = whole(v[r]).reshape(shape)
                self.add(fn, (r, w))
                self.have.add(w)
            src = w
        else:
            src = r
        how, _ = g.view(j)
        if how is None:
            return src
        k = n + n + j                              # views get slots of their own: they are used up at a write to the root
        if k not in self.have:
            def fn(v, s):
                v[k] = how(v[src])
            self.add(fn, (src, k))
            self.have.add(k)
        return k

    def state(self, r):
        grad, name = self.grad, self.g.keys[r]

        def fn(v, s):
            x = s.load(r)
            if not grad:
                s.state[name] = x
            v[r] = x
        return fn

    def call(self, node, i, out):
        """The step that puts operation i's result into slot `out`."""
        g, f, src = self.g, ops.build(node), self.g.sources(i)
        slots = [self.read(j, raw=node.op in ops.WEIGHTY and k == 0) for k, j in enumerate(src)]
        if out == i:
            order = g.memory(i)[1]
            if order is not None or i in g.written:
                inner = f

                def f(*a):
                    x = inner(*a)
                    return (x if order is None else x.permute(order)).contiguous()
        self.add(_call(f, out, slots, node.op in ops.CONTEXT), (*[k for k in slots if k >= 0], out))

    def compute(self, node, i):
        self.call(node, i, i)

    def write(self, node, i, r, t):
        g, grad = self.g, self.grad
        T, n = g.tensors, len(g.tensors)
        slots = None
        if node.op == "SET_ROWS":
            value, ids = self.read(t["src"][0]), self.read(t["src"][1])
            uses = (value, ids)
            ask = t["src"][1]
            if g.use[ask] == "input" and ask not in g.written and g.shape(i)[:2] == (1, 1):
                rows = g.shape(i)[2]

                def slots(s):
                    return s.once(("rows", ask, rows), lambda: ops.in_a_row(s.host(ask), rows))
        else:
            value = 3 * n + i
            self.call(node, i, value)
            ids, uses = None, (value,)
        if r not in self.have:                     # written before it is read
            self.read(r)
        dt, how = DTYPES[T[r]["type"]], g.view(i)[0]
        shape, full = g.memory(r)[0], g.view(i)[1] in ("same", "reshape") and math.prod(g.shape(i)) > 0
        name = g.keys[r] if g.is_state(r) else None
        if grad:
            if ids is not None:
                def fn(v, s):
                    x, run_ = v[value].to(dt), slots and slots(s)
                    if full:
                        w = v[r] if how is None else how(v[r])
                        v[r] = (ops.set_run(w, x, run_, True) if run_ else ops.set_rows(w, x, v[ids], True)).reshape(shape)
                    else:
                        w = v[r].contiguous().clone()
                        ops.set_rows(w if how is None else how(w), x, v[ids], False)
                        v[r] = w
                    if name:
                        s.new[name] = v[r]
            else:
                def fn(v, s):
                    if full:
                        v[r] = v[value].to(dt).reshape(shape)
                    else:
                        w = v[r].contiguous().clone()
                        how(w).copy_(v[value])
                        v[r] = w
                    if name:
                        s.new[name] = v[r]
        elif ids is not None:
            def fn(v, s):
                w, run_ = v[r], slots and slots(s)
                w = w if how is None else how(w)
                if run_:
                    ops.set_run(w, v[value], run_, False)
                else:
                    ops.set_rows(w, v[value].to(dt), v[ids], False)
        else:
            def fn(v, s):
                w = v[r]
                (w if how is None else how(w)).copy_(v[value])
        self.add(fn, (*uses, r))
        for j in [k for k in self.have if k >= 2 * n and g.root[k - 2 * n] == r and k < 3 * n]:
            self.have.discard(j)                   # views of what was there before

    def free(self, b):
        g, n, last = self.g, len(self.g.tensors), {}
        for k, used in enumerate(self.uses):
            for s in used:
                last[s] = k
        gone = [[] for _ in self.steps]
        for s, k in last.items():
            if s >= n or not g._kept(s) or g._last[s] < b:
                gone[k].append(s)
        self.steps = list(zip(self.steps, map(tuple, gone)))


def _call(f, out, slots, context):
    """The step that calls f. The usual numbers of sources are spelled out: this runs thousands of times per word."""
    if -1 in slots or len(slots) > 3:
        def fn(v, s):
            a = [None if k < 0 else v[k] for k in slots]
            v[out] = f(s, *a) if context else f(*a)
    elif context:
        if len(slots) == 1:
            a, = slots

            def fn(v, s):
                v[out] = f(s, v[a])
        elif len(slots) == 2:
            a, b = slots

            def fn(v, s):
                v[out] = f(s, v[a], v[b])
        elif len(slots) == 3:
            a, b, c = slots

            def fn(v, s):
                v[out] = f(s, v[a], v[b], v[c])
        else:
            def fn(v, s):
                v[out] = f(s)
    elif len(slots) == 1:
        a, = slots

        def fn(v, s):
            v[out] = f(v[a])
    elif len(slots) == 2:
        a, b = slots

        def fn(v, s):
            v[out] = f(v[a], v[b])
    elif len(slots) == 3:
        a, b, c = slots

        def fn(v, s):
            v[out] = f(v[a], v[b], v[c])
    else:
        def fn(v, s):
            v[out] = f()
    return fn


# ---------------------------------------------------------------------- caches as large as the text, not as the context
ROOM = (32, 64, 128, 256)                          # llama.cpp itself goes in steps of 256 cells
KEEP_AXES = {"ABS", "SGN", "NEG", "STEP", "TANH", "ELU", "RELU", "SIGMOID", "GELU", "GELU_ERF", "GELU_QUICK", "SILU", "HARDSWISH",
             "HARDSIGMOID", "EXP", "EXPM1", "SOFTPLUS", "FLOOR", "CEIL", "ROUND", "TRUNC", "SQR", "SQRT", "LOG", "SIN", "COS",
             "XIELU", "LEAKY_RELU", "SCALE", "CLAMP", "CONT", "DUP", "CPY"}


class Cells:
    """Caches that are filled through the same slots and seen through the same masks. roots: {cache: (its shape in memory,
    the axis of its cells)}, all `size` cells long, of which the graph reads the first `seen`. parts: {tensor: the axis of
    the cells}. masks and slots: the inputs that say which cells can be seen, and which are written (True: number by
    number, in a cache with a row for each number instead of each cell). whole: all of `seen` is looked at. rows: views of a
    whole cache, from which single cells are taken. spare: slots that name the last cell when there is nothing to write
    (llama.cpp writes something there that is never looked at): that cell is then the last one kept."""

    def __init__(self, size, seen, whole=False):
        self.size, self.seen, self.roots, self.parts, self.masks, self.slots = size, seen, {}, {}, set(), {}
        self.whole, self.rows, self.spare = whole, set(), set()

    def needed(self, g, step, state):
        """(cells to look at, cells to keep) for this step: what is in use, rounded up so that few programs are needed."""
        n, spare = 0, False
        for i, single in self.slots.items():
            a = step.host(i)
            a = a % self.size if single else a
            if i in self.spare:
                real = a[a != self.size - 1]
                a, spare = real, spare or real.size < a.size
            if a.size:
                n = max(n, 1 + int(a.max()))
        for i in self.masks:
            a = step.host(i)
            if a.size:
                open_ = np.flatnonzero((a > -np.inf).reshape(-1, a.shape[-1]).any(0))
                n = max(n, 1 + int(open_[-1])) if len(open_) else n
        if self.whole:                             # (cells written further on are kept too)
            n = min(-(-(max(self.seen, n) + spare) // ROOM[-1]) * ROOM[-1], self.size)
        else:
            n = min(next((k for k in ROOM if k >= n), self.seen), self.seen)
        have = max((x.numel() * self.size // math.prod(g.shape(r)) for r in self.roots
                    if (x := state.get(g.keys[r])) is not None), default=0)
        have = max(have, *(step.least.get(g.keys[r], 0) for r in self.roots))
        return self.seen if self.whole else n, max(n, have)


def _axis(ne, d, view, off):
    """Where axis d of a tensor laid out as `ne` is in a view of it (ne and steps in numbers), as (axis, length), None if the
    view cuts it up or doesn't start at its first cell."""
    step = math.prod(ne[:d])
    whole_, found = step * ne[d], None
    for k, (n, s) in enumerate(zip(*view)):
        if n == 1:
            continue
        if s == step and n <= ne[d] and found is None:
            found = k
        elif not (s < step and n * s <= step or s >= whole_ and s % whole_ == 0):
            return None
    return None if found is None or off % whole_ // step else found


def find_cells(g):
    """The caches of a program whose unused end can be left out: every use of them goes through a softmax with a mask, so
    cells that no token may see have no influence at all. A cache that is used in any other way stays as it is."""
    T, root = g.tensors, g.root
    axis, zero, group, bad, lay = {}, set(), {}, set(), {}        # axis, group: of tensors; zero: nothing in unseen cells

    def find(r):
        while group[r] != r:
            r = group[r]
        return r

    def join(a, b):
        for x in (a, b):
            group.setdefault(x, x)
        group[find(a)] = find(b)

    def steps(t, r):
        z = SIZES[T[r]["type"]]
        return (t["ne"], [b // z for b in t["nb"]]), t.get("offs", 0) // z

    def look(j):
        """(axis, owner) of the cells in tensor j, None: it has none."""
        r = root[j]
        if r not in axis:
            return None
        if j == r and r not in lay:
            return axis[r]
        view, off = steps(T[j], r)
        d = _axis(lay.get(r, T[r]["ne"]), axis[r], view, off)
        if d is None:
            bad.add(r)
        elif j not in seen:
            seen[j] = d
        return d
    seen, flat = {}, {}
    # caches written row by row through an input of slots
    for i in g.order:
        t, r = T[i], root[i]
        if t["op"] == "SET_ROWS" and g.is_state(r):
            slots, ne = t["src"][1], T[r]["ne"]
            if ne[2] * ne[3] != 1 or t.get("offs", 0) or g.use[root[slots]] != "input" or slots != root[slots]:
                continue
            if t["ne"][:2] == ne[:2]:
                d = 1
            elif t["ne"][0] == 1 and t["ne"][1] == ne[0] * ne[1]:
                d, lay[r] = 0, [ne[1], ne[0], 1, 1]            # (kept the other way round: a row for each number)
            else:
                continue
            if r in axis and axis[r] != d or flat.get(slots, d) != d:
                bad.update((r, slots))
            axis[r], flat[slots] = d, d
            join(r, slots)
    masks, handled = set(), set()

    def mask(j, n):
        """The input a mask comes from, through copies only."""
        chain = []
        while True:
            r = root[j]
            if T[j]["ne"][0] != n or T[j]["nb"][1] != T[j]["ne"][0] * SIZES[T[j]["type"]] and T[j]["ne"][1] > 1 or T[j].get("offs", 0):
                return None
            chain += [j, r]
            if g.use[r] == "input":
                return r, chain
            if T[r]["op"] not in ("CONT", "DUP", "CPY") or g.leaf[r]:
                return None
            j = T[r]["src"][0]
    for i in g.order:
        t, op, r = T[i], T[i]["op"], root[i]
        src = g.sources(i)
        if op == "SET_ROWS" and r in axis:
            if look(src[0]) is not None:
                bad.add(r)
            handled.add((i, src[1]))
            continue
        d = [look(j) if j >= 0 else None for j in src]
        if all(x is None for x in d):
            continue
        who = [root[j] for j, x in zip(src, d) if x is not None]
        for x in who:
            join(who[0], x)
        out = None
        if "view" in t:
            pass
        elif op in KEEP_AXES:
            out = d[0]
            if t["ne"] != T[src[0]]["ne"]:         # copied into another shape
                nb = natural(t["ne"], 1)
                out = _axis(T[src[0]]["ne"], d[0], (t["ne"], nb), 0)
            if out is not None and root[src[0]] in zero and op in ("CONT", "DUP", "CPY", "ABS", "NEG", "RELU", "SCALE") and \
                    not (op == "SCALE" and any(t["p"][1:2])):
                zero.add(i)
        elif op in ("ADD", "SUB", "MUL", "DIV"):
            if d[0] is not None and (d[1] == d[0] or d[1] is None and T[src[1]]["ne"][d[0]] == 1):
                out = d[0]
                if op == "MUL" and any(root[j] in zero for j in src) or op == "DIV" and root[src[0]] in zero and d[1] is None:
                    zero.add(i)
        elif op == "SOFT_MAX" and d[0] == 0 and len(src) > 1 and src[1] >= 0:
            m = mask(src[1], t["ne"][0])
            if m:
                masks.add(m[0])
                for x in m[1]:
                    if root[x] == x:
                        axis[x] = 0
                        join(x, who[0])
                handled.add((i, src[1]))
                out = 0
                zero.add(i)
        elif op == "MUL_MAT" and len([j for j in src if j >= 0]) == 2:
            a, b = d
            if a == 0 and b == 0:
                if root[src[0]] in zero or root[src[1]] in zero:
                    handled.update((i, j) for j in src)
                    continue
            elif a == 1 and b is None:
                out = 0
            elif a is None and b == 1:
                out = 1
            elif a in (2, 3) and a == b:
                out = a
        if out is None:
            bad.add(who[0])
            continue
        axis[i] = out
        join(i, who[0])
        handled.update((i, j) for j in src)
    # whoever looks at such a tensor without being understood spoils it
    for i in g.order:
        for j in g.reads(i):
            if root[j] in axis and (i, j) not in handled:
                bad.add(root[j])
    for i in g.outputs:
        if root[i] in axis:
            bad.add(root[i])
    spoilt = {find(x) for x in bad if x in group}
    out = {}
    for r in group:
        k = find(r)
        if k not in spoilt:
            out.setdefault(k, []).append(r)
    found = []
    for rs in out.values():
        caches = [r for r in rs if g.is_state(r)]
        sizes = {lay.get(r, T[r]["ne"])[axis[r]] for r in caches}
        ms = [r for r in rs if r in masks]
        lengths = {T[m]["ne"][0] for m in ms}
        if len(sizes) != 1 or len(lengths) != 1:
            continue
        c = Cells(sizes.pop(), lengths.pop())
        for r in rs:
            if r in caches:
                c.roots[r] = lay.get(r, T[r]["ne"]), axis[r]
            elif r in flat:
                c.slots[r] = flat[r] == 0
            else:
                c.parts[r] = axis[r]
        mine = set(rs)
        for j, d in seen.items():
            if root[j] in mine:
                c.parts[j] = d
        c.masks = set(ms)
        if all(T[j]["ne"][d] == c.seen and (j != root[j] or is_natural(T[j])) for j, d in c.parts.items()):
            found.append(c)
    return found


def find_ends(g, taken):
    """Of the other caches those that are only ever read from their first cell on up to where llama.cpp says the text ends,
    or cell by cell through an input: the memory behind that can be left out, and all that is looked at stays."""
    T, root, bad = g.tensors, g.root, set(taken)
    lay, read, slots, rows = {}, {}, {}, {}        # of each cache: (its shape in memory, the axis of its cells), how many are
    #                                                read, the inputs that name cells, the views GET_ROWS takes them from

    def across(t, ne):
        """Whether a view is some of the numbers of every cell."""
        return t["ne"][1] == ne[1] and t["nb"][1] == ne[0] * t["nb"][0] and t["ne"][0] * t["nb"][0] + t.get("offs", 0) <= t["nb"][1]

    def names(i, r):
        s = T[i]["src"][1]
        if g.use[root[s]] != "input" or root[s] in taken:
            bad.add(r)
        slots.setdefault(r, set()).add(root[s])
    for i in g.order:
        t, r = T[i], root[i]
        if not g.is_state(r):
            continue
        ne = T[r]["ne"]
        if t["op"] == "SET_ROWS" and ne[2] * ne[3] == 1 and across(t, ne):
            now = ne, 1
        elif t["op"] == "SET_ROWS" and ne[2] * ne[3] == 1 and t["ne"][:2] == [1, ne[0] * ne[1]] and not t.get("offs", 0):
            now = [ne[1], ne[0], 1, 1], 0
        else:
            bad.add(r)
            continue
        if lay.setdefault(r, now) != now:
            bad.add(r)
        names(i, r)
    for i in g.order:
        for j in g.reads(i):
            t, r = T[j], root[j]
            if r not in lay or r in bad:
                continue
            ne, axis = lay[r]
            if T[i]["op"] == "GET_ROWS" and j == T[i]["src"][0] and axis and j != r and across(t, ne):
                names(i, r)
                rows.setdefault(r, set()).add(j)
                continue
            z = SIZES[T[r]["type"]]
            d = None if j == r else _axis(ne, axis, (t["ne"], [b // z for b in t["nb"]]), t.get("offs", 0) // z)
            if d is None:
                bad.add(r)
            else:
                read[r] = max(read.get(r, 0), t["ne"][d])
    groups = {}
    for r, (ne, axis) in lay.items():
        groups.setdefault((tuple(sorted(slots[r])), axis, ne[axis]), []).append(r)
    found, single = [], {s: r for r, (_, axis) in lay.items() if not axis for s in slots[r]}
    for (names_, axis, size), rs in groups.items():
        if not axis and bad & set(rs) or axis and any(s in single for s in names_):     # (a number's slot changes with the
            continue                                                                    # size: for all that share it or none)
        rs = [r for r in rs if r not in bad]
        c = Cells(size, max((read.get(r, 0) for r in rs), default=0), True)
        if rs and c.seen < size:
            c.roots, c.slots = {r: lay[r] for r in rs}, {s: not axis for s in names_}
            c.rows = {j for r in rs for j in rows.get(r, ())}
            if not c.rows:
                c.spare = {s for s in names_ if all(T[i]["op"] == "SET_ROWS" and root[i] in c.roots and root[T[i]["src"][0]] != s
                                                    for i in g.order if any(root[j] == s for j in g.reads(i)))}
            found.append(c)
    return found


def resize(ne, axis, old, new, t, size, seen):
    """Tensor t's record after the memory it lies in, laid out as `ne`, got `new` instead of `old` steps along `axis`.
    seen: (axis of t that runs along it, its length now), or None."""
    step, z = math.prod(ne[:axis]) * size, t["ne"]
    row = step * old
    t = dict(t, ne=list(z), nb=[b // row * (step * new) if b >= row and b % row == 0 else b for b in t["nb"]])
    if t.get("offs"):
        t["offs"] = t["offs"] // row * (step * new) + t["offs"] % row
    if seen:
        t["ne"][seen[0]] = seen[1]
    return t


def shorten(g, sizes):
    """The same program for caches of other lengths. sizes: [(cells to look at, cells to keep)] for each of g.cells. The
    ids, the order and the pieces stay as they are; only shapes change."""
    T = list(g.tensors)
    program = object.__new__(Program)
    program.__dict__.update(g.__dict__)
    program.base, program.tensors, program.fits, program.kept = g, T, {}, {}
    program._views, program._units, program.known = {}, {}, {}
    for c, (seen, keep) in zip(g.cells, sizes):
        for r, (ne, axis) in c.roots.items():
            t, z = g.tensors[r], SIZES[g.tensors[r]["type"]]
            T[r] = dict(t, ne=[t["ne"][0], keep, 1, 1])
            T[r]["nb"] = natural(T[r]["ne"], z)
            program.kept[r] = c.size, [*ne[:axis], keep, *ne[axis + 1:]], axis
            for j in g.within[r]:
                p = c.parts.get(j)
                T[j] = resize(ne, axis, c.size, keep, g.tensors[j], z, None if p is None else (p, seen))
                if g.tensors[j]["op"] == "SET_ROWS" or j in c.rows:
                    T[j]["ne"][1] = g.tensors[j]["ne"][1] // c.size * keep
        for r, axis in c.parts.items():
            if g.root[r] != r:
                continue
            t, z = g.tensors[r], SIZES[g.tensors[r]["type"]]
            for j in g.within[r]:
                p = c.parts.get(j)
                T[j] = resize(t["ne"], axis, c.seen, seen, g.tensors[j], z, None if p is None else (p, seen))
            T[r] = dict(t, ne=[seen if d == axis else n for d, n in enumerate(t["ne"])])
            T[r]["nb"] = natural(T[r]["ne"], z)
            if r in c.masks:
                program.known[r] = seen, None, False
        for i, single in c.slots.items():
            if single or i in c.spare:
                program.known[i] = c.size, keep, i in c.spare
    return program


# ---------------------------------------------------------------------- running it
def run(program, weights, blob, state, device, start=None, stop=None, live=None, hook=None, grad=False, nodes=None):
    """Operations [start, stop) of `program.order` (all of them by default). Returns `Live`: {tensor id: value} of what is
    alive at `stop`; at the end that is `program.outputs`.

    weights   name -> an object like periscope.big.store's Matrix or Experts, or a plain tensor in the file's shape
    blob      the step's inputs, as the helper sent them
    state     {key: tensor}: caches and memories, filled in here. What is missing starts as zeros, so {} is a new text
    live      what the piece before `start` returned
    hook      called as hook(id, value) for every id in `nodes` as soon as it is known; when it returns a tensor, that takes
              the value's place for everything after it. Also {id: function(id, value)}. A view can be asked for too: what
              replaces it is written into the tensor it looks at. (Copy what you keep of a cache: it is written in place.)
    grad      nothing is written in place, results can be differentiated, `state` is not touched; what would have been
              written to it is in the result's `.step.new`. (Under torch.no_grad() all this holds but for the gradients.)"""
    return run_many([(program, blob, state, start, stop, live, hook)], weights, device, grad, nodes)[0]


def run_many(jobs, weights, device, grad=False, nodes=None):
    """`run` for the same piece of several texts, jobs = [(program, blob, state, start, stop, live, hook)]: a list of what
    it returns for each. One text goes after the other, but where words go to experts all texts wait for each other, so
    that each expert is read and expanded once for all of them."""
    ways = [_Way(weights, device, grad, nodes, *job) for job in jobs]
    names = [w.experts() for w in ways] if len(ways) > 1 else [[]]
    together = bool(names[0]) and all(n == names[0] for n in names)
    with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
        if not together:
            for w in ways:
                for _ in w.go():
                    pass
        else:
            going, picked = [w.go(True) for w in ways], (None, None)
            for w in ways:
                w.step.meets = True
            try:
                while all([next(g, None) for g in going]):
                    picked = _meet([w.step for w in ways], picked)
            finally:
                for w in ways:
                    w.step.meets, w.step.met = False, None
    return [w.out() for w in ways]


def _meet(steps, picked):
    """All these texts want products with the same experts: works them out in one go. picked: (their picks, who goes to which
    expert) of the last time, for an expert has several matrices."""
    asked = [s.met for s in steps]
    w, _, _, _, per, out, at = asked[0]
    ids = [a[2] for a in asked]
    if picked[0] is None or any(a is not b for a, b in zip(picked[0], ids)):
        groups = ops.group(torch.cat([i.reshape(a[3]) for i, a in zip(ids, asked)]))
        steps[0].ahead(None, at, [e for es, _ in groups.parts for e in es])
        picked = ids, groups
    y = ops.picked_products(w, torch.cat([a[1] for a in asked]), picked[1], per, out)
    for s, part in zip(steps, y.split([math.prod(a[3]) for a in asked])):
        s.met = part
    return picked


class _Way:
    """One text on its way through a piece of its program."""

    def __init__(self, weights, device, grad, nodes, program, blob, state, start, stop, live, hook):
        self.a, self.b = 0 if start is None else start, len(program.order) if stop is None else stop
        step = live.step if isinstance(live, Live) else None
        if step is None or step.base is not program or step.blob is not blob:
            step = Step(program, weights, blob, state, device)
        step.weights, step.state = weights, state
        program = step.program                     # the same, for the cells in use
        v = [None] * (4 * len(program.tensors))
        for i, x in (live or {}).items():
            v[i] = x
        if self.a:
            gone = [i for i in program.live(self.a) if v[i] is None]
            if gone:
                raise ValueError(f"Running from operation {self.a} needs the values of "
                                 f"{', '.join(program.tensors[i]['name'] or str(i) for i in gone[:5])} in `live`")
        self.program, self.step, self.v, self.grad = program, step, v, grad
        self.hooks = _hooks(program, hook, nodes) if hook is not None else {}

    def experts(self):
        """The names of the experts it comes to, in order."""
        T, p = self.program.tensors, self.program
        return [T[T[i]["src"][0]]["name"] for i in p.order[self.a:self.b] if T[i]["op"] == "MUL_MAT_ID"]

    def go(self, together=False):
        """Runs it. together: stops where it wants products with experts, to go on when `step.met` holds them."""
        a, b, v, step, program = self.a, self.b, self.v, self.step, self.program
        edges = [a] + [s.start for s in program.segments if a < s.start < b] + [b]
        for p, q in zip(edges, edges[1:]):
            step.ahead(p)
            unit = program.unit(p, q, self.grad)
            there = {unit.place[i]: hs for i, hs in self.hooks.items() if i in unit.place}
            stops = {unit.place[i] for i in unit.place if program.tensors[i]["op"] == "MUL_MAT_ID"} if together else ()
            if not there and not stops:
                for fn, gone in unit.steps:
                    fn(v, step)
                    for k in gone:
                        v[k] = None
                continue
            for k, (fn, gone) in enumerate(unit.steps):
                fn(v, step)
                if k in stops:
                    yield True
                    fn(v, step)
                if k in there:
                    _hooked(program, v, step, there[k], self.grad)
                for j in gone:
                    v[j] = None

    def out(self):
        program, v = self.program, self.v
        out = Live((i, v[i]) for i in program.live(self.b))
        for i in program.outputs:
            r = program.root[i]
            if r in out and r != i:
                how = program.view(i)[0]
                out[i] = out[r] if how is None else how(out[r])
        out.step = self.step
        return out


def walk_back(program, weights, blob, state, device, loss, stop=0, hook=None, nodes=None):
    """The gradients of a whole text with one piece's history in memory at a time: forward without history, keeping what
    is alive between the pieces, then piece by piece from the end, each run once more with gradients.

    loss(out) gets what `run` returns for the last piece and gives one number to go back from. Gradients add up in the
    `.grad` of whatever learns inside the weights, as with `backward()`. stop: the number of the piece (in
    `program.segments`) to stop at, when nothing before it learns. A `hook` is called on both ways; on the second one a
    value has gradients (`value.register_hook(...)` tells what arrives there).

    Returns (the loss, {id: gradient} at the values that go into piece `stop`)."""
    values, grads = walk_back_many([(program, blob, state, hook, nodes)], weights, device, lambda _, out: loss(out), stop)
    return values[0], grads[0]


def walk_back_many(texts, weights, device, loss, stop=0):
    """The same for several texts side by side, so that weights that come from a file are read once per layer and way, not
    once per text. texts: [(program, blob, state, hook, nodes)]; loss(number of the text, out). Returns ([loss of each],
    [gradients at piece `stop` of each])."""
    count = {len(t[0].segments) for t in texts}
    if len(count) != 1:
        raise ValueError("These texts don't go through the same layers")
    last, kept, live = count.pop() - 1, [], [None] * len(texts)
    with torch.no_grad():
        for k in range(last):
            kept.append(live)
            live = [run(p, weights, blob, state, device, p.segments[k].start, p.segments[k].stop, x, hook, True, nodes)
                    for (p, blob, state, hook, nodes), x in zip(texts, live)]
    kept.append(live)
    hold, values, grads = getattr(weights, "hold", None), [None] * len(texts), [{} for _ in texts]
    new = [{} if x is None else {k: y.detach() for k, y in x.step.new.items()} for x in live]
    for k in range(last, stop - 1, -1):
        held = hold and hold(list(dict.fromkeys(w for t in texts for w in t[0].segments[k].weights)))     # for both ways
        came = kept.pop()
        for n, (p, blob, state, hook, nodes) in enumerate(texts):
            live, came[n] = None if came[n] is None else came[n].cut(), None
            if live is not None:
                live.step.back = True
            with torch.enable_grad():
                out = run(p, weights, blob, state, device, p.segments[k].start, p.segments[k].stop, live, hook, True, nodes)
                if k == last:
                    value = loss(n, out)
                    values[n], ends, along = value.detach(), [value], [None]
                else:
                    ends = [i for i in grads[n] if out[i].requires_grad]
                    ends, along = [out[i] for i in ends], [grads[n][i] for i in ends]
            if ends and ends[0].requires_grad:
                torch.autograd.backward(ends, along)
            new[n] = {**{i: x.detach() for i, x in out.step.new.items()}, **new[n]}
            out.step.new = new[n]                  # (what is there now would hold on to this piece's history)
            grads[n] = {} if live is None else {i: x.grad for i, x in live.items() if x.grad is not None}
        del held
    return values, grads


def _hooks(program, hook, nodes):
    """{operation: [(id asked for, function)]}: the operation after which each value is there."""
    if isinstance(hook, dict):
        each = hook
    else:
        each = {i: hook for i in (program.order if nodes is None else nodes)}
    out, T = {}, program.tensors
    for i, fn in each.items():
        i = int(i)
        if i in program.at:
            p = i
        else:
            r = program.root[i]
            p = max((j for j in program.order if program.root[j] == r and j < i), default=None)
            if p is None or T[i]["op"] not in VIEWS:
                raise ValueError(f"{T[i]['name'] or 'tensor ' + str(i)} can't be watched: " +
                                 ("nothing in the result depends on it" if T[i]["op"] not in VIEWS else
                                  "it holds what goes into the graph, not something computed there"))
        out.setdefault(p, []).append((i, fn))
    return out


def _hooked(program, v, step, hooks, grad):
    for i, hook in hooks:
        r, (how, _) = program.root[i], program.view(i)
        x = v[r] if how is None else how(v[r])
        y = hook(i, x)
        if y is None or y is x:
            continue
        y = torch.as_tensor(y, device=x.device).to(x.dtype).expand(x.shape)
        if not grad and program.is_state(r):
            x.copy_(y)
        elif how is None:
            v[r] = y.contiguous().clone() if r in program.written else y
        else:
            w = v[r].contiguous().clone()
            how(w).copy_(y)
            v[r] = w
            if program.is_state(r):
                step.new[program.keys[r]] = w


class FileWeights(MutableMapping):
    """Weights out of a big.store.Store: matrices and experts stay compressed until they are multiplied, small tensors are
    kept. `over`: {name: object} takes the place of the file's (a LoRA wrapped round `store.matrix(name)`, an edit).

    Also a mapping {name: object} over all weights in the file (or those in `names`), as `W` is of a hand-written model:
    `weights[name] = lora` puts something in a weight's place, `del weights[name]` takes it away again. plain: names of
    matrices that nothing is multiplied with (kernels, tables of numbers), which are kept as plain tensors.

    `run` calls `coming` and `hold` where weights have them; other kinds of weights can do without."""

    def __init__(self, store, over=None, names=None):
        self.store, self.over, self.have, self.plain = store, dict(over or {}), {}, frozenset()
        self.names = dict.fromkeys(store.gf.tensors if names is None else names)

    def __call__(self, name):
        w = self.over.get(name)
        if w is None:
            w = self.have.get(name)
        if w is None:
            axes = 0 if name in self.plain else len(self.store.shape(name))
            w = self.store.matrix(name) if axes == 2 else self.store.experts(name) if axes == 3 else self.store.vector(name)
            self.have[name] = w
        return w

    def __getitem__(self, name):
        if name not in self:
            raise KeyError(name)
        return self(name)

    def __setitem__(self, name, w):
        if name not in self:
            raise KeyError(name)
        if w is self.have.get(name):
            self.over.pop(name, None)
        else:
            self.over[name] = w

    def __delitem__(self, name):
        del self.over[name]

    def __contains__(self, name):
        return name in self.names

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def _read(self, name):
        return self.store.has(name) and not isinstance(self.over.get(name), torch.Tensor)

    def coming(self, names, wide=False):
        """What will be multiplied with next, in this order. wide: this pass wants nearly every expert once."""
        self.store.scan = wide
        self.store.coming([x for x in names if self._read(x if isinstance(x, str) else x[0])])

    def hold(self, names):
        """Keeps these matrices expanded for as long as the caller keeps what comes back."""
        return self.store.hold([n for n in names if self._read(n) and len(self.store.shape(n)) == 2])
