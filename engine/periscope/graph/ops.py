"""llama.cpp's operations in PyTorch.

llama.cpp describes every architecture as a graph of about a hundred basic operations (ggml's). This file says what each
one computes, read from ggml/src/ggml-cpu/ops.cpp and ggml/src/ggml.c at the commit the helper is built from. run.py runs
whole graphs with it.

`build(node)` returns a plain function of the node's sources. Everything that depends only on shapes and parameters is
settled there, once, so a call does nothing but the arithmetic. All functions are pure (they never write into a source),
differentiable, and stay on the source's device: Apple GPUs have no float64, so nothing here uses it there.

Shapes are ggml's reversed, always four numbers: ggml's ne [a, b, c, d] is torch's (d, c, b, a). Integers are int64
whatever their size in ggml; f16 and bf16 values stay in that type in memory and are computed with in float32."""
from __future__ import annotations

import math
import struct

import numpy as np
import torch
import torch.nn.functional as F

FLOAT = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "f64": torch.float32}
INT = {"i8": torch.int64, "i16": torch.int64, "i32": torch.int64, "i64": torch.int64}
DTYPES = {**FLOAT, **INT}
SIZES = {"f32": 4, "f16": 2, "bf16": 2, "f64": 8, "i8": 1, "i16": 2, "i32": 4, "i64": 8}

GELU_TABLE = False        # llama.cpp's CPU looks GELU up in a table of half precision numbers (its GPU code doesn't).
#                           True copies that, to show where a difference comes from.
GROUP, GROUP_ROWS = 32, 4096           # experts multiplied together at most, and rows they get together
CHUNK = 32                             # tokens a linear attention takes in one block
WIDE = 1 << 26                         # numbers a scratch tensor may hold before the work is split


class Unsupported(NotImplementedError):
    """An operation this file doesn't know (or a form of it)."""


class Node:
    """What an operation needs to know about itself and its sources."""
    __slots__ = ("i", "op", "name", "type", "shape", "p", "f", "src", "own", "weight")

    def __init__(self, i, op, name, type, shape, p=(), src=(), own=False, weight=None):
        self.i, self.op, self.name, self.type, self.shape = i, op, name, type, tuple(shape)
        self.p = tuple(p) + (0,) * (16 - len(p))
        self.f = struct.unpack("16f", struct.pack("16i", *self.p))
        self.src = list(src)                       # Nodes, None where the operation leaves one out
        self.own = own                             # the result must not share memory with a source
        self.weight = weight                       # name in the file, when this is a weight itself

    def has(self, k):
        return k < len(self.src) and self.src[k] is not None


OPS = {}                   # op -> builder
RAW = set()                # builders that take f16 sources as they are
CONTEXT = set()            # builders whose function also wants the run (first argument): weights, tables, the device
WEIGHTY = {"MUL_MAT", "MUL_MAT_ID", "GET_ROWS"}          # their first source may be a weight that is never whole


def op(*names, raw=False, context=False):
    def note(fn):
        for n in names:
            OPS[n] = fn
            if raw:
                RAW.add(n)
            if context:
                CONTEXT.add(n)
        return fn
    return note


def build(n: Node):
    """The function that computes node `n` from its sources (and, for CONTEXT operations, the run)."""
    make = OPS.get(n.op)
    if make is None:
        raise Unsupported(f"This model uses the operation {n.op}, which Periscope can't run yet.")
    f = make(n)
    if n.op in RAW:
        return f
    half = [k for k, s in enumerate(n.src) if s is not None and s.type in ("f16", "bf16") and s.weight is None]
    if half:
        inner, at = f, [k + (n.op in CONTEXT) for k in half]

        def f(*a):
            a = list(a)
            for k in at:
                a[k] = a[k].float()
            return inner(*a)
    if n.type in ("f16", "bf16"):
        full, dt = f, DTYPES[n.type]
        return lambda *a: full(*a).to(dt)
    return f


def fit(small, big):
    """ggml repeats a smaller source over a larger one. None when torch's broadcasting already does that."""
    if all(s == b or s == 1 for s, b in zip(small, big)):
        return None
    times = tuple(b // s if s else 1 for s, b in zip(small, big))
    return lambda t: t.repeat(times)


# ---------------------------------------------------------------------- sums, products, single numbers
def _pair(fn):
    def make(n):
        r = fit(n.src[1].shape, n.src[0].shape)
        return fn if r is None else lambda a, b: fn(a, r(b))
    return make


OPS["ADD"] = _pair(torch.add)
OPS["SUB"] = _pair(torch.sub)
OPS["MUL"] = _pair(torch.mul)
OPS["DIV"] = _pair(torch.div)


def _gelu(x):
    if GELU_TABLE:
        y = F.gelu(x.half().float(), approximate="tanh").half().float()
        return torch.where(x <= -10, torch.zeros_like(x), torch.where(x >= 10, x, y))
    return F.gelu(x, approximate="tanh")


def _round(x):                                     # halves go away from zero, not to the even number
    t = x.trunc()
    return t + ((x - t).abs() >= 0.5) * x.sign()


UNARY = {
    "ABS": torch.abs, "SGN": torch.sign, "NEG": torch.neg, "STEP": lambda x: (x > 0).to(x.dtype), "TANH": torch.tanh,
    "ELU": F.elu, "RELU": F.relu, "SIGMOID": torch.sigmoid, "GELU": _gelu, "GELU_ERF": F.gelu,
    "GELU_QUICK": lambda x: x * torch.sigmoid(1.702 * x), "SILU": F.silu, "HARDSWISH": F.hardswish,
    "HARDSIGMOID": F.hardsigmoid, "EXP": torch.exp, "EXPM1": torch.expm1, "SOFTPLUS": F.softplus, "FLOOR": torch.floor,
    "CEIL": torch.ceil, "ROUND": _round, "TRUNC": torch.trunc, "SQR": torch.square, "SQRT": torch.sqrt, "LOG": torch.log,
    "SIN": torch.sin, "COS": torch.cos,
}
for _name, _fn in UNARY.items():
    OPS[_name] = lambda n, fn=_fn: fn


@op("XIELU")
def _xielu(n):
    _, alpha_n, alpha_p, beta, eps = n.f[:5]

    def f(x):
        return torch.where(x > 0, alpha_p * x * x, (torch.expm1(x.clamp(max=eps)) - x) * alpha_n) + beta * x
    return f


@op("LEAKY_RELU")
def _leaky(n):
    slope = n.f[0]
    return lambda x: F.leaky_relu(x, slope)


@op("SCALE")
def _scale(n):
    s, b = n.f[:2]
    return (lambda x: x * s) if b == 0 else (lambda x: x * s + b)


@op("CLAMP")
def _clamp(n):
    lo, hi = n.f[:2]
    return lambda x: x.clamp(lo, hi)


@op("SILU_BACK")
def _silu_back(n):
    def f(d, x):
        s = torch.sigmoid(x)
        return d * s * (1 + x * (1 - s))
    return f


@op("SIGMOID_BACK")
def _sigmoid_back(n):
    def f(d, x):
        s = torch.sigmoid(x)
        return d * s * (1 - s)
    return f


@op("ADD_ID", raw=True)
def _add_id(n):
    """a[t, i] + b[ids[t, i]]; an id below zero adds nothing."""
    def f(a, b, ids):
        ids = ids[0].to(torch.int64)
        r = b[0, 0].float()[ids.clamp(min=0)]
        return a.float() + r * (ids >= 0)[..., None]
    return f


def _region(n):
    """ACC and SET work on a window of the first source, given by byte strides and an offset."""
    nb1, nb2, nb3, off = n.p[:4]
    z = SIZES[n.type]
    size, stride = n.src[1].shape, (nb3 // z, nb2 // z, nb1 // z, 1)
    return lambda t: torch.as_strided(t, size, stride, off // z + t.storage_offset())


@op("ACC", "SET", raw=True)
def _acc(n):
    at, add = _region(n), n.op == "ACC"

    def f(a, b):
        r = a.contiguous().clone()
        w = at(r)
        (w.add_ if add else w.copy_)(b.to(r.dtype))
        return r
    return f


# ---------------------------------------------------------------------- moving numbers around
def _same(n):
    """The same numbers in another shape (or type); in memory of their own when somebody writes there later."""
    shape, dt, own = n.shape, DTYPES[n.type], n.own
    same = n.src[0].shape == shape

    def f(a, *_):
        r = a.to(dt)
        r = r.contiguous() if same else r.reshape(shape)
        return r.clone() if own else r
    return f


OPS["CONT"] = OPS["DUP"] = OPS["CPY"] = OPS["RESHAPE"] = _same
RAW |= {"CONT", "DUP", "CPY", "RESHAPE"}


@op("REPEAT", raw=True)
def _repeat(n):
    shape, src, own = n.shape, n.src[0].shape, n.own
    if fit(src, shape) is None:
        return (lambda a, *_: a.expand(shape).contiguous().clone()) if own else (lambda a, *_: a.expand(shape))
    times = tuple(b // s if s else 1 for s, b in zip(src, shape))
    return lambda a, *_: a.repeat(times)


@op("REPEAT_BACK")
def _repeat_back(n):
    shape = [x for s, b in zip(n.shape, n.src[0].shape) for x in (b // s, s)]
    return lambda a: a.reshape(shape).sum((0, 2, 4, 6))


@op("CONCAT", raw=True)
def _concat(n):
    dim = 3 - n.p[0]
    return lambda a, b: torch.cat((a, b), dim)


@op("PAD")
def _pad(n):
    lr, circular = n.p[:8], n.p[8]
    if not circular:
        return lambda a: F.pad(a, lr)

    def f(a):
        for d in range(4):
            lo, hi, size = lr[2 * d], lr[2 * d + 1], a.shape[3 - d]
            if lo or hi:
                a = a.index_select(3 - d, (torch.arange(-lo, size + hi, device=a.device) % size))
        return a
    return f


@op("PAD_REFLECT_1D")
def _pad_reflect(n):
    lo, hi = n.p[:2]
    size = n.src[0].shape[3]
    at = torch.tensor([abs(i) if i < size else 2 * (size - 1) - i for i in range(-lo, size + hi)])
    return lambda a: a.index_select(3, at.to(a.device))


@op("ROLL")
def _roll(n):
    shifts = tuple(n.p[3 - d] for d in range(4))
    return lambda a: a.roll(shifts, (0, 1, 2, 3))


@op("DIAG")
def _diag(n):
    return lambda a: torch.diag_embed(a[:, :, 0])


@op("TRI")
def _tri(n):
    return [lambda a: a.triu(0), lambda a: a.triu(1), lambda a: a.tril(0), lambda a: a.tril(-1)][n.p[0]]


@op("FILL", raw=True, context=True)
def _fill(n):
    v, dt = n.f[0], DTYPES[n.type]
    return lambda run, *_: torch.full(n.shape, v, dtype=dt, device=run.device)


@op("ARANGE", context=True)
def _arange(n):
    lo, _, step = n.f[:3]
    at = torch.from_numpy(np.float32(lo) + np.float32(step) * np.arange(n.shape[3], dtype=np.float32))
    return lambda run: at.view(1, 1, 1, -1).to(run.device)


@op("TIMESTEP_EMBEDDING")
def _timestep(n):
    dim, most = n.p[0], n.p[1]
    half = dim // 2
    w = torch.from_numpy(np.exp(-np.float32(math.log(most)) * np.arange(half, dtype=np.float32) / np.float32(half)))

    def f(t):
        a = t.reshape(-1, 1) * w.to(t.device)
        return F.pad(torch.cat((a.cos(), a.sin()), 1), (0, dim - 2 * half)).view(1, 1, -1, dim)
    return f


@op("SLEEP", raw=True)
def _sleep(n):
    return lambda a: a


# ---------------------------------------------------------------------- picking rows and numbers
@op("GET_ROWS", raw=True, context=True)
def _get_rows(n):
    a, shape, flat = n.src[0], n.shape, n.src[0].shape[0] == n.src[0].shape[1] == 1
    is_int = a.type in INT
    out3 = shape[:3] + (1,)

    def f(run, a, ids):
        if not isinstance(a, torch.Tensor):                                         # a weight: only these rows are read
            if flat:
                return weight_rows(a, ids.reshape(-1)).view(shape)
            a = whole(a).view(n.src[0].shape)
        if flat:
            r = a[0, 0] if a.dim() == 4 else a.reshape(n.src[0].shape[2:])
            r = r.index_select(0, ids.reshape(-1)).view(shape)
        else:
            r = a.gather(2, ids.reshape(out3).to(torch.int64).expand(shape))
        return r if is_int else r.float()
    return f


def in_a_row(a, rows):
    """Row numbers a (of `rows`) that follow each other, as a cache's slots nearly always do: (first, how many, the rows of
    a block, blocks) when they are first, first + 1, ... in each of `blocks` equal blocks, block after block for the first,
    then for the second. None when they are anything else."""
    a = a.reshape(-1)
    if not len(a):
        return None
    first, step = int(a[0]), int(a[1] - a[0]) if len(a) > 1 else 1
    if step == 1:
        n, step, blocks = len(a), rows, 1
    else:
        blocks = rows // step if step > 1 and rows % step == 0 else 0
        if not blocks or len(a) % blocks:
            return None
        n = len(a) // blocks
    if first < 0 or first + n > step or not np.array_equal(a.reshape(n, blocks), first + np.arange(n)[:, None] + step * np.arange(blocks)):
        return None
    return first, n, step, blocks


def set_run(root_view, value, run, grad):
    """`set_rows` for rows that follow each other: a copy into a slice, not number by number."""
    first, n, step, blocks = run
    width = root_view.shape[3]
    dst = root_view.reshape(blocks, step, width)
    value = value.reshape(n, blocks, width).transpose(0, 1)
    if grad:
        return torch.cat((dst[:, :first], value, dst[:, first + n:]), 1)
    dst.narrow(1, first, n).copy_(value)


def set_rows(root_view, value, ids, grad):
    """dst[ids] = value, row by row, for every matrix of a stack. `root_view` is written to, unless `grad`: then a new
    tensor of that shape is returned."""
    d3, d2, rows, width = root_view.shape
    n = value.shape[2]
    if d3 == d2 == 1:
        dst, ids, value = root_view[0, 0], ids.reshape(-1), value.reshape(n, width)
        if grad:
            return dst.index_put((ids,), value).view(root_view.shape)               # (Apple GPUs had no index_copy yet)
        dst.index_put_((ids,), value)
        return root_view
    ids = ids[0]                                                                    # [1 or d3, 1 or d2, n]
    ids = ids.repeat(d3 // ids.shape[0], d2 // ids.shape[1], 1)[..., None].expand(d3, d2, n, width)
    if grad:
        return root_view.scatter(2, ids, value)
    root_view.scatter_(2, ids, value)
    return root_view


@op("GET_ROWS_BACK")
def _get_rows_back(n):
    def f(a, ids):
        a = a.reshape(-1, n.shape[3])
        return a.new_zeros(n.shape[2:]).index_add(0, ids.reshape(-1), a).view(n.shape)
    return f


@op("ARGMAX")
def _argmax(n):
    size = n.src[0].shape[3]

    def f(a):                                      # the last one of equals
        at = torch.arange(size, device=a.device)
        return ((a == a.amax(-1, keepdim=True)) * at).amax(-1).view(n.shape)
    return f


@op("ARGSORT")
def _argsort(n):
    down = n.p[0] == 1
    return lambda a: a.sort(dim=-1, descending=down, stable=True).indices


@op("TOP_K")
def _top_k(n):
    k = n.shape[3]
    # Between scores of exactly 0 the earlier one is taken, as llama.cpp's sort does; a device's own topk takes any.
    return lambda a: (a - 1e-30 * torch.arange(a.shape[-1], device=a.device)).topk(k, -1).indices


@op("COUNT_EQUAL", raw=True)
def _count_equal(n):
    return lambda a, b: (a == b).sum().view(1, 1, 1, 1)


@op("TOP_K_MASK", raw=True)
def _top_k_mask(n):
    """The mask where a pick (or an extra cell) allows it, minus infinity everywhere else."""
    cells = n.shape[3]
    has_score, has_blocks, has_extra = n.has(2), n.has(3), n.has(4)
    times = fit(n.src[0].shape, n.shape)

    def f(mask, top, score=None, blocks=None, extra=None):
        n_pick = blocks.shape[2] if has_blocks else score.shape[3] if has_score else cells
        ok = (top >= 0) & (top < n_pick)
        top = top.clamp(0, max(0, n_pick - 1))
        if has_score:
            ok = ok & (score.gather(3, top) > -math.inf)
        if has_blocks:
            at = torch.where(ok[..., None], blocks[0, 0][top], -1).flatten(3)
        else:
            at = torch.where(ok, top, -1)
        if has_extra:
            at = torch.cat((at, extra), 3)
        at = torch.where((at >= 0) & (at < cells), at, cells)                       # one cell more catches the misses
        keep = torch.zeros(*n.shape[:3], cells + 1, device=mask.device).scatter_(3, at, 1.0)[..., :cells] > 0
        if times is not None:
            mask = times(mask)
        return torch.where(keep, mask, -math.inf).to(mask.dtype)
    return f


@op("CUSTOM", raw=True)
def _custom(n):
    """llama.cpp's own operations that ggml only knows as "custom": two exist, told apart by their sources."""
    if len(n.src) == 2:                                                             # a x + y
        s = n.f[8]
        return lambda x, y: s * x + y
    if len(n.src) == 4 and n.p[9] <= 1:                                             # the cells a top-k mask keeps, listed
        cells, size, dt = n.p[8], n.shape[3], DTYPES[n.type]

        def f(top, score, blocks, extra):
            n_pick = blocks.shape[2]
            top = top.sort(-1).values
            ok = (top >= 0) & (top < n_pick)
            top = top.clamp(0, n_pick - 1)
            ok = ok & (score.gather(3, top) > -math.inf)
            at = torch.cat((torch.where(ok[..., None], blocks[0, 0][top], -1).flatten(3), extra), 3)[..., :size]
            at = torch.where((at >= 0) & (at < cells), at, -1)
            at = F.pad(at, (0, size - at.shape[3]), value=-1)
            return at if n.type in INT else torch.where(at >= 0, 0.0, -math.inf).to(dt)
        return f
    raise Unsupported("This model uses an operation of its own (CUSTOM), which Periscope can't run yet.")


# ---------------------------------------------------------------------- sums and norms over a row
@op("SUM")
def _sum(n):
    return lambda a: a.sum().view(1, 1, 1, 1)


@op("SUM_ROWS")
def _sum_rows(n):
    return lambda a: a.sum(-1, keepdim=True)


@op("MEAN")
def _mean(n):
    return lambda a: a.mean(-1, keepdim=True)


@op("CUMSUM")
def _cumsum(n):
    return lambda a: a.cumsum(-1)


@op("NORM")
def _norm(n):
    eps, size = n.f[0], n.shape[3:]
    return lambda a: F.layer_norm(a, size, None, None, eps)


@op("RMS_NORM")
def _rms_norm(n):
    eps = n.f[0]
    return lambda a: a * a.square().mean(-1, keepdim=True).add_(eps).rsqrt_() if not a.requires_grad else \
        a * (a.square().mean(-1, keepdim=True) + eps).rsqrt()


@op("L2_NORM")
def _l2_norm(n):
    eps = n.f[0]
    return lambda a: a / torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp(min=eps)


@op("GROUP_NORM")
def _group_norm(n):
    groups, eps, channels = n.p[0], n.f[1], n.shape[1]
    per = -(-channels // groups)

    def f(a):
        out = []
        for c in range(0, channels, per):
            x = a[:, c:c + per]
            x = x - x.mean((1, 2, 3), keepdim=True)
            out.append(x * (x.square().mean((1, 2, 3), keepdim=True) + eps).rsqrt())
        return torch.cat(out, 1)
    return f


def alibi_slopes(heads, most):
    two = 2 ** int(math.floor(math.log2(heads)))
    m0, m1 = 2.0 ** (-most / two), 2.0 ** (-most / 2.0 / two)
    return torch.tensor([m0 ** (h + 1) if h < two else m1 ** (2 * (h - two) + 1) for h in range(heads)],
                        dtype=torch.float32).view(-1, 1, 1)


@op("SOFT_MAX")
def _soft_max(n):
    """softmax(scale a + slope mask). A third source is one more thing each head may look at that writes nothing (its
    score only takes weight from the others)."""
    scale, most = n.f[:2]
    shape, has_mask, has_sink = n.shape, n.has(1), n.has(2)
    slopes = alibi_slopes(shape[1], most) if has_mask and most > 0 else None
    rows = shape[2]
    cut = has_mask and n.src[1].shape[2] != rows
    times = fit(n.src[1].shape[:2] + (rows, shape[3]), shape) if has_mask else None

    def f(a, mask=None, sink=None):
        if scale != 1:
            a = a * scale
        if has_mask:
            if cut:
                mask = mask[:, :, :rows]
            if slopes is not None:
                mask = mask * slopes.to(mask.device)
            a = a + (mask if times is None else times(mask))
        if has_sink:
            s = sink.reshape(1, -1, 1, 1).expand(shape[:3] + (1,))
            return torch.cat((a, s), -1).softmax(-1)[..., :-1]
        return a.softmax(-1)
    return f


@op("SOFT_MAX_BACK")
def _soft_max_back(n):
    return lambda g, y: (g - (g * y).sum(-1, keepdim=True)) * y


@op("CROSS_ENTROPY_LOSS")
def _cross_entropy(n):
    return lambda a, b: (-(a.log_softmax(-1) * b).sum() / a[..., 0].numel()).view(1, 1, 1, 1)


# ---------------------------------------------------------------------- gated units
def _glu(act):
    def make(n):
        swapped, half = n.p[1], n.shape[3]
        if n.has(1):
            return lambda a, b: act(a) * b
        if swapped:
            return lambda a: act(a[..., half:]) * a[..., :half]
        return lambda a: act(a[..., :half]) * a[..., half:]
    return make


for _name, _act in (("REGLU", F.relu), ("GEGLU", _gelu), ("SWIGLU", F.silu), ("GEGLU_ERF", F.gelu),
                    ("GEGLU_QUICK", UNARY["GELU_QUICK"])):
    OPS[_name] = _glu(_act)


def _halves(n, fn):
    swapped, half = n.p[1], n.shape[3]
    if n.has(1):
        return fn
    return (lambda a: fn(a[..., half:], a[..., :half])) if swapped else (lambda a: fn(a[..., :half], a[..., half:]))


@op("SWIGLU_OAI")
def _swiglu_oai(n):
    alpha, limit = n.f[2:4]

    def fn(g, u):
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        return g * torch.sigmoid(alpha * g) * (u + 1)
    return _halves(n, fn)


@op("SWIGLU_CLAMP")
def _swiglu_clamp(n):
    limit = n.f[3]
    return _halves(n, lambda g, u: F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit))


# ---------------------------------------------------------------------- matrices
def whole(w) -> torch.Tensor:
    """All of a weight as float32."""
    if isinstance(w, torch.Tensor):
        return w
    if len(w.shape) == 3:
        return torch.stack([w.full(e) for e in range(w.shape[0])])
    return w.full()


def weight_rows(w, ids) -> torch.Tensor:
    if isinstance(w, torch.Tensor):
        return w.index_select(0, ids).float()
    if hasattr(type(w), "rows"):
        return w.rows(ids)
    return w.full(ids)


@op("MUL_MAT", context=True)
def _mul_mat(n):
    """b a^T: ggml writes the matrix first, with its outputs as rows."""
    a, b = n.src[0].shape, n.src[1].shape
    scaled = n.has(2)
    r0, r1 = b[0] // a[0] if a[0] else 1, b[1] // a[1] if a[1] else 1
    odd = (r0 > 1 and a[0] > 1) or (r1 > 1 and a[1] > 1)                            # each matrix serves r neighbours
    flat = a[0] == a[1] == 1
    if n.src[0].weight is not None:
        heads, w3 = a[1], a[:2] == b[:2] and a[0] == 1 and a[1] > 1

        def f(run, w, b, s=None, _=None):
            if isinstance(w, torch.Tensor):
                w = w.float()
                y = F.linear(b, w.reshape(a[2:])) if flat else times(w.reshape(a), b)
            elif flat:
                y = w.mm(b)
            elif w3 and hasattr(w, "mm_many"):
                y = w.mm_many(range(heads), b[0])[None]
            else:
                y = times(whole(w).view(a), b)
            return y * s if scaled else y
    else:
        def f(run, m, b, s=None, _=None):
            y = times(m, b)
            return y * s if scaled else y

    def times(m, b):
        if odd:
            m = m.repeat_interleave(r1, 1) if r1 > 1 else m
            m = m.repeat_interleave(r0, 0) if r0 > 1 else m
        return torch.matmul(b, m.transpose(-1, -2))
    return f


@op("OUT_PROD")
def _out_prod(n):
    a, b = n.src[0].shape, n.src[1].shape
    r0, r1 = b[0] // a[0], b[1] // a[1]

    def f(a, b):
        if r1 > 1:
            a = a.repeat_interleave(r1, 1)
        if r0 > 1:
            a = a.repeat_interleave(r0, 0)
        return b.transpose(-1, -2) @ a
    return f


@op("SOLVE_TRI")
def _solve_tri(n):
    return lambda a, b: torch.linalg.solve_triangular(a, b, upper=False)


# ---- mixtures of experts
class Groups:
    """Who goes to which expert: parts [(experts, at [n, m])], where in the T k flattened picks each expert's share is.
    Shares are filled up to the longest of their part with `at` = T k, one past the end."""
    __slots__ = ("parts", "tokens", "k", "size", "places", "_rows")

    def __init__(self, parts, tokens, k):
        self.parts, self.tokens, self.k, self.size, self.places, self._rows = parts, tokens, k, tokens * k, None, {}

    def rows(self, per):
        """(experts, at, rows): with the row each pick reads in an input that has `per` rows for each token (k, or fewer
        that its experts share). Filling reads row 0."""
        if per not in self._rows:
            self._rows[per] = [(es, at, (at // self.k * per + at % self.k % per) * (at < self.size)) for es, at in self.parts]
        return self._rows[per]


def group(ids: torch.Tensor) -> Groups:
    """ids [T, k]: each token's experts, below zero for none. Waits for the device once."""
    T, K = ids.shape
    dev, ids = ids.device, ids.cpu()
    if T == 1 and bool((ids >= 0).all()):
        return Groups([(ids[0].tolist(), torch.arange(K, device=dev)[:, None])], T, K)
    e, order = ids.reshape(-1).sort(stable=True)
    skip = int((e < 0).sum())
    e, order = e[skip:], order[skip:]
    if not len(e):
        return Groups([], T, K)
    es, count = e.unique_consecutive(return_counts=True)
    start = count.cumsum(0) - count
    by = count.argsort(descending=True, stable=True)
    es, count, start, i, parts = es[by], count[by], start[by], 0, []
    while i < len(es):
        m = int(count[i])
        j = min(len(es), i + max(1, min(GROUP, GROUP_ROWS // m)))
        if m > 4:                                                                   # little filling: shares of like length
            j = i + int((count[i:j] * 2 >= m).sum())
        a = torch.arange(m)[None]
        parts.append((es[i:j].tolist(), torch.where(a < count[i:j, None], order[(start[i:j, None] + a).clamp(max=len(order) - 1)], T * K)))
        i = j
    ats = torch.cat([at.reshape(-1) for _, at in parts]).to(dev).split([at.numel() for _, at in parts])
    return Groups([(es, a.view(at.shape)) for (es, at), a in zip(parts, ats)], T, K)         # one trip to the device


class _Plain:
    """Experts that are all in memory, [E, out, in]."""

    def __init__(self, w):
        self.w = w

    def mm_many(self, es, xs):
        return torch.bmm(xs, self.w[es].float().transpose(1, 2))


def _many(w, es, x):
    if hasattr(type(w), "mm_many"):
        return w.mm_many(es, x)
    return torch.stack([w.mm(e, x[i]) for i, e in enumerate(es)])


def expert_products(w, x, groups, per, width):
    """[picks, out]: every pick's own expert times its row of x [rows, in]."""
    if groups.tokens == 1 and len(groups.parts) == 1:
        return _many(w, groups.parts[0][0], x[groups.rows(per)[0][2]])[:, 0]
    out = torch.zeros(groups.size + 1, width, device=x.device)
    for es, at, rows in groups.rows(per):
        out[at] = _many(w, es, x[rows]).to(out.dtype)
    return out[:-1]


class _Frozen(torch.autograd.Function):
    """`expert_products` with experts that don't learn. They are read and expanded again on the way back, so nothing of
    them is kept in between, however many there are."""

    @staticmethod
    def forward(ctx, x, w, groups, per, width):
        ctx.back, ctx.rows = (w, groups, per), x.shape[0]
        return expert_products(w, x, groups, per, width)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        w, groups, per = ctx.back
        g, dx = F.pad(g, (0, 0, 0, 1)), None
        for es, at, rows in groups.rows(per):
            d = w.back_many(es, g[at])
            if dx is None:
                dx = torch.zeros(ctx.rows, d.shape[-1], device=g.device)
            dx.index_add_(0, rows.reshape(-1), d.flatten(0, 1))
        return dx, None, None, None, None


@op("MUL_MAT_ID", context=True)
def _mul_mat_id(n):
    (_, E, out, inp), shape, ids_at = n.src[0].shape, n.shape, n.src[2].i
    per = n.src[1].shape[2]
    scaled = n.has(3)
    if scaled:
        s = n.src[3].shape
        each = 1 if s[2:] == (E, out) else 2 if math.prod(s) == E else 0

    def f(run, w, b, ids, scale=None, _=None):
        x = b.reshape(-1, inp)
        if isinstance(w, torch.Tensor):
            w = _Plain(w.reshape(E, out, inp))
        if run.meets:                              # other texts are on their way to these experts: once for all of them
            if run.met is None:
                run.met = w, x, ids, shape[1:3], per, out, ids_at
                return None
            y, run.met = run.met, None
        else:
            y = picked_products(w, x, run.groups(ids_at, ids, shape[1:3]), per, out)
        if scaled:
            e = ids.reshape(-1).clamp(min=0)
            y = y * (scale.reshape(E, out)[e] if each == 1 else scale.reshape(-1)[e][:, None] if each else scale.reshape(()))
        return y.reshape(shape)
    return f


def picked_products(w, x, groups, per, out):
    """`expert_products`, for the way back too."""
    frozen = hasattr(type(w), "back_many")
    if not torch.is_grad_enabled() or frozen and not x.requires_grad:
        return expert_products(w, x, groups, per, out)
    if frozen:
        return _Frozen.apply(x, w, groups, per, out)
    # plain tensors, or experts with something that learns on top
    ys = [_many(w, es, x[rows]).reshape(-1, out) for es, _, rows in groups.rows(per)]
    return torch.cat(ys + [x.new_zeros(1, out)])[_places(groups, x.device)]


def _places(groups, device):
    """Where each pick is in the parts laid end to end (just past the end, where zeros are: nowhere)."""
    if groups.places is None:
        at = torch.cat([a.reshape(-1) for _, a in groups.parts] or [torch.zeros(0, dtype=torch.int64, device=device)])
        where = torch.full((groups.size + 1,), len(at), device=device, dtype=torch.int64)
        where[at] = torch.arange(len(at), device=device)
        groups.places = where[:-1]
    return groups.places


# ---------------------------------------------------------------------- positions
def rope_table(p, f, pos, factors, width, back):
    """cos and sin for every position and pair of channels, as llama.cpp's CPU works them out: in float32, each angle
    from the one before."""
    dims, mode, orig, base, scale, ext, mag, fast, slow = p[1], p[2], p[4], *f[5:11]
    sec, one = p[11:15], np.float32
    pairs = (width if mode == 24 else dims) // 2
    step = one(np.power(one(base), one(-2.0 / dims)))
    pos = pos.reshape(-1).astype(np.float32)

    def angles(at, n):
        t = np.full((len(at), max(1, n)), step, np.float32)
        t[:, 0] = at
        return np.multiply.accumulate(t, 1, dtype=np.float32)[:, :n]
    if mode & 8:                                                                    # time, height, width, extra
        at, every = pos.reshape(4, -1), sum(sec)
        i = np.arange(pairs)
        s = i % every
        ends = np.cumsum(sec)
        if mode == 40:                                                              # interleaved
            kind = np.where((s % 3 == 1) & (s < 3 * sec[1]), 1, np.where((s % 3 == 2) & (s < 3 * sec[2]), 2,
                            np.where((s % 3 == 0) & (s < 3 * sec[0]), 0, 3)))
        else:
            kind = np.where(s < ends[0], 0, np.where(s < ends[1], 1, np.where(s < ends[2], 2, 3)))
        k = i
        if mode == 24:                                                              # each section starts over
            first = np.array([0, ends[0], ends[1], ends[2]])
            k = s - first[kind]
        t = np.stack([angles(a, pairs) for a in at])[kind, :, k].T
    else:
        t = angles(pos, pairs)
    if factors is not None:
        t = t / factors.reshape(-1)[:pairs].astype(np.float32)
    inner, mag = one(scale) * t, one(mag)
    if ext != 0:                                                                    # YaRN
        def corner(r):
            return dims * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(base))
        lo, hi = corner(fast), corner(slow)
        if not p[3]:
            lo, hi = math.floor(lo), math.ceil(hi)
        lo, hi = one(max(0, lo)), one(min(dims - 1, hi))
        ramp = (1 - np.clip((np.arange(pairs, dtype=np.float32) - lo) / max(one(0.001), hi - lo), 0, 1)) * one(ext)
        inner = inner * (1 - ramp) + t * ramp
        mag = mag * (one(1) + one(0.1) * np.log(one(1) / one(scale)))
    return np.cos(inner) * mag, np.sin(inner) * mag * one(-1 if back else 1)


@op("ROPE", "ROPE_BACK", context=True)
def _rope(n):
    p, nums, width, back = n.p, n.f, n.shape[3], n.op == "ROPE_BACK"
    dims, mode, at = p[1], p[2], p[15]
    size = width if mode == 24 else dims
    half, rest = size // 2, (at, width - at - size)
    pos_at, ff_at = n.src[1].i, n.src[2].i if n.has(2) else None
    key = (pos_at, ff_at, p[1:], width if mode == 24 else 0, back)
    order = n.shape[:3] + (half, 2)

    def table(run, pos, ff):
        def make():
            c, s = rope_table(p, nums, run.numpy(pos_at, pos), None if ff is None else run.numpy(ff_at, ff), width, back)
            t = torch.from_numpy(np.stack((c, s)).astype(np.float32)).to(run.device)
            return t[0, :, None], t[1, :, None]                                     # [positions, 1, pairs]
        return run.once(key, make)

    def f(run, x, pos, ff=None):
        c, s = table(run, pos, ff)
        y = x if not any(rest) else x[..., at:at + size]
        if mode == 0:
            a, b = y.reshape(order).unbind(-1)
            y = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(3)
        else:
            a, b = y[..., :half], y[..., half:]
            y = torch.cat((a * c - b * s, a * s + b * c), -1)
        if any(rest):
            y = torch.cat((x[..., :at], y, x[..., at + size:]), -1)
        return y
    return f


# ---------------------------------------------------------------------- attention
@op("FLASH_ATTN_EXT")
def _flash(n):
    scale, most, cap = n.f[:3]
    if n.has(5):
        raise Unsupported("This model uses attention over listed cells, which Periscope can't run yet.")
    q, k, v = (s.shape for s in n.src[:3])
    slopes = alibi_slopes(q[1], most) if n.has(3) and most > 0 else None
    has_sink = n.has(4)

    def like(t, to):
        for d in (0, 1):
            if t.shape[d] not in (1, to[d]):
                t = t.repeat_interleave(to[d] // t.shape[d], d)
        return t

    def f(q, k, v, mask=None, sink=None, *_):
        w = q @ like(k, q.shape).transpose(-1, -2) * scale
        if cap:
            w = cap * torch.tanh(w / cap)
        if mask is not None:
            mask = mask[:, :, :q.shape[2]]
            if slopes is not None:
                mask = mask * slopes.to(mask.device)
            r = fit(mask.shape, w.shape)
            w = w + (mask if r is None else r(mask))
        if has_sink:
            w = torch.cat((w, sink.reshape(1, -1, 1, 1).expand(*w.shape[:3], 1)), -1).softmax(-1)[..., :-1]
        else:
            w = w.softmax(-1)
        return (w @ like(v, q.shape)).transpose(1, 2)
    return f


@op("LIGHTNING_INDEXER")
def _lightning(n):
    """Every query head against one key per cell: the rectified products, weighted and summed."""
    streams, _, T, cells = n.shape
    heads = n.src[0].shape[2]
    step = max(1, WIDE // max(1, heads * cells))

    def f(q, k, w, mask):
        kt, out = k[:, :, 0].transpose(-1, -2), []                                  # [s, D, cells]
        for a in range(0, T, step):
            s = (q[:, a:a + step] @ kt[:, None]).relu_()                            # [s, t, H, cells]
            out.append(w[:, 0, a:a + step, None] @ s)
        y = torch.cat(out, 1)[:, :, 0].view(n.shape)
        r = fit(mask.shape, n.shape)
        return y + (mask if r is None else r(mask))
    return f


# ---------------------------------------------------------------------- hyper-connections
@op("DSV4_HC_COMB")
def _hc_comb(n):
    """How the four residual streams are mixed: a table per token whose rows and columns each sum to one."""
    eps, times, T = n.f[0], n.p[1], n.shape[1]

    def f(mixes, scale, base):
        c = (mixes[0, 0, :, 8:] * scale.reshape(-1)[2] + base.reshape(-1)[8:]).view(T, 4, 4)     # [T, from, to]
        c = c.softmax(-1) + eps
        c = c / (c.sum(1, keepdim=True) + eps)
        for _ in range(1, times):
            c = c / (c.sum(2, keepdim=True) + eps)
            c = c / (c.sum(1, keepdim=True) + eps)
        return c[None]
    return f


@op("DSV4_HC_PRE")
def _hc_pre(n):
    scale, gated, shape = n.f[0], n.p[1], n.shape
    if gated:
        return lambda x, w: ((x * torch.sigmoid(w)).sum(2) * scale).view(shape)
    return lambda x, w: ((w[0, 0, :, None] @ x[0]) * scale).view(shape)


@op("DSV4_HC_POST")
def _hc_post(n):
    if n.has(3):
        return lambda x, r, p, c: (c[0].transpose(1, 2) @ r[0] + p[0, 0, :, :, None] * x[0, 0, :, None])[None]
    return lambda x, r, p, c=None: r + (p[0, 0, :, :, None] * x[0, 0, :, None])[None]


# ---------------------------------------------------------------------- state that is carried from token to token
@op("SSM_CONV")
def _ssm_conv(n):
    k, T = n.src[1].shape[3], n.shape[2]

    def f(sx, c):                                                                   # [s, inner, k - 1 + T], [inner, k]
        sx, c = sx[0], c.reshape(-1, k)
        y = sx[:, :, :T] * c[:, :1]
        for j in range(1, k):
            y = y + sx[:, :, j:j + T] * c[:, j:j + 1]
        return y.transpose(1, 2)[None]
    return f


def _keep(states, K):
    """The last K states, newest first; zeros where there were fewer tokens."""
    last = states[-K:][::-1]
    return last + [torch.zeros_like(last[0])] * (K - len(last))


@op("SSM_SCAN")
def _ssm_scan(n):
    """Mamba: each state decays by exp(dt A) and takes in dt B x. All tokens' factors are worked out together; only the
    running sum goes token by token (one operation each)."""
    s, x = n.src[0].shape, n.src[1].shape
    (_, heads, dim, ds), (S, T) = s, x[:2]
    K, share = max(1, n.p[0]), heads // n.src[4].shape[2]

    def f(s, x, dt, A, B, C, ids):
        dt = F.softplus(dt).view(S, T, heads, 1, 1)
        fade = (dt * A.view(1, 1, heads, 1, -1)).exp()
        if share > 1:
            B, C = B.repeat_interleave(share, 2), C.repeat_interleave(share, 2)
        come = B.view(S, T, heads, 1, ds) * (x.view(S, T, heads, dim, 1) * dt)
        h = s.index_select(0, ids.reshape(-1))
        hs = []
        for a, b in zip(fade.unbind(1), come.unbind(1)):
            h = torch.addcmul(b, h, a)
            hs.append(h)
        y = (torch.stack(hs, 1) * C.view(S, T, heads, 1, ds)).sum(-1)
        return torch.cat([y.reshape(-1)] + [h.reshape(-1) for h in _keep(hs, K)]).view(n.shape)
    return f


class _UnitInverse(torch.autograd.Function):
    """(1 + N)^-1 for the part of N [..., c, c] below the diagonal, c a power of two: solved blocks are doubled in size,
    so it takes nothing but products (a triangular solve is slow on a GPU), and the way back needs the inverse only."""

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


def delta_scan(q, k, v, g, beta, S, last=1, chunk=CHUNK):
    """The gated delta rule. q, k, v [B, T, d]; g (log of what is kept) [B, T, 1] or, one per channel, [B, T, d]; beta
    [B, T, 1]; S [B, d, d]. For every token

        S = exp(g)[:, None] * S;   S = S + k (beta (v - k S))^T;   out = q S

    -> (outputs [B, T, d], the last `last` states, newest first). Within a block of tokens the corrections
    beta (v - k S) solve a small triangular system, so a block is a few matrix products and only S goes from block to
    block: far fewer steps for a GPU, and training keeps one S per block."""
    B, T, d = v.shape
    out, states, wide = [], [], g.shape[-1] > 1
    head = T - (last - 1 if last > 1 else 0)                                        # the tokens whose states aren't wanted
    c = 1
    while c < min(chunk // (2 if wide else 1), head):
        c *= 2
    if head >= 4:
        n = -(-head // c)
        fill = n * c - head                                                         # g = beta = 0 changes nothing
        Q, Kk, V, G, W = (F.pad(a[:, :head], (0, 0, 0, fill)).reshape(B, n, c, -1) for a in (q, k, v, g, beta))
        strict = torch.ones(c, c, device=v.device).tril(-1)
        KW, first = Kk * W, G.cumsum(2).exp()
        # what is left of token j's share at token i, summed from j on (differences of one sum would lose digits)
        if wide:
            pair = (G[:, :, :, None] * strict[..., None]).cumsum(2).exp()           # [B, n, i, j, d]
            low = strict + torch.eye(c, device=v.device)
            N = torch.einsum("bnid,bnijd,bnjd->bnij", KW, pair, Kk) * strict
            seen = torch.einsum("bnid,bnijd,bnjd->bnij", Q, pair, Kk) * low
            end = Kk * pair[:, :, -1]
        else:
            low = strict + torch.eye(c, device=v.device)
            pair = (G * strict).cumsum(2).exp() * low                               # [B, n, i, j]
            N, seen = (KW @ Kk.transpose(-1, -2)) * pair, (Q @ Kk.transpose(-1, -2)) * pair
            end = Kk * pair[:, :, -1, :, None]
        M = _UnitInverse.apply(N)
        d0, dS, Q, end = M @ (V * W), M @ (KW * first), Q * first, end.transpose(-1, -2)
        left = first[:, :, -1, :, None]
        for i in range(n):
            u = d0[:, i] - dS[:, i] @ S
            out.append(Q[:, i] @ S + seen[:, i] @ u)
            S = S * left[:, i] + end[:, i] @ u
        out = [torch.cat(out, 1)[:, :head]]
        states.append(S)
    else:
        head = 0
    fade = g[:, head:].exp()
    for t in range(head, T):
        S = S * fade[:, t - head, :, None]
        S = S + k[:, t, :, None] * ((v[:, t, None] - k[:, t, None] @ S) * beta[:, t, None])
        out.append(q[:, t, None] @ S)
        states.append(S)
    return torch.cat(out, 1), _keep(states, last)


@op("GATED_DELTA_NET", context=True)
def _delta_net(n):
    S, T, H, d = n.src[2].shape
    K, pend, keep = max(1, n.p[0]), n.p[1], n.p[2]

    def rows(t, lead):                                                              # [s, T, h, x] -> [s H, T, x]
        s, T_, h, x = t.shape
        if s != S:
            t = t.repeat_interleave(S // s, 0)
        if h != H:
            t = t.repeat(1, 1, H // h, 1)
        return t.transpose(1, 2).reshape(S * H, T_, x)

    def f(run, q, k, v, g, beta, state, pk=None, pv=None, pgb=None, n_rep=None):
        M = state.reshape(S * H, d, d).transpose(1, 2)                              # ggml keeps it turned round
        first = None
        if pend:                                                                    # tokens put off until now
            r = run.numpy(n.src[9].i, n_rep).reshape(-1)
            pq, pk, pv, pgb = rows(pk, S) * 0, rows(pk, S), rows(pv, S), rows(pgb, S)
            Ms = []
            for s in range(S):
                a, m = slice(s * H, s * H + H), int(r[s])
                Ms.append(M[a] if m == 0 else delta_scan(pq[a, :m], pk[a, :m], pv[a, :m], pgb[a, :m],
                                                         pgb[a, pend:pend + m, :1], M[a])[1][0])
            M = torch.cat(Ms)
            first = M
        o, states = delta_scan(rows(q, S), rows(k, S), rows(v, S), rows(g, S), rows(beta, S), M, K)
        o = o.view(S, H, T, d).transpose(1, 2) / math.sqrt(d)
        if keep:
            states = [first if first is not None else M]
        return torch.cat([o.reshape(-1)] + [m.transpose(1, 2).reshape(-1) for m in states]).view(n.shape)
    return f


def _sequences(n, state):
    """RWKV's operations take the tokens of S sequences one after another: [S, T, heads, size] each."""
    T, H, d = n.src[0].shape[1:]
    S = math.prod(n.src[state].shape) // (H * d * d)
    return S, T // S, H, d


@op("RWKV_WKV6")
def _wkv6(n):
    S, T, H, d = _sequences(n, 5)

    def f(k, v, r, tf, td, state):
        k, v, r, td = (a.reshape(S, T, H, d) for a in (k, v, r, td))
        tf, M, out = tf.reshape(1, H, d), state.reshape(S, H, d, d), []
        rf = r * tf[:, None]
        for t in range(T):
            out.append(((r[:, t, :, None] @ M)[:, :, 0] + (rf[:, t] * k[:, t]).sum(-1, keepdim=True) * v[:, t])[:, None])
            M = M * td[:, t, :, :, None] + k[:, t, :, :, None] * v[:, t, :, None]
        return torch.cat((torch.cat(out, 1).reshape(-1), M.reshape(-1))).view(n.shape)
    return f


@op("GATED_LINEAR_ATTN")
def _gla(n):
    S, T, H, d = _sequences(n, 4)
    scale = n.f[0]

    def f(k, v, q, g, state):
        k, v, q, g = (a.reshape(S, T, H, d) for a in (k, v, q, g))
        M, out = state.reshape(S, H, d, d), []
        for t in range(T):
            M = M * g[:, t, :, :, None] + k[:, t, :, :, None] * v[:, t, :, None]
            out.append(q[:, t, :, None] @ M)
        return torch.cat((torch.stack(out, 1).reshape(-1) * scale, M.reshape(-1))).view(n.shape)
    return f


@op("RWKV_WKV7")
def _wkv7(n):
    S, T, H, d = _sequences(n, 6)

    def f(r, w, k, v, a, b, state):
        r, w, k, v, a, b = (x.reshape(S, T, H, d) for x in (r, w, k, v, a, b))
        M, out = state.reshape(S, H, d, d), []
        for t in range(T):
            s = M @ a[:, t, :, :, None]
            M = M * w[:, t, :, None] + v[:, t, :, :, None] * k[:, t, :, None] + s * b[:, t, :, None]
            out.append(M @ r[:, t, :, :, None])
        return torch.cat((torch.stack(out, 1).reshape(-1), M.reshape(-1))).view(n.shape)
    return f


# ---------------------------------------------------------------------- convolutions and pooling
def _windows(x, dim, out, k, s, p, d):
    """Every window of k numbers along `dim`, zeros outside: that axis becomes [out, k]."""
    pad = [0, 0] * (x.dim() - 1 - dim) + [p, max(0, (out - 1) * s + (k - 1) * d + 1 - p - x.shape[dim])]
    x = F.pad(x, pad)
    at = torch.arange(out, device=x.device)[:, None] * s + torch.arange(k, device=x.device)[None] * d
    return x.index_select(dim, at.reshape(-1)).unflatten(dim, (out, k))


@op("IM2COL")
def _im2col(n):
    s0, s1, p0, p1, d0, d1, two = n.p[:7]
    kh, kw = n.src[0].shape[2:]
    if not two:
        out = n.shape[2]
        return lambda _, b: _windows(b[0], 2, out, kw, s0, p0, d0).permute(0, 2, 1, 3).reshape(n.shape)
    oh, ow = n.shape[1:3]

    def f(_, b):
        y = _windows(_windows(b, 3, ow, kw, s0, p0, d0), 2, oh, kh, s1, p1, d1)     # [N, C, oh, kh, ow, kw]
        return y.permute(0, 2, 4, 1, 3, 5).reshape(n.shape)
    return f


@op("IM2COL_3D")
def _im2col_3d(n):
    s0, s1, s2, p0, p1, p2, d0, d1, d2, C = n.p[:10]
    kd, kh, kw = n.src[0].shape[1:]
    _, D, H, W = n.src[1].shape
    N = n.src[1].shape[0] // C
    od, oh, ow = n.shape[0] // N, *n.shape[1:3]

    def f(_, b):
        y = _windows(b.reshape(N, C, D, H, W), 4, ow, kw, s0, p0, d0)
        y = _windows(_windows(y, 3, oh, kh, s1, p1, d1), 2, od, kd, s2, p2, d2)     # [N, C, od, kd, oh, kh, ow, kw]
        return y.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(n.shape)
    return f


@op("CONV_TRANSPOSE_1D")
def _conv_t1(n):
    s = n.p[0]
    return lambda k, x: F.conv_transpose1d(x[0], k[0], stride=s)[None]


@op("CONV_TRANSPOSE_2D")
def _conv_t2(n):
    s = n.p[0]
    return lambda k, x: F.conv_transpose2d(x, k, stride=s)


@op("COL2IM_1D")
def _col2im_1d(n):
    s, C, crop = n.p[:3]
    T, size = n.src[0].shape[2], n.shape[3]
    k = n.src[0].shape[3] // C

    def f(a):
        at = (torch.arange(T, device=a.device)[:, None] * s + torch.arange(k, device=a.device)).reshape(-1)
        y = a.new_zeros(C, max((T - 1) * s + k, crop + size)).index_add(1, at, a[0, 0].view(T, C, k).transpose(0, 1).reshape(C, -1))
        return y[:, crop:crop + size].view(n.shape)
    return f


@op("CONV_2D")
def _conv_2d(n):
    s0, s1, p0, p1, d0, d1 = n.p[:6]
    return lambda k, x: F.conv2d(x, k, stride=(s1, s0), padding=(p1, p0), dilation=(d1, d0))


@op("CONV_2D_DW")
def _conv_2d_dw(n):
    s0, s1, p0, p1, d0, d1 = n.p[:6]
    C = n.src[1].shape[1]
    return lambda k, x: F.conv2d(x, k.reshape(C, 1, *k.shape[2:]), stride=(s1, s0), padding=(p1, p0), dilation=(d1, d0), groups=C)


@op("CONV_3D")
def _conv_3d(n):
    s0, s1, s2, p0, p1, p2, d0, d1, d2, C, N, out = n.p[:12]

    def f(k, x):
        y = F.conv3d(x.reshape(N, C, *x.shape[1:]), k.reshape(out, C, *k.shape[1:]), stride=(s2, s1, s0),
                     padding=(p2, p1, p0), dilation=(d2, d1, d0))
        return y.reshape(n.shape)
    return f


@op("POOL_1D")
def _pool_1d(n):
    kind, k, s, p = n.p[:4]

    def f(a):
        x = a.reshape(-1, 1, a.shape[3])
        y = F.avg_pool1d(x, k, s, p, count_include_pad=False) if kind == 1 else F.max_pool1d(x, k, s, p)
        return y.reshape(n.shape)
    return f


@op("POOL_2D")
def _pool_2d(n):
    kind, k0, k1, s0, s1, p0, p1 = n.p[:7]
    if kind == 1:
        return lambda a: F.avg_pool2d(a, (k1, k0), (s1, s0), (p1, p0))
    return lambda a: F.max_pool2d(a, (k1, k0), (s1, s0), (p1, p0))


@op("UPSCALE")
def _upscale(n):
    kind, corners = n.p[0] & 0xFF, bool(n.p[0] & (1 << 8))
    if n.p[0] & (1 << 9):
        raise Unsupported("This model resizes with smoothing, which Periscope can't run yet.")
    src, shape = n.src[0].shape, n.shape

    def near(a, dims):
        for d in dims:
            if src[d] != shape[d]:
                at = (torch.arange(shape[d], device=a.device) * src[d]) // shape[d]
                a = a.index_select(d, at)
        return a
    if kind == 0:
        return lambda a: near(a, (0, 1, 2, 3))
    how = {1: "bilinear", 2: "bicubic"}[kind]
    return lambda a: near(F.interpolate(a, shape[2:], mode=how, align_corners=corners), (0, 1))


@op("WIN_PART")
def _win_part(n):
    nx, ny, w = n.p[:3]
    _, H, W, C = n.src[0].shape
    return lambda a: F.pad(a[0], (0, 0, 0, nx * w - W, 0, ny * w - H)).view(ny, w, nx, w, C).transpose(1, 2).reshape(n.shape)


@op("WIN_UNPART")
def _win_unpart(n):
    w = n.p[0]
    _, H, W, C = n.shape
    nx, ny = -(-W // w), -(-H // w)
    return lambda a: a.reshape(ny, nx, w, w, C).transpose(1, 2).reshape(ny * w, nx * w, C)[:H, :W][None]


@op("GET_REL_POS")
def _get_rel_pos(n):
    _, q, k, C = n.shape
    return lambda a: a[0, 0][torch.arange(q, device=a.device)[:, None] - torch.arange(k, device=a.device)[None] + k - 1][None]


@op("ADD_REL_POS")
def _add_rel_pos(n):
    def f(a, pw, ph):
        N, h, w, m = pw.shape
        return (a.reshape(N, h, w, m, m) + ph.reshape(N, h, w, m, 1) + pw.reshape(N, h, w, 1, m)).reshape(a.shape)
    return f
