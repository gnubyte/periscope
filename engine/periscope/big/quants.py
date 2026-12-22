"""GGUF quantizations expanded with torch, on whatever device the bytes are on.

    w = expand(raw, "Q4_K")            # raw uint8 [..., bytes per row] -> float32 [..., weights per row]
    w = expand(raw, t, torch.float16)  # the same, rounded once to float16

The results are the ones ggml's `to_float` and gguf-py's `dequantize` give, bit for bit on the CPU (a GPU may fuse a
multiply and an add, which moves a value by one unit in the last place). A type without a torch version here goes
through gguf-py's numpy code instead: slower, same numbers.

How they are written, because it has to run on MPS, which nobody here could try:
- only uint8, int32, float16 and float32; no 64-bit numbers, no unsigned 16/32-bit ones (MPS has them in part only);
- nothing is written through a view that skips memory (older MPS versions silently drop such writes);
- codes and scales are multiplied in one step on a GPU, where the memory they pass through is what takes the time, and
  in two on the CPU, which is 5x slower at mixed uint8 x float32 (`_scaled`; same numbers either way);
- the codebooks of the IQ types are float tables with the signs (or IQ1's delta) already in, read by index_select with
  int32 indices, so a group of 8 weights is one lookup.
`check(t, device)` compares the device's result with the CPU's on made-up blocks, once per type; where it differs or an
op is missing, `expand` does that type on the CPU and moves the result, so a gap in MPS costs speed, not correctness.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from ..gguf_io import import_gguf

gguf = import_gguf()
GT = gguf.GGMLQuantizationType
SIZES = gguf.GGML_QUANT_SIZES            # type -> (weights per block, bytes per block)

CPU_CHUNK = 1 << 20                      # weights expanded at a time on the CPU: stays inside its cache
GPU_CHUNK = 1 << 26                      # and on a GPU: 256 MB of float32


def as_type(t):
    """A GGMLQuantizationType from itself, its name or its number."""
    if isinstance(t, str):
        return GT[t]
    return GT(int(t))


def row_bytes(t, n: int) -> int:
    """Bytes a row of `n` weights takes."""
    block, size = SIZES[as_type(t)]
    if n % block:
        raise ValueError(f"A row of {n} weights is not a whole number of {as_type(t).name} blocks of {block}")
    return n // block * size


# ---------------------------------------------------------------------- small pieces
def _f16(b):
    """Pairs of bytes -> float32 (as half floats), last axis halved."""
    b = b.contiguous()
    if b.storage_offset() % 2:
        b = b.clone()
    return b.view(torch.float16).float()


def _shr(x, n):
    return torch.bitwise_right_shift(x, n)


def _shl(x, n):
    return torch.bitwise_left_shift(x, n)


def _nib(b, dim):
    """Low nibbles, then high nibbles, on a new axis `dim`."""
    return torch.stack([b & 15, _shr(b, 4)], dim)


def _two(b, dim):
    """The four 2-bit fields of each byte on a new axis `dim`, lowest first."""
    return torch.stack([b & 3, _shr(b, 2) & 3, _shr(b, 4) & 3, _shr(b, 6)], dim)


def _bits(b, dim, to: int = 0):
    """The eight bits of each byte on a new axis `dim`, lowest first, each moved to bit `to`."""
    m = 1 << to
    return torch.stack([(_shr(b, i - to) if i >= to else _shl(b, to - i)) & m for i in range(8)], dim)


ONE_STEP: bool | None = None             # None: as the device likes it. Tests set it to try both ways on the CPU


def _scaled(q, d, minus: int = 0):
    """(q - minus) * d as fresh float32: q uint8 below 128, d float32."""
    if q.device.type != "cpu" if ONE_STEP is None else ONE_STEP:
        return (q.view(torch.int8) - minus if minus else q) * d
    q = q.float()
    return (q.sub_(minus) if minus else q).mul_(d)


_tables: dict = {}
_tlock = threading.Lock()


def _table(name: str, device) -> torch.Tensor:
    key = (name, str(device))
    t = _tables.get(key)
    if t is None:
        with _tlock:
            t = _tables[key] = torch.from_numpy(np.ascontiguousarray(_make_table(name), dtype=np.float32)).to(device)
    return t


def _make_table(name: str) -> np.ndarray:
    Q = gguf.quants
    bits = 1.0 - 2.0 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)            # [256, 8] a byte's bits as signs

    def grid(cls):
        cls.init_grid()
        return cls.grid.reshape(cls.grid_shape)
    ks = bits[np.frombuffer(Q.IQ2_XXS.ksigns, dtype=np.uint8)]                    # [128, 8] 7 bits + parity as signs
    if name == "sign8":
        return bits
    if name == "bit16":                                                           # [256, 8] a byte's bits as 0 or 16
        return (1.0 - bits) * 8.0
    if name == "ksign":
        return ks
    if name == "iq4":
        return np.array(Q.IQ4_NL.kvalues)
    if name == "e4m3":
        return Q.dequantize(np.arange(256, dtype=np.uint8), GT.F8_E4M3)
    if name == "iq2xxs":                                                          # [grid 8 bits | sign 7 bits, 8]
        return (grid(Q.IQ2_XXS)[:, None] * ks[None]).reshape(-1, 8)
    if name == "iq2xs":                                                           # [sign 7 bits | grid 9 bits, 8]
        return (grid(Q.IQ2_XS)[None] * ks[:, None]).reshape(-1, 8)
    if name == "iq1":                                                             # [delta's sign | grid 11 bits, 8]
        g = grid(Q.IQ1_S)
        return np.concatenate([g + 0.125, g - 0.125])
    return grid({"iq2s": Q.IQ2_S, "iq3xxs": Q.IQ3_XXS, "iq3s": Q.IQ3_S}[name])


def _look(name, idx):
    """Rows (or single values) of a table by int32 index, as fresh memory (so it may be changed in place)."""
    return _table(name, idx.device).index_select(0, idx.reshape(-1))


# ---------------------------------------------------------------------- one per type: [N, bytes] -> [N, weights]
def _f32(b):
    b = b.contiguous()
    if b.storage_offset() % 4:
        b = b.clone()
    return b.view(torch.float32)


def _bf16(b):
    b = b.contiguous()
    if b.storage_offset() % 2:
        b = b.clone()
    return _shl(b.view(torch.int16).to(torch.int32), 16).view(torch.float32)


def _e4m3(b):
    return _look("e4m3", b.to(torch.int32)).view(b.shape)


def _q8_0(b):
    return _scaled(b[:, 2:].view(torch.int8), _f16(b[:, :2]))


def _q4_0(b):
    return _scaled(_nib(b[:, 2:], 1).view(-1, 32), _f16(b[:, :2]), 8)


def _q4_1(b):
    dm = _f16(b[:, :4])
    return _scaled(_nib(b[:, 4:], 1).view(-1, 32), dm[:, :1]).add_(dm[:, 1:])


def _q5(qh, qs):
    return _nib(qs, 1).view(-1, 32).float().add_(_look("bit16", qh.to(torch.int32)).view(-1, 32))


def _q5_0(b):
    return _q5(b[:, 2:6], b[:, 6:]).sub_(16).mul_(_f16(b[:, :2]))


def _q5_1(b):
    dm = _f16(b[:, :4])
    return _q5(b[:, 4:8], b[:, 8:]).mul_(dm[:, :1]).add_(dm[:, 1:])


def _q2_k(b):
    n, sc, dm = b.shape[0], b[:, :16], _f16(b[:, 80:84])
    dl, ml = _scaled(sc & 15, dm[:, :1]), _scaled(_shr(sc, 4), dm[:, 1:])
    q = _two(b[:, 16:80].view(n, 2, 32), 2).view(n, 16, 16)
    return _scaled(q, dl[..., None]).sub_(ml[..., None]).view(n, 256)


def _q3_k(b):
    n, lo, hi = b.shape[0], b[:, 96:104], b[:, 104:108]
    sc = _nib(lo, 1).view(n, 16) | _shl(_two(hi, 1).view(n, 16), 4)
    dl = _scaled(sc, _f16(b[:, 108:110]), 32)
    q = _two(b[:, 32:96].view(n, 2, 32), 2).view(n, 8, 32) | _bits(b[:, :32], 1, to=2)
    return _scaled(q.view(n, 16, 16), dl[..., None], 4).view(n, 256)


def _k_scales(b):
    """The 6-bit scales and minimums of Q4_K and Q5_K (12 bytes), times the block's two half floats: [N, 8] each."""
    dm, a, m, h = _f16(b[:, :4]), b[:, 4:8], b[:, 8:12], b[:, 12:16]
    sc = torch.cat([a & 63, (h & 15) | (_shr(a, 2) & 48)], 1)
    mn = torch.cat([m & 63, _shr(h, 4) | (_shr(m, 2) & 48)], 1)
    return _scaled(sc, dm[:, :1]), _scaled(mn, dm[:, 1:])


def _q4_k(b):
    n, (dl, ml) = b.shape[0], _k_scales(b)
    q = _nib(b[:, 16:].view(n, 4, 32), 2).view(n, 8, 32)
    return _scaled(q, dl[..., None]).sub_(ml[..., None]).view(n, 256)


def _q5_k(b):
    n, (dl, ml) = b.shape[0], _k_scales(b)
    q = _nib(b[:, 48:].view(n, 4, 32), 2).view(n, 8, 32) | _bits(b[:, 16:48], 1, to=4)
    return _scaled(q, dl[..., None]).sub_(ml[..., None]).view(n, 256)


def _q6_k(b):
    n = b.shape[0]
    dl = _scaled(b[:, 192:208].view(torch.int8), _f16(b[:, 208:210]))
    hi = _two(b[:, 128:192].view(n, 2, 32), 2).view(n, 8, 32)
    q = _nib(b[:, :128].view(n, 2, 64), 2).view(n, 8, 32) | _shl(hi, 4)
    return _scaled(q.view(n, 16, 16), dl[..., None], 32).view(n, 256)


def _iq4_nl(b):
    n = b.shape[0]
    return _look("iq4", _nib(b[:, 2:], 1).to(torch.int32)).view(n, 32).mul_(_f16(b[:, :2]))


def _iq4_xs(b):
    n = b.shape[0]
    ls = _nib(b[:, 4:8], 2).view(n, 8) | _shl(_two(b[:, 2:4], 2).view(n, 8), 4)
    dl = _scaled(ls, _f16(b[:, :2]), 32)
    w = _look("iq4", _nib(b[:, 8:].view(n, 8, 16), 2).to(torch.int32))
    return w.view(n, 8, 32).mul_(dl[..., None]).view(n, 256)


def _seven(b):
    """Four 7-bit fields and the top 4 bits of each little-endian 32-bit word: b [..., 4] uint8 ->
    (int32 [..., 4], uint8 [...]). The word is never put together as a whole: its sign bit would be a scale bit."""
    top = _shr(b[..., 3], 4)
    w = b.to(torch.int32)
    w = w[..., 0] | _shl(w[..., 1], 8) | _shl(w[..., 2], 16) | _shl(w[..., 3] & 15, 24)
    return torch.stack([w & 127, _shr(w, 7) & 127, _shr(w, 14) & 127, _shr(w, 21)], -1), top


def _iq2_xxs(b):
    n, g = b.shape[0], b[:, 2:].view(-1, 8, 8)
    s, top = _seven(g[:, :, 4:])
    db = (top.float().add_(0.5) * _f16(b[:, :2])).mul_(0.25)
    w = _look("iq2xxs", _shl(g[:, :, :4].to(torch.int32), 7) | s)
    return w.view(n, 8, 32).mul_(db[..., None]).view(n, 256)


def _iq2_xs(b):
    n, q = b.shape[0], b[:, 2:66].view(-1, 32, 2).to(torch.int32)
    db = (_nib(b[:, 66:], 2).view(n, 16).float().add_(0.5) * _f16(b[:, :2])).mul_(0.25)
    return _look("iq2xs", q[..., 0] | _shl(q[..., 1], 8)).view(n, 16, 16).mul_(db[..., None]).view(n, 256)


def _iq2_s(b):
    n = b.shape[0]
    idx = b[:, 2:34].to(torch.int32) | _shl(_two(b[:, 66:74], 2).view(n, 32).to(torch.int32), 8)
    db = (_nib(b[:, 74:], 2).view(n, 16).float().add_(0.5) * _f16(b[:, :2])).mul_(0.25)
    w = _look("iq2s", idx).mul_(_look("sign8", b[:, 34:66].to(torch.int32)))
    return w.view(n, 16, 16).mul_(db[..., None]).view(n, 256)


def _iq3_xxs(b):
    n = b.shape[0]
    s, top = _seven(b[:, 66:].view(n, 8, 4))
    db = (top.float().add_(0.5) * _f16(b[:, :2])).mul_(0.5)
    w = _look("iq3xxs", b[:, 2:66].to(torch.int32)).view(n, 8, 32).mul_(_look("ksign", s).view(n, 8, 32))
    return w.mul_(db[..., None]).view(n, 256)


def _iq3_s(b):
    n = b.shape[0]
    idx = b[:, 2:66].to(torch.int32) | _shl(_bits(b[:, 66:74], 2).view(n, 64).to(torch.int32), 8)
    db = _nib(b[:, 106:], 2).view(n, 8).float().mul_(2).add_(1).mul_(_f16(b[:, :2]))
    w = _look("iq3s", idx).view(n, 8, 32).mul_(_look("sign8", b[:, 74:106].to(torch.int32)).view(n, 8, 32))
    return w.mul_(db[..., None]).view(n, 256)


def _iq1_s(b):
    n, h = b.shape[0], b[:, 34:].view(-1, 8, 2).to(torch.int32)
    h = h[..., 0] | _shl(h[..., 1], 8)
    dl = (_shr(h, 12) & 7).float().mul_(2).add_(1).mul_(_f16(b[:, :2]))
    three = torch.stack([h & 7, _shr(h, 3) & 7, _shr(h, 6) & 7, _shr(h, 9) & 7], 2)
    idx = b[:, 2:34].to(torch.int32).view(n, 8, 4) | _shl(three, 8) | _shl(_shr(h, 15), 11)[..., None]
    return _look("iq1", idx).view(n, 8, 32).mul_(dl[..., None]).view(n, 256)


def _iq1_m(b):
    """The only type whose half-float scale is spread over the block: a nibble in each of the four scale words."""
    n, sb = b.shape[0], b[:, 48:].view(-1, 4, 2)
    top = _shr(sb[..., 1], 4)
    d = _f16(torch.stack([top[:, 0] | _shl(top[:, 1], 4), top[:, 2] | _shl(top[:, 3], 4)], 1))
    s = sb.to(torch.int32)
    s = s[..., 0] | _shl(s[..., 1], 8)
    s = torch.stack([s & 7, _shr(s, 3) & 7, _shr(s, 6) & 7, _shr(s, 9) & 7], 2).view(n, 16)
    dl = s.float().mul_(2).add_(1).mul_(d)
    idx = b[:, :32].to(torch.int32) | _shl(_nib(b[:, 32:48], 2).view(n, 32).to(torch.int32), 8)
    return _look("iq1", idx).view(n, 16, 16).mul_(dl[..., None]).view(n, 256)


EXPAND = {GT.F32: _f32, GT.F16: _f16, GT.BF16: _bf16, GT.F8_E4M3: _e4m3, GT.Q8_0: _q8_0, GT.Q4_0: _q4_0, GT.Q4_1: _q4_1,
          GT.Q5_0: _q5_0, GT.Q5_1: _q5_1, GT.Q2_K: _q2_k, GT.Q3_K: _q3_k, GT.Q4_K: _q4_k, GT.Q5_K: _q5_k, GT.Q6_K: _q6_k,
          GT.IQ4_NL: _iq4_nl, GT.IQ4_XS: _iq4_xs, GT.IQ3_XXS: _iq3_xxs, GT.IQ3_S: _iq3_s, GT.IQ2_XXS: _iq2_xxs,
          GT.IQ2_XS: _iq2_xs, GT.IQ2_S: _iq2_s, GT.IQ1_S: _iq1_s, GT.IQ1_M: _iq1_m}
_PLAIN = {GT.F64: np.float64, GT.I8: np.int8, GT.I16: np.int16, GT.I32: np.int32, GT.I64: np.int64}


def expand_numpy(raw: np.ndarray, t) -> np.ndarray:
    """gguf-py's own expansion of raw uint8 [..., bytes per row] -> float32. The slow path for types without a torch
    version, and what the tests hold the torch versions against."""
    t = as_type(t)
    raw = np.ascontiguousarray(raw)
    if t in _PLAIN:
        return raw.view(_PLAIN[t]).astype(np.float32)
    try:
        return gguf.quants.dequantize(raw, t).astype(np.float32, copy=False)
    except NotImplementedError:
        raise ValueError(f"Periscope can't read weights stored as {t.name} yet") from None


def expand(raw: torch.Tensor, t, dtype=torch.float32, chunk: int | None = None) -> torch.Tensor:
    """raw uint8 [..., bytes per row] on any device -> [..., weights per row] there, as float32 (or `dtype`).
    `chunk` weights are worked on at a time, so what is needed on top of the result stays bounded. The result never
    shares memory with `raw`."""
    t = as_type(t)
    fn, (block, size) = EXPAND.get(t), SIZES[t]
    if raw.shape[-1] % size:
        raise ValueError(f"{raw.shape[-1]} bytes per row is not a whole number of {t.name} blocks of {size} bytes")
    if raw.device.type == "mps" and dtype == torch.float32:                    # 4 to 6 times faster than the torch version
        from . import metal
        if metal.fits(t, raw.shape[-1] // size * block) and metal.ready(t):
            return metal.expand(raw, t)
    if fn is None or not check(t, raw.device):
        w = expand(raw.cpu(), t, dtype, chunk) if fn is not None else \
            torch.from_numpy(np.array(expand_numpy(raw.cpu().numpy(), t))).to(dtype)
        return w.to(raw.device)
    sh = (*raw.shape[:-1], raw.shape[-1] // size * block)
    if t == GT.F32:
        w = _f32(raw).to(dtype)
        return (w.clone() if w.data_ptr() == raw.data_ptr() else w).view(sh)
    b = raw.reshape(-1, size)
    step = max(1, (chunk or (CPU_CHUNK if raw.device.type == "cpu" else GPU_CHUNK)) // block)
    if b.shape[0] <= step:
        return fn(b).to(dtype).view(sh)
    out = torch.empty(b.shape[0], block, dtype=dtype, device=raw.device)
    for i in range(0, b.shape[0], step):
        out[i:i + step] = fn(b[i:i + step])
    return out.view(sh)


# ---------------------------------------------------------------------- does this device give the right numbers?
_checked: dict = {}


def sample_blocks(t, n: int = 64, seed: int = 0) -> np.ndarray:
    """[n, bytes per block] made-up blocks of a type: random bits with half-float scales that are ordinary numbers."""
    t = as_type(t)
    b = np.random.default_rng(seed).integers(0, 256, (n, SIZES[t][1]), dtype=np.uint8)
    if t == GT.F32:
        return np.random.default_rng(seed).standard_normal(n, np.float32).view(np.uint8).reshape(n, 4)
    at = {GT.F16: (0,), GT.BF16: (0,), GT.Q4_1: (0, 2), GT.Q5_1: (0, 2), GT.Q4_K: (0, 2), GT.Q5_K: (0, 2),
          GT.Q2_K: (80, 82), GT.Q3_K: (108,), GT.Q6_K: (208,), GT.F8_E4M3: (), GT.IQ1_M: ()}.get(t, (0,))
    for i in at:
        b[:, i + 1] = (b[:, i + 1] & 0x83) | 0x38       # exponent of a half float (or bfloat) around 1
    if t == GT.IQ1_M:
        b[:, 53] = (b[:, 53] & 0x0f) | 0x80             # the third nibble and the fourth of the scale: 0x38..
        b[:, 55] = (b[:, 55] & 0x0f) | 0x30
    return b


def check(t, device) -> bool:
    """Whether `device` expands type `t` as the CPU does (tried once per type and device, on made-up blocks)."""
    device = torch.device(device)
    if device.type == "cpu":
        return True
    key = (as_type(t), device.type)
    if key not in _checked:
        fn, b = EXPAND[key[0]], torch.from_numpy(sample_blocks(key[0]))
        try:
            want, got = fn(b), fn(b.to(device)).cpu()
            # A fused multiply-add rounds once where the CPU rounds twice: allow that, measured against the block's
            # largest weight (a weight near zero is the difference of two larger numbers).
            tol = 5e-7 * want.nan_to_num().abs().amax(1, keepdim=True)
            near = (got.nan_to_num() - want.nan_to_num()).abs() <= tol
            ok = bool(near.all() and (got.isnan() == want.isnan()).all())
            why = "gives different numbers"
        except Exception as e:
            said = (str(e).splitlines() or ["no reason given"])[0][:160]
            ok, why = False, f"can't ({e.__class__.__name__}: {said})"
        if not ok:
            print(f"[big] {device.type} {why} for {key[0].name} weights; they are expanded on the CPU instead (slower)")
        _checked[key] = ok
    return _checked[key]
