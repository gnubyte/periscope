"""Metal kernels for the weights of a GGUF, so that a Mac's GPU works from the file's own bytes.

    if ready(t):                       # an Apple GPU, and its results were checked for this type
        w = expand(raw, t)             # raw uint8 [..., bytes per row] on "mps" -> float32 [..., weights per row]
        y = mul(raw, t, x)             # x [tokens, width] @ W.T without ever writing W out

`quants.expand` does the same with torch operations, which pass every weight through memory several times. `mul` reads
the quantized bytes once and nothing else, so its speed is the memory's: that is what makes a word at a time quick.
With many tokens, expanding once (`expand`) and one matmul is quicker; `FEW` is where the two meet.

Every type is decoded 32 weights at a time by a function `decode(block, c, q, s, m)`: weights 32c .. 32c+31 of a block are
q[i] * s[i / 16] + m[i / 16]. The numbers are those of `quants`, which are ggml's. The kernels need a row to be a whole
number of 32 weights; `ready` is False where there is no Apple GPU or the check fails, and the callers fall back to torch.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from . import quants
from .quants import GT, SIZES

FEW = 8                                  # up to this many tokens, `mul`; above, `expand` and one matmul
ROWS = 4                                 # rows a SIMD group multiplies together (they share the reading of x)

# What the kernels' language calls things, for the decoders below: H = a half float as float, U = 16 bits, W = 32 bits.
_COMMON = """
#include <metal_stdlib>
using namespace metal;
#define ALL _Pragma("clang loop unroll(full)")
"""
_HELPERS = """
#define H(p) float(as_type<half>(*(device const ushort*)(p)))
#define U(p) uint(*(device const ushort*)(p))
#define W(p) (U(p) | (U((p) + 2) << 16))
#define EACH ALL for (int i = 0; i < 32; i++)
#define SIGN(bits, i, v) (((bits) >> (i)) & 1 ? -(v) : (v))
#define PARITY(s) ((s) | ((popcount(s) & 1) << 7))
"""
_K_SCALES = """
    device const uchar* a = b + 4 + (c & 3);
    uint sc = c < 4 ? a[0] & 63 : (a[8] & 15) | ((a[0] >> 2) & 48);
    uint mn = c < 4 ? a[4] & 63 : (a[8] >> 4) | ((a[4] >> 2) & 48);
    s = H(b) * sc; m = -(H(b + 2) * mn);
"""
_TWO_BITS = "uint k = 2 * (c & 3); device const uchar* p = b + {at} + 32 * (c >> 2);"
_NIB = "EACH q[i] = {f}((b[{at} + (i & 15)] >> (i & 16 ? 4 : 0)) & 15);"
_IQ2_SCALES = "uint n = b[{at} + c]; s = float2((n & 15) + 0.5f, (n >> 4) + 0.5f) * H(b) * 0.25f;"
_DECODE = {
    GT.F16: "EACH q[i] = H(b + 2 * i); s = 1;",
    GT.BF16: "EACH q[i] = as_type<float>(U(b + 2 * i) << 16); s = 1;",
    GT.F8_E4M3: "EACH q[i] = GRID[b[i]]; s = 1;",
    GT.Q8_0: "EACH q[i] = float(as_type<char>(b[2 + i])); s = H(b);",
    GT.Q4_0: _NIB.format(at=2, f="-8 + int") + " s = H(b);",
    GT.Q4_1: _NIB.format(at=4, f="float") + " s = H(b); m = H(b + 2);",
    GT.Q5_0: "uint h = W(b + 2); EACH q[i] = float(int(((b[6 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15) + "
             "(((h >> i) & 1) << 4)) - 16); s = H(b);",
    GT.Q5_1: "uint h = W(b + 4); EACH q[i] = float(((b[8 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15) + "
             "(((h >> i) & 1) << 4)); s = H(b); m = H(b + 2);",
    GT.Q2_K: _TWO_BITS.format(at=16) + """
    uint n = U(b + 2 * c);
    EACH q[i] = float((p[i] >> k) & 3);
    s = H(b + 80) * float2(n & 15, (n >> 8) & 15); m = -(H(b + 82) * float2((n >> 4) & 15, n >> 12));""",
    GT.Q3_K: _TWO_BITS.format(at=32) + """
    EACH q[i] = float(int(((p[i] >> k) & 3) | (((b[i] >> c) & 1) << 2)) - 4);
    int v[2];
    ALL for (int j = 0; j < 2; j++) {
        uint g = 2 * c + j;
        v[j] = int(((b[96 + (g & 7)] >> (g & 8 ? 4 : 0)) & 15) | (((b[104 + (g & 3)] >> (2 * (g >> 2))) & 3) << 4)) - 32;
    }
    s = H(b + 108) * float2(v[0], v[1]);""",
    GT.Q4_K: _K_SCALES + """
    device const uint* p = (device const uint*)(b + 16 + 32 * (c >> 1));
    ALL for (int i = 0; i < 8; i++) {
        uint v = p[i] >> (4 * (c & 1));
        q[4 * i] = float(v & 15); q[4 * i + 1] = float((v >> 8) & 15);
        q[4 * i + 2] = float((v >> 16) & 15); q[4 * i + 3] = float((v >> 24) & 15);
    }""",
    GT.Q5_K: _K_SCALES + """
    device const uchar* p = b + 48 + 32 * (c >> 1);
    uint k = 4 * (c & 1);
    EACH q[i] = float(((p[i] >> k) & 15) | (((b[16 + i] >> c) & 1) << 4));""",
    GT.Q6_K: """
    uint k = c & 3;
    device const uchar* p = b + 64 * (c >> 2) + 32 * (k & 1);
    device const uchar* h = b + 128 + 32 * (c >> 2);
    EACH q[i] = float(int(((p[i] >> (4 * (k >> 1))) & 15) | (((h[i] >> (2 * k)) & 3) << 4)) - 32);
    s = H(b + 208) * float2(as_type<char>(b[192 + 2 * c]), as_type<char>(b[193 + 2 * c]));""",
    GT.IQ4_NL: "EACH q[i] = GRID[(b[2 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15]; s = H(b);",
    GT.IQ4_XS: """
    device const uchar* p = b + 8 + 16 * c;
    EACH q[i] = GRID[(p[i & 15] >> (i & 16 ? 4 : 0)) & 15];
    int v = int(((b[4 + (c >> 1)] >> (4 * (c & 1))) & 15) | (((b[2 + (c >> 2)] >> (2 * (c & 3))) & 3) << 4)) - 32;
    s = H(b) * v;""",
    GT.IQ2_XXS: """
    device const uchar* p = b + 2 + 8 * c;
    uint w = W(p + 4);
    ALL for (int j = 0; j < 4; j++) {
        uint sg = PARITY((w >> (7 * j)) & 127), g = 8 * p[j];
        ALL for (int i = 0; i < 8; i++) q[8 * j + i] = SIGN(sg, i, float(GRID[g + i]));
    }
    s = (float(w >> 28) + 0.5f) * H(b) * 0.25f;""",
    GT.IQ2_XS: """
    ALL for (int j = 0; j < 4; j++) {
        uint u = U(b + 2 + 8 * c + 2 * j), sg = PARITY(u >> 9), g = 8 * (u & 511);
        ALL for (int i = 0; i < 8; i++) q[8 * j + i] = SIGN(sg, i, float(GRID[g + i]));
    }
    """ + _IQ2_SCALES.format(at=66),
    GT.IQ2_S: """
    ALL for (int j = 0; j < 4; j++) {
        uint sg = b[34 + 4 * c + j], g = 8 * (b[2 + 4 * c + j] | (((b[66 + c] >> (2 * j)) & 3) << 8));
        ALL for (int i = 0; i < 8; i++) q[8 * j + i] = SIGN(sg, i, float(GRID[g + i]));
    }
    """ + _IQ2_SCALES.format(at=74),
    GT.IQ3_XXS: """
    uint w = W(b + 66 + 4 * c);
    ALL for (int j = 0; j < 8; j++) {
        uint sg = PARITY((w >> (7 * (j >> 1))) & 127) >> (4 * (j & 1)), g = 4 * b[2 + 8 * c + j];
        ALL for (int i = 0; i < 4; i++) q[4 * j + i] = SIGN(sg, i, float(GRID[g + i]));
    }
    s = (float(w >> 28) + 0.5f) * H(b) * 0.5f;""",
    GT.IQ3_S: """
    ALL for (int j = 0; j < 8; j++) {
        uint sg = b[74 + 4 * c + (j >> 1)] >> (4 * (j & 1)), g = 4 * (b[2 + 8 * c + j] | (((b[66 + c] >> j) & 1) << 8));
        ALL for (int i = 0; i < 4; i++) q[4 * j + i] = SIGN(sg, i, float(GRID[g + i]));
    }
    s = float(2 * ((b[106 + (c >> 1)] >> (4 * (c & 1))) & 15) + 1) * H(b);""",
    GT.IQ1_S: """
    uint h = U(b + 34 + 2 * c);
    float d = h >> 15 ? -0.125f : 0.125f;
    ALL for (int j = 0; j < 4; j++) {
        uint g = 8 * (b[2 + 4 * c + j] | (((h >> (3 * j)) & 7) << 8));
        ALL for (int i = 0; i < 8; i++) q[8 * j + i] = float(GRID[g + i]) + d;
    }
    s = float(2 * ((h >> 12) & 7) + 1) * H(b);""",
    GT.IQ1_M: """
    ALL for (int j = 0; j < 4; j++) {
        uint n = (b[32 + 2 * c + (j >> 1)] >> (4 * (j & 1))) & 15, g = 8 * (b[4 * c + j] | ((n & 7) << 8));
        float d = n >> 3 ? -0.125f : 0.125f;
        ALL for (int i = 0; i < 8; i++) q[8 * j + i] = float(GRID[g + i]) + d;
    }
    uint h = 0;
    ALL for (int j = 0; j < 4; j++) h |= (U(b + 48 + 2 * j) >> 12) << (4 * j);
    uint n = U(b + 48 + 2 * (c >> 1)) >> (6 * (c & 1));
    s = float(as_type<half>(ushort(h))) * float2(2 * (n & 7) + 1, 2 * ((n >> 3) & 7) + 1);""",
}
_HAS_MIN = {GT.Q4_1, GT.Q5_1, GT.Q2_K, GT.Q4_K, GT.Q5_K}

_KERNELS = """
// One thread per 32 weights. d: chunks in a row's block, bytes of a block.
kernel void expand(device const uchar* raw [[buffer(0)]], device float* out [[buffer(1)]],
                   uint at [[thread_position_in_grid]]) {
    float q[32]; float2 s, m = 0;
    decode(raw + ulong(at / PER) * SIZE, at % PER, q, s, m);
    device float* o = out + ulong(at) * 32;
    EACH o[i] = q[i] * s[i >> 4] + m[i >> 4];
}

// A SIMD group multiplies ROWS rows: each of its 32 threads takes every 32nd chunk of the row, and the sums are added up.
// Where fewer rows are left, the last one is done again: loops of a fixed length are what the compiler makes fast.
// d: rows, chunks in a row, tokens, bytes in a row. N: the tokens, if they are known here.
template <int N> static void multiply(device const uchar* raw, device const float* x, device float* out, constant int4& d,
                                      uint group, uint lane) {
    const int first = int(group) * ROWS, rows = min(ROWS, d.x - first), n = N ? N : d.z, width = 32 * d.y;
    float sum[ROWS][N ? N : MOST];
    for (int r = 0; r < ROWS; r++) for (int t = 0; t < n; t++) sum[r][t] = 0;
    device const uchar* w = raw + ulong(first) * ulong(d.w);
    for (int c = int(lane); c < d.y; c += 32) {
        const uint block = uint(c) / PER, part = uint(c) % PER;
        device const float* v = x + 32 * c;
        float one[32];
        if (N == 1) { EACH one[i] = v[i]; }
#if HAS_MIN
        float2 all[N ? N : MOST];
        for (int t = 0; t < n; t++) {
            all[t] = 0;
            ALL for (int i = 0; i < 16; i++) all[t] += float2(v[t * width + i], v[t * width + 16 + i]);
        }
#endif
        ALL for (int r = 0; r < ROWS; r++) {
            float q[32]; float2 s, m = 0;
            decode(w + min(r, rows - 1) * d.w + block * SIZE, part, q, s, m);
            for (int t = 0; t < n; t++) {
                device const float* u = v + t * width;
                float2 y = 0;
                if (N == 1) { ALL for (int i = 0; i < 16; i++) y += float2(q[i] * one[i], q[16 + i] * one[16 + i]); }
                else { ALL for (int i = 0; i < 16; i++) y += float2(q[i] * u[i], q[16 + i] * u[16 + i]); }
#if HAS_MIN
                sum[r][t] += dot(y, s) + dot(all[t], m);
#else
                sum[r][t] += dot(y, s);
#endif
            }
        }
    }
    for (int r = 0; r < ROWS; r++) for (int t = 0; t < n; t++) {
        const float y = simd_sum(sum[r][t]);
        if (lane == 0 && r < rows) out[t * d.x + first + r] = y;
    }
}

#define KERNEL(name, N) kernel void name(device const uchar* raw [[buffer(0)]], device const float* x [[buffer(1)]], \\
        device float* out [[buffer(2)]], constant int4& d [[buffer(3)]], \\
        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \\
    multiply<N>(raw, x, out, d, group, lane); }
KERNEL(multiply_one, 1)
KERNEL(multiply_few, 0)
"""


def _grid(t) -> str:
    """The codebook of a type as a constant of the program."""
    Q = quants.gguf.quants
    if t == GT.F8_E4M3:
        v = Q.dequantize(np.arange(256, dtype=np.uint8), t)
        return "constant float GRID[256] = {%s};" % ",".join(f"{x!r}f" if "." in repr(x) or "e" in repr(x) else "NAN"
                                                             for x in map(float, v))
    if t in (GT.IQ4_NL, GT.IQ4_XS):
        g = np.array(Q.IQ4_NL.kvalues)
    else:
        cls = {GT.IQ2_XXS: Q.IQ2_XXS, GT.IQ2_XS: Q.IQ2_XS, GT.IQ2_S: Q.IQ2_S, GT.IQ3_XXS: Q.IQ3_XXS, GT.IQ3_S: Q.IQ3_S,
               GT.IQ1_S: Q.IQ1_S, GT.IQ1_M: Q.IQ1_S}.get(t)
        if cls is None:
            return ""
        cls.init_grid()
        g = cls.grid.reshape(-1)
    return "constant char GRID[%d] = {%s};" % (len(g), ",".join(str(int(x)) for x in g))


def decoder(t) -> str:
    """The decoder of a type, in the part of Metal's language that is C++ too."""
    t = quants.as_type(t)
    block, size = SIZES[t]
    chunk = max(block, 32)
    return "\n".join([_HELPERS, f"#define PER {chunk // 32}u", f"#define SIZE {size * chunk // block}u",
                      f"#define HAS_MIN {int(t in _HAS_MIN)}", _grid(t),
                      "static inline void decode(device const uchar* b, uint c, thread float* q, thread float2& s, "
                      "thread float2& m) {", _DECODE[t], "}"])


def source(t) -> str:
    return "\n".join([_COMMON, f"#define ROWS {ROWS}\n#define MOST {FEW}", decoder(t), _KERNELS])


# GLM-5.3-Flash's stream weights: a softmax, then rows and columns made to sum to 1 in turn, some 20 times. As torch
# operations that is 160 small ones per layer; here it is one. d: streams, rounds.
_BALANCE = _COMMON + """
kernel void balance(device const float* logits [[buffer(0)]], device float* out [[buffer(1)]], constant float& eps [[buffer(2)]],
                    constant int2& d [[buffer(3)]], uint at [[thread_position_in_grid]]) {
    const int n = d.x;
    float c[8][8];
    device const float* v = logits + ulong(at) * n * n;
    for (int i = 0; i < n; i++) {
        float top = v[i * n], sum = 0;
        for (int j = 1; j < n; j++) top = max(top, v[i * n + j]);
        for (int j = 0; j < n; j++) { c[i][j] = exp(v[i * n + j] - top); sum += c[i][j]; }
        for (int j = 0; j < n; j++) c[i][j] = c[i][j] / sum + eps;
    }
    for (int k = 0; k < d.y; k++) {
        if (k) for (int i = 0; i < n; i++) {
            float sum = eps;
            for (int j = 0; j < n; j++) sum += c[i][j];
            for (int j = 0; j < n; j++) c[i][j] /= sum;
        }
        for (int j = 0; j < n; j++) {
            float sum = eps;
            for (int i = 0; i < n; i++) sum += c[i][j];
            for (int i = 0; i < n; i++) c[i][j] /= sum;
        }
    }
    device float* o = out + ulong(at) * n * n;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) o[i * n + j] = c[i][j];
}
"""

# ---------------------------------------------------------------------- calling them
_libs: dict = {}
_lock = threading.Lock()


def _lib(t):
    lib = _libs.get(t)
    if lib is None:
        lib = _libs[t] = torch.mps.compile_shader(source(t))
        if lib.multiply_one.thread_execution_width != 32:
            raise RuntimeError(f"this GPU works in groups of {lib.multiply_one.thread_execution_width}, not 32")
    return lib


def fits(t, width: int) -> bool:
    """Whether rows of `width` weights are made of whole chunks."""
    return width % max(32, SIZES[t][0]) == 0


def expand(raw: torch.Tensor, t) -> torch.Tensor:
    t = quants.as_type(t)
    block, size = SIZES[t]
    n = raw.numel() // size * block
    out = torch.empty((*raw.shape[:-1], raw.shape[-1] // size * block), dtype=torch.float32, device=raw.device)
    if n:
        _lib(t).expand(raw.contiguous(), out, threads=(n // 32,))
    return out


def mul(raw: torch.Tensor, t, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """x [tokens, width] @ W.T for W's bytes `raw` [rows, bytes per row]: float32 [tokens, rows], or written to `out`."""
    t = quants.as_type(t)
    rows, size, n = raw.shape[0], raw.shape[1], x.shape[0]
    x, raw = x.float().contiguous(), raw.contiguous()
    lib = _lib(t)
    if out is None:
        out = torch.empty((n, rows), dtype=torch.float32, device=x.device)
    if n > FEW:
        for a in range(0, n, FEW):
            mul(raw, t, x[a:a + FEW], out[a:a + FEW])
        return out
    if n and rows:
        (lib.multiply_one if n == 1 else lib.multiply_few)(
            raw, x, out, (rows, x.shape[1] // 32, n, size), threads=(-(-rows // ROWS) * 32,), group_size=(32,),
            arg_casts={3: "int32"})
    return out


_ready: dict = {}


def ready(t) -> bool:
    """Whether this computer's GPU runs the kernels for type `t` and gives the CPU's numbers (tried once per type)."""
    t = quants.as_type(t)
    if t not in _ready:
        with _lock:
            if t not in _ready:
                _ready[t] = _try(t)
    return _ready[t]


def _try(t) -> bool:
    if t not in _DECODE or not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return False
    try:
        block, size = SIZES[t]
        width, rows = max(block, 32) * 3, 7
        raw = torch.from_numpy(quants.sample_blocks(t, rows * width // block)).reshape(rows, -1)
        want = quants.expand(raw, t).nan_to_num()
        got = expand(raw.to("mps"), t).cpu().nan_to_num()
        top = want.abs().amax()
        if not bool(((got - want).abs() <= 1e-6 * top).all()):
            raise ArithmeticError("different weights")
        if t == GT.F8_E4M3:                                    # its made-up bytes hold codes that aren't numbers
            return True
        x = torch.from_numpy(np.random.default_rng(1).standard_normal((3, width), np.float32))
        for n in (1, 3):
            y, z = x[:n] @ want.T, mul(raw.to("mps"), t, x[:n].to("mps")).cpu()
            if not bool(((y - z).abs() <= 1e-6 * top * width).all()):
                raise ArithmeticError("different products")
        return True
    except Exception as e:
        said = (str(e).splitlines() or ["no reason given"])[0][:200]
        print(f"[big] no Metal kernel for {t.name} weights on this Mac ({e.__class__.__name__}: {said}); torch does them (slower)")
        return False


def balance(logits: torch.Tensor, rounds: int, eps: float) -> torch.Tensor:
    """logits [T, n, n] on "mps", n up to 8 -> softmax over the last axis plus `eps`, columns made to sum to 1, then
    `rounds` - 1 times rows and columns."""
    lib = _libs.get("balance")
    if lib is None:
        lib = _libs["balance"] = torch.mps.compile_shader(_BALANCE)
    out = torch.empty_like(logits)
    if len(logits):
        lib.balance(logits.contiguous(), out, float(eps), (logits.shape[-1], int(rounds)), threads=(len(logits),),
                    arg_casts={3: "int32"})
    return out
