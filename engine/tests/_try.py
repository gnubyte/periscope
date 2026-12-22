"""Variants of the multiply kernel, timed."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from big_speed import SAMPLES, timed
from periscope.big import metal, quants
GT = quants.GT
UN = '_Pragma("clang loop unroll(full)") '
def unrolled(s):
    s = s.replace("#define EACH for", "#define EACH " + UN + "for")
    for a in ("for (int i = 0; i < 16; i++)", "for (int i = 0; i < 32; i++)", "for (int i = 0; i < 8; i++)", "for (int i = 0; i < 4; i++)",
              "for (int j = 0; j < 4; j++)", "for (int j = 0; j < 8; j++)", "for (int j = 0; j < 2; j++)", "for (int r = 0; r < ROWS; r++)"):
        s = s.replace("#define EACH " + UN + a, "#define EACH " + UN + "@@").replace(a, UN + a).replace("@@", a)
    return s
def rows(s, n): return s.replace(f"#define ROWS {metal.ROWS}\n", f"#define ROWS {n}\n")
def fixed(s):   # all ROWS rows always (the caller's shapes divide), so the loop can be unrolled
    return s.replace("for (int r = 0; r < rows; r++) {", UN + "for (int r = 0; r < ROWS; r++) {")
def vec(s):     # x read as float4s, q kept as float4s
    return s.replace("float2 y = 0;\n                for (int i = 0; i < 16; i++) y += float2(q[i] * u[i], q[16 + i] * u[16 + i]);",
      "float2 y = 0;\n                " + UN + "for (int i = 0; i < 4; i++) { device const packed_float4* z = (device const packed_float4*)u; y += float2(dot(float4(q[4*i],q[4*i+1],q[4*i+2],q[4*i+3]), float4(z[i])), dot(float4(q[16+4*i],q[17+4*i],q[18+4*i],q[19+4*i]), float4(z[4+i]))); }")
def words(s):   # Q4_K: 32 bits at a time
    return s.replace("""    device const ushort* p = (device const ushort*)(b + 16 + 32 * (c >> 1));
    uint k = 4 * (c & 1);
    for (int i = 0; i < 16; i++) {
        uint v = uint(p[i]) >> k;
        q[2 * i] = float(v & 15); q[2 * i + 1] = float((v >> 8) & 15);
    }""", """    device const uint* p = (device const uint*)(b + 16 + 32 * (c >> 1));
    uint k = 4 * (c & 1);
    """ + UN + """for (int i = 0; i < 8; i++) {
        float4 v = float4(as_type<uchar4>((p[i] >> k) & 0x0f0f0f0fu));
        q[4 * i] = v.x; q[4 * i + 1] = v.y; q[4 * i + 2] = v.z; q[4 * i + 3] = v.w;
    }""")
def copyx(s):   # x once into registers for all rows
    return s.replace("        for (int r = 0; r < rows; r++) {\n            float q[32]", "        float xs[32]; " + UN + "for (int i = 0; i < 32; i++) xs[i] = v[i];\n        for (int r = 0; r < rows; r++) {\n            float q[32]") \
            .replace("device const float* u = v + t * width;", "thread const float* u = xs;")
V = {"as is": lambda s: s, "unrolled": unrolled, "unrolled, 1 row": lambda s: rows(unrolled(s), 1), "unrolled, 2 rows": lambda s: rows(unrolled(s), 2),
     "unrolled, 8 rows": lambda s: rows(unrolled(s), 8), "unrolled, all rows": lambda s: fixed(unrolled(s)), "unrolled, all rows, 2": lambda s: rows(fixed(unrolled(s)), 2),
     "unrolled, vec": lambda s: unrolled(vec(s)), "unrolled, words": lambda s: unrolled(words(s)), "unrolled, words, vec": lambda s: unrolled(words(vec(s))),
     "unrolled, words, vec, all rows": lambda s: fixed(unrolled(words(vec(s)))), "unrolled, x copied": lambda s: unrolled(copyx(s)),
     "unrolled, words, x copied, all rows": lambda s: fixed(unrolled(words(copyx(s)))), "unrolled, words, x copied, all rows, 2": lambda s: rows(fixed(unrolled(words(copyx(s)))), 2),
     "unrolled, words, x copied, all rows, 8": lambda s: rows(fixed(unrolled(words(copyx(s)))), 8)}
def run(t, name, change):
    b, size = quants.SIZES[t]
    out = []
    try:
        src = change(metal.source(t))
        lib = torch.mps.compile_shader(src)
        import re
        R = int(re.search(r"#define ROWS (\d+)", src).group(1))
        for rows_, width in ((8192, 4096), (512, 2048)):
            raw = torch.from_numpy(np.resize(SAMPLES[t], (rows_, width // b * size))).to("mps")
            x = torch.randn(1, width, device="mps"); y = torch.empty(1, rows_, device="mps")
            many = 1 if rows_ > 1000 else 64
            def f():
                for _ in range(many):
                    lib.multiply_one(raw, x, y, (rows_, width // 32, 1, raw.shape[1]), threads=(-(-rows_ // R) * 32,), group_size=(32,), arg_casts={3: "int32"})
            s = min(timed(f, 0.4, 5) for _ in range(2))
            off = float((y.cpu() - x.cpu() @ quants.expand(raw.cpu(), t).T).abs().max() / (x.norm().cpu() * quants.expand(raw.cpu(), t).norm(dim=1).max()))
            out.append(f"{many * rows_ * width / s / 1e9:6.1f}G/s (off {off:.0e})")
    except Exception as e:
        out.append(f"{type(e).__name__}: {str(e)[:300]}")
    print(f"  {t.name:6s} {name:42s} " + "   ".join(out), flush=True)
torch.set_grad_enabled(False)
print("                                             8192 x 4096              512 x 2048")
for name, change in V.items():
    run(GT.Q4_K, name, change)
for t in (GT.Q6_K, GT.Q2_K, GT.IQ2_XXS, GT.Q8_0):
    for name in ("as is", "unrolled", "unrolled, all rows", "unrolled, x copied", "unrolled, vec"):
        run(t, name, V[name])
