"""How fast big/metal.py's kernels are on this Mac, next to torch's way (expand, then a matmul). About a minute."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from big_speed import SAMPLES, TYPES, bandwidth, sync, timed  # noqa: E402
from periscope.big import metal, quants  # noqa: E402

ROWS, WIDTH = 8192, 4096


def main():
    torch.set_grad_enabled(False)
    bw, g = bandwidth(), 1e-9
    print(f"torch {torch.__version__}; copying memory: {bw * g:.0f} GB/s")
    print("G weights/s             expand: torch   Metal |  multiply, Metal, by tokens: " + "  ".join(f"{n:5d}" for n in (1, 2, 4, 8))
          + " | expand + matmul: " + "  ".join(f"{n:5d}" for n in (1, 8, 64, 256)) + " | of the bandwidth")
    for t in TYPES:
        b, size = quants.SIZES[t]
        raw = torch.from_numpy(np.resize(SAMPLES[t], (ROWS, WIDTH // b * size))).to("mps")
        if not metal.ready(t):
            continue
        n = ROWS * WIDTH * g
        x = torch.randn(256, WIDTH, device="mps")
        old, new = (n / timed(lambda f=f: f(raw, t), 0.3) for f in (quants.expand, metal.expand))
        direct = [n / timed(lambda k=k: metal.mul(raw, t, x[:k]), 0.3) for k in (1, 2, 4, 8)]
        both = [n / timed(lambda k=k: x[:k] @ metal.expand(raw, t).T, 0.3) for k in (1, 8, 64, 256)]
        print(f"{t.name:8s}                      {old:6.2f}  {new:6.2f} |                              "
              + "  ".join(f"{v:5.1f}" for v in direct) + " |                  " + "  ".join(f"{v:5.2f}" for v in both)
              + f" | {direct[0] / g * size / b / bw:.2f}", flush=True)
    # An expert's size, one call after another: what calling a kernel costs.
    raw = torch.from_numpy(np.resize(SAMPLES[quants.GT.Q4_K], (512, 2048 // 256 * 144))).to("mps")
    x = torch.randn(1, 2048, device="mps")
    for what, fn in (("a kernel", lambda: metal.mul(raw, quants.GT.Q4_K, x)), ("torch's expand and matmul", lambda: x @ quants.expand(raw, quants.GT.Q4_K).T)):
        def many(fn=fn):
            for _ in range(200):
                fn()
        t0 = time.perf_counter()
        many()
        asked = time.perf_counter() - t0
        sync()
        print(f"one Qwen4 expert matrix (512 x 2048) with {what}: {timed(many, 0.5) / 200 * 1e6:.0f} us each, of which asking {asked / 200 * 1e6:.0f} us")


if __name__ == "__main__":
    main()
