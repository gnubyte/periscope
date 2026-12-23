"""What a Mac's GPU does after an error, measured: whether, and after how long, the same process and a new one can use it again.
Not a test: strands.py's `_empty` and what the engine says when the GPU is gone go by what this prints.

    python tests/mac_gpu_errors.py            # each case in a process of its own
    python tests/mac_gpu_errors.py hang       # one
"""
import os
import subprocess
import sys
import time

import torch

HANG = """#include <metal_stdlib>
using namespace metal;
kernel void hang(device float* x [[buffer(0)]], constant uint& far [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float v = x[i];
    for (uint a = 0; a < far; a++) for (uint b = 0; b < 1000000000u; b++) v = sin(v) + float(b & 7u);
    x[i] = v;
}"""
NEW = "import torch; print('a new process:', torch.ones(8, device='mps').sum().item())"


def said(e):
    return f"{type(e).__name__}: {str(e)[:230]}"


def works():
    try:
        x = torch.arange(8.0, device="mps").sum().item()
        torch.mps.synchronize()
        return x == 28.0, f"{x}"
    except Exception as e:
        return False, said(e)


def back(seconds=45):
    """Try again until it works or the time is over; say what each new answer was."""
    t0, last, n = time.time(), None, 0
    while time.time() - t0 < seconds:
        ok, s = works()
        n += 1
        if s != last:
            print(f"  after {time.time() - t0:.2f} s, try {n}: {s}", flush=True)
            last = s
        if ok:
            return True
        time.sleep(0.05 if n < 20 else 1)
    print(f"  still not after {n} tries in {seconds} s", flush=True)
    r = subprocess.run([sys.executable, "-c", NEW], capture_output=True, text=True)
    print("  " + (r.stdout.strip() or r.stderr.strip()[-300:]), flush=True)
    return False


def hang(queued=0):
    lib = torch.mps.compile_shader(HANG)
    x = torch.ones(4096, device="mps")
    t0 = time.time()
    lib.hang(x, 1000)
    for _ in range(queued):
        x = x * 1.0001
        torch.mps.commit() if hasattr(torch.mps, "commit") else None
    try:
        torch.mps.synchronize()
        print(f"  no error after {time.time() - t0:.1f} s", flush=True)
    except Exception as e:
        print(f"  {time.time() - t0:.1f} s: {said(e)}", flush=True)


def full():
    held, t0 = [], time.time()
    try:
        while len(held) < 64:
            held.append(torch.ones(256, 1024, 1024, device="mps"))           # 1 GB each
            torch.stack([h[0, 0, 0] for h in held]).sum().item()
        print("  no error", flush=True)
    except Exception as e:
        print(f"  {len(held)} GB, {time.time() - t0:.1f} s: {said(e)}", flush=True)
    held.clear()
    torch.mps.empty_cache()


CASES = {"hang": lambda: (hang(), back()), "queued": lambda: (hang(50), back()),
         "again": lambda: [(hang(), back(20)) for _ in range(4)], "full": lambda: (full(), back())}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        CASES[sys.argv[1]]()
    else:
        print(f"torch {torch.__version__}, {torch.mps.recommended_max_memory() / 1e9:.1f} GB for the GPU", flush=True)
        for c in CASES:
            print(f"{c}:", flush=True)
            try:
                r = subprocess.run([sys.executable, __file__, c], timeout=400,
                                   env={**os.environ, "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0"} if c == "full" else None)
                print(f"  ended with {r.returncode}", flush=True)
            except subprocess.TimeoutExpired:
                print("  no end after 400 s", flush=True)
