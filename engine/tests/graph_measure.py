"""Where the general engine's numbers come from, measured (no pass or fail). From engine/:

    PERISCOPE_TINY=FOLDER DEVICE=mps python tests/graph_measure.py [model ...]

For llama.cpp's tiny models: how far the device is from the CPU with the same operations, how far each of them is from
llama.cpp's own CPU code (which looks GELU up in a coarse table), and for the worst ones the operations where the device
leaves the CPU. Distances are squared differences over the variance."""
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
import torch

from periscope.graph.llama import Llama
from periscope.graph.run import Program, run
from tests import graph_ops_test as T

DEVICE = os.environ.get("DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
STEPS = (20, 1, 30, 45)


def weights(path, device):
    have, cpu = {}, T.weights_of(path)

    def w(name):
        if name not in have:
            have[name] = cpu(name).to(device)
        return have[name]
    return w


def measure(path, look=False):
    """(device to CPU, device to llama.cpp, CPU to llama.cpp), the worst of the steps; and where they part when asked."""
    here, there, sh, st, at, worst, parted = weights(path, DEVICE), weights(path, "cpu"), {}, {}, 0, [0, 0, 0], []
    with Llama(path, n_ctx=300) as m, Llama(path, n_ctx=300, mode="real") as real:
        last = min(m.info["n_ctx_train"] or 300, 300)
        for n in STEPS:
            n = min(n, last - at)
            if n <= 0:
                break
            ids = T.words(n, at, m.info)
            s, r, at = m.step(ids, "all"), real.step(ids, "all"), at + n
            p, a, b = Program(s.graph), {}, {}
            hooks = [{i: (lambda i, x, d=d: d.__setitem__(i, x.detach().float().cpu().clone())) for i in p.at} if look else None
                     for d in (a, b)]
            y = run(p, here, s.blob, sh, DEVICE, hook=hooks[0])[p.logits].float().cpu()
            z = run(p, there, s.blob, st, "cpu", hook=hooks[1])[p.logits]
            e = T.off(y, z), T.off(y, np.frombuffer(r.blob, np.float32)), T.off(z, np.frombuffer(r.blob, np.float32))
            if look and e[0] > worst[0]:
                parted = [(p.tensors[i]["op"], p.tensors[i]["name"], T.off(a[i], b[i])) for i in p.order
                          if i in a and b[i].numel() > 1 and float(b[i].float().var()) > 0]
            worst = [max(u, v) for u, v in zip(worst, e)]
    return worst, parted


def main():
    files = T.tiny_models()
    names = sys.argv[1:] or os.environ.get("NAMES", "").split() or list(files)
    print(f"torch {torch.__version__} on {DEVICE}\n{'':30s} device-CPU  device-llama  CPU-llama", flush=True)
    begun, all_ = time.time(), []
    for name in names:
        try:
            all_.append((*measure(files[name])[0], name))
        except Exception as e:  # noqa: BLE001  (one model must not end the list)
            print(f"{name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    for a, b, c, name in sorted(all_, reverse=True):
        print(f"{name:30s} {a:9.1e} {b:12.1e} {c:12.1e}")
    print(f"{len(all_)} models in {time.time() - begun:.0f} s")
    for *_, name in sorted(all_, reverse=True)[:6]:
        print(f"\n{name}: where the device leaves the CPU")
        seen = 0.0
        for op, what, e in measure(files[name], look=True)[1]:
            if e > 1e-12 and e > 3 * seen:
                print(f"  {op:16s} {what:32s} {e:.1e}")
            seen = max(seen, e)


if __name__ == "__main__":
    main()
