"""How fast this computer runs the big models: one repeating group of four layers of Qwen4 35B-A3B and of GLM-5.3-Flash at
their real widths, 4-bit, with made-up weights and only as many experts as fit here. What a token costs doesn't depend on
how many experts there are, so four layers' time gives the whole model's.

    python tests/big_speed.py [device]          # about two minutes
"""
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import big_glm_test as G  # noqa: E402
import big_qwen4_test as Q  # noqa: E402
from periscope.big import metal, quants  # noqa: E402
from periscope.big.glm5next import Glm5Next  # noqa: E402
from periscope.big.qwen4exp import Qwen4Exp  # noqa: E402
from periscope.gguf_io import GGUFSet, total_memory  # noqa: E402
from periscope.strands import attach, detach  # noqa: E402

GT = quants.GT
DEV = sys.argv[1] if len(sys.argv) > 1 else "mps" if torch.backends.mps.is_available() else "cpu"
QWEN = dict(D=2048, H=16, KV=2, HD=256, ROPE=64, HK=16, HV=32, DS=128, RANK=256, IH=4, ID=128, BUDGET=2048, E=16, TOP=8,
            FF=512)
GLM = dict(D=4096, FFD=12288, FFE=2048, H=64, KD=128, HDK=256, V=256, RANK=512, QRANK=1536, IH=32, ID=128, POOL=16,
           BUDGET=2048, E=8, TOPK=8, DENSE=0, NEXTN=0, L=4, MLA=[0, 0, 0, 1], FULL=[0, 0, 0, 1])
TYPES = (GT.Q4_K, GT.Q4_0, GT.Q8_0, GT.Q6_K, GT.Q3_K, GT.Q2_K, GT.IQ2_XXS, GT.F16)
SAMPLES = {t: quants.sample_blocks(t, 4096) for t in TYPES}
WHOLE = {"qwen4": ("Qwen4 35B-A3B", 40, 248320 * 2048), "glm": ("GLM-5.3-Flash", 45, 154880 * 4096)}


class Quick:
    """A random generator that doesn't take minutes for a billion numbers: it repeats a few."""
    some = np.random.default_rng(0).standard_normal(1 << 20).astype(np.float32)

    def standard_normal(self, shape=()):
        n = int(np.prod(shape, dtype=np.int64))
        return np.resize(self.some, n).reshape(shape) if n > 1 else np.float32(0.5)

    def uniform(self, lo, hi, n):
        return np.linspace(lo, hi, n)

    def integers(self, *a):
        return np.random.default_rng(0).integers(*a)


def blocks(a, t):
    """Made-up blocks in the shape `a` takes as type `t`: how fast they expand doesn't depend on what they say."""
    t = quants.as_type(t)
    b, size = quants.SIZES[t]
    return np.resize(SAMPLES[t], (*a.shape[:-1], a.shape[-1] // b * size))


def sync():
    if DEV == "mps":
        torch.mps.synchronize()
    elif DEV == "cuda":
        torch.cuda.synchronize()


def timed(fn, at_least=1.5, least=3):
    fn(), fn()
    sync()
    took = []
    while sum(took) < at_least or len(took) < least:
        t = time.perf_counter()
        fn()
        sync()
        took.append(time.perf_counter() - t)
    return float(np.median(took))


def where(fn, times, lines=16) -> str:
    """The Python functions a token spends its time in; waiting for the GPU shows up in whatever asks for a number."""
    import cProfile
    import io
    import pstats
    sync()
    prof = cProfile.Profile()
    prof.runcall(fn)
    out = io.StringIO()
    st = pstats.Stats(prof, stream=out)
    rows = sorted(((tt, nc, f) for f, (_, nc, tt, _, _) in st.stats.items()), reverse=True)[:lines]
    return "\n".join(f"      {tt / times * 1e3:7.2f} ms {nc / times:7.1f} calls  {Path(f[0]).name}:{f[1]} {f[2][:90]}" for tt, nc, f in rows)


def bandwidth():
    a = torch.zeros(1 << 28, device=DEV)                                  # 1 GB, read and written
    b = torch.empty_like(a)
    return 2 * a.numel() * 4 / timed(lambda: b.copy_(a))


def model(key, folder):
    path = f"{folder}/{key}.gguf"
    mod, sizes, make, write = ((Q, QWEN, Qwen4Exp, Q.write_tiny_qwen4) if key == "qwen4" else
                               (G, GLM, Glm5Next, G.write_tiny_glm))
    with patch.multiple(mod, **sizes), patch.object(np.random, "default_rng", lambda *_: Quick()), \
            patch.object(np.random, "RandomState", lambda *_: Quick()), patch.object(mod.gguf.quants, "quantize", blocks):
        write(path, quant="Q4_K" if key == "qwen4" else GT.Q4_K)
    return make(GGUFSet.open(path), device=DEV, budget=3e9, log=lambda *_: None), path


def many(m, groups):
    """What a pass over many tokens costs, as in training and for a batch of questions: the second of two, with nothing
    kept expanded, once just forward and once there and back with an adapter on every layer."""
    m.store._expanded, m.store.budget = 0, 3e9
    rng = np.random.default_rng(3)
    names = [f"blk.{i}.{n}.weight" for i in range(m.L) for n in ("attn_output", "attn_qkv_gate", "attn_kv_a_mqa", "ffn_down_shexp")
             if m.has(i, n + ".weight")]
    for tokens, texts, learn in ((64, 1, False), (512, 4, False), (1024, 4, False), (512, 4, True)):
        batch = [[int(i) for i in rng.integers(5, 260, tokens // texts)] for _ in range(texts)]
        lw = attach(m, names, 8, 16.0) if learn else {}
        ps = [p for w in lw.values() for p in w.trainable()]
        for _ in range(2):
            m.store.reset_stats()
            t0 = time.perf_counter()
            if learn:
                with torch.enable_grad():
                    (-sum(x.sum() for x in type(m).logprobs_many.__wrapped__(m, batch))).backward()
                assert all(p.grad is not None for p in ps)
            else:
                m.forward_many(batch, logits_for="none")
            sync()
            took = time.perf_counter() - t0
        s, products = m.store.stats(), m.pass_cost(tokens, texts, m.L if learn else 0)["products"]
        print(f"  {tokens:4d} tokens in {texts}{' there and back' if learn else ''}: {took:.2f} s for four layers, "
              f"{s['weights_expanded'] / 1e9:.2f}G weights expanded, {products / 1e12:.2f}T products, {s['bytes_read'] / 1e9:.2f} GB read",
              flush=True)
        if learn:
            detach(m, names)


def main():
    torch.set_grad_enabled(False)
    print(f"torch {torch.__version__} on {DEV}, {total_memory() / 1e9:.0f} GB of memory")
    bw = bandwidth()
    print(f"memory bandwidth, copying on this device: {bw / 1e9:.0f} GB/s")
    rate = {}
    for t in TYPES:
        shape = (8192, 4096)
        raw = torch.from_numpy(blocks(np.empty(shape, np.uint8), t)).to(DEV)
        x = torch.randn(1, 4096, device=DEV)
        direct = DEV == "mps" and metal.ready(t)
        rate[t] = shape[0] * shape[1] / timed(lambda: metal.mul(raw, t, x) if direct else x @ quants.expand(raw, t).T, 0.7)
        print(f"  {t.name:8s} {'multiplied from its bytes' if direct else 'expanded and multiplied'}: {rate[t] / 1e9:6.2f}G weights/s", flush=True)
        spread = shape[0] * shape[1] / timed(lambda: quants.expand(raw, t), 0.7)
        print(f"           expanded:              {spread / 1e9:6.2f}G weights/s", flush=True)
    w = torch.randn(8192, 4096, device=DEV)
    for n in (64, 1024):
        x = torch.randn(n, 4096, device=DEV)
        print(f"  float32  multiplied by {n:4d} tokens: {n * w.numel() / timed(lambda: x @ w.T, 0.7) / 1e12:6.3f}T products/s")
    x = torch.randn(1, 4096, device=DEV)
    print(f"  float32  multiplied:              {w.numel() / timed(lambda: x @ w.T, 0.7) / 1e9:6.2f}G weights/s")
    with tempfile.TemporaryDirectory() as d:
        for key, (name, layers, vocab) in WHOLE.items():
            m, path = model(key, d)
            assert m.L == 4
            groups = layers / m.L
            ids = [int(i) for i in np.random.default_rng(3).integers(5, 260, 256)]
            for how, keep in (("nothing kept expanded", 0), ("as Periscope runs it", None)):
                m.store._expanded, m.store.budget = keep, 3e9 if keep == 0 else 4.5e9
                st = m.new_state()
                t0 = time.perf_counter()
                m.forward(ids, st)
                sync()
                prompt = time.perf_counter() - t0
                m.forward(ids[:1], st), m.forward(ids[1:2], st)
                m.store.reset_stats()
                n = [2]

                def token():
                    m.forward([ids[n[0]]], st)
                    n[0] += 1
                step = timed(token, 3)
                s = m.store.stats()
                each = s["weights_expanded"] / (n[0] - 2)
                whole = step * groups + vocab / rate[GT.Q4_K]
                work = (each * groups + vocab) / rate[GT.Q4_K]
                print(f"{name}, {how}: four layers take {step * 1e3:.0f} ms for a token ({each / 1e9:.3f}G weights), "
                      f"{prompt:.2f} s for {len(ids)} tokens, read from the file or not: {s['bytes_read'] / 1e9:.2f} GB\n"
                      f"  so the whole model, all in memory: {whole:.2f} s per token = {1 / whole:.2f} tokens/s, of which "
                      f"about {work:.2f} s is the multiplying itself", flush=True)
                if keep is None:
                    print(where(lambda: [token() for _ in range(8)], 8), flush=True)
                if step > 3:
                    break
            many(m, groups)
            m.store.close()
            os.remove(path)


if __name__ == "__main__":
    main()
