"""How fast this computer runs models through the general engine: four layers of a model at its real width, 4-bit, with
nothing in the weights (what a token costs doesn't depend on what they say). Four layers' time gives the whole model's.

    python tests/graph_speed.py [device]          # about a minute; needs python native/build.py
"""
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from periscope.graph.model import Model  # noqa: E402
from periscope.strands import LoRAWeight  # noqa: E402
from tests.big_speed import where  # noqa: E402
from tests.graph_native_test import Q, layers, words, write  # noqa: E402

DEV = sys.argv[1] if len(sys.argv) > 1 else "mps" if torch.backends.mps.is_available() else "cpu"
V, FOUR = 32000, 4


def llama_8b(path):
    D, H, KV, F, t, f = 4096, 32, 8, 14336, Q.Q4_K, Q.F32
    each = [("attn_norm.weight", (D,), f), ("attn_q.weight", (D, D), t), ("attn_k.weight", (D, D // H * KV), t),
            ("attn_v.weight", (D, D // H * KV), t), ("attn_output.weight", (D, D), t), ("ffn_norm.weight", (D,), f),
            ("ffn_gate.weight", (D, F), t), ("ffn_up.weight", (D, F), t), ("ffn_down.weight", (F, D), t)]
    return write(path, "llama", {
        "block_count": FOUR, "embedding_length": D, "context_length": 8192, "feed_forward_length": F, "attention.head_count": H,
        "attention.head_count_kv": KV, "attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 5e5, "rope.dimension_count": D // H,
        "vocab_size": V, **words(V)},
        shapes=[("token_embd.weight", (D, V), t), ("output_norm.weight", (D,), f), ("output.weight", (D, V), Q.Q6_K),
                *layers([(range(FOUR), each)])])


def qwen3_30b(path):
    D, H, KV, HD, E, F, t, f = 2048, 32, 4, 128, 16, 768, Q.Q4_K, Q.F32          # (128 experts, of which 8 work: 16 will do)
    each = [("attn_norm.weight", (D,), f), ("attn_q.weight", (D, H * HD), t), ("attn_k.weight", (D, KV * HD), t),
            ("attn_v.weight", (D, KV * HD), t), ("attn_output.weight", (H * HD, D), t), ("attn_q_norm.weight", (HD,), f),
            ("attn_k_norm.weight", (HD,), f), ("ffn_norm.weight", (D,), f), ("ffn_gate_inp.weight", (D, E), f),
            ("ffn_gate_exps.weight", (D, F, E), t), ("ffn_up_exps.weight", (D, F, E), t), ("ffn_down_exps.weight", (F, D, E), t)]
    return write(path, "qwen3moe", {
        "block_count": FOUR, "embedding_length": D, "context_length": 32768, "feed_forward_length": 6144, "attention.head_count": H,
        "attention.head_count_kv": KV, "attention.key_length": HD, "attention.value_length": HD,
        "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6, "expert_count": E, "expert_used_count": 8,
        "expert_feed_forward_length": F, **words(V)},
        shapes=[("token_embd.weight", (D, V), t), ("output_norm.weight", (D,), f), ("output.weight", (D, V), Q.Q6_K),
                *layers([(range(FOUR), each)])])


def sync():
    if DEV == "mps":
        torch.mps.synchronize()
    elif DEV == "cuda":
        torch.cuda.synchronize()


def took(fn, times=1):
    sync()
    t = time.perf_counter()
    for _ in range(times):
        fn()
    sync()
    return (time.perf_counter() - t) / times


def measure(name, make, whole, folder):
    path = make(f"{folder}/{name}.gguf")
    size = os.path.getsize(path) / 1e9
    with Model(path, DEV, n_ctx=4096, budget=3e9) as m:
        ids = [int(i) for i in np.random.default_rng(0).integers(5, 260, 1024)]
        text = m.text()
        text.read(ids[:16])
        first = took(lambda: text.read([7]))
        for _ in range(4):
            text.read([7])
        one = took(lambda: text.read([7]), 12)
        prof = where(lambda: [text.read([7]) for _ in range(8)], 8, 12)
        many = {}
        for n in (64, 512, 1024):
            took(lambda: m.text().read(ids[:n]))
            many[n] = took(lambda: m.text().read(ids[:n]))
        names = [n for n in m.lora_targets() if n.startswith("blk.") and ("attn_output" in n or "ffn_down." in n)]
        for n in names:
            w = m.W[n]
            m.W[n] = LoRAWeight(w, 8, 16.0, m.device)
        batch = [ids[i * 128:(i + 1) * 128] for i in range(4)]
        for _ in range(2):
            learn = took(lambda: m.gradients(batch, lambda n, x: x.float().logsumexp(-1).mean()))
        per = whole / FOUR
        print(f"\n{name}: {FOUR} of {whole} layers, {size:.1f} GB in the file, on {DEV}\n"
              f"  one more word: {one * 1e3:.1f} ms ({first * 1e3:.0f} ms the first time) -> about {1 / (one * per):.1f} words a second for the whole model\n"
              + "".join(f"  {n} words at once: {t:.2f} s -> about {n / (t * per):.0f} a second\n" for n, t in many.items()) +
              f"  4 × 128 words there and back with {len(names)} adapters: {learn:.2f} s -> about {learn * per:.0f} s for the whole model\n{prof}", flush=True)
    os.remove(path)


if __name__ == "__main__":
    print("torch", torch.__version__)
    with tempfile.TemporaryDirectory() as folder:
        measure("Llama 3 8B", llama_8b, 32, folder)
        measure("Qwen3 30B-A3B", qwen3_30b, 48, folder)
