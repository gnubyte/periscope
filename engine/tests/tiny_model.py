"""A tiny random model in a real GGUF file, for tests that need a model but not a download.

It is a Gemma 3 (sandwich norms, sliding-window + global layers, q/k norms) with a byte-level BPE vocabulary of the
256 bytes plus Gemma's chat markers, so Periscope's own loader, tokenizer, chat format, hooks and GGUF writer all run
on it exactly as on a real model. Its answers are noise; tests check mechanics, not quality.
"""
from __future__ import annotations

import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType, GGUFValueType

SPECIAL = ["<pad>", "<eos>", "<bos>", "<start_of_turn>", "<end_of_turn>"]


def _byte_tokens() -> list[str]:
    """GPT-2's byte-to-unicode table, as the 256 base tokens of a byte-level BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, (chr(c) for c in cs)))
    return [table[b] for b in range(256)]


def write_tiny_gemma(path: str, layers: int = 4, d_model: int = 64, ffn: int = 96, heads: int = 4, kv_heads: int = 2,
                     head_dim: int = 16, seed: int = 0, name: str = "tiny-gemma") -> str:
    rng = np.random.default_rng(seed)
    tokens = SPECIAL + _byte_tokens() + ["Ġt"]
    types = [3] * len(SPECIAL) + [1] * 257
    V = len(tokens)
    w = GGUFWriter(path, arch="gemma3")
    w.add_name(name)
    w.add_uint32("gemma3.block_count", layers)
    w.add_uint32("gemma3.embedding_length", d_model)
    w.add_uint32("gemma3.feed_forward_length", ffn)
    w.add_uint32("gemma3.attention.head_count", heads)
    w.add_uint32("gemma3.attention.head_count_kv", kv_heads)
    w.add_uint32("gemma3.attention.key_length", head_dim)
    w.add_uint32("gemma3.attention.value_length", head_dim)
    w.add_float32("gemma3.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_float32("gemma3.rope.freq_base", 10000.0)
    w.add_uint32("gemma3.attention.sliding_window", 32)
    w.add_uint32("gemma3.context_length", 2048)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "default")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", types)
    w.add_array("tokenizer.ggml.merges", ["Ġ t"])
    w.add_uint32("tokenizer.ggml.bos_token_id", 2)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_bool("tokenizer.ggml.add_bos_token", True)

    def mat(rows, cols, s=0.08):
        return (rng.standard_normal((rows, cols)) * s).astype(np.float32)

    def norm(n):   # GGUF stores Gemma's norm weights with the +1 already applied
        return (1.0 + rng.standard_normal(n) * 0.05).astype(np.float32)

    w.add_tensor("token_embd.weight", mat(V, d_model, 0.5))
    w.add_tensor("output_norm.weight", norm(d_model))
    for l in range(layers):
        p = f"blk.{l}."
        w.add_tensor(p + "attn_norm.weight", norm(d_model))
        w.add_tensor(p + "attn_q.weight", mat(heads * head_dim, d_model))
        w.add_tensor(p + "attn_k.weight", mat(kv_heads * head_dim, d_model))
        w.add_tensor(p + "attn_v.weight", mat(kv_heads * head_dim, d_model))
        w.add_tensor(p + "attn_output.weight", mat(d_model, heads * head_dim))
        w.add_tensor(p + "attn_q_norm.weight", norm(head_dim))
        w.add_tensor(p + "attn_k_norm.weight", norm(head_dim))
        w.add_tensor(p + "post_attention_norm.weight", norm(d_model))
        w.add_tensor(p + "ffn_norm.weight", norm(d_model))
        w.add_tensor(p + "ffn_gate.weight", mat(ffn, d_model))
        w.add_tensor(p + "ffn_up.weight", mat(ffn, d_model))
        w.add_tensor(p + "ffn_down.weight", mat(d_model, ffn))
        w.add_tensor(p + "post_ffw_norm.weight", norm(d_model))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


__all__ = ["write_tiny_gemma", "GGMLQuantizationType"]
