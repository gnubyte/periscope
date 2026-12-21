"""A tiny qwen4exp-like GGUF holding only the engram (PLE n-gram hash) metadata and its table, so the engram code is
tested on real GGUF bytes without a 100 GB download.

    from engram_fixture import write_engram_gguf
    fx = write_engram_gguf(tmp / "e.gguf", ggml_type="Q5_1", split=True)
    fx.paths     # the file, or its shards (`e-00001-of-00002.gguf`, ... like llama.cpp's gguf-split)
    fx.table     # float32 [rows, width]: what ggml dequantizes the stored bytes to (scale not applied)
    fx.params    # the constants written to the metadata

Table bytes are random *blocks* (scales, nibbles, high bits) rather than quantized floats, and `fx.table` is worked
out from them by plain scalar transliterations of ggml's dequantize_row_* (ggml/src/ggml-quants.c and
ggml_f8_e4m3_to_fp32 in ggml-impl.h at llama.cpp 6a72ead), independent of the gguf package and of the code under
test. Supported: F32, F16, BF16, Q8_0, Q4_0, Q5_1, IQ4_NL and F8_E4M3 (type 43; the gguf writer doesn't know it, so
the table is written as I8, which has the same 1-byte layout, and the type id in the header is patched).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType, GGUFWriter

ARCH = "qwen4exp"
TABLE = "per_layer_token_embd.weight"
SCALE = "per_layer_token_embd.scale"
F8_E4M3 = 43
KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q4_0": (32, 18), "Q5_1": (32, 24),
         "IQ4_NL": (32, 18), "F8_E4M3": (1, 1)}


@dataclass
class EngramFixture:
    paths: list[str]
    table: np.ndarray              # float32 [rows, width], exact dequantized values (before any scale)
    raw: np.ndarray                # uint8 [rows, row_bytes] as stored
    params: dict = field(default_factory=dict)
    ggml_type: str = "Q8_0"
    scale: float | None = None


# ---------------------------------------------------------------------------------------------- reference dequant

def _f16(b: bytes) -> float:
    return float(np.frombuffer(b, dtype="<f2")[0].astype(np.float32))


def f8_e4m3_value(x: int) -> float:
    """ggml_f8_e4m3_to_fp32, written out from the OCP FP8 rules it implements."""
    if x & 0x7F == 0x7F:
        return float("nan")
    e, m = (x >> 3) & 0xF, x & 0x7
    mag = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -mag if x & 0x80 else mag


def reference_dequant_row(type_name: str, row: bytes, width: int) -> list[float]:
    """One row, value by value, as ggml's C code computes it (float32 arithmetic via numpy scalars)."""
    f32 = np.float32
    out: list[float] = []
    if type_name == "F32":
        return [float(v) for v in np.frombuffer(row, dtype="<f4")]
    if type_name == "F16":
        return [float(v) for v in np.frombuffer(row, dtype="<f2").astype(np.float32)]
    if type_name == "BF16":
        return [float(np.array([v << 16], dtype=np.uint32).view(np.float32)[0])
                for v in np.frombuffer(row, dtype="<u2").tolist()]
    if type_name == "F8_E4M3":
        return [f8_e4m3_value(b) for b in row]
    bs, ts = BLOCK[type_name]
    for i in range(width // bs):
        b = row[i * ts:(i + 1) * ts]
        if type_name == "Q8_0":                 # y = qs[j]*d
            d = f32(_f16(b[:2]))
            out += [float(f32(q) * d) for q in np.frombuffer(b[2:], dtype=np.int8).tolist()]
        elif type_name == "Q4_0":               # y[j] = (lo-8)*d, y[j+16] = (hi-8)*d
            d = f32(_f16(b[:2]))
            qs = b[2:]
            out += [float(f32((qs[j] & 0x0F) - 8) * d) for j in range(16)]
            out += [float(f32((qs[j] >> 4) - 8) * d) for j in range(16)]
        elif type_name == "Q5_1":               # 5-bit with min: x = nibble | high bit from qh; y = x*d + m
            d, m = f32(_f16(b[:2])), f32(_f16(b[2:4]))
            qh = struct.unpack("<I", b[4:8])[0]
            qs = b[8:]
            lo, hi = [], []
            for j in range(16):
                xh0 = ((qh >> (j + 0)) << 4) & 0x10
                xh1 = ((qh >> (j + 12))) & 0x10
                lo.append(float(f32((qs[j] & 0x0F) | xh0) * d + m))
                hi.append(float(f32((qs[j] >> 4) | xh1) * d + m))
            out += lo + hi
        elif type_name == "IQ4_NL":             # y[j] = d*kvalues[lo], y[j+16] = d*kvalues[hi]
            d = f32(_f16(b[:2]))
            qs = b[2:]
            out += [float(d * f32(KVALUES_IQ4NL[qs[j] & 0x0F])) for j in range(16)]
            out += [float(d * f32(KVALUES_IQ4NL[qs[j] >> 4])) for j in range(16)]
        else:
            raise ValueError(type_name)
    return out


def random_table(type_name: str, rows: int, width: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(raw uint8 [rows, row_bytes], float32 [rows, width]) for random but valid stored bytes of a type."""
    bs, ts = BLOCK[type_name]
    if width % bs:
        raise ValueError(f"width {width} is not a multiple of {type_name}'s block size {bs}")
    nb = width // bs
    if type_name == "F32":
        raw = rng.standard_normal((rows, width)).astype("<f4").view(np.uint8)
    elif type_name == "F16":
        raw = rng.standard_normal((rows, width)).astype("<f2").view(np.uint8)
    elif type_name == "BF16":
        bits = (rng.standard_normal((rows, width)).astype("<f4").view("<u4") >> 16).astype("<u2")
        raw = bits.view(np.uint8)
    elif type_name == "F8_E4M3":
        raw = rng.integers(0, 256, (rows, width), dtype=np.uint8)
        raw[(raw & 0x7F) == 0x7F] ^= 0x01          # no NaN codes: keep the comparisons simple
    else:
        raw = rng.integers(0, 256, (rows, nb, ts), dtype=np.uint8)
        d = rng.uniform(0.002, 0.05, (rows, nb)) * rng.choice([-1.0, 1.0], (rows, nb))
        raw[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, nb, 2)
        if type_name == "Q5_1":
            m = rng.uniform(-0.5, 0.5, (rows, nb))
            raw[:, :, 2:4] = m.astype("<f2").view(np.uint8).reshape(rows, nb, 2)
        raw = raw.reshape(rows, nb * ts)
    raw = np.ascontiguousarray(raw.reshape(rows, nb * ts))
    table = np.array([reference_dequant_row(type_name, bytes(raw[r]), width) for r in range(rows)], dtype=np.float32)
    return raw, table


# ---------------------------------------------------------------------------------------------- writer

def default_params(seed: int = 0, ngram_size: int = 3, heads_per_ngram: int = 2, width: int = 32,
                   vocab_sizes: list[int] | None = None) -> dict:
    rng = np.random.default_rng(seed + 1000)
    n_heads = (ngram_size - 1) * heads_per_ngram
    vocab = list(vocab_sizes) if vocab_sizes else [int(v) for v in rng.integers(80, 120, n_heads)]
    offsets = [int(sum(vocab[:h])) for h in range(n_heads)]
    mult = [int(v) | 1 for v in rng.integers(2**40, 2**45, ngram_size, dtype=np.int64)]   # like the real ~45-bit ones
    return {"block_count": 4, "layers": [1], "ngram_size": ngram_size, "heads_per_ngram": heads_per_ngram,
            "conv_kernel": 4, "eos_token_id": 5, "image_token_id": None, "width": width,
            "multipliers": mult, "head_offsets": offsets, "head_vocab_sizes": vocab, "n_vocab": 600,
            "full_attention_interval": 4}


def _patch_tensor_type(path: str, name: str, old: int, new: int):
    """Rewrite one tensor's ggml type id in a GGUF header (found by its name record, not by the code under test)."""
    data = bytearray(Path(path).read_bytes())
    rec = struct.pack("<Q", len(name)) + name.encode()
    pos = data.find(rec)
    if pos < 0:
        raise ValueError(f"{name} not in {path}")
    p = pos + len(rec)
    nd = struct.unpack_from("<I", data, p)[0]
    p += 4 + 8 * nd
    if struct.unpack_from("<I", data, p)[0] != old:
        raise ValueError(f"{name}: expected type {old}")
    struct.pack_into("<I", data, p, new)
    Path(path).write_bytes(bytes(data))


def write_engram_gguf(path, ggml_type: str = "Q8_0", *, seed: int = 0, params: dict | None = None,
                      split: bool = False, layout: str = "merged", pad_rows: int = 0, table_rows: int | None = None,
                      scale: float | None = None, arch: str = ARCH, array_type=GGUFValueType.UINT64,
                      omit: tuple[str, ...] = (), extra_kv: dict | None = None,
                      extra_tensors: dict | None = None) -> EngramFixture:
    """Write the fixture. `params` overrides `default_params(seed)` entries. `split` writes a metadata-only first
    shard and puts the table (and scale) in later shards. `layout="per_head"` writes the ENGRAFT fork's
    `ple_ngram_embd.{h}.weight` tensors instead of llama.cpp's single table. `table_rows` forces the table's row
    count (to test a too-small table); `omit` drops metadata keys (without the `qwen4exp.` prefix);
    `array_type` is the GGUF type used for the three hash-constant arrays; `extra_kv` adds raw
    {key: (value, GGUFValueType[, subtype])} entries; `extra_tensors` adds {name: float32 array} tensors written
    after the table, so the file looks like a whole model rather than a table-only (--shard) file.

    With scale=None, no extra tensors and no split, the file holds exactly one tensor, the table: llama.cpp's
    "PLE-only" file, which replaces a model's own table when loaded after it."""
    p = default_params(seed)
    p.update(params or {})
    rng = np.random.default_rng(seed)
    rows_needed = max(o + v for o, v in zip(p["head_offsets"], p["head_vocab_sizes"]))
    rows = table_rows if table_rows is not None else rows_needed + pad_rows
    width = p["width"]
    raw, table = random_table(ggml_type, rows, width, rng)

    path = str(path)
    w = GGUFWriter(path, arch=arch, split_max_tensors=1 if split else 0, small_first_shard=split)
    pre = f"{arch}."

    def put(key, fn, *args):
        if key not in omit:
            fn(pre + key, *args)

    put("block_count", w.add_uint32, p["block_count"])
    put("full_attention_interval", w.add_uint32, p["full_attention_interval"])
    put("ple.layers", w.add_array, p["layers"])
    put("ple.ngram_size", w.add_uint32, p["ngram_size"])
    put("ple.heads_per_ngram", w.add_uint32, p["heads_per_ngram"])
    put("ple.conv_kernel", w.add_uint32, p["conv_kernel"])
    put("ple.eos_token_id", w.add_uint32, p["eos_token_id"])
    if p.get("image_token_id"):
        put("ple.image_token_id", w.add_uint32, p["image_token_id"])
    put("embedding_length_per_layer_input", w.add_uint32, width)
    for key, name in (("ple.layer_multipliers", "multipliers"), ("ple.head_offsets", "head_offsets"),
                      ("ple.head_vocab_sizes", "head_vocab_sizes")):
        if key not in omit:
            w.add_key_value(pre + key, list(p[name]), GGUFValueType.ARRAY, array_type)
    for key, spec in (extra_kv or {}).items():
        w.add_key_value(key, *spec)

    def add(name: str, raw_rows: np.ndarray):
        if ggml_type == "F32":
            w.add_tensor(name, raw_rows.view("<f4").reshape(raw_rows.shape[0], width))
        elif ggml_type == "F16":
            w.add_tensor(name, raw_rows.view("<f2").reshape(raw_rows.shape[0], width))
        elif ggml_type == "F8_E4M3":
            w.add_tensor(name, raw_rows, raw_dtype=Q.I8)        # patched to type 43 below
        else:
            w.add_tensor(name, raw_rows, raw_dtype=Q[ggml_type])

    names = []
    if layout == "merged":
        add(TABLE, raw)
        names.append(TABLE)
    elif layout == "per_head":
        for h, (o, v) in enumerate(zip(p["head_offsets"], p["head_vocab_sizes"])):
            name = f"ple_ngram_embd.{h}.weight"
            add(name, raw[o:o + v])
            names.append(name)
    else:
        raise ValueError(layout)
    if scale is not None:
        w.add_tensor(SCALE, np.array([scale], dtype=np.float32))
    for name, arr in (extra_tensors or {}).items():
        w.add_tensor(name, np.asarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    if split:
        stem = path[:-5] if path.endswith(".gguf") else path
        n_files = 1 + len(names) + (1 if scale is not None else 0) + len(extra_tensors or {})
        paths = [f"{stem}-{i:05d}-of-{n_files:05d}.gguf" for i in range(1, n_files + 1)]
    else:
        paths = [path]
    if ggml_type == "F8_E4M3":
        for name in names:
            for fp in paths:
                if (struct.pack("<Q", len(name)) + name.encode()) in Path(fp).read_bytes()[:1 << 20]:
                    _patch_tensor_type(fp, name, int(Q.I8), F8_E4M3)
                    break
    return EngramFixture(paths=paths, table=table, raw=raw, params=p, ggml_type=ggml_type, scale=scale)


def random_tokens(rng: np.random.Generator, n: int, vocab: int, eos: int, p_eos: float = 0.1) -> list[int]:
    """Random token ids with EOS sprinkled in (so window cuts happen)."""
    t = rng.integers(0, vocab, n)
    t[rng.random(n) < p_eos] = eos
    return [int(x) for x in t]
