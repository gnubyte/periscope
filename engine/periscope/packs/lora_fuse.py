"""Make a LoRA trained elsewhere loadable by llama.cpp when the GGUF has fused tensors (Qwen4, Qwen 3.5): fuse the adapters
of split projections into them. (An adapter that Periscope trains itself is on the file's own tensors: it needs none of this.)

    from periscope.packs import lora_fuse
    base = lora_fuse.inspect_base("Qwen4-35B-A3B-UD-Q4_K_XL.gguf")     # header only: no weights are read
    base["fused"][0]   # illustrative, sizes to check on the Spark: {'fused_name': 'blk.0.attn_qkv_gate.weight',
                       #   'parts': ['blk.0.attn_qkv.weight', 'blk.0.attn_gate.weight'], 'part_rows': [QKV, Z], ...}
    report = lora_fuse.fuse("my-lora.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "my-lora-fused.gguf")
    report["verified"], report["max_abs_error"]   # True, float rounding: the fused adapter reproduces every part
    lora_fuse.verify("my-lora.gguf", "my-lora-fused.gguf", base_gguf="Qwen4-...gguf")   # the same check, on its own

    python -m periscope.packs.lora_fuse my-lora.gguf --base BASE.gguf --out my-lora-fused.gguf [--dry-run]

**The problem.** llama.cpp's converter writes some pairs of projections that read the same input as ONE weight, so
the runtime does one matrix multiply instead of two. For Qwen4 (llama.cpp arch `qwen4exp`) and Qwen3.5 the Gated
DeltaNet layers' `in_proj_qkv` and `in_proj_z` become one `blk.N.attn_qkv_gate.weight` (and `in_proj_b` +
`in_proj_a` become `blk.N.ssm_beta_alpha.weight`). A LoRA trained with PEFT/Unsloth on `in_proj_qkv` and `in_proj_z`
is converted by `convert_lora_to_gguf.py` into SEPARATE adapters named `blk.N.attn_qkv.weight.lora_a/b` and
`blk.N.attn_gate.weight.lora_a/b` (the converter's merge step skips LoRA tensors). The base GGUF has no tensor of
either name, so llama.cpp refuses the adapter: "LoRA tensor 'blk.0.attn_qkv.weight' does not exist in base model".

**The fix is exact, not an approximation.** A LoRA part changes its weight by dW_i = s_i * B_i @ A_i, with B_i of
shape (rows_i, r_i), A_i of shape (r_i, inputs) and s_i = alpha_i / r_i. The fused weight is the parts stacked by
rows, so its change is the parts' changes stacked by rows:

    [dW_1; dW_2; ...] = s_f * B_f @ A_f     A_f = vstack(A_1, A_2, ...)        rank r_f = r_1 + r_2 + ...
                                            B_f = block-diagonal(B_1 * s_1/s_f, B_2 * s_2/s_f, ...)

where s_f = alpha / r_f is the scale llama.cpp gives the fused pair. Each part's own scale is folded into its block
of B, so the fused pair reproduces the converted adapter's per-part scales exactly, including parts with different
ranks (PEFT `rank_pattern`). `adapter.lora.alpha` is kept as it is, because every other tensor's scale (alpha / its
own rank) depends on it: the folding makes that one alpha right for the fused pairs too. A part with no adapter gets
an all-zero block of rows (rank 0: nothing is added). An adapter that already targets the fused tensor (Unsloth GGUF
training, or this tool run twice) is kept as it is, or combined with any part adapters for the same tensor. Every
other tensor and all metadata are copied through byte for byte.

Two scale traps sit in the converter, before this tool runs. PEFT `alpha_pattern` (a different alpha for some
modules) is dropped by convert_lora_to_gguf.py, which writes only `lora_alpha`: give the fused parts' real alphas
with `alphas=` / `--alpha`, keyed by GGUF part name (`attn_gate`), GGUF tensor name (`blk.0.attn_gate.weight`) or
the part's PEFT module name (`in_proj_z`, or `model.layers.0.linear_attn.in_proj_z` for one layer). Only parts this
tool fuses can take one: any other key is refused, because every other tensor is copied unchanged and llama.cpp
scales it by adapter.lora.alpha / its rank whatever you pass. rsLoRA (`use_rslora=True`, scale alpha / sqrt(r)) is
ignored by the converter too, so llama.cpp scales such an adapter by alpha / r: train without rsLoRA for llama.cpp.

**What was checked in llama.cpp's source** (tag b12973, commit 59b71652, the release the DGX Spark runs, and master
d0a75b31 of 2026-12-20; same in both):

- `conversion/qwen4exp.py` `_SHARED_INPUT_MERGES` lists (merged, (a, b)): attn_qkv_gate = (attn_qkv, attn_gate),
  ssm_beta_alpha = (ssm_beta, ssm_alpha), both on linear-attention layers only; hc_attn_down_inject =
  (hc_attn_down, hc_attn_inject) and hc_ffn_down_inject = (hc_ffn_down, hc_ffn_inject) on every layer.
  `conversion/qwen.py` `_merge_shared_input` writes `torch.cat([a, b], dim=0)`: a's rows first. It skips the merge
  for LoRA tensors (`hasattr(data, "get_lora_A_B")`) and for pre-quantized checkpoints (`quantization_config`, kept
  FP8), so some Qwen4 GGUFs have no fused tensors at all: this tool goes by what the base file actually holds.
- `src/models/qwen4exp.cpp` loads attn_qkv_gate as ne {n_embd, key_dim*2 + value_dim + value_dim} with
  key_dim = ssm.state_size * ssm.group_count, value_dim = ssm.state_size * ssm.time_step_rank, and splits it at
  run time as the qkv rows, then the z rows; ssm_beta_alpha is time_step_rank rows of beta, then of alpha;
  hc_*_down_inject is hyper_connection.low_rank rows, then hyper_connection.count rows.
- `conversion/base.py` with `--fuse-qkv` writes attn_qkv = `torch.cat([q, k, v], dim=0)` (optional; the LoRA
  converter never fuses).
- `convert_lora_to_gguf.py` names tensors `<base name>.lora_a` / `.lora_b`, stores A as PEFT's (rank, inputs) and B
  as (outputs, rank) — ggml ne {inputs, rank} and {rank, outputs} — and writes general.type = "adapter",
  adapter.type = "lora", adapter.lora.alpha (float32).
- `src/llama-adapter.cpp` / `.h` pair tensors by those suffixes, require general.type "adapter", the base's arch and
  adapter.type "lora", refuse a pair whose name isn't a base tensor ("does not exist in base model"), check base
  ne0 == a.ne0, base ne1 == b.ne1, a.ne1 == b.ne0 (token_embd is stored flipped), and scale each pair by
  alpha / b.ne0 (or by 1 when alpha is 0). `llama-server --lora FILE` / `--lora-scaled FILE:SCALE` load adapters;
  GET/POST /lora-adapters list them and set their scales. verify() with the base runs the same name and shape check
  on every pair of the fused file, so `--verify` is a fair gate before serving.

**Verified here on tiny models** (engine/tests/lora_fuse_test.py, CPU): on synthetic GGUFs the fused adapter
reproduces the part deltas to ~1e-9 (attn_qkv_gate, ssm_beta_alpha, the hc_*_down_inject pairs, a --fuse-qkv attn_qkv
with a gated q and zero k/v blocks), the metadata and other tensors are untouched, mismatched shapes, unused alpha
keys and unreadable files are refused, an unmerged base (separate DeltaNet attn_qkv + attn_gate) is left alone, a
dry run exits like the real run, verify() with the base rejects the unfused adapter and a file that kept its part
adapters, and a second run changes nothing. With llama.cpp's OWN converters (b12973 and master d0a75b31) on tiny
Qwen3.5 (qwen35) and Qwen4 (qwen4exp) checkpoints made in the test (`LlamaCppConverterTest`, runs when
PERISCOPE_LLAMA_CPP points at a checkout): convert_lora_to_gguf.py really does write separate attn_qkv / attn_gate /
ssm_beta adapters that the base doesn't have, the metadata gives every fused tensor's part sizes (hc ones included),
and after fusing, each fused delta equals what convert_hf_to_gguf.py wrote for the PEFT-merged checkpoint (merged
attn_qkv_gate minus base) to ~1e-8, V-head reorder included; the reversed part order is off by the size of the delta
itself; a PEFT alpha_pattern is really dropped by the converter and `alphas={"in_proj_z": ...}` puts it back.
**To check on the Spark**: that llama-server actually loads the fused file on the real Qwen4 GGUF
(no llama.cpp binary ran here) and that answers with `--lora` match the PEFT adapter on the HF model. Don't train
routed experts: expert LoRAs don't convert (llama.cpp issue #34019) and this tool doesn't fuse 3-D (expert)
tensors.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shlex
import sys
from pathlib import Path

import numpy as np

from .. import gguf_io
from ..gguf_io import GGMLQuantizationType, GGUFReader, GGUFSet, dequantize

FORMAT = "lora-fuse/1"
LLAMA_CPP_CHECKED = ("b12973 (59b716523f1ba73be12a9f0f51eb4c072b7fa523)",
                     "master d0a75b311e636c2aee571ba7ef0b555a60370523 (2026-12-20)")
ROW_CHUNK = 4096          # rows of a reconstructed delta held in memory at once by verify()


class FuseError(ValueError):
    """The adapter can't be fused onto this base (the message says exactly why)."""


# ------------------------------------------------------------------------------------------- the pattern table
# How a fused base tensor is put together. Add a row to support a new one; `order` passed to fuse() adds or
# overrides rows at run time. Each row:
#   kind          the fused tensor's short name: the base tensor is blk.N.<kind>.weight
#   parts         the separate tensors' short names, IN THE ORDER THEIR ROWS ARE CONCATENATED in the fused tensor
#   sizes         alternative ways to work the part row counts out from the base's metadata: lists of SIZE_RULES
#                 names, one per part (or plain ints); the first alternative whose sizes add up to the fused tensor's
#                 rows is used. Empty: sizes come from the adapter's part shapes.
#   unless        short names that, present in the same base layer, mean this name is NOT a fused tensor there
#   hf_modules    the Hugging Face module names a PEFT adapter targets for the parts, in the same order (for
#                 messages and recipes, and so `alphas` can be keyed by PEFT alpha_pattern names)
#   archs         llama.cpp architectures known to write this fused tensor
#   order_source  where the part order was read from (llama.cpp source, see the module docstring)

def _hp_ssm(hp, il):
    st, grp, vh, inner = (hp("ssm.state_size", il), hp("ssm.group_count", il), hp("ssm.time_step_rank", il),
                          hp("ssm.inner_size", il))
    return st, grp, vh, inner


def _deltanet_qkv(hp, il):            # 2 * key_dim + value_dim, value_dim = ssm.inner_size (what the converter writes)
    st, grp, _vh, inner = _hp_ssm(hp, il)
    return None if None in (st, grp, inner) else 2 * st * grp + inner


def _deltanet_z(hp, il):
    return hp("ssm.inner_size", il)


def _deltanet_qkv_state(hp, il):      # what qwen4exp.cpp computes: value_dim = ssm.state_size * ssm.time_step_rank
    st, grp, vh, _inner = _hp_ssm(hp, il)
    return None if None in (st, grp, vh) else 2 * st * grp + st * vh


def _deltanet_z_state(hp, il):
    st, _grp, vh, _inner = _hp_ssm(hp, il)
    return None if None in (st, vh) else st * vh


def _key_length(hp, il):
    k = hp("attention.key_length", il)
    if k is None and hp("embedding_length", il) and hp("attention.head_count", il):
        k = hp("embedding_length", il) // hp("attention.head_count", il)
    return k


def _attn_q(hp, il, mult=1):
    h, k = hp("attention.head_count", il), _key_length(hp, il)
    return None if None in (h, k) else mult * h * k


def _attn_k(hp, il):
    h, k = hp("attention.head_count_kv", il), _key_length(hp, il)
    return None if None in (h, k) else h * k


def _attn_v(hp, il):
    h = hp("attention.head_count_kv", il)
    v = hp("attention.value_length", il) or _key_length(hp, il)
    return None if None in (h, v) else h * v


SIZE_RULES = {
    "deltanet_qkv": _deltanet_qkv,
    "deltanet_z": _deltanet_z,
    "deltanet_qkv_state": _deltanet_qkv_state,
    "deltanet_z_state": _deltanet_z_state,
    "deltanet_v_heads": lambda hp, il: hp("ssm.time_step_rank", il),
    "hc_low_rank": lambda hp, il: hp("hyper_connection.low_rank", il),
    "hc_count": lambda hp, il: hp("hyper_connection.count", il),
    "attn_q": _attn_q,
    "attn_q_gated": lambda hp, il: _attn_q(hp, il, 2),     # Qwen3.5/Qwen4 full attention: q and its gate
    "attn_k": _attn_k,
    "attn_v": _attn_v,
}

_SRC_SHARED = ("llama.cpp conversion/qwen4exp.py _SHARED_INPUT_MERGES + conversion/qwen.py _merge_shared_input "
               "(torch.cat([a, b], dim=0)); src/models/qwen4exp.cpp create_merged")
FUSED_PATTERNS: list[dict] = [
    {"kind": "attn_qkv_gate", "parts": ["attn_qkv", "attn_gate"],
     "sizes": [["deltanet_qkv", "deltanet_z"], ["deltanet_qkv_state", "deltanet_z_state"]],
     "unless": [], "hf_modules": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
     "archs": ["qwen35", "qwen35moe", "qwen4exp"], "order_source": _SRC_SHARED},
    {"kind": "ssm_beta_alpha", "parts": ["ssm_beta", "ssm_alpha"],
     "sizes": [["deltanet_v_heads", "deltanet_v_heads"]],
     "unless": [], "hf_modules": ["linear_attn.in_proj_b", "linear_attn.in_proj_a"],
     "archs": ["qwen35", "qwen35moe", "qwen4exp"], "order_source": _SRC_SHARED},
    {"kind": "hc_attn_down_inject", "parts": ["hc_attn_down", "hc_attn_inject"],
     "sizes": [["hc_low_rank", "hc_count"]], "unless": [], "hf_modules": [],
     "archs": ["qwen4exp"], "order_source": _SRC_SHARED},
    {"kind": "hc_ffn_down_inject", "parts": ["hc_ffn_down", "hc_ffn_inject"],
     "sizes": [["hc_low_rank", "hc_count"]], "unless": [], "hf_modules": [],
     "archs": ["qwen4exp"], "order_source": _SRC_SHARED},
    # Only with convert_hf_to_gguf.py --fuse-qkv. In a Qwen3.5/Qwen4 GGUF written WITHOUT the shared-input merge,
    # blk.N.attn_qkv is the DeltaNet projection (next to attn_gate / ssm_conv1d), not q|k|v: `unless` covers that.
    {"kind": "attn_qkv", "parts": ["attn_q", "attn_k", "attn_v"],
     "sizes": [["attn_q", "attn_k", "attn_v"], ["attn_q_gated", "attn_k", "attn_v"]],
     "unless": ["attn_gate", "ssm_conv1d", "ssm_out"], "hf_modules": ["self_attn.q_proj", "self_attn.k_proj",
                                                                       "self_attn.v_proj"],
     "archs": ["any, with convert_hf_to_gguf.py --fuse-qkv", "those whose checkpoint has one projection for the three "
               "itself (GPT-2, Falcon, BLOOM, MPT...: `one_projection`): an adapter for it needs no fusing"],
     "order_source": "llama.cpp conversion/base.py --fuse-qkv (torch.cat([q, k, v], dim=0))"},
]

_BLK = re.compile(r"^blk\.(\d+)\.(.+)\.weight$")


def parse_order(order) -> dict[str, list[str]]:
    """`order` as {kind: [part, ...]}: from a dict, a list of "kind=part1,part2" strings, or one such string with
    entries separated by ';'. The parts are listed in the order their rows are concatenated in the fused tensor."""
    if not order:
        return {}
    if isinstance(order, dict):
        items = order.items()
    else:
        specs = [order] if isinstance(order, str) else list(order)
        items = []
        for spec in specs:
            for entry in (e.strip() for e in str(spec).split(";")):
                if not entry:
                    continue
                kind, eq, parts = entry.partition("=")
                if not eq:
                    raise FuseError(f"--order {entry!r}: expected FUSED=PART1,PART2 "
                                    "(e.g. attn_qkv_gate=attn_qkv,attn_gate)")
                items.append((kind.strip(), parts.split(",")))
    out = {}
    for kind, parts in items:
        parts = [p.strip() for p in parts if p and p.strip()]
        kind = _short(kind.strip())
        parts = [_short(p) for p in parts]
        if len(parts) < 2 or len(set(parts)) != len(parts) or kind in parts:
            raise FuseError(f"--order for {kind!r} needs two or more different part names, got {parts}")
        out[kind] = parts
    return out


def _short(name: str) -> str:
    """'blk.3.attn_gate.weight' or 'attn_gate.weight' -> 'attn_gate'."""
    m = _BLK.match(name)
    if m:
        return m.group(2)
    return name.removesuffix(".weight")


def patterns(order=None) -> list[dict]:
    """The pattern table with `order` (see parse_order) applied: a new kind is added (its part sizes then come from
    the adapter's shapes), a known kind with the same parts in another order gets its size rules re-ordered to
    match, and a known kind with other parts is replaced."""
    table = [dict(p) for p in FUSED_PATTERNS]
    for kind, parts in parse_order(order).items():
        old = next((p for p in table if p["kind"] == kind), None)
        if old is not None and sorted(old["parts"]) == sorted(parts):
            perm = [old["parts"].index(x) for x in parts]
            moved = perm != list(range(len(parts)))
            old.update(parts=parts, sizes=[[alt[i] for i in perm] for alt in old["sizes"]],
                       order_source="--order (given by you)" if moved else old["order_source"])
            continue
        row = {"kind": kind, "parts": parts, "sizes": [], "unless": [], "hf_modules": [], "archs": [],
               "order_source": "--order (given by you)"}
        if old is not None:
            table[table.index(old)] = row
        else:
            table.append(row)
    return table


# ------------------------------------------------------------------------------------------------- inspection


def _np_shape(ne) -> list[int]:
    """ggml ne (input length first) -> numpy order (rows = outputs first)."""
    return [int(x) for x in reversed([int(v) for v in ne])]


def _hp_reader(get, arch: str):
    def hp(key: str, layer: int | None = None):
        v = get(f"{arch}.{key}")
        if isinstance(v, (list, tuple, np.ndarray)):
            if layer is None or layer >= len(v):
                return None
            v = v[layer]
        try:
            v = int(v)
        except (TypeError, ValueError):
            return None
        return v if v > 0 else None
    return hp


def inspect_base(gguf_path, order=None) -> dict:
    """What a base GGUF holds, from its header only (no weights are read; a split model is read as one, pass any
    part): `{arch, layers, tensors: {name: [rows, cols]}, types, fused: [...], metadata, notes}`.

    Shapes are in numpy order — [rows (outputs), cols (inputs)], the reverse of GGUF's ne. Each `fused` entry is one
    fused tensor found by the pattern table: `{fused_name, kind, layer, parts: [part tensor names in concatenation
    order], rows, cols, part_rows: [rows per part] or None, sizes_from, order_source, hf_modules}`. `part_rows` is
    worked out from the metadata (head counts, key/value lengths, the DeltaNet state and gate sizes) when the
    numbers add up to `rows`; otherwise it is None and fuse() takes the sizes from the adapter's part shapes.
    Raises FuseError, naming the file, when it (or a part of a split model) is missing or isn't a readable GGUF."""
    table = patterns(order)
    with _open_base(gguf_path) as g:
        return _inspect_open_base(g, gguf_path, table)


@contextlib.contextmanager
def _open_base(gguf_path):
    """GGUFSet.open() with every way it can fail turned into a FuseError that names the file. Its split-model
    warnings go to stderr (and into the notes), so they can't mix into the command line's JSON on stdout."""
    p = Path(gguf_path).expanduser()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            g = GGUFSet.open(p)
    except FileNotFoundError as e:
        raise FuseError(f"Can't open the base model: {e}") from e
    except Exception as e:
        raise FuseError(f"{p.name} is not a readable GGUF base model ({e.__class__.__name__}: {e})") from e
    with g:
        yield g


def one_projection(arch: str) -> bool:
    """Whether models of this llama.cpp architecture have one projection for q, k and v themselves (GPT-2, Falcon, BLOOM, MPT):
    blk.N.attn_qkv then isn't fused by the converter, and an adapter trained on that projection is named after it already."""
    G = gguf_io._gguf
    names = next((G.MODEL_TENSORS.get(k, []) for k, v in G.MODEL_ARCH_NAMES.items() if v == arch), [])
    return G.MODEL_TENSOR.ATTN_QKV in names and G.MODEL_TENSOR.ATTN_Q not in names


def _inspect_open_base(g: GGUFSet, gguf_path, table: list[dict]) -> dict:
    """inspect_base() on an open file set (the metadata is read while it is open)."""
    arch = str(g.field("general.architecture", "") or "")
    tensors = {name: _np_shape(t.shape) for name, t in g.tensors.items()}
    types = {name: t.ggml_type.name for name, t in g.tensors.items()}
    files = [p.name for p in g.paths]
    hp = _hp_reader(lambda k: g.field(k, None), arch)
    meta = {}
    for key in ("block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
                "attention.key_length", "attention.value_length", "ssm.state_size", "ssm.group_count",
                "ssm.time_step_rank", "ssm.inner_size", "hyper_connection.count", "hyper_connection.low_rank"):
        v = g.field(f"{arch}.{key}", None)
        if v is not None:
            meta[key] = v
    gtype = g.field("general.type", None)
    by_layer: dict[int, set[str]] = {}
    for name in tensors:
        m = _BLK.match(name)
        if m:
            by_layer.setdefault(int(m.group(1)), set()).add(m.group(2))
    layers, own = hp("block_count") or (max(by_layer) + 1 if by_layer else 0), one_projection(arch)
    fused, notes = [], [f"{w} (gguf reader)" for w in getattr(g, "warnings", [])]
    for il in sorted(by_layer):
        names = by_layer[il]
        for p in table:
            if p["kind"] not in names:
                continue
            fname = f"blk.{il}.{p['kind']}.weight"
            if any(u in names for u in p["unless"]):
                continue
            if any(part in names for part in p["parts"]):
                notes.append(f"{fname}: the base also holds separate {', '.join(x for x in p['parts'] if x in names)} "
                             "tensors in this layer, so part adapters target those directly and nothing is fused")
                continue
            shape = tensors[fname]
            if len(shape) != 2:
                notes.append(f"{fname} has {len(shape)} dimensions; only 2-D (non-expert) tensors are fused")
                continue
            rows, cols = shape
            part_rows, sizes_from = None, None
            for alt in p["sizes"]:
                got = [a if isinstance(a, int) else SIZE_RULES[a](hp, il) for a in alt]
                if None not in got and all(x > 0 for x in got) and sum(got) == rows:
                    part_rows, sizes_from = got, "metadata (" + " + ".join(str(a) for a in alt) + ")"
                    break
            if part_rows is None and p["sizes"]:
                notes.append(f"{fname}: the metadata's part sizes don't add up to its {rows} rows; sizes will come "
                             "from the adapter's part shapes")
            fused.append({"fused_name": fname, "kind": p["kind"], "layer": il,
                          "parts": [f"blk.{il}.{x}.weight" for x in p["parts"]], "rows": rows, "cols": cols,
                          "part_rows": part_rows, "sizes_from": sizes_from, "order_source": p["order_source"],
                          "hf_modules": [] if own and p["kind"] == "attn_qkv" else list(p["hf_modules"])})
    if own and any(f["kind"] == "attn_qkv" for f in fused):
        notes.append(f"{arch} models have one projection for q, k and v themselves: an adapter trained on it is named attn_qkv "
                     "already and needs no fusing")
    if gtype == "adapter":
        notes.append("this file is an adapter (general.type = adapter), not a base model")
    return {"path": str(gguf_path), "files": files, "arch": arch, "general_type": gtype, "layers": int(layers),
            "tensors": tensors,
            "types": types, "shape_order": "numpy: [rows (outputs), cols (inputs)], the reverse of GGUF's ne",
            "fused": fused, "metadata": meta, "notes": notes}


def _open_adapter(path) -> GGUFReader:
    p = Path(path).expanduser()
    if not p.exists():
        raise FuseError(f"No such adapter file: {p}")
    try:
        r = GGUFReader(str(p))
    except Exception as e:
        raise FuseError(f"{p.name} is not a readable GGUF file ({e.__class__.__name__}: {e})") from e
    if r.endianess != gguf_io._gguf.GGUFEndian.LITTLE:
        raise FuseError(f"{p.name} is a big-endian GGUF; only little-endian adapters are supported")
    return r


def _field(r: GGUFReader, key: str, default=None):
    f = r.fields.get(key)
    if f is None:
        return default
    try:
        return f.contents()
    except Exception:
        return default


def inspect_adapter(lora_gguf) -> dict:
    """A LoRA GGUF's tensors and how they pair up: `{arch, general_type, adapter_type, alpha, rank, ranks,
    tensors: {name: [shape]}, types, pairs: {base_name: {a, b, a_name, b_name, rank, type}}, unpaired, other}`.

    Tensors are named `<base tensor>.lora_a` (shape [rank, inputs]) and `<base tensor>.lora_b` (shape
    [outputs, rank]), as llama.cpp's convert_lora_to_gguf.py writes them (token_embd's lora_a is flipped:
    [vocab, rank]); shapes are in numpy order. A pair's rank is lora_b's last axis, as llama.cpp reads it. `alpha` is
    adapter.lora.alpha (None when the file has none: llama.cpp then scales by 1, not alpha / rank). `rank` is the
    rank shared by every pair, or None when they differ (`ranks` counts each)."""
    r = _open_adapter(lora_gguf)
    tensors = {t.name: _np_shape(t.shape) for t in r.tensors}
    types = {t.name: t.tensor_type.name for t in r.tensors}
    halves: dict[str, dict] = {}
    other = []
    for name in tensors:
        for suffix, key in ((".lora_a", "a"), (".lora_b", "b")):
            if name.endswith(suffix):
                halves.setdefault(name[: -len(suffix)], {})[key] = name
                break
        else:
            other.append(name)
    pairs, unpaired = {}, []
    for base, h in halves.items():
        if "a" not in h or "b" not in h:
            unpaired.append(h.get("a") or h.get("b"))
            continue
        a, b = tensors[h["a"]], tensors[h["b"]]
        ta, tb = types[h["a"]], types[h["b"]]
        # The rank is lora_b's last numpy axis (ggml b->ne[0], what llama.cpp divides alpha by). Not lora_a's
        # first axis: for token_embd the converter stores lora_a flipped, [vocab, rank].
        pairs[base] = {"a": a, "b": b, "a_name": h["a"], "b_name": h["b"], "rank": int(b[-1]) if len(b) >= 2 else None,
                       "type": ta if ta == tb else f"{ta}/{tb}"}
    ranks: dict[int, int] = {}
    for p in pairs.values():
        if p["rank"] is not None:
            ranks[p["rank"]] = ranks.get(p["rank"], 0) + 1
    alpha = _field(r, "adapter.lora.alpha")
    return {"path": str(lora_gguf), "arch": _field(r, "general.architecture"),
            "general_type": _field(r, "general.type"), "adapter_type": _field(r, "adapter.type"),
            "alpha": None if alpha is None else float(alpha),
            "rank": next(iter(ranks)) if len(ranks) == 1 else None, "ranks": dict(sorted(ranks.items())),
            "tensors": tensors, "types": types, "pairs": pairs, "unpaired": sorted(unpaired), "other": other}


# ------------------------------------------------------------------------------------------------- the plan


def lora_scale(alpha, rank: int) -> float:
    """The factor llama.cpp multiplies B @ A by (src/llama-adapter.h get_scale, with the user scale at 1):
    alpha / rank, or 1 when alpha is 0 or missing."""
    return float(alpha) / rank if alpha else 1.0


def _part_alpha(alphas: dict, name: str, file_alpha):
    """The alpha a pair was trained with: `alphas` (resolved by _resolve_alphas) by full tensor name, then by short
    name, else the file's."""
    for key in (name, _short(name)):
        if key in alphas:
            return float(alphas[key])
    return file_alpha


_HF_LAYER = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.+)$")
ALPHA_KEYS_HELP = ("GGUF part names (attn_qkv, attn_gate, ssm_beta, ssm_alpha, ...), GGUF tensor names "
                   "(blk.0.attn_gate.weight) or the parts' PEFT module names (in_proj_qkv, in_proj_z, in_proj_b, "
                   "in_proj_a; model.layers.N.linear_attn.in_proj_z for one layer)")


def _resolve_alphas(alphas, table: list[dict]) -> tuple[dict, dict]:
    """`alphas` as given -> ({GGUF key: alpha}, {given key: GGUF key}).

    A key is a GGUF tensor name (`blk.0.attn_gate.weight`), a PEFT module name of a part in the pattern table's
    `hf_modules` column (`in_proj_z`, `linear_attn.in_proj_z`, or `model.layers.0.linear_attn.in_proj_z`, which
    means that layer only; a `base_model.model.` prefix and `.weight` suffix are fine), or else a GGUF part name
    (`attn_gate`). Whether the key matches anything is checked after planning (_unused_alphas)."""
    hf: dict[str, str] = {}
    for p in table:
        for part, mod in zip(p["parts"], p["hf_modules"]):
            hf.setdefault(mod, part)
    resolved, origin = {}, {}
    for key, val in dict(alphas or {}).items():
        given = str(key).strip()
        try:
            val = float(val)
        except (TypeError, ValueError):
            raise FuseError(f"alpha for {given!r} is {val!r}, not a number") from None
        if not math.isfinite(val):
            raise FuseError(f"alpha for {given!r} is {val}, not a finite number")
        k = given.removeprefix("base_model.model.")
        if _BLK.match(k):
            gguf = k
        else:
            k = k.removesuffix(".weight")
            m = _HF_LAYER.match(k)
            layer, path = (int(m.group(1)), m.group(2)) if m else (None, k)
            hits = sorted({part for mod, part in hf.items()
                           if path == mod or mod.endswith("." + path) or path.endswith("." + mod)})
            if len(hits) > 1:
                raise FuseError(f"alpha key {given!r} matches more than one part ({', '.join(hits)}); use the GGUF "
                                "part or tensor name")
            if hits:
                gguf = f"blk.{layer}.{hits[0]}.weight" if layer is not None else hits[0]
            else:
                gguf = k
        if gguf in resolved and resolved[gguf] != val:
            other = next(g for g, r in origin.items() if r == gguf)
            raise FuseError(f"alphas {other!r} and {given!r} both mean {gguf} but give {resolved[gguf]:g} and {val:g}")
        resolved[gguf] = val
        origin[given] = gguf
    return resolved, origin


def _unused_alphas(origin: dict, block_names) -> list[str]:
    """The given alpha keys that match none of the pairs this run fuses (by full tensor name or short name)."""
    names = set(block_names) | {_short(n) for n in block_names}
    return [given for given, gguf in origin.items() if gguf not in names]


def _unused_alpha_message(unused: list[str], origin: dict, block_names) -> str:
    shown = ", ".join(given if origin[given] == given else f"{given} (= {origin[given]})" for given in unused)
    fused = sorted({_short(n) for n in block_names})
    return (f"These alphas match no part this tool fuses here, so they would have no effect: {shown}. Only the "
            "parts of a fused tensor can take an alpha; every other tensor is copied unchanged and llama.cpp scales "
            "it by adapter.lora.alpha / its rank. Keys can be " + ALPHA_KEYS_HELP + ". Parts fused here: "
            + (", ".join(fused) if fused else "none"))


def _llama_shape_problem(base_shape, a, b, name) -> str | None:
    """llama-adapter.cpp's shape check, in numpy order: base [out, in], a [r, in], b [out, r]."""
    if len(a) != len(b) or len(a) != len(base_shape):
        return f"{name}: lora_a {a} / lora_b {b} don't have the base tensor's {len(base_shape)} dimensions {base_shape}"
    if name.endswith("token_embd.weight"):   # stored flipped: see llm_build_inp_embd() (llama.cpp str_endswith)
        if base_shape[-1] != b[-2] or base_shape[-2] != a[-2]:
            return f"{name}: token_embd adapter {a}/{b} doesn't fit the base's {base_shape}"
        return None
    if base_shape[-1] != a[-1]:
        return f"{name}: lora_a takes {a[-1]} inputs but the base tensor takes {base_shape[-1]} (base {base_shape})"
    if base_shape[-2] != b[-2]:
        return f"{name}: lora_b gives {b[-2]} outputs but the base tensor has {base_shape[-2]} rows (base {base_shape})"
    if a[-2] != b[-1]:
        return f"{name}: lora_a has rank {a[-2]} but lora_b has rank {b[-1]}"
    if len(a) == 3 and (a[0] != base_shape[0] or b[0] != base_shape[0]):
        return f"{name}: expert count differs from the base ({a[0]}/{b[0]} vs {base_shape[0]})"
    return None


def plan(adapter_gguf, base_gguf, order=None, alphas=None) -> dict:
    """What fuse() would do, without writing anything: the report fuse() returns, minus the output checks.
    Raises FuseError when a fused tensor's parts don't add up (the message names the tensor and the numbers), when
    a file is missing or unreadable, or when an `alphas` key matches no part that is fused (it would do nothing)."""
    alphas, alpha_origin = _resolve_alphas(alphas, patterns(order))
    ad = inspect_adapter(adapter_gguf)
    if ad["general_type"] != "adapter":
        raise FuseError(f"{Path(adapter_gguf).name}: general.type is {ad['general_type']!r}, not 'adapter' — "
                        "this is not a LoRA GGUF (pass the adapter first and the base model with --base)")
    if ad["adapter_type"] not in (None, "lora"):
        raise FuseError(f"{Path(adapter_gguf).name}: adapter.type is {ad['adapter_type']!r}; only 'lora' is supported")
    base = inspect_base(base_gguf, order)
    if base["general_type"] == "adapter":
        raise FuseError(f"{Path(base_gguf).name} is an adapter, not a base model: pass the model the adapter was "
                        "trained on with --base")
    if ad["arch"] != base["arch"]:
        raise FuseError(f"The adapter is for {ad['arch']!r} but the base model is {base['arch']!r} "
                        "(llama.cpp refuses this too: 'model arch and LoRA arch mismatch')")
    if ad["unpaired"]:
        raise FuseError(f"The adapter has lora tensors without their other half: {', '.join(ad['unpaired'][:6])}")
    file_alpha = ad["alpha"]
    pairs = ad["pairs"]
    groups, already, errors, consumed = [], [], [], set()
    for f in base["fused"]:
        fname, rows, cols = f["fused_name"], f["rows"], f["cols"]
        present = [(i, n) for i, n in enumerate(f["parts"]) if n in pairs]
        pre = pairs.get(fname)
        if not present:
            if pre is not None:
                already.append(fname)
            continue
        where = f"{fname} (fused from {' + '.join(_short(n) for n in f['parts'])}, {rows} rows x {cols} inputs)"
        bad = []
        for i, n in present + ([(None, fname)] if pre else []):
            p = pairs[n]
            if len(p["a"]) != 2 or len(p["b"]) != 2:
                bad.append(f"{n} is a {len(p['a'])}-D (expert) adapter; only 2-D adapters are fused")
                continue
            if p["a"][1] != cols:
                bad.append(f"{n}.lora_a takes {p['a'][1]} inputs, the base tensor takes {cols}")
            if p["a"][0] != p["b"][1]:
                bad.append(f"{n}: lora_a has rank {p['a'][0]} but lora_b has rank {p['b'][1]}")
        if pre and len(pairs[fname]["b"]) == 2 and pairs[fname]["b"][0] != rows:
            bad.append(f"{fname}.lora_b gives {pairs[fname]['b'][0]} outputs, the fused tensor has {rows} rows")
        if bad:
            errors.append(f"{where}: " + "; ".join(bad))
            continue
        got = {i: pairs[n]["b"][0] for i, n in present}
        sizes, sizes_from = f["part_rows"], f["sizes_from"]
        if sizes is not None:
            wrong = [f"{f['parts'][i]}.lora_b gives {got[i]} rows, the base's metadata makes {_short(f['parts'][i])} "
                     f"{sizes[i]} of the {rows} rows ({sizes_from})" for i in got if got[i] != sizes[i]]
            if wrong:
                errors.append(f"{where}: " + "; ".join(wrong) + " — is this adapter for another model?")
                continue
        else:
            missing = [i for i in range(len(f["parts"])) if i not in got]
            known = sum(got.values())
            if not missing:
                if known != rows:
                    errors.append(f"{where}: the part adapters give {' + '.join(str(got[i]) for i in sorted(got))} = "
                                  f"{known} rows, but the fused tensor has {rows}")
                    continue
                sizes, sizes_from = [got[i] for i in range(len(f["parts"]))], "the adapter's part shapes"
            elif len(missing) == 1 and rows - known > 0:
                sizes = [got.get(i, rows - known) for i in range(len(f["parts"]))]
                sizes_from = f"the adapter's part shapes; {_short(f['parts'][missing[0]])} = the remaining rows"
            else:
                why = (f"they give {known} rows, the fused tensor has only {rows}" if rows - known <= 0
                       else f"{len(missing)} parts have no adapter and the metadata doesn't give their sizes")
                errors.append(f"{where}: can't place the part adapters — {why}")
                continue
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int).tolist()
        blocks = []
        r_f = 0
        if pre:
            pa = _part_alpha(alphas, fname, file_alpha)
            blocks.append({"name": fname, "existing_fused": True, "rank": pairs[fname]["rank"], "alpha": pa,
                           "row_offset": 0, "rows": rows, "type": pairs[fname]["type"]})
            r_f += pairs[fname]["rank"]
        for i, n in enumerate(f["parts"]):
            if n in pairs:
                blocks.append({"name": n, "existing_fused": False, "rank": pairs[n]["rank"],
                               "alpha": _part_alpha(alphas, n, file_alpha), "row_offset": offsets[i],
                               "rows": sizes[i], "type": pairs[n]["type"]})
                r_f += pairs[n]["rank"]
        s_f = lora_scale(file_alpha, r_f)
        for b in blocks:
            b["scale"] = lora_scale(b["alpha"], b["rank"])
            b["fold"] = b["scale"] / s_f
        groups.append({"fused_name": fname, "kind": f["kind"], "layer": f["layer"], "rows": rows, "cols": cols,
                       "rank": r_f, "scale": s_f, "part_rows": sizes, "sizes_from": sizes_from,
                       "order": [_short(n) for n in f["parts"]], "order_source": f["order_source"],
                       "blocks": blocks,
                       "zero_blocks": [{"name": n, "rows": sizes[i], "reason": "no adapter for this part"}
                                       for i, n in enumerate(f["parts"]) if n not in pairs]})
        consumed.update(b["name"] for b in blocks)
    if errors:
        raise FuseError("Can't fuse this adapter onto this base:\n  - " + "\n  - ".join(errors))
    block_names = [b["name"] for g in groups for b in g["blocks"]]
    unused = _unused_alphas(alpha_origin, block_names)
    if unused:
        raise FuseError(_unused_alpha_message(unused, alpha_origin, block_names))
    # Every other pair must fit the base the way llama.cpp checks it, or llama.cpp would refuse the file anyway.
    problems = _load_problems({n: p for n, p in pairs.items() if n not in consumed}, base)
    out_type = {}
    for g in groups:
        types = {b["type"] for b in g["blocks"]}
        t = types.pop() if len(types) == 1 else None
        out_type[g["fused_name"]] = t if t in ("F32", "F16", "BF16") else "F32"
        g["type"] = out_type[g["fused_name"]]
        if t != g["type"]:
            g["type_note"] = f"parts are {sorted({b['type'] for b in g['blocks']})}; written as F32"
    return {"format": FORMAT, "adapter": str(adapter_gguf), "base": str(base_gguf), "arch": ad["arch"],
            "alpha": file_alpha, "alpha_note": "adapter.lora.alpha is kept; each part's scale is folded into its "
                                               "block of lora_b so alpha / fused rank reproduces it",
            "fused": groups, "already_fused": already,
            "removed": sorted(n for g in groups for b in g["blocks"] for n in (b["name"] + ".lora_a",
                                                                               b["name"] + ".lora_b")),
            "removed_reason": "replaced by the fused pair that reproduces them exactly",
            "alphas": {given: {"applies_to": gguf, "alpha": alphas[gguf]} for given, gguf in alpha_origin.items()},
            "problems": problems, "base_notes": base["notes"], "changed": bool(groups),
            "llama_cpp_checked": list(LLAMA_CPP_CHECKED)}


def _load_problems(pairs: dict, base: dict) -> list[str]:
    """llama-adapter.cpp's load checks on these pairs ({base name: inspect_adapter pair}) against an inspected base:
    the name must be a base tensor ('does not exist in base model') and the shapes must fit. One message each."""
    problems = []
    fused_names = {f["fused_name"] for f in base["fused"]}
    part_of = {part: f["fused_name"] for f in base["fused"] for part in f["parts"]}
    for name, p in pairs.items():
        shape = base["tensors"].get(name)
        if shape is None:
            m = _BLK.match(name)
            hint = ""
            if name in part_of:
                hint = (f" It is a part of the base's fused {part_of[name]}: fuse the adapter (lora fuse) so it "
                        "targets the fused tensor.")
            elif m:
                short, il = m.group(2), int(m.group(1))
                cands = sorted(n for n in base["tensors"] if (mm := _BLK.match(n)) and int(mm.group(1)) == il
                               and short in mm.group(2) and mm.group(2) != short and n not in fused_names)
                if cands:
                    k = _short(cands[0])
                    hint = (f" The base has {', '.join(cands[:3])}: if that is a fused tensor made of {short} and "
                            f"other parts, pass --order {k}=<parts in the order the converter concatenated them> "
                            f"(e.g. {k}={short},...); the order can't be guessed safely.")
            problems.append(f"{name}: no tensor of that name in the base model (llama.cpp: 'does not exist in base "
                            f"model').{hint}")
            continue
        why = _llama_shape_problem(shape, p["a"], p["b"], name)
        if why:
            problems.append(why)
    return problems


# ------------------------------------------------------------------------------------------------- fusing


def _load(t) -> np.ndarray:
    """A reader tensor as float64, numpy order."""
    a = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float64)
    return a.reshape(_np_shape(t.shape))


def _fused_arrays(group: dict, tens: dict) -> tuple[np.ndarray, np.ndarray]:
    """A_f (rank x inputs) and B_f (rows x rank) for one fused group, float64."""
    a_parts, b_f = [], np.zeros((group["rows"], group["rank"]), dtype=np.float64)
    col = 0
    for blk in group["blocks"]:
        a = _load(tens[blk["name"] + ".lora_a"])
        b = _load(tens[blk["name"] + ".lora_b"])
        r = blk["rank"]
        a_parts.append(a)
        b_f[blk["row_offset"]: blk["row_offset"] + blk["rows"], col: col + r] = b * blk["fold"]
        col += r
    return np.vstack(a_parts), b_f


def _encode(arr: np.ndarray, type_name: str):
    """(data, raw_dtype) for the writer."""
    if type_name == "F16":
        if np.abs(arr).max(initial=0.0) > 65504:
            return arr.astype(np.float32), GGMLQuantizationType.F32
        return arr.astype(np.float16), GGMLQuantizationType.F16
    if type_name == "BF16":
        data = gguf_io._gguf.quants.quantize(arr.astype(np.float32), GGMLQuantizationType.BF16)
        return data, GGMLQuantizationType.BF16
    return arr.astype(np.float32), GGMLQuantizationType.F32


def _write(reader: GGUFReader, out: Path, groups: list[dict]) -> None:
    tens = {t.name: t for t in reader.tensors}
    owner = {}
    for g in groups:
        for blk in g["blocks"]:
            owner[blk["name"] + ".lora_a"] = g
            owner[blk["name"] + ".lora_b"] = g
    arch = str(_field(reader, "general.architecture"))
    tmp = out.with_name(out.name + ".part")
    w = gguf_io._Writer(str(tmp), arch=arch, endianess=reader.endianess)
    align = _field(reader, "general.alignment")
    if align:
        w.data_alignment = int(align)
    V = gguf_io.GGUFValueType
    for f in reader.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."):
            continue
        vtype = f.types[0]
        sub = (f.types[1] if len(f.types) > 1 else V.INT32) if vtype == V.ARRAY else None
        w.add_key_value(f.name, f.contents(), vtype, sub_type=sub)
    done = set()
    for t in reader.tensors:
        g = owner.get(t.name)
        if g is None:
            w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
            continue
        if g["fused_name"] in done:
            continue
        done.add(g["fused_name"])
        a_f, b_f = _fused_arrays(g, tens)
        for suffix, arr in ((".lora_a", a_f), (".lora_b", b_f)):
            data, qt = _encode(arr, g["type"])
            if qt != GGMLQuantizationType[g["type"]]:
                g["type_note"] = f"values too large for {g['type']}; written as {qt.name}"
            w.add_tensor(g["fused_name"] + suffix, data, raw_shape=data.shape if data.dtype == np.uint8 else None,
                         raw_dtype=qt)
    try:
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file(progress=False)
        w.close()
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def fuse(adapter_gguf, base_gguf, out_gguf, order=None, report=None, alphas=None, strict: bool = True,
         dry_run: bool = False) -> dict:
    """Write `out_gguf`: the adapter with every set of part adapters (e.g. attn_qkv + attn_gate) replaced by one
    exact adapter for the base's fused tensor (attn_qkv_gate), everything else copied through unchanged.

    `order` adds or overrides fused tensors' part orders (see parse_order; the built-in ones come from llama.cpp's
    source). `alphas` gives the alpha a fused part was trained with when it isn't the file's adapter.lora.alpha
    (PEFT alpha_pattern, which the converter drops): {"attn_gate": 8}, {"in_proj_z": 8} or
    {"blk.0.attn_gate.weight": 8}; a key that matches no fused part is refused (it would do nothing). `report` is a
    path to write the JSON report to, or a dict to fill in. `strict` (default) refuses when any other adapter tensor
    wouldn't load on this base either; strict=False writes the file and lists those under `problems`. `dry_run`
    only plans and writes nothing; it doesn't raise for the refusals that come after planning (an `out` that is an
    input file or a directory, `strict` problems) but lists them under `would_refuse`, so a dry run and a real run
    agree (the command line exits 2 for both).

    Returns the report: {format, fused: [{fused_name, rank, part_rows, blocks: [{name, rank, alpha, scale, fold,
    row_offset, rows}], zero_blocks}], already_fused, removed, problems, would_refuse, max_abs_error, max_rel_error,
    verified, loads_on_base, next_step}. Raises FuseError, explaining which tensor and which numbers, when shapes
    don't add up, and for the refusals above (unless dry_run)."""
    out = Path(out_gguf).expanduser() if out_gguf else None
    if not dry_run and out is None:
        raise FuseError("No output file given (--out FUSED.gguf)")
    rep = plan(adapter_gguf, base_gguf, order=order, alphas=alphas)
    refuse = []
    if out is not None:
        if out.is_dir():
            refuse.append(f"--out {out} is a directory; give the fused adapter a file name, e.g. "
                          f"{out / (Path(adapter_gguf).stem + '-fused.gguf')}")
        elif out.exists():
            inputs = [Path(adapter_gguf).expanduser(), *GGUFSet.shard_paths(base_gguf)]
            if any(out.resolve() == src.resolve() for src in inputs):
                refuse.append(f"--out {out} is one of the input files; write the fused adapter to a new file")
    if rep["problems"] and strict:
        refuse.append("Other tensors in this adapter wouldn't load on this base either (pass strict=False / "
                      "--no-strict to write it anyway):\n  - " + "\n  - ".join(rep["problems"]))
    if refuse and not dry_run:
        raise FuseError("\n".join(refuse))
    rep["dry_run"] = bool(dry_run)
    rep["would_refuse"] = refuse
    rep["out"] = None if dry_run else str(out)
    if rep["already_fused"] and not rep["fused"]:
        rep["note"] = "already fused: nothing to change; the file is copied through as it is"
    elif not rep["fused"]:
        rep["note"] = ("nothing to fuse: the adapter has no separate part adapters for a fused tensor of this base; "
                       "the file is copied through as it is")
    if not dry_run:
        reader = _open_adapter(adapter_gguf)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            _write(reader, out, rep["fused"])
        except OSError as e:
            raise FuseError(f"Couldn't write {out}: {e.__class__.__name__}: {e}") from e
        finally:
            del reader
        det = verify_details(adapter_gguf, out, base_gguf=base_gguf, order=order, alphas=alphas)
        # Pairs that won't load on the base were accepted with strict=False (they are in `problems`); anything else
        # verify finds means the fused file is wrong.
        accepted = set(rep["problems"]) if not strict else set()
        rep.update(max_abs_error=det["max_abs_error"], max_rel_error=det["max_rel_error"],
                   unchanged_tensors=det["unchanged_tensors"], metadata_identical=det["metadata_identical"],
                   verified=all(p in accepted for p in det["problems"]), loads_on_base=not det["load_problems"],
                   verify_problems=det["problems"])
        for g in rep["fused"]:
            g["max_abs_error"] = next((x["max_abs_error"] for x in det["groups"] if x["fused_name"] == g["fused_name"]),
                                      None)
        rep["next_step"] = (f"to check on the Spark: llama-server -m {shlex.quote(str(base_gguf))} --lora "
                            f"{shlex.quote(str(out))}  (it must load without 'does not exist in base model'; compare "
                            "answers with the adapter off)")
    if isinstance(report, dict):
        report.update(rep)
    elif report:
        try:
            Path(report).expanduser().parent.mkdir(parents=True, exist_ok=True)
            Path(report).expanduser().write_text(json.dumps(rep, indent=2, default=str) + "\n")
        except OSError as e:
            raise FuseError(f"Couldn't write the report {report}: {e.__class__.__name__}: {e}") from e
    return rep


# ------------------------------------------------------------------------------------------------- verifying


def _tolerance(type_name: str) -> float:
    return {"F32": 1e-5, "F16": 2e-3, "BF16": 2e-2}.get(type_name, 1e-5)


def verify_details(adapter_gguf, fused_gguf, base_gguf=None, order=None, alphas=None) -> dict:
    """Check a fused adapter against the adapter it was made from, on CPU with numpy:

    - every fused pair's delta, alpha/rank * B_f @ A_f (alpha read from the fused file), against the part deltas it
      replaces, alpha_i/r_i * B_i @ A_i, stacked by rows in the fused tensor's order (zero rows for parts that had
      no adapter, plus any fused adapter the original already had) -> max_abs_error / max_rel_error;
    - every other tensor byte-identical, nothing missing or extra, and the metadata identical;
    - no part adapter left next to its fused pair (llama.cpp would refuse it), and every `alphas` key used;
    - with `base_gguf`: that the fused file would load on that base the way llama-adapter.cpp checks it (same
      arch, every pair names a base tensor and fits its shape). These failures are also listed in `load_problems`.

    Without `base_gguf` the fused tensors are recognised by the pattern table; with it, by what the base holds. The
    row offsets come from the parts' shapes; when two or more parts of one fused tensor had no adapter, the base's
    metadata gives their sizes (so pass `base_gguf`). Returns {max_abs_error, max_rel_error, groups,
    unchanged_tensors, metadata_identical, problems, load_problems, ok}."""
    table_rows = patterns(order)
    alphas, alpha_origin = _resolve_alphas(alphas, table_rows)
    table = {p["kind"]: p for p in table_rows}
    orig, new = inspect_adapter(adapter_gguf), inspect_adapter(fused_gguf)
    r_o, r_n = _open_adapter(adapter_gguf), _open_adapter(fused_gguf)
    to, tn = {t.name: t for t in r_o.tensors}, {t.name: t for t in r_n.tensors}
    base = inspect_base(base_gguf, order) if base_gguf else None
    base_fused = {f["fused_name"]: f for f in base["fused"]} if base else None
    base_rows = {name: f["part_rows"] for name, f in base_fused.items()} if base else {}
    a_orig, a_new = orig["alpha"], new["alpha"]
    problems, load_problems, groups, explained, used_names = [], [], [], set(), []
    max_abs = max_rel = 0.0
    layer_names: dict[int, set[str]] = {}
    for name in new["pairs"]:
        if (m := _BLK.match(name)):
            layer_names.setdefault(int(m.group(1)), set()).add(m.group(2))

    def parts_of(name):
        """The part tensor names of `name` if it is a fused tensor (by the base when given, else the table)."""
        if base_fused is not None:
            return list(base_fused[name]["parts"]) if name in base_fused else None
        m = _BLK.match(name)
        pat = table.get(m.group(2)) if m else None
        if pat is None or any(u in layer_names.get(int(m.group(1)), ()) for u in pat["unless"]):
            return None
        return [f"blk.{m.group(1)}.{x}.weight" for x in pat["parts"]]

    for name, p in new["pairs"].items():
        parts = parts_of(name)
        if parts is None:
            continue
        left = [q for q in parts if q in new["pairs"]]
        if left:
            problems.append(f"{', '.join(left)}: part adapter(s) left next to the fused pair {name}; the base holds "
                            "only the fused tensor, so llama.cpp refuses them ('does not exist in base model')")
        present = [i for i, n in enumerate(parts) if n in orig["pairs"]]
        pre = orig["pairs"].get(name)
        if not present:         # nothing was fused here: the byte-for-byte check below covers it
            continue
        if len(p["a"]) != 2:
            problems.append(f"{name}: fused pair is not 2-D")
            continue
        rows, cols = p["b"][0], p["a"][1]
        # Row layout of the parts in the fused tensor.
        sizes = [orig["pairs"][parts[i]]["b"][0] if i in present else None for i in range(len(parts))]
        missing = [i for i, s in enumerate(sizes) if s is None]
        if len(missing) == 1:
            sizes[missing[0]] = rows - sum(s for s in sizes if s is not None)
        elif len(missing) > 1:
            meta = base_rows.get(name)
            if not meta:
                problems.append(f"{name}: {len(missing)} of its parts had no adapter, so their rows can't be placed "
                                "without the base model: pass base_gguf / --base")
                continue
            sizes = list(meta)
        if any(s is None or s < 0 for s in sizes) or sum(sizes) != rows:
            problems.append(f"{name}: the fused pair has {rows} rows but the parts add up to {sizes}")
            continue
        offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        contrib = []        # (row_offset, rows, A, B, scale)
        if pre is not None:
            contrib.append((0, rows, _load(to[pre["a_name"]]), _load(to[pre["b_name"]]),
                            lora_scale(_part_alpha(alphas, name, a_orig), pre["rank"])))
            explained.update((pre["a_name"], pre["b_name"]))
            used_names.append(name)
        for i in present:
            q = orig["pairs"][parts[i]]
            contrib.append((int(offs[i]), sizes[i], _load(to[q["a_name"]]), _load(to[q["b_name"]]),
                            lora_scale(_part_alpha(alphas, parts[i], a_orig), q["rank"])))
            explained.update((q["a_name"], q["b_name"]))
            used_names.append(parts[i])
        wrong_inputs = [a.shape[1] for _off, _n, a, _b, _s in contrib if a.shape[1] != cols]
        if wrong_inputs:
            problems.append(f"{name}: parts take {wrong_inputs} inputs, the fused pair takes {cols}")
            continue
        a_f, b_f = _load(tn[p["a_name"]]), _load(tn[p["b_name"]])
        s_f = lora_scale(a_new, p["rank"])
        g_abs, g_ref = 0.0, 0.0
        for r0 in range(0, rows, ROW_CHUNK):        # a few thousand rows at a time: bounded memory on big models
            r1 = min(rows, r0 + ROW_CHUNK)
            got = s_f * (b_f[r0:r1] @ a_f)
            want = np.zeros((r1 - r0, cols))
            for off, n, a, b, s in contrib:
                lo, hi = max(r0, off), min(r1, off + n)
                if lo < hi:
                    want[lo - r0: hi - r0] += s * (b[lo - off: hi - off] @ a)
            g_abs = max(g_abs, float(np.abs(got - want).max(initial=0.0)))
            g_ref = max(g_ref, float(np.abs(want).max(initial=0.0)))
        rel = g_abs / g_ref if g_ref > 0 else (0.0 if g_abs == 0 else float("inf"))
        tol = _tolerance(new["types"][p["b_name"]])
        groups.append({"fused_name": name, "rows": rows, "rank": p["rank"], "part_rows": sizes,
                       "max_abs_error": g_abs, "max_rel_error": rel, "max_delta": g_ref, "ok": rel <= tol})
        explained.update((p["a_name"], p["b_name"]))
        max_abs, max_rel = max(max_abs, g_abs), max(max_rel, rel)
        if rel > tol:
            problems.append(f"{name}: the fused delta differs from the parts by {g_abs:.3g} ({rel:.3g} relative, "
                            f"tolerance {tol:g} for {new['types'][p['b_name']]})")
    unchanged = 0
    for nm, t in to.items():
        if nm in explained:
            continue
        u = tn.get(nm)
        if u is None:
            problems.append(f"{nm} is missing from the fused file")
        elif u.tensor_type != t.tensor_type or _np_shape(u.shape) != _np_shape(t.shape) or \
                u.data.tobytes() != t.data.tobytes():
            problems.append(f"{nm} changed in the fused file")
        else:
            unchanged += 1
    extra = sorted(set(tn) - set(to) - explained)
    if extra:
        problems.append(f"the fused file has tensors that don't come from the adapter: {', '.join(extra[:6])}")
    keys_o = {k for k in r_o.fields if not k.startswith("GGUF.")}
    keys_n = {k for k in r_n.fields if not k.startswith("GGUF.")}
    meta_same = keys_o == keys_n and all(_same(_field(r_o, k), _field(r_n, k)) for k in keys_o)
    if not meta_same:
        diff = sorted((keys_o ^ keys_n) | {k for k in keys_o & keys_n if not _same(_field(r_o, k), _field(r_n, k))})
        problems.append(f"metadata differs: {', '.join(diff[:8])}")
    unused = _unused_alphas(alpha_origin, used_names)
    if unused:
        problems.append(_unused_alpha_message(unused, alpha_origin, used_names))
    if base is not None:
        if new["arch"] != base["arch"]:
            load_problems.append(f"the fused file is for {new['arch']!r} but the base model is {base['arch']!r} "
                                 "(llama.cpp: 'model arch and LoRA arch mismatch')")
        if new["general_type"] != "adapter":
            load_problems.append(f"the fused file's general.type is {new['general_type']!r}, not 'adapter'")
        if new["unpaired"]:
            load_problems.append(f"lora tensors without their other half: {', '.join(new['unpaired'][:6])}")
        load_problems.extend(_load_problems(new["pairs"], base))
        problems.extend(load_problems)
    return {"max_abs_error": max_abs, "max_rel_error": max_rel, "groups": groups, "unchanged_tensors": unchanged,
            "metadata_identical": meta_same, "problems": problems, "load_problems": load_problems,
            "ok": not problems}


def _same(x, y) -> bool:
    if isinstance(x, float) or isinstance(y, float):
        try:
            return float(x) == float(y) or (np.isnan(float(x)) and np.isnan(float(y)))
        except (TypeError, ValueError):
            return False
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    return x == y


def verify(adapter_gguf, fused_gguf, base_gguf=None, order=None, alphas=None) -> float:
    """The largest absolute difference between the fused adapter's deltas and the part deltas they replace (see
    verify_details). Raises FuseError if the fused file is otherwise wrong: a tensor missing, changed or added,
    parts that can't be placed, part adapters left next to their fused pair, an `alphas` key that matches nothing,
    or (with `base_gguf`) a pair llama.cpp wouldn't load on that base."""
    det = verify_details(adapter_gguf, fused_gguf, base_gguf=base_gguf, order=order, alphas=alphas)
    structural = [p for p in det["problems"] if "differs from the parts" not in p]
    if structural:
        raise FuseError("The fused file doesn't match the adapter:\n  - " + "\n  - ".join(structural))
    return det["max_abs_error"]


# ------------------------------------------------------------------------------------------------- command line


def _parse_alphas(items) -> dict:
    """--alpha PART=NUMBER items -> {PART: alpha}. The same PART twice with different numbers is refused."""
    out = {}
    for item in items or []:
        name, eq, val = str(item).partition("=")
        name = name.strip()
        if not eq or not name:
            raise FuseError(f"--alpha {item!r}: expected PART=NUMBER (e.g. attn_gate=16)")
        try:
            v = float(val)
        except ValueError:
            raise FuseError(f"--alpha {item!r}: expected PART=NUMBER (e.g. attn_gate=16)") from None
        if name in out and out[name] != v:
            raise FuseError(f"--alpha {name} is given twice ({out[name]:g} and {v:g})")
        out[name] = v
    return out


def add_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The `lora fuse` arguments, for wiring into another parser (run them with `run(args)`)."""
    ap.add_argument("adapter", help="the LoRA GGUF from convert_lora_to_gguf.py (or Unsloth)")
    ap.add_argument("--base", required=True, help="the base model GGUF the adapter is for (any part of a split one)")
    ap.add_argument("--out", help="where to write the fused adapter")
    ap.add_argument("--order", action="append", default=[], metavar="FUSED=PART1,PART2",
                    help="part order of a fused tensor not in the built-in table (or to override one); "
                         "the order the converter concatenated the parts' rows in")
    ap.add_argument("--alpha", action="append", default=[], metavar="PART=ALPHA",
                    help="the alpha a FUSED part was trained with if not the file's adapter.lora.alpha (the converter "
                         "drops PEFT alpha_pattern). PART: " + ALPHA_KEYS_HELP + ". A PART that isn't fused is "
                         "refused: other tensors are copied unchanged, so an alpha for them can't take effect")
    ap.add_argument("--report", help="also write the JSON report here")
    ap.add_argument("--no-strict", action="store_true", help="write even if other tensors wouldn't load on this base")
    ap.add_argument("--dry-run", action="store_true",
                    help="only show what would be fused; exits 2, like the real run, if the real run would refuse")
    ap.add_argument("--inspect", action="store_true", help="only show the base's fused tensors and the adapter's pairs")
    ap.add_argument("--verify", metavar="FUSED.gguf",
                    help="only check an already fused file against the adapter, and that it would load on --base "
                         "(exit 1 if not)")
    return ap


def run(args) -> int:
    """Run the `lora fuse` command from parsed arguments. Exit code: 0 ok, 1 the fused file failed verification,
    2 refused (the message on stderr says why; a dry run that the real run would refuse also exits 2)."""
    try:
        alphas = _parse_alphas(args.alpha)
        if args.inspect:
            b, a = inspect_base(args.base, args.order), inspect_adapter(args.adapter)
            out = {"base": {k: b[k] for k in ("arch", "layers", "fused", "metadata", "notes")} | {
                       "tensor_count": len(b["tensors"])},
                   "adapter": {k: a[k] for k in ("arch", "general_type", "adapter_type", "alpha", "rank", "ranks",
                                                 "pairs", "unpaired", "other")}}
            print(json.dumps(out, indent=2, default=str))
            return 0
        if args.verify:
            det = verify_details(args.adapter, args.verify, base_gguf=args.base, order=args.order, alphas=alphas)
            print(json.dumps(det, indent=2, default=str))
            return 0 if det["ok"] else 1
        if not args.dry_run and not args.out:
            raise FuseError("--out FUSED.gguf is required (or --dry-run)")
        rep = fuse(args.adapter, args.base, args.out, order=args.order, report=args.report, alphas=alphas,
                   strict=not args.no_strict, dry_run=args.dry_run)
    except FuseError as e:
        print(f"lora fuse: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=2, default=str))
    if rep.get("would_refuse"):
        print("lora fuse: dry run only; the real run would refuse:\n" + "\n".join(rep["would_refuse"]),
              file=sys.stderr)
        return 2
    return 0 if rep.get("verified", True) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lora fuse", description="Fuse a LoRA's part adapters (e.g. attn_qkv + "
                                 "attn_gate) into the base GGUF's fused tensors (attn_qkv_gate) so llama.cpp loads it.")
    return run(add_arguments(ap).parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
