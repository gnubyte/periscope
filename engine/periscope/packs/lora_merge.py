"""Merge a LoRA adapter into a Hugging Face checkpoint, one shard at a time, then turn the merged model into the EXL3
checkpoint the GLM-5.3-Flash Spark repo serves.

Why this exists. GLM-5.3-Flash is 320B parameters: about 640 GB in bf16 (Z.AI publishes it as block FP8, about
306 GiB). That never fits in a DGX Spark's 128 GB, and the Spark's serving engine (TensorFold, in
gnubyte/glm-5.3-flash-1210-dgx-spark) has no LoRA support. So a GLM adapter is trained in the cloud and comes back
to the Spark like this: merge it into the base weights here (low memory, runs on the Spark), requantize the merged
model to EXL3 with exllamav3's convert.py, and point the repo's start.sh at the result:

    from periscope.packs import lora_merge as lm
    r = lm.merge("~/models/GLM-5.3-Flash", "~/adapters/godot-r32", "~/models/GLM-5.3-Flash-godot")
    cmd = lm.exl3_command("~/models/GLM-5.3-Flash-godot", "~/models/GLM-5.3-Flash-godot-exl3-2.5bpw")
    plan = lm.spark_plan("~/models/GLM-5.3-Flash-godot", glm_repo_dir="~/glm-5.3-flash-1210-dgx-spark")

The same merge is Qwen4's "merge" route: merge the adapter into the bf16 Hugging Face checkpoint, then convert the
merged model to GGUF and quantize it as usual. Merging before conversion sidesteps llama.cpp's adapter pitfalls (its
converter writes `in_proj_qkv` and `in_proj_z` as two adapters where Qwen4 GGUFs store one fused tensor).

How the merge works (`merge`):

- The adapter is a PEFT folder: `adapter_config.json` (r, lora_alpha, use_rslora, fan_in_fan_out, rank_pattern,
  alpha_pattern, modules_to_save, target_modules) and `adapter_model.safetensors`. Keys look like
  `base_model.model.<module>.lora_A.weight` / `.lora_B.weight`; each pair updates the base tensor `<module>.weight`
  by `scale * B @ A` (transposed for `fan_in_fan_out` and for embedding LoRAs), where scale is `alpha / r`, or
  `alpha / sqrt(r)` with rsLoRA (per-module r and alpha from rank_pattern / alpha_pattern, matched the way PEFT
  matches them). `lora_B.bias` (PEFT's lora_bias) is added to the base bias the same way. modules_to_save copies
  replace their base tensor outright.
- Adapter module names are the model's *module* paths, which are not always the checkpoint's *tensor* names: a
  text-only Qwen4 adapter says `model.layers.3.linear_attn.in_proj_qkv` where the checkpoint stores
  `model.language_model.layers.3.linear_attn.in_proj_qkv.weight`, and transformers loads GLM-5.3-Flash's
  `self_attn.f_a_proj` as `self_attn.forget_gate.f_a_proj`. When the exact name is missing, the base tensor with the
  same last name and the same layer numbers whose path contains (or is contained in) the adapter's path is used, if
  exactly one fits best and its shape agrees. Every such remap is listed in the report. `key_map` adds your own
  regex rewrites, tried first.
- Every base shard is streamed: tensors the adapter doesn't touch are copied byte for byte in 32 MiB pieces; a
  merged tensor is read a block of rows at a time, decoded to float32, given its rows of the delta, rounded to the
  output dtype and written, so memory holds one row block (about 2M values, under 100 MB with its temporaries),
  never a whole tensor or shard: a 4096 x 8192 bf16 test checkpoint merged at 185 MB peak RSS, Python included.
  A writer thread writes and hashes one piece while the next is merged, and finished shards are dropped from the
  page cache (posix_fadvise), which matters on the Spark where the page cache shares memory with the GPU.
  Merged tensors are written as `dtype` ('bf16' default; 'fp16', 'fp32', or 'base' to keep each tensor's own float
  type). Block-FP8 base tensors (`weight` in F8_E4M3 plus `weight_scale_inv`, the format of Z.AI's release) are
  dequantized with config.json's `weight_block_size` (default 128 x 128; the last block of a dimension that isn't a
  multiple of it is partial, as in transformers' and exllamav3's loaders), merged and written in `dtype` with their
  scale dropped, and config.json's `quantization_config.modules_to_not_convert` lists them. The same goes for an FP8
  tensor a modules_to_save copy replaces. They are never put back into FP8: a LoRA delta is typically well under 1%
  of a weight while e4m3 rounds in steps of about 6%, so most of the delta would round away.
- Per merged tensor the report records how big the delta is next to the weight (`delta_rel`, the ratio of Frobenius
  norms), how much of it survived rounding to the output dtype (`retained`: the projection of what was written minus
  the base onto the exact delta, 1.0 is all of it) and the rounding noise next to the delta (`rounding_rel`). A tiny
  delta merged into bf16 can partly round away; the numbers say when that happened, and `dtype='fp32'` for the
  merged tensors is the fix (only those tensors get bigger; everything else is copied as stored).
- Each output shard is written to `<name>.partial`, hashed (sha256) while it is written, flushed and renamed.
  `.periscope-merge-state.json` records each finished shard's hash and the plan it was written for, so an
  interrupted merge picks up where it stopped: a shard whose file still hashes to the recorded value under the
  same plan is skipped; anything else is written again. The plan covers the base shard's header and size (not
  every byte of it), the adapter's sha256 and its adapter_config.json for shards it touches, what happens to each
  tensor and from where (which adapter module, transposed or not, FP8 scale layout), and CODE_VERSION, so a fixed
  key_map, a changed config or a newer Periscope rewrites what it must. Shards that are only copied don't depend on
  the adapter, so merging a second adapter into the same folder rewrites only the shards with adapted tensors.
  Config, tokenizer, generation and other small top-level files are copied, a new index is written (when the base
  had one), and `periscope-merge.json` holds the report.
- The output folder may not hold other .safetensors files (or a stale index): exllamav3's loader and the Spark
  repo's prepare.sh read every *.safetensors in a folder, and a later file's tensor overrides an earlier one. Files
  an earlier Periscope merge wrote there (a different shard layout, per the state file) are deleted and listed under
  'notes'; any other leftover stops the merge with its name.
- Before anything is written the plan prints: shards, tensors to merge/copy, the exact bytes it will write (from
  the shard headers), the free space where it writes, and the peak memory. Adapter tensors that match no base
  tensor stop the merge (an adapter for another model, or a module the checkpoint names differently), unless
  `allow_unmatched=True`; then they are listed, never silently dropped. DoRA, aLoRA, QA-LoRA, KaSA, Arrow and other
  variants that aren't a plain weight delta are refused, as are routed-expert LoRAs (3-D fused experts): train
  attention only. So are adapters whose init rewrote the base weights (init_lora_weights pissa*, olora, corda,
  astra, lora_ga, loftq): their A/B are relative to W - B0 @ A0, not W; PEFT's
  save_pretrained(..., path_initial_model_for_weight_conversion=...) turns them into a plain LoRA that merges.
  VeLoRA and MonteCLoRA adapters merge (PEFT merges them as plain LoRA); their training-only state tensors are
  listed under 'ignored'.

What is checked where (the honesty labels used throughout):

- verified here on a tiny model: the merge math and the key remapping, against PEFT's own `merge_and_unload()` on
  tiny Llama, GLM-5.3-Flash (`Glm5NextForConditionalGeneration`) and Qwen4 (`Qwen4ExpForCausalLM`) models built from
  transformers' configs (tests/lora_merge_test.py): logits agree within 1e-4 in fp32, and within one bf16 step per
  weight in bf16; also a PiSSA adapter (refused raw, matching once PEFT converts it) and VeLoRA / MonteCLoRA
  adapters. Block-FP8 dequantization (partial edge blocks included) against a torch repeat-and-crop reference;
  resume (including after a key_map or config change), stale files in the output folder, refusal of unmatched keys,
  rsLoRA and dry runs are tested too.
- from official docs / source: the exllamav3 flags (doc/convert.md, README.md and the argparse in
  exllamav3/conversion/convert_model.py at commit EXLLAMAV3_COMMIT), and what the Spark repo's start.sh accepts
  (its scripts/prepare.sh `inspect_model` and engine patch 0055's `admit`).
- to check on the Spark: everything about the real 320B checkpoint and the GB10 itself: the merge's wall time on
  640 GB, whether exllamav3 builds on aarch64 + CUDA 13, conversion time and peak memory, and whether TensorFold
  serves the converted layout at full speed.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = "periscope-lora-merge/1"
STATE_FORMAT = "periscope-lora-merge-state/1"
# Part of every shard's resume signature: bump it whenever the bytes a merge writes change for the same inputs (a math
# fix), so shards written by older code are written again instead of being skipped as already done.
CODE_VERSION = "periscope-lora-merge-code/2"   # 2: block-FP8 scales use the configured block size (partial edge blocks)
REPORT_NAME = "periscope-merge.json"
STATE_NAME = ".periscope-merge-state.json"
INDEX_NAME = "model.safetensors.index.json"
CHUNK_ELEMS = 1 << 21          # a merged tensor is processed in row blocks of about this many values (8 MB as f32)
COPY_CHUNK = 32 << 20          # untouched tensors are copied in pieces of this many bytes
BYTES_PER_BLOCK_VALUE = 36     # measured peak bytes per row-block value while merging (raw, w, d, w + d, written, back)

# exllamav3: what exl3_command was written against (read 2026-12-21).
EXLLAMAV3_REPO = "https://github.com/turboderp-org/exllamav3"
EXLLAMAV3_DOC_URL = "https://raw.githubusercontent.com/turboderp-org/exllamav3/master/doc/convert.md"
EXLLAMAV3_README_URL = "https://raw.githubusercontent.com/turboderp-org/exllamav3/master/README.md"
EXLLAMAV3_COMMIT = "4a6d9e2255f475bad2dee41a3e07c7e6783f3733"   # master, 2026-12-20 ("Actions: Pin uv to 0.13.17")
EXLLAMAV3_ARGPARSE = "exllamav3/conversion/convert_model.py"
EXL3_CODEBOOKS = ("mul1", "mcg", "3inst")                          # convert_model.py prepare()
EXL3_HALF_RATES = (1.5, 2.5, 3.5)                                  # conversion/allocation.py HALF_RATES (mul1 only)

GLM_REPO = "https://github.com/gnubyte/GLM-5.3-Flash-1210-DGX-Spark"
GLM_MODEL_TYPE = "glm5_next"

_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I64": 8, "I32": 4,
             "I16": 2, "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1}
_MERGEABLE = ("F32", "F16", "BF16", "F8_E4M3", "F8_E5M2")
_OUT_DTYPES = {"bf16": "BF16", "bfloat16": "BF16", "fp16": "F16", "f16": "F16", "float16": "F16",
               "fp32": "F32", "f32": "F32", "float32": "F32", "base": "base"}
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".msgpack", ".onnx")
_UNSUPPORTED_VARIANTS = {   # adapter_config flags whose adapters are not a plain weight delta
    "use_dora": "DoRA rescales each weight by a learned magnitude; Periscope merges plain LoRA only",
    "use_qalora": "QA-LoRA pools its inputs; it is not a plain weight delta",
    "alora_invocation_tokens": "an activated LoRA only switches on after its invocation tokens; merging would make it "
                               "always on",
    "layer_replication": "layer replication changes the model's layer list",
    "use_bdlora": "BD-LoRA is not a plain weight delta",
    "kasa_config": "KaSA truncates the base weight's smallest singular components and puts a learned diagonal "
                   "(lora_diag) between A and B; it is not a plain B @ A delta on this base",
    "arrow_config": "Arrow routes between several adapters per token; PEFT itself refuses to merge it",
}
# init_lora_weights values (PEFT tuners/lora/layer.py) that leave the base weight alone, so B @ A is a delta on the
# original checkpoint ("mica" is a variant whose merge is the plain delta; True/False/None are the defaults).
_PLAIN_INITS = ("gaussian", "eva", "orthogonal", "nora", "mica")
# ... and the ones that overwrite base_layer.weight at init (W_res = W - B0 @ A0, or a LoftQ-quantized residual).
_BASE_REWRITING_INITS = ("pissa", "corda", "astra", "olora", "lora_ga", "loftq")
# Variants whose merge PEFT defines as the plain delta, but whose adapters also carry training-only state that
# merge_and_unload ignores (PEFT tuners/lora/variants.py). Their state tensors are listed under 'ignored', not dropped.
_TRAINING_ONLY_STATE = {
    "velora_config": (".lora_velora_embed", "VeLoRA's activation-compression embedding (training only; PEFT merges "
                                            "VeLoRA as plain LoRA)"),
    "monteclora_config": (".lora_monteclora_sampler.", "MonteCLoRA's sampler state (training only; PEFT merges "
                                                       "MonteCLoRA as plain LoRA, without the Monte Carlo sampling)"),
}


class MergeError(Exception):
    """The merge can't go ahead (or stopped). `report` holds everything worked out so far."""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report


# --- small helpers ------------------------------------------------------------------------------------------------

def _human(n: float | int | None) -> str:
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def _drop_cache(f) -> None:
    """Tell the kernel this file's pages won't be needed again. A merge streams hundreds of GB; on a Spark the page
    cache shares the 128 GB with the GPU, so finished shards shouldn't linger there."""
    try:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(COPY_CHUNK)
            if not b:
                break
            h.update(b)
        _drop_cache(f)
    return h.hexdigest()


def _json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, path)


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _existing_parent(p: Path) -> Path:
    p = p.absolute()
    while not p.exists():
        p = p.parent
    return p


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


# --- safetensors, read and written directly (no torch or safetensors package needed) --------------------------------

def read_safetensors_header(path) -> tuple[dict, dict | None, int, bytes]:
    """(tensors, metadata, data_start, header_bytes) of a .safetensors file, reading only its header.

    tensors maps name -> {"dtype", "shape", "data_offsets": [begin, end]} (offsets relative to data_start)."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise MergeError(f"{path}: not a safetensors file (shorter than 8 bytes)")
        n = struct.unpack("<Q", head)[0]
        if n <= 0 or n > 256 << 20:
            raise MergeError(f"{path}: not a safetensors file (header length {n})")
        raw = f.read(n)
    if len(raw) != n:
        raise MergeError(f"{path}: truncated safetensors header")
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise MergeError(f"{path}: unreadable safetensors header ({e})") from e
    meta = hdr.pop("__metadata__", None)
    return hdr, meta, 8 + n, raw


def _header_bytes(entries: list[tuple[str, str, list[int], int]], metadata: dict | None) -> tuple[bytes, int]:
    """The 8-byte length plus JSON header for tensors laid out back to back in `entries` order; and the data size."""
    hdr: dict = {}
    if metadata:
        hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    off = 0
    for name, dtype, shape, nbytes in entries:
        hdr[name] = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return struct.pack("<Q", len(raw)) + raw, off


def save_safetensors(path, tensors: dict, metadata: dict | None = None) -> None:
    """Write numpy arrays as a .safetensors file. A value is an array (float32/float16/int types map to their
    safetensors dtype) or a (dtype, shape, raw_bytes) tuple for types numpy lacks ("BF16", "F8_E4M3")."""
    np_names = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("float64"): "F64",
                np.dtype("int64"): "I64", np.dtype("int32"): "I32", np.dtype("int16"): "I16", np.dtype("int8"): "I8",
                np.dtype("uint8"): "U8", np.dtype("bool"): "BOOL"}
    items = []
    for name, v in tensors.items():
        if isinstance(v, tuple):
            dt, shape, raw = v
        else:
            a = np.ascontiguousarray(v)
            dt, shape, raw = np_names[a.dtype], list(a.shape), a.astype(a.dtype.newbyteorder("<")).tobytes()
        items.append((name, dt, list(shape), bytes(raw)))
    items.sort(key=lambda t: (-_ITEMSIZE.get(t[1], 1), t[0]))
    head, _ = _header_bytes([(n, d, s, len(r)) for n, d, s, r in items], metadata)
    with open(path, "wb") as f:
        f.write(head)
        for *_, raw in items:
            f.write(raw)


def _fp8_lut(exp_bits: int, man_bits: int, bias: int, kind: str) -> np.ndarray:
    vals = np.zeros(256, np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e = (b >> man_bits) & ((1 << exp_bits) - 1)
        m = b & ((1 << man_bits) - 1)
        if e == 0:
            v = (m / (1 << man_bits)) * 2.0 ** (1 - bias)
        elif kind == "e4m3fn" and e == 15 and m == 7:
            v = float("nan")
        elif kind == "e5m2" and e == 31:
            v = float("inf") if m == 0 else float("nan")
        else:
            v = (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
        vals[b] = sign * v
    return vals


_E4M3 = _fp8_lut(4, 3, 7, "e4m3fn")    # torch.float8_e4m3fn
_E5M2 = _fp8_lut(5, 2, 15, "e5m2")     # torch.float8_e5m2


def decode(raw, dtype: str) -> np.ndarray:
    """Raw little-endian bytes of a safetensors dtype -> a flat float32 array."""
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dtype == "BF16":
        a = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        a <<= 16
        return a.view(np.float32)
    if dtype == "F8_E4M3":
        return _E4M3[np.frombuffer(raw, dtype=np.uint8)]
    if dtype == "F8_E5M2":
        return _E5M2[np.frombuffer(raw, dtype=np.uint8)]
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").astype(np.float32)
    raise MergeError(f"can't decode {dtype} tensors")


def encode(x: np.ndarray, dtype: str) -> bytes:
    """A float32 array -> raw little-endian bytes in F32, F16 or BF16 (round to nearest even, like torch)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if dtype == "F32":
        return x.tobytes()
    if dtype == "F16":
        return x.astype("<f2").tobytes()
    if dtype == "BF16":
        u = x.view(np.uint32)
        r = u >> 16                     # round to nearest even: add 0x7FFF plus the lowest kept bit, then truncate
        r &= 1
        r += 0x7FFF
        r += u
        r >>= 16
        out = r.astype("<u2")
        if not np.isfinite(x).all():
            nan = np.isnan(x)
            out[nan] = 0x7FC0
        return out.tobytes()
    raise MergeError(f"can't write merged tensors as {dtype}")


# --- the adapter ----------------------------------------------------------------------------------------------------

_LORA_KEY = re.compile(
    r"^(?P<mod>.+?)\.(?P<part>lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector)"
    r"(?:\.(?P<adapter>(?!(?:weight|bias)$)[^.]+))?(?:\.(?P<param>weight|bias))?$")


class _Lora:
    """One adapted module: its A/B factors (float32), optional bias, how to apply them, and its scale."""

    def __init__(self, module: str):
        self.module = module            # module path as PEFT names it (without "base_model.model.")
        self.A = self.B = self.bias = None
        self.kind = "linear"            # or "embedding"
        self.fan_in_fan_out = False
        self.r = self.alpha = None
        self.scale = None
        self.adapter_keys: list[str] = []

    @property
    def transposed(self) -> bool:
        return self.fan_in_fan_out or self.kind == "embedding"

    def weight_shape(self) -> tuple[int, int]:
        out_f, in_f = self.B.shape[0], self.A.shape[1]
        return (in_f, out_f) if self.transposed else (out_f, in_f)

    def rows(self, r0: int, r1: int) -> np.ndarray:
        """Rows r0:r1 of the delta, scale included, as float32 (PEFT: transpose(B @ A, fan_in_fan_out) * scaling)."""
        if self.transposed:
            d = self.A[:, r0:r1].T @ self.B.T
        else:
            d = self.B[r0:r1] @ self.A
        d *= np.float32(self.scale)
        return d


def _pattern_key(patterns, module: str):
    """PEFT's get_pattern_key: the first pattern p with re.match(rf"(.*\\.)?({p})$", module)."""
    for p in patterns:
        if re.match(rf"(.*\.)?({p})$", module):
            return p
    return None


def _check_init(cfg: dict, cfg_path: Path) -> None:
    """Refuse adapters whose PEFT init rewrote the base weights: their A/B are relative to that rewritten base."""
    init = cfg.get("init_lora_weights", True)
    if init is None or isinstance(init, bool):
        return
    s = str(init).lower()
    if s in _PLAIN_INITS:
        return
    if s.startswith(_BASE_REWRITING_INITS):
        if s.startswith("loftq"):
            remedy = ("LoftQ adapters belong with the LoftQ residual base PEFT made at init, not the original "
                      "checkpoint")
        else:
            remedy = ("re-save the trained adapter with save_pretrained(out, path_initial_model_for_weight_conversion="
                      "<the adapter saved right after get_peft_model, before training>): PEFT then turns it into a "
                      "plain LoRA on the original base (rank 2r, init_lora_weights true), which merges correctly")
        raise MergeError(
            f"{cfg_path}: init_lora_weights={init!r}: this initialisation overwrites the base weights at the start of "
            "training (PEFT keeps W - B0 @ A0, or a quantized residual, in the base layer), so lora_A / lora_B are "
            "relative to that rewritten base, not to the checkpoint you are merging into, and the merged weights "
            f"would be wrong. Fix: {remedy}. (If the base folder you pass really is that rewritten base, a copy of "
            "adapter_config.json saying init_lora_weights: true describes the adapter correctly.)")
    raise MergeError(f"{cfg_path}: init_lora_weights={init!r} is not an initialisation Periscope knows; it can't tell "
                     f"whether it rewrote the base weights (known plain ones: true, false, {', '.join(_PLAIN_INITS)})")


def load_adapter(adapter_dir) -> dict:
    """Read a PEFT adapter folder (or its adapter_model.safetensors) into float32 arrays, without merging anything.

    Refuses (MergeError) anything that isn't a plain weight delta on the base it was trained on: DoRA and other
    variants, and adapters whose init (PiSSA, OLoRA, CorDA, Astra, LoRA-GA, LoftQ) rewrote the base weights.

    Returns {"config", "loras": {module: _Lora}, "replacements": {module_key: (array, dtype, src_key)},
    "unmatched": [{"adapter_key", "reason"}], "ignored": [{"adapter_key", "reason"}] (training-only variant state
    that PEFT's merge ignores too), "sha256", "config_sha256", "bytes_f32", "path"}."""
    p = Path(adapter_dir).expanduser()
    st = p if p.is_file() else p / "adapter_model.safetensors"
    cfg_path = (p.parent if p.is_file() else p) / "adapter_config.json"
    if not st.exists():
        if (st.parent / "adapter_model.bin").exists():
            raise MergeError(f"{st.parent}: adapter_model.bin is a pickle, which Periscope never loads; save the "
                             "adapter with safe_serialization=True (the PEFT default) to get adapter_model.safetensors")
        raise MergeError(f"no adapter_model.safetensors in {st.parent}")
    if not cfg_path.exists():
        raise MergeError(f"no adapter_config.json in {cfg_path.parent}")
    cfg = json.loads(cfg_path.read_text())
    ptype = str(cfg.get("peft_type", "LORA")).upper()
    if ptype != "LORA":
        raise MergeError(f"{cfg_path}: peft_type {ptype}; Periscope merges LoRA adapters only")
    for flag, why in _UNSUPPORTED_VARIANTS.items():
        if cfg.get(flag):
            raise MergeError(f"{cfg_path}: {flag} is set: {why}")
    _check_init(cfg, cfg_path)
    state_markers = [(marker, why) for flag, (marker, why) in _TRAINING_ONLY_STATE.items() if cfg.get(flag)]
    r_default = cfg.get("r")
    alpha_default = cfg.get("lora_alpha")
    if not isinstance(r_default, (int, float)) or r_default <= 0:
        raise MergeError(f"{cfg_path}: r must be a positive number, got {r_default!r}")
    if alpha_default is None:
        alpha_default = r_default
    rslora = bool(cfg.get("use_rslora"))
    fifo = bool(cfg.get("fan_in_fan_out"))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}
    mts = cfg.get("modules_to_save") or []
    if isinstance(mts, str):
        mts = [mts]

    hdr, _meta, data_start, _raw = read_safetensors_header(st)
    loras: dict[str, _Lora] = {}
    replacements: dict[str, tuple] = {}
    unmatched: list[dict] = []
    ignored: list[dict] = []
    total_f32 = 0
    with open(st, "rb") as f:
        def read(info):
            b0, b1 = info["data_offsets"]
            f.seek(data_start + b0)
            raw = f.read(b1 - b0)
            return decode(raw, info["dtype"]).reshape(info["shape"])

        for key in sorted(hdr):
            info = hdr[key]
            k = key[len("base_model.model."):] if key.startswith("base_model.model.") else key
            if ".lora_diag" in f".{k}":
                raise MergeError(f"{st}: {key} is a KaSA singular-value diagonal; KaSA is not a plain B @ A delta")
            hit = next((why for marker, why in state_markers if marker in f".{k}"), None)
            if hit:
                ignored.append({"adapter_key": key, "reason": hit})
                continue
            m = _LORA_KEY.match(k)
            if m:
                part, mod, param = m["part"], m["mod"], m["param"]
                if part == "lora_magnitude_vector":
                    raise MergeError(f"{st}: {key} is a DoRA magnitude vector; Periscope merges plain LoRA only")
                if info["dtype"] not in _MERGEABLE or len(info["shape"]) not in (1, 2):
                    unmatched.append({"adapter_key": key, "reason": f"{info['dtype']} {info['shape']}: not a 2-D float "
                                      "LoRA factor (3-D factors are fused routed experts, which Periscope never "
                                      "merges: train attention only)"})
                    continue
                lo = loras.setdefault(mod, _Lora(mod))
                lo.adapter_keys.append(key)
                arr = read(info)
                total_f32 += arr.size * 4
                if part in ("lora_A", "lora_embedding_A") and param != "bias":
                    lo.A = arr
                elif part in ("lora_B", "lora_embedding_B") and param != "bias":
                    lo.B = arr
                elif part == "lora_B" and param == "bias":
                    lo.bias = arr
                else:
                    unmatched.append({"adapter_key": key, "reason": "a LoRA tensor Periscope doesn't know how to merge"})
                if part.startswith("lora_embedding"):
                    lo.kind = "embedding"
                continue
            if "trainable_tokens" in k or "token_adapter" in k:
                unmatched.append({"adapter_key": key, "reason": "trainable-token deltas are not merged by Periscope"})
                continue
            kk = re.sub(r"\.modules_to_save\.[^.]+\.", ".", k)
            mod_path = kk.rsplit(".", 1)[0]
            if kk != k or any(mod_path == t or mod_path.endswith("." + t) for t in mts):
                arr = read(info)
                total_f32 += arr.size * 4
                replacements[kk] = (arr, info["dtype"], key)
                continue
            unmatched.append({"adapter_key": key, "reason": "not a LoRA factor and not a modules_to_save copy"})

    for mod, lo in sorted(loras.items()):
        if lo.A is None or lo.B is None or lo.A.ndim != 2 or lo.B.ndim != 2:
            unmatched.append({"adapter_key": ", ".join(lo.adapter_keys),
                              "reason": "lora_A and lora_B must both be present and 2-D"})
            del loras[mod]
            continue
        if lo.A.shape[0] != lo.B.shape[1]:
            raise MergeError(f"{st}: {mod}: lora_A is {list(lo.A.shape)} but lora_B is {list(lo.B.shape)}; "
                             "their ranks differ")
        rk = _pattern_key(rank_pattern.keys(), mod)
        ak = _pattern_key(alpha_pattern.keys(), mod)
        r = rank_pattern[rk] if rk is not None else r_default
        alpha = alpha_pattern[ak] if ak is not None else alpha_default
        if int(r) != lo.A.shape[0]:
            raise MergeError(f"{st}: {mod} has rank {lo.A.shape[0]} but adapter_config.json says r={r}; the config "
                             "doesn't describe these weights")
        lo.r, lo.alpha = int(r), float(alpha)
        lo.scale = lo.alpha / math.sqrt(lo.r) if rslora else lo.alpha / lo.r
        lo.fan_in_fan_out = fifo and lo.kind == "linear"
        if lo.bias is not None and lo.bias.shape != (lo.B.shape[0],):
            raise MergeError(f"{st}: {mod}: lora_B.bias is {list(lo.bias.shape)}, expected [{lo.B.shape[0]}]")
    return {"config": cfg, "loras": loras, "replacements": replacements, "unmatched": unmatched, "ignored": ignored,
            "sha256": _sha256_file(st), "config_sha256": _json_sha(cfg), "bytes_f32": total_f32, "path": str(st),
            "use_rslora": rslora, "rank_pattern": rank_pattern, "alpha_pattern": alpha_pattern}


# --- the base checkpoint ----------------------------------------------------------------------------------------------

class _BaseTensor:
    __slots__ = ("name", "shard", "dtype", "shape", "start", "end")

    def __init__(self, name, shard, dtype, shape, start, end):
        self.name, self.shard, self.dtype, self.shape, self.start, self.end = name, shard, dtype, shape, start, end

    @property
    def nbytes(self) -> int:
        return self.end - self.start


def _read_base(base: Path) -> dict:
    """The base checkpoint's layout from its index (or single file) and shard headers."""
    idx_path = base / INDEX_NAME
    notes = []
    if idx_path.exists():
        index = json.loads(idx_path.read_text())
        wm = index.get("weight_map") or {}
        if not wm:
            raise MergeError(f"{idx_path}: empty weight_map")
        shard_names = sorted(set(wm.values()))
        layout = "index"
        others = sorted(p.name for p in base.glob("*.safetensors") if p.name not in shard_names)
        for o in others:
            notes.append({"file": o, "reason": "a .safetensors file the index doesn't list: left out"})
    elif (base / "model.safetensors").exists():
        index, wm, shard_names, layout = None, None, ["model.safetensors"], "single"
    else:
        shard_names = sorted(p.name for p in base.glob("*.safetensors"))
        if not shard_names:
            raise MergeError(f"{base}: no model.safetensors.index.json and no .safetensors files; is this a Hugging "
                             "Face checkpoint folder?")
        index, wm, layout = None, None, "unindexed"
        notes.append({"file": "*", "reason": f"no index; all {len(shard_names)} .safetensors files are treated as "
                                             "shards and mirrored without an index"})
    shards = {}
    tensors: dict[str, _BaseTensor] = {}
    for name in shard_names:
        path = base / name
        if not path.exists():
            raise MergeError(f"{base}: the index lists {name}, which is missing")
        hdr, meta, data_start, raw = read_safetensors_header(path)
        size = path.stat().st_size
        ts = []
        for tname, info in hdr.items():
            b0, b1 = info["data_offsets"]
            if data_start + b1 > size:
                raise MergeError(f"{path}: tensor {tname} runs past the end of the file (truncated download?)")
            t = _BaseTensor(tname, name, info["dtype"], list(info["shape"]), data_start + b0, data_start + b1)
            if tname in tensors:
                raise MergeError(f"{base}: tensor {tname} is in both {tensors[tname].shard} and {name}")
            if wm is not None and wm.get(tname) not in (None, name):
                raise MergeError(f"{base}: the index puts {tname} in {wm[tname]} but it is in {name}")
            if wm is not None and tname not in wm:
                notes.append({"tensor": tname, "reason": f"in {name} but not in the index: copied, and added to the "
                                                         "new index"})
            tensors[tname] = t
            ts.append(t)
        ts.sort(key=lambda t: t.start)
        shards[name] = {"path": path, "metadata": meta, "size": size, "tensors": ts,
                        "header_sha": hashlib.sha256(raw).hexdigest()}
    if wm is not None:
        missing = sorted(k for k, v in wm.items() if k not in tensors)
        if missing:
            raise MergeError(f"{base}: the index lists {len(missing)} tensor(s) its shards don't hold, e.g. "
                             f"{missing[:3]}")
    return {"layout": layout, "index": index, "shards": shards, "tensors": tensors, "notes": notes}


def _match_module(module: str, weights: dict[str, str], by_leaf: dict, key_map) -> tuple[str | None, str, list]:
    """The base weight name for an adapter module: (key or None, rule, candidates considered)."""
    if module in weights:
        return weights[module], "exact", []
    for pat, repl in key_map:
        alt = re.sub(pat, repl, module)
        if alt != module and alt in weights:
            return weights[alt], f"key_map {pat!r} -> {repl!r}", []
    parts = module.split(".")
    digits = tuple(p for p in parts if p.isdigit())
    cands = []
    for cpath in by_leaf.get((parts[-1], digits), ()):
        cparts = cpath.split(".")
        short, long_ = (cparts, parts) if len(cparts) <= len(parts) else (parts, cparts)
        it = iter(long_)
        if all(x in it for x in short):
            cands.append((abs(len(cparts) - len(parts)), cpath))
    if not cands:
        return None, "no match", []
    cands.sort()
    best = [c for c in cands if c[0] == cands[0][0]]
    if len(best) > 1:
        return None, "ambiguous", [c[1] for c in best]
    return weights[best[0][1]], "same last name and layer numbers, path contained in the other", [c[1] for c in cands]


def _out_dtype(base_dtype: str, want: str) -> str:
    if want != "base":
        return want
    return base_dtype if base_dtype in ("F32", "F16", "BF16") else "BF16"


# --- the merge ------------------------------------------------------------------------------------------------------

def _emitter(report):
    """Where progress lines go: `report` if it is callable, else stderr, so a caller printing JSON (or anything else)
    on stdout never gets the plan and progress mixed into it."""
    if callable(report):
        return report
    return lambda line: print(line, file=sys.stderr, flush=True)


def _stdout(line: str) -> None:
    """The command line's `merge`: the plan and progress are its output, so they go to stdout."""
    print(line, flush=True)


def merge(base_dir, adapter_dir, out_dir, dtype: str = "bf16", report=None, dry_run: bool = False, *,
          allow_unmatched: bool = False, key_map=(), check_disk: bool = True,
          chunk_elems: int = CHUNK_ELEMS) -> dict:
    """Merge the PEFT adapter in `adapter_dir` into the Hugging Face checkpoint in `base_dir`, writing a full
    checkpoint to `out_dir`, one shard at a time (see the module docstring for the details).

    dtype: how merged tensors are written: 'bf16' (default), 'fp16', 'fp32', or 'base' (each tensor's own float
           type; block-FP8 tensors become bf16). Tensors the adapter doesn't touch are copied byte for byte.
    report: where progress lines go: a callable taking one string (default: printed to stderr, so stdout stays
           yours). A str or Path is taken as an extra place to write the JSON report (it is always written to
           <out_dir>/periscope-merge.json too); its progress lines go to stderr.
    dry_run: work out and print the plan (sizes, matches, disk and memory) and write nothing at all.
    allow_unmatched: merge anyway when some adapter tensors match no base tensor (they are listed in the report).
    key_map: extra (regex, replacement) rewrites from adapter module paths to checkpoint names, tried first.
    check_disk: refuse to start when the destination lacks the free space the plan needs.
    chunk_elems: values per row block for merged tensors (memory knob; the result doesn't depend on it).

    The output folder may already hold an earlier merge: shards still valid under the same plan are skipped, files
    an earlier Periscope merge wrote for another shard layout are deleted (listed under 'notes'), and any other
    .safetensors file (or a stale index) is a plan error, because loaders read every *.safetensors in the folder.

    Returns the report (format "periscope-lora-merge/1"; besides the merged/replaced/biases/remapped lists it has
    'unmatched', 'ignored' (training-only variant tensors PEFT's merge ignores too), 'dropped', 'notes', 'warnings',
    'errors' and 'plan'). Raises MergeError when the merge can't be done; the error's `.report` holds the plan worked
    out so far (None when the adapter itself is refused)."""
    if sys.byteorder != "little":
        raise MergeError("this merge assumes a little-endian machine")
    t0 = time.time()
    say = _emitter(report)
    report_path = Path(report).expanduser() if isinstance(report, (str, Path)) else None
    base = Path(base_dir).expanduser()
    out = Path(out_dir).expanduser()
    want = _OUT_DTYPES.get(str(dtype).lower())
    if want is None:
        raise MergeError(f"dtype {dtype!r}: use bf16, fp16, fp32 or base")
    if not base.is_dir():
        raise MergeError(f"base checkpoint folder not found: {base}")
    adir = Path(adapter_dir).expanduser()
    if _inside(out, base) or _inside(base, out):
        raise MergeError(f"the output folder {out} overlaps the base checkpoint {base}; write somewhere else")
    if adir.exists() and (_inside(out, adir if adir.is_dir() else adir.parent)):
        raise MergeError(f"the output folder {out} is inside the adapter folder; write somewhere else")
    key_map = [(str(a), str(b)) for a, b in key_map]

    ad = load_adapter(adir)
    bl = _read_base(base)
    tensors = bl["tensors"]
    weights = {k[: -len(".weight")]: k for k in tensors if k.endswith(".weight")}
    by_leaf = defaultdict(list)
    for mpath in weights:
        ps = mpath.split(".")
        by_leaf[(ps[-1], tuple(p for p in ps if p.isdigit()))].append(mpath)
    cfg_json = {}
    if (base / "config.json").exists():
        try:
            cfg_json = json.loads((base / "config.json").read_text())
        except json.JSONDecodeError:
            cfg_json = {}
    qcfg = cfg_json.get("quantization_config") or (cfg_json.get("text_config") or {}).get("quantization_config") or {}
    block = qcfg.get("weight_block_size") or [128, 128]

    rep: dict = {
        "format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_dir": str(base), "adapter_dir": str(adir), "out_dir": str(out), "dtype": want, "dry_run": dry_run,
        "adapter": {k: ad["config"].get(k) for k in ("r", "lora_alpha", "use_rslora", "fan_in_fan_out",
                                                      "target_modules", "modules_to_save", "rank_pattern",
                                                      "alpha_pattern", "lora_bias", "base_model_name_or_path",
                                                      "peft_version")},
        "adapter_sha256": ad["sha256"], "adapter_config_sha256": ad["config_sha256"], "base_layout": bl["layout"],
        "code_version": CODE_VERSION,
        "merged": [], "replaced": [], "biases": [], "remapped": [], "unmatched": list(ad["unmatched"]),
        "ignored": list(ad["ignored"]), "dropped": [], "notes": list(bl["notes"]), "warnings": [], "errors": [],
        "copied_files": [], "skipped_files": [], "shards_written": [], "shards_skipped": [],
    }
    scales = sorted({round(lo.scale, 9) for lo in ad["loras"].values()})
    rep["scale"] = scales[0] if len(scales) == 1 else None
    rep["scales"] = {m: lo.scale for m, lo in sorted(ad["loras"].items())} if len(scales) > 1 else None

    # 1. match adapter modules to base tensors
    plan_merge: dict[str, dict] = {}     # base weight name -> what to do
    plan_bias: dict[str, dict] = {}
    plan_replace: dict[str, dict] = {}
    drop: dict[str, str] = {}            # base tensor name -> why it is left out
    fp8_converted: set[str] = set()      # modules whose FP8 weight is written as a float type (config.json is told)

    def fp8_scale_key(key: str) -> str | None:
        stem = key[: -len("weight")]
        return next((stem + s for s in ("weight_scale_inv", "weight_scale") if stem + s in tensors), None)

    for mod, lo in sorted(ad["loras"].items()):
        key, rule, cands = _match_module(mod, weights, by_leaf, key_map)
        if key is None:
            why = ("ambiguous: " + ", ".join(cands)) if rule == "ambiguous" else "no base tensor with this name"
            if ".experts." in f".{mod}." or mod.endswith(".experts"):
                why += " (routed experts: Periscope never merges expert LoRAs; train attention only)"
            rep["unmatched"].append({"adapter_key": f"{mod}.lora_A/lora_B", "reason": why})
            continue
        if rule != "exact":
            rep["remapped"].append({"adapter_module": mod, "base_tensor": key, "rule": rule})
        if key in plan_merge:
            rep["errors"].append(f"{mod} and {plan_merge[key]['lora'].module} both map to {key}; pass key_map to say "
                                 "which is which")
            continue
        t = tensors[key]
        if len(t.shape) != 2 or tuple(t.shape) != lo.weight_shape():
            rep["errors"].append(f"{mod}: the adapter makes a {list(lo.weight_shape())} delta but {key} is "
                                 f"{t.shape}" + (" (fan_in_fan_out)" if lo.fan_in_fan_out else ""))
            continue
        if t.dtype not in _MERGEABLE:
            rep["errors"].append(f"{key} is {t.dtype}; Periscope merges into F32, F16, BF16 or FP8 weights only")
            continue
        item = {"lora": lo, "tensor": t, "scale_t": None, "scale_kind": None, "block": None,
                "out_dtype": _out_dtype(t.dtype, want)}
        if t.dtype.startswith("F8_"):
            sk = fp8_scale_key(key)
            if sk is None:
                rep["errors"].append(f"{key} is {t.dtype} with no weight_scale_inv / weight_scale beside it")
                continue
            s_t = tensors[sk]
            rows, cols = t.shape
            if _numel(s_t.shape) == 1:
                kind = "tensor"
            elif len(s_t.shape) == 2 and s_t.shape == [-(-rows // block[0]), -(-cols // block[1])]:
                # scale[i, j] covers rows i*block[0]..(i+1)*block[0] and the same for columns; the last block of a
                # dimension that isn't a multiple of the block is partial (HF finegrained_fp8, exllamav3 linear.py:
                # expand the grid by whole blocks, then crop). The block size comes from config.json, never from
                # dividing the shape by the grid, which is wrong for those partial blocks.
                kind = "block"
                item["block"] = (int(block[0]), int(block[1]))
            else:
                rep["errors"].append(f"{sk} is {s_t.shape}: not a per-tensor scale or a {block} block grid for "
                                     f"{key} {t.shape}")
                continue
            item["scale_t"], item["scale_kind"] = s_t, kind
            drop[sk] = f"the FP8 scale of {key}, which is written as {item['out_dtype']} after the merge"
            fp8_converted.add(key[: -len(".weight")])
        plan_merge[key] = item
        if lo.bias is not None:
            bkey = key[: -len("weight")] + "bias"
            if bkey not in tensors:
                rep["errors"].append(f"{mod} has lora_B.bias but the base has no {bkey}")
            elif tuple(tensors[bkey].shape) != (lo.B.shape[0],) or tensors[bkey].dtype not in ("F32", "F16", "BF16"):
                rep["errors"].append(f"{bkey} is {tensors[bkey].dtype} {tensors[bkey].shape}; can't add lora_B.bias")
            else:
                plan_bias[bkey] = {"lora": lo, "tensor": tensors[bkey],
                                   "out_dtype": _out_dtype(tensors[bkey].dtype, want)}
    for rkey, (arr, adt, src) in sorted(ad["replacements"].items()):
        target = rkey if rkey in tensors else None
        if target is None and rkey.endswith(".weight"):
            k2, rule, _ = _match_module(rkey[: -len(".weight")], weights, by_leaf, key_map)
            if k2 is not None:
                target = k2
                rep["remapped"].append({"adapter_module": rkey, "base_tensor": k2, "rule": rule})
        if target is None:
            rep["unmatched"].append({"adapter_key": src, "reason": "modules_to_save copy with no base tensor of "
                                                                   "this name"})
            continue
        t = tensors[target]
        if list(arr.shape) != t.shape:
            rep["errors"].append(f"{src} is {list(arr.shape)} but {target} is {t.shape}")
            continue
        if target in plan_merge:
            rep["errors"].append(f"{target} is both LoRA-adapted and replaced by modules_to_save")
            continue
        od = _out_dtype(t.dtype if t.dtype in ("F32", "F16", "BF16") else adt, want)
        if od not in ("F32", "F16", "BF16"):
            od = "BF16"
        if t.dtype.startswith("F8_"):
            # the copy is written as a float type, so the base's FP8 scale must go too: loaders (exllamav3,
            # transformers' fp8) apply weight_scale_inv whenever it is present and would rescale the new weight
            sk = fp8_scale_key(target) if target.endswith(".weight") else None
            if sk is not None:
                drop[sk] = f"the FP8 scale of {target}, which modules_to_save replaces with a {od} copy"
            if target.endswith(".weight"):
                fp8_converted.add(target[: -len(".weight")])
        plan_replace[target] = {"array": arr, "tensor": t, "src": src, "out_dtype": od}
    if not plan_merge and not plan_replace and not plan_bias:
        rep["errors"].append("the adapter changes no base tensor")
    if rep["unmatched"] and not allow_unmatched:
        n = len(rep["unmatched"])
        first = "; ".join(f"{u['adapter_key']} ({u['reason']})" for u in rep["unmatched"][:5])
        rep["errors"].append(f"{n} adapter tensor(s) match no base tensor: {first}"
                             + (f"; and {n - 5} more (all in the report)" if n > 5 else "")
                             + ". Is this the base the adapter was trained on? Pass key_map (--key-map REGEX=REPLACEMENT) "
                               "for renamed modules, or allow_unmatched=True (--allow-unmatched) to merge the rest.")
    elif rep["unmatched"]:
        rep["warnings"].append(f"{len(rep['unmatched'])} adapter tensor(s) matched no base tensor and were left out "
                               "(allow_unmatched); they are listed under 'unmatched'")
    lossy = sorted({(t["tensor"].dtype, t["out_dtype"]) for t in plan_merge.values()
                    if t["tensor"].dtype in ("F32", "F16", "BF16") and
                    _ITEMSIZE[t["out_dtype"]] < _ITEMSIZE[t["tensor"].dtype]})
    for a, b in lossy:
        rep["warnings"].append(f"merged tensors stored as {a} in the base are written as {b} (dtype={dtype!r}); "
                               "pass dtype='base' to keep them as they were")

    # 2. lay out every output shard
    shard_plans = []
    for name, sh in bl["shards"].items():
        entries = []
        for t in sh["tensors"]:
            if t.name in drop:
                rep["dropped"].append({"tensor": t.name, "shard": name, "reason": drop[t.name]})
                continue
            if t.name in plan_merge:
                it = plan_merge[t.name]
                od = it["out_dtype"]
                entries.append({"name": t.name, "action": "merge", "dtype": od, "shape": t.shape,
                                "nbytes": _numel(t.shape) * _ITEMSIZE[od], "src": t, "item": it})
            elif t.name in plan_replace:
                it = plan_replace[t.name]
                od = it["out_dtype"]
                entries.append({"name": t.name, "action": "replace", "dtype": od, "shape": t.shape,
                                "nbytes": _numel(t.shape) * _ITEMSIZE[od], "src": t, "item": it})
            elif t.name in plan_bias:
                it = plan_bias[t.name]
                od = it["out_dtype"]
                entries.append({"name": t.name, "action": "bias", "dtype": od, "shape": t.shape,
                                "nbytes": _numel(t.shape) * _ITEMSIZE[od], "src": t, "item": it})
            else:
                entries.append({"name": t.name, "action": "copy", "dtype": t.dtype, "shape": t.shape,
                                "nbytes": t.nbytes, "src": t, "item": None})
        # larger element types first keeps every tensor aligned to its own element size
        entries.sort(key=lambda e: (-_ITEMSIZE.get(e["dtype"], 1), e["src"].start))
        head, data = _header_bytes([(e["name"], e["dtype"], e["shape"], e["nbytes"]) for e in entries],
                                   sh["metadata"])
        # what this shard's bytes depend on; a shard that only copies doesn't depend on the adapter, so merging
        # another adapter into the same folder skips it (for GLM that is most of the 640 GB: the expert shards).
        # A touched shard depends on the adapter's tensors and its config (fan_in_fan_out, patterns), on which
        # adapter module feeds which tensor (a fixed key_map changes that and nothing else), on the delta's
        # orientation and on the FP8 scale layout; CODE_VERSION makes a later math fix rewrite old shards.
        touched = any(e["action"] != "copy" for e in entries)
        sig = {"code": FORMAT, "code_version": CODE_VERSION, "base_header_sha": sh["header_sha"],
               "base_size": sh["size"],
               "adapter_sha": ad["sha256"] if touched else None,
               "adapter_config_sha": ad["config_sha256"] if touched else None,
               "entries": [[e["name"], e["action"], e["dtype"]] + _sig_detail(e) for e in entries]}
        shard_plans.append({"name": name, "entries": entries, "header": head, "out_bytes": len(head) + data,
                            "in_bytes": sh["size"], "plan_sha": _json_sha(sig),
                            "merged": sum(e["action"] == "merge" for e in entries),
                            "replaced": sum(e["action"] == "replace" for e in entries)})

    # 3. which shards are already done (resume), disk and memory
    state_path = out / STATE_NAME
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
            if state.get("format") != STATE_FORMAT:
                state = {}
        except json.JSONDecodeError:
            state = {}
    done_before = {}
    for sp in shard_plans:
        rec = (state.get("shards") or {}).get(sp["name"])
        f = out / sp["name"]
        if rec and rec.get("plan") == sp["plan_sha"] and f.exists() and f.stat().st_size == rec.get("bytes"):
            done_before[sp["name"]] = rec
    # Files already in the output folder that this merge won't write. exllamav3's loader and the Spark repo's
    # prepare.sh read every *.safetensors in the folder (a later file's tensor overrides an earlier one of the same
    # name), and a leftover index points loaders at shards that aren't there, so none may stay. Ones the state file
    # says an earlier Periscope merge wrote here (another shard layout) are deleted; anything else stops the merge.
    planned = {sp["name"] for sp in shard_plans}
    recorded = state.get("shards") or {}
    own_files = set(state.get("files") or [])
    stale_own, stale_foreign, partials = [], [], []
    if out.is_dir():
        for p in sorted(out.glob("*.safetensors")):
            if p.name in planned:
                continue
            rec = recorded.get(p.name)
            (stale_own if rec and p.is_file() and p.stat().st_size == rec.get("bytes") else stale_foreign).append(p.name)
        if bl["layout"] != "index" and (out / INDEX_NAME).exists():
            (stale_own if INDEX_NAME in own_files else stale_foreign).append(INDEX_NAME)
        partials = sorted(p.name for p in out.glob("*.partial"))
    if stale_foreign:
        rep["errors"].append(
            f"{out} already holds {len(stale_foreign)} file(s) this merge would not write and no earlier Periscope "
            f"merge here recorded: {', '.join(stale_foreign[:8])}" + (" ..." if len(stale_foreign) > 8 else "") +
            ". exllamav3 and the Spark repo's prepare.sh read every *.safetensors in a folder, so a leftover file's "
            "tensors can override the merged ones (and a leftover index points at shards that aren't there). Move "
            "or delete them, or merge into an empty folder.")
    aux, skipped_files = [], []
    for p in sorted(base.iterdir()):
        if p.name == INDEX_NAME or p.name in bl["shards"]:
            continue
        if p.name.startswith("."):
            skipped_files.append({"file": p.name, "reason": "hidden"})
        elif p.is_dir():
            skipped_files.append({"file": p.name + "/", "reason": "a subfolder (not part of the HF checkpoint "
                                                                  "files): not copied"})
        elif p.name.endswith(_WEIGHT_SUFFIXES):
            skipped_files.append({"file": p.name, "reason": "weights the merge doesn't use (other format, or not in "
                                                            "the index): not copied"})
        elif p.is_file():
            aux.append(p)
    rep["skipped_files"] = skipped_files
    out_total = sum(sp["out_bytes"] for sp in shard_plans)
    to_write = sum(sp["out_bytes"] for sp in shard_plans if sp["name"] not in done_before)
    aux_bytes = sum(p.stat().st_size for p in aux)
    need = to_write + aux_bytes + (1 << 20)
    free = shutil.disk_usage(_existing_parent(out)).free
    largest = max((e for sp in shard_plans for e in sp["entries"] if e["action"] in ("merge", "replace", "bias")),
                  key=lambda e: _numel(e["shape"]), default=None)
    work = 0
    if largest is not None:
        cols = largest["shape"][-1] if largest["shape"] else 1
        rows_per = max(1, chunk_elems // max(1, cols))
        if largest["action"] == "replace":
            work = _numel(largest["shape"]) * 8
        else:
            work = min(rows_per, largest["shape"][0]) * cols * BYTES_PER_BLOCK_VALUE
    peak = ad["bytes_f32"] + work + 2 * COPY_CHUNK + (48 << 20)    # + two copy pieces in flight + the interpreter
    rep["plan"] = {
        "shards": [{"name": sp["name"], "in_bytes": sp["in_bytes"], "out_bytes": sp["out_bytes"],
                    "merged": sp["merged"], "replaced": sp["replaced"],
                    "done_before": sp["name"] in done_before} for sp in shard_plans],
        "tensors": len(tensors), "merged": len(plan_merge), "replaced": len(plan_replace), "biases": len(plan_bias),
        "dropped": len(drop), "out_bytes": out_total, "bytes_to_write": to_write + aux_bytes,
        "disk_free_bytes": free, "disk_needed_bytes": need, "peak_memory_bytes": peak,
        "adapter_bytes_f32": ad["bytes_f32"],
        "largest_merged_tensor": None if largest is None else {"name": largest["name"], "shape": largest["shape"]},
        "stale_to_delete": stale_own, "stale_foreign": stale_foreign, "partials_to_delete": partials,
    }
    say(f"LoRA merge: {base}  +  {adir}  ->  {out}")
    say(f"  adapter: r={ad['config'].get('r')} alpha={ad['config'].get('lora_alpha')} "
        f"rsLoRA={'on' if ad['use_rslora'] else 'off'}; scale "
        + (f"{rep['scale']:.6g}" if rep["scale"] is not None else f"per module ({len(scales)} values)")
        + f"; {len(ad['loras'])} module(s), {len(ad['replacements'])} modules_to_save copy(ies)")
    say(f"  plan: {len(shard_plans)} shard(s), {len(tensors)} tensors: {len(plan_merge)} merged, "
        f"{len(plan_replace)} replaced, {len(plan_bias)} bias(es), {len(drop)} dropped, the rest copied as stored; "
        f"merged tensors written as {want if want != 'base' else 'their own dtype'}")
    if rep["remapped"]:
        say(f"  {len(rep['remapped'])} adapter module(s) matched under another name, e.g. "
            f"{rep['remapped'][0]['adapter_module']} -> {rep['remapped'][0]['base_tensor']} (all in the report)")
    if rep["ignored"]:
        say(f"  {len(rep['ignored'])} training-only variant tensor(s) left out, as PEFT's merge_and_unload leaves "
            f"them out, e.g. {rep['ignored'][0]['adapter_key']} (all under 'ignored' in the report)")
    if stale_own:
        say(f"  {len(stale_own)} file(s) an earlier Periscope merge left in {out} (another shard layout) will be "
            f"deleted: {', '.join(stale_own[:4])}" + (" ..." if len(stale_own) > 4 else ""))
    say(f"  disk: writes {_human(to_write + aux_bytes)} to {out} (whole output {_human(out_total + aux_bytes)}; "
        f"free there now: {_human(free)})" + (f"; {len(done_before)} shard(s) already written will be checked "
                                               "and skipped" if done_before else ""))
    say(f"  memory: peak about {_human(peak)} (adapter as float32 {_human(ad['bytes_f32'])} + one row block "
        f"{_human(work)} + two copy pieces {_human(2 * COPY_CHUNK)} + Python); tensors stream in row blocks, "
        "never whole")
    if check_disk and need > free:
        rep["errors"].append(f"not enough disk: the merge writes {_human(need)} to {out} but only {_human(free)} "
                             "is free there")
    for w in rep["warnings"]:
        say(f"  warning: {w}")
    for e in rep["errors"]:
        say(f"  error: {e}")
    rep["ok"] = not rep["errors"]
    if dry_run:
        say("  dry run: nothing written")
        rep["seconds"] = round(time.time() - t0, 3)
        return _finish_report(rep, None, report_path)
    if rep["errors"]:
        _finish_report(rep, None, report_path)
        raise MergeError(rep["errors"][0] if len(rep["errors"]) == 1 else
                         f"{len(rep['errors'])} problems; first: {rep['errors'][0]}", rep)

    # 4. write
    out.mkdir(parents=True, exist_ok=True)
    for name in partials:
        (out / name).unlink(missing_ok=True)
        rep["notes"].append({"file": name, "reason": "an unfinished shard from an interrupted merge: deleted"})
    for name in stale_own:
        (out / name).unlink(missing_ok=True)
        rep["notes"].append({"file": name, "reason": "left in this folder by an earlier Periscope merge with another "
                                                     "shard layout: deleted, so loaders that read every "
                                                     "*.safetensors here can't pick up its old tensors"})
    state = {"format": STATE_FORMAT,
             "shards": {k: v for k, v in recorded.items() if k in planned},
             "files": sorted(f for f in own_files if f not in stale_own)}
    _write_json_atomic(state_path, state)
    stats_all = []
    for sp in shard_plans:
        f = out / sp["name"]
        rec = done_before.get(sp["name"])
        if rec is not None:
            say(f"  {sp['name']}: written before; checking its sha256")
            if _sha256_file(f) == rec.get("sha256"):
                rep["shards_skipped"].append(sp["name"])
                stats_all.extend(rec.get("stats") or [])
                say(f"  {sp['name']}: matches, skipped")
                continue
            say(f"  {sp['name']}: changed since; writing it again")
        ts = time.time()
        digest, stats = _write_shard(sp, bl["shards"], out, chunk_elems)
        state["shards"][sp["name"]] = {"plan": sp["plan_sha"], "sha256": digest, "bytes": sp["out_bytes"],
                                       "stats": stats}
        _write_json_atomic(state_path, state)
        rep["shards_written"].append(sp["name"])
        stats_all.extend(stats)
        say(f"  {sp['name']}: {_human(sp['out_bytes'])}, {sp['merged']} merged, {time.time() - ts:.1f}s")

    # 5. small files, config, index
    fp8_modules = sorted(fp8_converted)
    for p in aux:
        shutil.copy2(p, out / p.name)
        rep["copied_files"].append(p.name)
    if fp8_modules and (out / "config.json").exists():
        c = json.loads((out / "config.json").read_text())
        q = c.get("quantization_config")
        if q is None and isinstance(c.get("text_config"), dict):
            q = c["text_config"].get("quantization_config")
        if isinstance(q, dict):
            keep = list(q.get("modules_to_not_convert") or [])
            q["modules_to_not_convert"] = keep + [m for m in fp8_modules if m not in keep]
            (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
            rep["notes"].append({"file": "config.json", "reason": f"quantization_config.modules_to_not_convert "
                                 f"now lists the {len(fp8_modules)} FP8 module(s) the merge wrote as float weights "
                                 "(merged or replaced by modules_to_save), which are no longer FP8"})
    if bl["layout"] == "index":
        wm = {}
        for sp in shard_plans:
            for e in sp["entries"]:
                wm[e["name"]] = sp["name"]
        idx = dict(bl["index"])
        meta = dict(idx.get("metadata") or {})
        meta["total_size"] = sum(e["nbytes"] for sp in shard_plans for e in sp["entries"])
        idx["metadata"] = meta
        idx["weight_map"] = dict(sorted(wm.items()))
        _write_json_atomic(out / INDEX_NAME, idx)
        state["files"] = sorted(set(state["files"]) | {INDEX_NAME})
        _write_json_atomic(state_path, state)

    by_key = {s["key"]: s for s in stats_all}
    for key in sorted(plan_merge):
        it = plan_merge[key]
        s = dict(by_key.get(key) or {"key": key})
        s.update({"module": it["lora"].module, "shard": it["tensor"].shard, "shape": it["tensor"].shape,
                  "base_dtype": it["tensor"].dtype, "out_dtype": it["out_dtype"], "r": it["lora"].r,
                  "scale": it["lora"].scale})
        rep["merged"].append(s)
    for key in sorted(plan_replace):
        it = plan_replace[key]
        rep["replaced"].append({"key": key, "from": it["src"], "out_dtype": it["out_dtype"]})
    for key in sorted(plan_bias):
        rep["biases"].append({"key": key, "module": plan_bias[key]["lora"].module,
                              "out_dtype": plan_bias[key]["out_dtype"]})
    rr = [m["rounding_rel"] for m in rep["merged"] if m.get("rounding_rel") is not None]
    if rr and float(np.median(rr)) > 0.5:
        rep["warnings"].append(f"rounding to the output dtype is {float(np.median(rr)):.2f}x the size of the delta "
                               "(median over merged tensors): a good part of the adapter rounded away; merge with "
                               "dtype='fp32' (only the merged tensors grow)")
        say(f"  warning: {rep['warnings'][-1]}")
    dr = [m["delta_rel"] for m in rep["merged"] if m.get("delta_rel") is not None]
    rep["summary"] = {"merged": len(rep["merged"]),
                      "delta_rel_median": float(np.median(dr)) if dr else None,
                      "retained_min": min((m["retained"] for m in rep["merged"] if m.get("retained") is not None),
                                          default=None),
                      "shards_written": len(rep["shards_written"]), "shards_skipped": len(rep["shards_skipped"])}
    rep["seconds"] = round(time.time() - t0, 3)
    say(f"  done in {rep['seconds']:.1f}s: {len(rep['shards_written'])} shard(s) written, "
        f"{len(rep['shards_skipped'])} skipped; report in {out / REPORT_NAME}")
    return _finish_report(rep, out / REPORT_NAME, report_path)


def _sig_detail(e: dict) -> list:
    """The part of a shard entry's resume signature that says where its new bytes come from."""
    it = e["item"]
    if e["action"] in ("merge", "bias"):
        lo = it["lora"]
        d = [lo.module, lo.kind, bool(lo.transposed), lo.scale]
        if e["action"] == "merge":
            d += [it.get("scale_kind"), list(it["block"]) if it.get("block") else None,
                  it["scale_t"].name if it.get("scale_t") is not None else None]
        return d
    if e["action"] == "replace":
        return [it["src"]]
    return []


def _finish_report(rep: dict, path: Path | None, extra: Path | None) -> dict:
    for p in (path, extra):
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(p, rep)
    return rep


def _write_shard(sp: dict, shards: dict, out: Path, chunk_elems: int) -> tuple[str, list[dict]]:
    """Write one output shard (to .partial, then renamed); return its sha256 and per-tensor merge stats."""
    final = out / sp["name"]
    partial = out / (sp["name"] + ".partial")
    h = hashlib.sha256()
    stats = []
    handles = {}

    def fh(shard_name):
        if shard_name not in handles:
            handles[shard_name] = open(shards[shard_name]["path"], "rb")
        return handles[shard_name]

    def read(t: _BaseTensor, b0: int, b1: int) -> bytes:
        f = fh(t.shard)
        f.seek(t.start + b0)
        b = f.read(b1 - b0)
        if len(b) != b1 - b0:
            raise MergeError(f"{t.shard}: short read in {t.name}")
        return b

    try:
        with open(partial, "wb") as fo, ThreadPoolExecutor(1) as pool:
            # one writer thread writes and hashes the previous piece while the next one is read or merged (file
            # writes and sha256 release the GIL); at most two pieces are alive at a time
            pending = []

            def write(b):
                fo.write(b)
                h.update(b)

            def put(b):
                if pending:
                    pending.pop().result()
                pending.append(pool.submit(write, b))

            put(sp["header"])
            for e in sp["entries"]:
                t = e["src"]
                if e["action"] == "copy":
                    for b0 in range(0, t.nbytes, COPY_CHUNK):
                        put(read(t, b0, min(t.nbytes, b0 + COPY_CHUNK)))
                elif e["action"] == "replace":
                    put(encode(e["item"]["array"].reshape(-1), e["dtype"]))
                elif e["action"] == "bias":
                    lo = e["item"]["lora"]
                    b = decode(read(t, 0, t.nbytes), t.dtype)
                    put(encode(b + lo.bias * np.float32(lo.scale), e["dtype"]))
                else:
                    stats.append(_merge_tensor(e, read, put, chunk_elems))
            if pending:
                pending.pop().result()
            fo.flush()
            os.fsync(fo.fileno())
            _drop_cache(fo)
    finally:
        for f in handles.values():
            _drop_cache(f)
            f.close()
    os.replace(partial, final)
    return h.hexdigest(), stats


def _merge_tensor(e: dict, read, put, chunk_elems: int) -> dict:
    it = e["item"]
    t, lo, od = it["tensor"], it["lora"], e["dtype"]
    rows, cols = t.shape
    isz = _ITEMSIZE[t.dtype]
    rows_per = max(1, chunk_elems // max(1, cols))
    scale = None
    if it["scale_t"] is not None:
        s_t = it["scale_t"]
        scale = decode(read(s_t, 0, s_t.nbytes), s_t.dtype).reshape(s_t.shape)
        if it["scale_kind"] == "block":
            # the configured block size; the last block of a dimension may be partial (see _plan in merge())
            br, bc = it["block"]
            rows_per = max(br, rows_per // br * br)
            col_idx = np.arange(cols) // bc
    w2 = d2 = dot = res2 = 0.0
    dmax = 0.0
    for r0 in range(0, rows, rows_per):
        r1 = min(rows, r0 + rows_per)
        w = decode(read(t, r0 * cols * isz, r1 * cols * isz), t.dtype).reshape(r1 - r0, cols)
        if scale is not None:
            if it["scale_kind"] == "tensor":
                w = w * np.float32(scale.reshape(-1)[0])
            else:
                w = w * scale[np.arange(r0, r1) // br][:, col_idx]
        d = lo.rows(r0, r1)
        m = w + d
        if not np.isfinite(m).all() and (~np.isfinite(m) & np.isfinite(w)).any():
            raise MergeError(f"merging {lo.module} into {t.name} gives NaN/inf: the adapter looks broken")
        raw = encode(m, od)
        put(raw)
        # what was written, as float32 (F32 is written exactly, so m itself)
        back = m if od == "F32" else decode(raw, od).reshape(r1 - r0, cols)
        wf, df, bf = w.ravel(), d.ravel(), back.ravel()
        w2 += float(np.dot(wf, wf))
        d2 += float(np.dot(df, df))
        bf -= wf                        # now: written - base
        dot += float(np.dot(bf, df))
        bf -= df                        # now: rounding error
        res2 += float(np.dot(bf, bf))
        dmax = max(dmax, float(df.max(initial=0.0)), -float(df.min(initial=0.0)))
        del w, d, m, back, wf, df, bf
    return {"key": t.name,
            "delta_rel": math.sqrt(d2 / w2) if w2 > 0 else None,
            "delta_max": dmax,
            "retained": dot / d2 if d2 > 0 else None,
            "rounding_rel": math.sqrt(res2 / d2) if d2 > 0 else None}


# --- EXL3: the exllamav3 convert.py command -----------------------------------------------------------------------------

def _valid_side_bits(name: str, v, codebook: str) -> float | int:
    v = float(v)
    if v == 16 or (v.is_integer() and 1 <= v <= 8):
        return int(v)
    if codebook == "mul1" and v in EXL3_HALF_RATES:
        return v
    raise ValueError(f"{name} must be an integer 1-8, 16, or one of {EXL3_HALF_RATES} with the mul1 codebook "
                     f"(exllamav3 convert_model.py); got {v}")


def _fmt_bits(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def exl3_command(merged_dir, out_dir, bits: float = 2.5, head_bits: float = 6, work_dir=None,
                 codebook: str = "mul1", extra=(), *, hq: int = 0, recipe=None, mtp_bits=None, vision_bits=None,
                 devices=None, resume: bool = False, python: str = "python",
                 exllamav3_dir=None) -> list[str]:
    """The exllamav3 convert.py command (argv list) that quantizes the merged bf16 model to EXL3 for the Spark repo.

    Every flag was checked against exllamav3's doc/convert.md and the argparse in convert_model.py at
    EXLLAMAV3_COMMIT (see exl3_explained() for the per-flag notes and what is still to check on the Spark):
    -i merged_dir, -o out_dir, -w work_dir (default: <out_dir>-work; it needs room for a full copy of the output and
    holds the checkpoints), -b bits (skipped with a recipe that names target_bpw), -hb head_bits, -cb codebook,
    optional -hq [N], -rcp recipe.yaml, -mb, -vb, -d devices. resume=True gives the resume form, `-w work_dir -r`.
    head_bits=None leaves -hb out; with a recipe the recipe's head_bits then applies (convert_model.py prepare(): a
    -hb on the command line overrides it). For a recipe from recipe_from_reference() use exl3_command_for_recipe(),
    which also passes the reference's MTP and vision widths (a recipe can't carry those).
    `extra` is appended as is; a flag this function already sets is refused there (pass it as a parameter)."""
    if codebook not in EXL3_CODEBOOKS:
        raise ValueError(f"codebook must be one of {EXL3_CODEBOOKS}; got {codebook!r}")
    out_dir = str(Path(out_dir).expanduser())
    work = str(Path(work_dir).expanduser()) if work_dir else out_dir.rstrip("/") + "-work"
    script = str(Path(exllamav3_dir).expanduser() / "convert.py") if exllamav3_dir else "convert.py"
    if resume:
        return [python, script, "-w", work, "-r"]
    if bits is not None and not (1 <= float(bits) <= 8):
        raise ValueError(f"bits must be between 1 and 8 (exllamav3 convert_model.py); got {bits}")
    hb = None if head_bits is None else _valid_side_bits("head_bits", head_bits, codebook)
    cmd = [python, script, "-i", str(Path(merged_dir).expanduser()), "-o", out_dir, "-w", work]
    recipe_has_target = False
    if recipe:
        rp = Path(recipe).expanduser()
        recipe_has_target = rp.exists() and bool(re.search(r"^(target_bpw|achieved_bpw):", rp.read_text(), re.M))
    if bits is not None and not recipe_has_target:
        cmd += ["-b", _fmt_bits(bits)]
    elif bits is None and not recipe:
        raise ValueError("pass bits, or a recipe (exllamav3 needs --bits or --recipe)")
    if hb is not None:
        cmd += ["-hb", _fmt_bits(hb)]
    cmd += ["-cb", codebook]
    if hq:
        cmd += ["-hq"] if int(hq) == 1 else ["-hq", str(int(hq))]
    if recipe:
        cmd += ["-rcp", str(Path(recipe).expanduser())]
    if mtp_bits is not None:
        cmd += ["-mb", _fmt_bits(_valid_side_bits("mtp_bits", mtp_bits, codebook))]
    if vision_bits is not None:
        vb = float(vision_bits)
        if not (vb == 16 or (vb.is_integer() and 1 <= vb <= 8)):
            raise ValueError(f"vision_bits must be an integer 1-8 or 16 (exllamav3 convert_model.py); got {vision_bits}")
        cmd += ["-vb", str(int(vb))]
    if devices:
        cmd += ["-d", ",".join(str(d) for d in devices) if not isinstance(devices, str) else devices]
    taken = {"-i", "--in_dir", "-o", "--out_dir", "-w", "--work_dir", "-b", "--bits", "-hb", "--head_bits", "-cb",
             "--codebook", "-hq", "--hq", "-rcp", "--recipe", "-mb", "--mtp_bits", "-vb", "--vision_bits", "-d",
             "--devices", "-r", "--resume"}
    extra = [str(x) for x in extra]
    clash = [x for x in extra if x.split("=", 1)[0] in taken]
    if clash:
        raise ValueError(f"extra repeats flags exl3_command sets: {clash}; pass them as parameters")
    return cmd + extra


def exl3_explained(merged_dir, out_dir, bits: float = 2.5, head_bits: float = 6, work_dir=None,
                   codebook: str = "mul1", extra=(), **kw) -> dict:
    """exl3_command plus the reasons: {"command", "shell", "resume_command", "resume_shell", "explanation",
    "source", "verified", "check_on_spark"}."""
    cmd = exl3_command(merged_dir, out_dir, bits, head_bits, work_dir, codebook, extra, **kw)
    kw_resume = {k: v for k, v in kw.items() if k in ("python", "exllamav3_dir")}
    rcmd = exl3_command(merged_dir, out_dir, bits, head_bits, work_dir, codebook, (), resume=True, **kw_resume)
    work = cmd[cmd.index("-w") + 1]
    lines = [
        f"exllamav3 convert.py, flags checked against {EXLLAMAV3_DOC_URL} and {EXLLAMAV3_README_URL}, and against "
        f"the argparse in {EXLLAMAV3_ARGPARSE} at commit {EXLLAMAV3_COMMIT[:12]} (2026-12-20).",
        "Run it from an exllamav3 checkout (python convert.py ...), or pass exllamav3_dir.",
        f"-i {cmd[cmd.index('-i') + 1]}: the merged model in unquantized HF format; the doc wants config.json, "
        "tokenizer.json and .safetensors files there (merge() copies the tokenizer files over).",
        f"-o {cmd[cmd.index('-o') + 1]}: the EXL3 output; created if missing, overwritten if it exists (doc).",
        f"-w {work}: temporary storage and checkpoints; needs free space for a whole copy of the output (doc). "
        "Ctrl-C is safe; resume with the resume command below (all other settings come back from the job).",
    ]
    if "-b" in cmd:
        lines.append(f"-b {cmd[cmd.index('-b') + 1]}: target average bits per weight (doc). With the mul1 codebook "
                     f"the half rates {EXL3_HALF_RATES} are valid per-tensor rates (allocation.py HALF_RATES).")
    lines += [
        (f"-hb {cmd[cmd.index('-hb') + 1]}: lm_head bits. The doc says an integer 1-8 (default 6); the argparse also "
         "takes 16 (unquantized) and 1.5/2.5/3.5 with mul1. On the command line it overrides a recipe's head_bits."
         if "-hb" in cmd else
         "-hb not passed: convert.py uses the recipe's head_bits, or its default 6 (convert_model.py prepare())."),
        f"-cb {codebook}: the trellis codebook. mul1 is exllamav3's default and the codebook of the checkpoint the "
        "Spark repo serves by default (Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw: mul1 2.5bpw routed experts); passed "
        "explicitly so the job records it. The repo's engine detects mcg vs mul1 at start-up (its README) and its "
        "admit() check accepts only those two (patch 0055).",
    ]
    if "-hq" in cmd:
        lines.append("-hq: raises select layers above the base rate; for GLM-5.3-Flash exllamav3 promotes attention "
                     "by 2 bits, shared experts by 2 and dense MLPs by 1 (select_hq_bits in "
                     "architecture/glm5_next.py). Costs ~0.05-0.1 bpw on a MoE (doc).")
    if "-rcp" in cmd:
        lines.append("-rcp: a per-tensor recipe (wildcards allowed, later entries win) used instead of the budgeted "
                     "allocation; convert.py checks that it covers every quantized tensor before calibration starts "
                     "(doc + allocation.py). recipe_from_reference() writes one that copies the served checkpoint's "
                     "layout, which is what TensorFold's kernels are tuned for.")
    if "-mb" in cmd:
        lines.append(f"-mb {cmd[cmd.index('-mb') + 1]}: MTP layer bits (convert.py default 4; a recipe can't set it).")
    if "-vb" in cmd:
        lines.append(f"-vb {cmd[cmd.index('-vb') + 1]}: vision tower bits (convert.py default: the architecture's; a "
                     "recipe can't set it).")
    lines += [
        "--no_swap is not passed: convert.py turns swapping to system memory off by itself when every device is an "
        "integrated GPU, and exllamav3's util/memory.py names the GB10 as one (it also reads free memory as "
        "MemAvailable there). It should print 'Swapping to system memory disabled (integrated GPU)'.",
        "Block-FP8 input is fine: exllamav3 dequantizes weight + weight_scale_inv per tensor at load "
        "(modules/linear.py), and a tensor without a scale is read as plain floats, so merge()'s output from Z.AI's "
        "FP8 release (merged tensors in bf16, the rest still FP8) is valid input.",
        f"Resume: {shlex.join(rcmd)}",
    ]
    check = [
        "exllamav3 on the Spark: the README's prebuilt wheels are linux_x86_64; the GB10 is aarch64 with CUDA 13 "
        "(sm_121), so expect a source build (pip install --no-build-isolation . with a CUDA build of torch for "
        "aarch64; README: torch >= 2.6, CUDA >= 12.4). Check it imports and sees the GPU.",
        "Memory and time for a 320B MoE on one GB10: the doc gives neither for a model this size (it quantizes "
        "layer by layer with Hessians computed on the fly). Stop the server first (./stop.sh frees ~100 GiB).",
        "Disk: the work dir and the output each need about the size of the EXL3 result (~95 GiB at 2.5 bpw, going "
        "by the published checkpoint), on top of the merged input.",
        "Layout: whether TensorFold serves the new per-tensor widths at full speed. Its fused mul1 expert kernels "
        "are written for 2.0/2.5 bpw (k2 4/5) and 4 bpw (k2 8, patch 0093); a budgeted -b 2.5 run may give some "
        "experts other widths. A recipe copied from the served checkpoint avoids that.",
        "Then: check_exl3_dir(out), DRY_RUN=1 MODEL_SOURCE=local MODEL_DIR=<out> ./start.sh, and a real start.",
    ]
    return {"command": cmd, "shell": shlex.join(cmd), "resume_command": rcmd, "resume_shell": shlex.join(rcmd),
            "explanation": lines,
            "source": {"doc": EXLLAMAV3_DOC_URL, "readme": EXLLAMAV3_README_URL, "repo": EXLLAMAV3_REPO,
                       "commit": EXLLAMAV3_COMMIT, "argparse": EXLLAMAV3_ARGPARSE},
            "verified": ["flag names, value ranges and defaults: from the doc and convert_model.py argparse/prepare() "
                         f"at {EXLLAMAV3_COMMIT[:12]} (read, not run: exllamav3 needs a CUDA GPU)",
                         "the command's shape and quoting: tests/lora_merge_test.py"],
            "check_on_spark": check}


# --- EXL3: copying the served checkpoint's layout into a recipe ------------------------------------------------------------

def _num_layers(cfg: dict) -> int | None:
    tc = cfg.get("text_config") or {}
    n = tc.get("num_hidden_layers", cfg.get("num_hidden_layers"))
    return int(n) if isinstance(n, int) else None


def reference_layout(reference_dir) -> dict:
    """Bits per weight of every EXL3 linear in an existing EXL3 checkpoint (the one the Spark serves now).

    Read from quantization_config.json's tensor_storage when present (exllamav3 writes it), else from the
    safetensors headers: each EXL3 linear stores `<key>.trellis` whose last dimension is 16 x bpw, and a
    `<key>.mul1` or `<key>.mcg` tensor naming its codebook (exllamav3 conversion/quant_config.py)."""
    ref = Path(reference_dir).expanduser()
    layout, codebooks, unquantized = {}, Counter(), []
    qc = ref / "quantization_config.json"
    source = None
    if qc.exists():
        q = json.loads(qc.read_text())
        ts = q.get("tensor_storage") or {}
        for key, info in ts.items():
            if info.get("quant_format") == "exl3" and info.get("bits_per_weight") is not None:
                layout[key] = float(info["bits_per_weight"])
                codebooks["mul1" if info.get("mul1_multiplier") else "mcg" if info.get("mcg_multiplier") else "?"] += 1
            elif re.search(r"(proj|_b|wk|wq_b|lm_head)$", key):
                unquantized.append(key)
        if layout:
            source = "quantization_config.json"
    if not layout:
        names = set()
        trellis = {}
        for f in sorted(ref.glob("*.safetensors")):
            hdr, _m, _s, _r = read_safetensors_header(f)
            for k, info in hdr.items():
                names.add(k)
                if k.endswith(".trellis"):
                    trellis[k[: -len(".trellis")]] = info["shape"]
        for key, shape in trellis.items():
            layout[key] = shape[-1] / 16
            codebooks["mul1" if f"{key}.mul1" in names else "mcg" if f"{key}.mcg" in names else "?"] += 1
        source = "safetensors headers" if layout else None
    if not layout:
        raise MergeError(f"{ref}: no EXL3 tensors found (no quantization_config.json tensor_storage and no "
                         "*.trellis tensors)")
    cfg = json.loads((ref / "config.json").read_text()) if (ref / "config.json").exists() else {}
    qcfg = cfg.get("quantization_config") or {}
    cb = qcfg.get("codebook") or (codebooks.most_common(1)[0][0] if codebooks else None)
    return {"layout": layout, "codebook": cb, "codebook_counts": dict(codebooks), "source": source,
            "num_hidden_layers": _num_layers(cfg), "bits": qcfg.get("bits"), "avg_bits": qcfg.get("avg_bits"),
            "unquantized": sorted(unquantized)}


def _recipe_lookup(entries: list[tuple[str, float]]):
    """exllamav3 allocation.py's lookup: the last entry matching a key wins (exact keys and fnmatch patterns)."""
    exact, patterns = {}, []
    for i, (k, v) in enumerate(entries):
        if any(c in k for c in "*?["):
            patterns.append((i, re.compile(fnmatch.translate(k)), v))
        else:
            exact[k] = (i, v)

    def lookup(key):
        best = exact.get(key)
        for i, rx, v in reversed(patterns):
            if best is not None and i < best[0]:
                break
            if rx.match(key):
                return v
        return None if best is None else best[1]
    return lookup


def _mode(values) -> float:
    c = Counter(values)
    return max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _compress_layout(layout: dict[str, float]) -> list[tuple[str, float]]:
    """A short recipe that gives every key its bits: wildcard defaults, then per-layer overrides, then exact keys."""
    gen_all = lambda k: re.sub(r"(?<=\.)\d+(?=\.|$)", "*", k)
    gen_exp = lambda k: re.sub(r"(?<=\.experts\.)\d+(?=\.)", "*", k)
    groups = defaultdict(list)
    for k in layout:
        groups[gen_all(k)].append(k)
    first, second, third = [], [], []
    for g in sorted(groups):
        keys = groups[g]
        m2 = _mode(layout[k] for k in keys)
        first.append((g, m2))
        sub = defaultdict(list)
        for k in keys:
            sub[gen_exp(k)].append(k)
        for g1 in sorted(sub):
            m1 = _mode(layout[k] for k in sub[g1])
            if m1 != m2:
                second.append((g1, m1))
            third += [(k, layout[k]) for k in sorted(sub[g1]) if layout[k] != m1]
    entries = first + second + third
    look = _recipe_lookup(entries)
    fixes = [(k, v) for k, v in sorted(layout.items()) if look(k) != v]
    return entries + fixes


def recipe_from_reference(reference_dir, out_path=None, target_bpw=None) -> dict:
    """An exllamav3 recipe (-rcp) that reproduces the per-tensor bit widths of an existing EXL3 checkpoint, plus the
    -hb / -mb / -vb values its lm_head, MTP and vision parts used. Use it on the checkpoint the Spark serves today
    (by default ~/.cache/glm53-single-spark/model) so the merged model comes out in the same layout.

    Returns {"tensors": [(pattern, bits)...], "head_bits", "mtp_bits", "vision_bits", "codebook", "target_bpw",
    "budgeted", "source", "verified", "yaml", "path"}; writes the YAML to out_path when given."""
    ref = reference_layout(reference_dir)
    n_layers = ref["num_hidden_layers"]
    head, mtp, vision, budget = {}, {}, {}, {}
    for k, b in ref["layout"].items():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", k)
        if k == "lm_head" or k.endswith(".lm_head"):
            head[k] = b
        elif "visual" in k.split(".") or ".vision" in f".{k}" or k.startswith("vision"):
            vision[k] = b
        elif n_layers is not None and m and int(m.group(1)) >= n_layers and "visual" not in k:
            mtp[k] = b
        else:
            budget[k] = b
    if not budget:
        raise MergeError(f"{reference_dir}: no budgeted EXL3 tensors left after taking out lm_head, MTP and vision")
    entries = _compress_layout(budget)
    look = _recipe_lookup(entries)
    ok = all(look(k) == v for k, v in budget.items())

    def one(d, name):
        vals = sorted(set(d.values()))
        if not vals:
            return None
        if len(vals) > 1:
            return _mode(d.values())
        return vals[0]
    tb = target_bpw if target_bpw is not None else (ref["bits"] if ref["bits"] is not None else ref["avg_bits"])
    res = {"tensors": entries, "head_bits": one(head, "head"), "mtp_bits": one(mtp, "mtp"),
           "vision_bits": one(vision, "vision"), "codebook": ref["codebook"], "target_bpw": tb,
           "budgeted": len(budget), "head": len(head), "mtp": len(mtp), "vision": len(vision),
           "mixed": {n: sorted(set(d.values())) for n, d in (("head", head), ("mtp", mtp), ("vision", vision))
                     if len(set(d.values())) > 1},
           "source": ref["source"], "unquantized_in_reference": ref["unquantized"], "verified": ok,
           "reference_dir": str(reference_dir), "notes": []}
    flags = {"head": "-hb", "mtp": "-mb", "vision": "-vb"}
    for part, widths in res["mixed"].items():
        res["notes"].append(f"the reference's {part} tensors use several widths {widths}; exllamav3 gives that part one "
                            f"width ({flags[part]}, plus -hq promotion), so the most common one is suggested")
    if ref["unquantized"]:
        res["notes"].append(f"{len(ref['unquantized'])} linear-looking tensor(s) are stored unquantized in the "
                            "reference and are not in the recipe; convert.py refuses a recipe that misses a "
                            "budgeted tensor before calibration starts, so a gap shows up at once")
    if not ok:
        res["notes"].append("the compressed recipe does not reproduce every width; this should not happen")
    lines = [f"# exllamav3 recipe written by Periscope (lora_merge.recipe_from_reference) from {reference_dir}",
             f"# source: {ref['source']}; {len(budget)} budgeted tensors in {len(entries)} entries (later entries win)"]
    if tb is not None:
        lines.append(f"target_bpw: {_fmt_bits(tb)}")
    if res["head_bits"] is not None:
        lines.append(f"head_bits: {_fmt_bits(res['head_bits'])}")
    lines.append("tensors:")
    lines += [f"  {json.dumps(k)}: {_fmt_bits(v)}" for k, v in entries]
    res["yaml"] = "\n".join(lines) + "\n"
    if out_path:
        p = Path(out_path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(res["yaml"])
        res["path"] = str(p)
    return res


def exl3_command_for_recipe(res: dict, merged_dir, out_dir, work_dir=None, *, recipe=None, bits=None,
                            **kw) -> dict:
    """The convert.py command that goes with a recipe_from_reference() result, so the output really has the
    reference's layout: -rcp the recipe, plus the reference's lm_head, MTP and vision widths as -hb / -mb / -vb.
    Why all three on the command line: convert_model.py reads only `tensors`, target_bpw/achieved_bpw and head_bits
    from a recipe (so MTP and vision widths can't travel in it), and a -hb on the command line overrides the
    recipe's head_bits. A part the reference doesn't have is left to exllamav3's default (MTP 4, vision: the
    architecture's default), and `notes` says so. Other keywords go to exl3_command (python, exllamav3_dir, hq...).

    Returns {"command", "shell", "head_bits", "mtp_bits", "vision_bits", "codebook", "notes"}."""
    path = recipe or res.get("path")
    if not path:
        raise ValueError("the recipe has no file yet: call recipe_from_reference(..., out_path) or pass recipe=")
    notes = []
    cb = res.get("codebook")
    if cb not in EXL3_CODEBOOKS:
        notes.append(f"the reference's codebook is {cb!r}; using mul1 (what the Spark repo's engine expects)")
        cb = "mul1"
    if bits is None and res.get("target_bpw") is None:
        bits = 2.5
        notes.append("the reference names no target bpw; -b 2.5 is passed (with a recipe convert.py uses it for "
                     "reporting only)")
    vb = res.get("vision_bits")
    if vb is not None and not (float(vb) == 16 or (float(vb).is_integer() and 1 <= float(vb) <= 8)):
        notes.append(f"the reference's vision width {vb} isn't one convert.py accepts for -vb (integers 1-8 or 16); "
                     "left to exllamav3's default")
        vb = None
    for part, v, default in (("lm_head", res.get("head_bits"), "6"), ("MTP", res.get("mtp_bits"), "4"),
                             ("vision", vb, "the architecture's default")):
        if v is None:
            notes.append(f"the reference has no quantized {part} tensors; convert.py's default applies ({default})")
    cmd = exl3_command(merged_dir, out_dir, bits, res.get("head_bits"), work_dir, cb, recipe=path,
                       mtp_bits=res.get("mtp_bits"), vision_bits=vb, **kw)
    return {"command": cmd, "shell": shlex.join(cmd), "head_bits": res.get("head_bits"),
            "mtp_bits": res.get("mtp_bits"), "vision_bits": vb, "codebook": cb, "notes": notes}


# --- checking the result for the Spark repo, and the plan ------------------------------------------------------------------

def check_exl3_dir(path) -> dict:
    """Would the Spark repo's start.sh accept this folder as MODEL_DIR? The checks its scripts/prepare.sh
    inspect_model() makes (model_type glm5_next, *.safetensors, tokenizer.json) and its engine's admit() (patch
    0055: quant_method exl3, bits / avg_bits within 1-8, codebook mcg or mul1). Offline; reads only config.json and
    file names. {"ok", "problems", "facts"}."""
    d = Path(path).expanduser()
    problems, facts = [], {}
    cj = d / "config.json"
    if not cj.exists():
        return {"ok": False, "problems": [f"no config.json in {d}"], "facts": facts}
    c = json.loads(cj.read_text())
    facts["model_type"] = c.get("model_type")
    if c.get("model_type") != GLM_MODEL_TYPE:
        problems.append(f"model_type {c.get('model_type')!r}: the Spark repo serves GLM-5.3-Flash ({GLM_MODEL_TYPE})")
    shards = sorted(p.name for p in d.glob("*.safetensors"))
    facts["safetensors"] = len(shards)
    if not shards:
        problems.append("no *.safetensors files")
    if not (d / "tokenizer.json").exists():
        problems.append("no tokenizer.json")
    q = c.get("quantization_config") or (c.get("text_config") or {}).get("quantization_config") or {}
    facts["quant_method"] = q.get("quant_method")
    facts["codebook"] = q.get("codebook")
    facts["bits"], facts["avg_bits"] = q.get("bits"), q.get("avg_bits")
    if q.get("quant_method") != "exl3":
        problems.append(f"quant_method {q.get('quant_method')!r}: start.sh warns and serves it as stored; the "
                        "recipe is written for EXL3")
    else:
        for k in ("bits", "avg_bits"):
            v = q.get(k)
            if v is not None and not (isinstance(v, (int, float)) and 1 <= v <= 8):
                problems.append(f"quantization_config.{k} = {v!r}: the engine admits 1 to 8")
        if q.get("codebook") not in ("mcg", "mul1"):
            problems.append(f"codebook {q.get('codebook')!r}: the engine reads 'mcg' or 'mul1'")
    facts["vision"] = bool(c.get("vision_config"))
    return {"ok": not problems, "problems": problems, "facts": facts}


def _repo_defaults(repo: Path) -> dict:
    info = {"dir": str(repo), "found": repo.is_dir()}
    if not repo.is_dir():
        return info
    info["start_sh"] = (repo / "start.sh").exists()
    cfg = repo / "scripts" / "config.sh"
    if cfg.exists():
        text = cfg.read_text(errors="replace")
        for name in ("PORT", "SERVED_NAME", "DATA_DIR", "MODEL_SOURCE", "QUANT", "MIN_AVAIL_GIB"):
            m = re.search(rf'^{name}="\$\{{{name}:-(.*?)\}}"', text, re.M)
            if m:
                info[name.lower()] = m.group(1)
        info["local_supported"] = "MODEL_SOURCE" in text and "local" in text
    readme = repo / "README.md"
    if readme.exists():
        info["readme_mentions_local"] = "MODEL_SOURCE=local" in readme.read_text(errors="replace")
    return info


def _shell_path(path: str) -> str:
    """A path for a shell command: quoted, but a leading ~/ stays outside the quotes so the shell still expands it."""
    if path == "~":
        return "~"
    if path.startswith("~/"):
        rest = path[2:]
        return "~/" + (shlex.quote(rest) if rest else "")
    return shlex.quote(path)


def spark_plan(merged_dir, glm_repo_dir=None, *, base_dir=None, adapter_dir=None, out_dir=None, work_dir=None,
               reference_dir=None, bits: float = 2.5, head_bits: float = 6) -> dict:
    """Plain-English steps from a cloud-trained GLM-5.3-Flash adapter to serving it on one Spark with the
    gnubyte/glm-5.3-flash-1210-dgx-spark repo. Each step says where it runs, the commands, and how sure we are
    ('verified here on a tiny model', 'from official docs (link)', 'to check on the Spark').

    adapter_dir is where training left the adapter. If that folder exists on this machine it is used where it is;
    otherwise it is taken as a path on the cloud machine, step 1 copies it to ~/adapters/<its name> on the Spark and
    step 3 merges from there. Step 2 scores the stock model while the Spark still serves it and saves that report:
    one Spark holds one GLM at a time, so the last step compares the merged model with the saved report. base_dir is the base checkpoint on the Spark (default ~/models/GLM-5.3-Flash). Every
    command is valid shell: paths are quoted, and the remaining placeholders (you@cloud-host, PACKS, RECIPE_DIR)
    are single words to replace.

    Returns {"steps": [...], "text": "...", "repo": {...}, "exl3": exl3_explained(...), "out_dir", "work_dir",
    "adapter_on_spark", "recipe", "quantize_script"}."""
    q = shlex.quote
    merged = str(Path(merged_dir).expanduser())
    out = str(Path(out_dir).expanduser()) if out_dir else merged.rstrip("/") + f"-exl3-{_fmt_bits(bits)}bpw"
    work = str(Path(work_dir).expanduser()) if work_dir else out + "-work"
    repo = _repo_defaults(Path(glm_repo_dir).expanduser()) if glm_repo_dir else {"dir": None, "found": False}
    repo_sh = q(repo["dir"]) if repo.get("found") else "~/glm-5.3-flash-1210-dgx-spark"
    data_dir = repo.get("data_dir", "${XDG_CACHE_HOME:-$HOME/.cache}/glm53-single-spark")
    ref_sh = q(str(Path(reference_dir).expanduser())) if reference_dir else f'"{data_dir}/model"'
    port = repo.get("port", "8888")
    served = repo.get("served_name", "GLM-5.3-Flash")
    recipe_path = work + "-recipe.yaml"
    script_path = work + "-quantize.sh"
    ex = exl3_explained(merged, out, bits, head_bits, work)
    base_sh = q(str(Path(base_dir).expanduser())) if base_dir else "~/models/GLM-5.3-Flash"

    # the adapter: where it is now, and where it is on the Spark
    if adapter_dir and Path(adapter_dir).expanduser().exists():
        adapter_on_spark = str(Path(adapter_dir).expanduser())
        adapter_sh = q(adapter_on_spark)
        fetch = [f"ls {adapter_sh}/adapter_config.json {adapter_sh}/adapter_model.safetensors   # already here"]
    else:
        remote = str(adapter_dir).rstrip("/") if adapter_dir else "/path/on/cloud/ADAPTER"
        name = Path(remote).name or "adapter"
        adapter_on_spark = f"~/adapters/{name}"
        adapter_sh = _shell_path(adapter_on_spark)
        fetch = ["mkdir -p ~/adapters",
                 f"rsync -a --protect-args you@cloud-host:{q(remote)} ~/adapters/   # lands in {adapter_on_spark}"]
    steps = [
        {"title": "Bring the adapter to the Spark, and check the base is there",
         "where": "Spark (NVMe)",
         "commands": fetch + [
             f"ls {base_sh}/config.json {base_sh}/model.safetensors.index.json && du -sh {base_sh}",
             f"# base not on the Spark yet? hf download zai-org/GLM-5.3-Flash --local-dir {base_sh}",
             "df -h ~"],
         "why": "The adapter is small (tens to hundreds of MB); rsync copies the folder (adapter_config.json + "
                "adapter_model.safetensors) and nothing is uploaded anywhere. The base must be the exact checkpoint "
                "it was trained on, already on the Spark's NVMe: Z.AI's block-FP8 release (~306 GiB; the Spark "
                "repo's README credits zai-org/GLM-5.3-Flash as its source) or a bf16 copy (~640 GB). The merge "
                "writes a full copy, so leave room for the base twice, plus ~200 GiB for the EXL3 step.",
         "label": "to check on the Spark (disk: df -h; the Hugging Face repo id and size are from the Spark repo's "
                  "README and the release notes, not checked here)"},
        {"title": "Score the stock model now, while the Spark still serves it",
         "where": "Spark (the server as it runs today)",
         "commands": [f"python -m periscope.packs lora eval --url http://127.0.0.1:{port}/v1 --model {q(served)} "
                      f"--kind tensorfold --packs PACKS --godot --recipe-dir RECIPE_DIR --save-base-report"],
         "why": "One Spark holds one GLM at a time, so the stock model can't be asked again once the merged one "
                "is serving. This saves its answers to the held-out tests in RECIPE_DIR (the adapter's recipe "
                "folder; PACKS a comma-separated list); the last step compares the merged model with this report. "
                "Do it before the merge and the quantization, which both want the server stopped.",
         "label": "the save/compare pair verified here against a tiny llama-server; on the Spark: to check"},
        {"title": "Merge the adapter into the base, shard by shard",
         "where": "Spark CPU (the GPU isn't used)",
         "commands": [f"python -m periscope.packs lora merge --base-hf {base_sh} --adapter {adapter_sh} "
                      f"--out {q(merged)} --dtype bf16 --dry-run   # the disk/memory plan and the module matches",
                      f"python -m periscope.packs lora merge --base-hf {base_sh} --adapter {adapter_sh} "
                      f"--out {q(merged)} --dtype bf16"],
         "why": "Streams every shard: untouched tensors are copied, adapted ones are merged a row block at a time "
                "(a few hundred MB of memory in all), and each finished shard is dropped from the page cache. Stop "
                "the server first if memory is tight: whether its memory guard stays quiet while 300-640 GB stream "
                "past is to check on the Spark. Interrupted runs resume, skipping shards whose sha256 still matches "
                "the same plan. FP8 tensors the adapter touches come out as bf16 (dequantized with their 128x128 "
                "block scales, partial edge blocks included); the rest stay FP8, which exllamav3 reads directly. "
                "Read periscope-merge.json: every remapped module name, and 'retained' near 1.0 (if a lot of the "
                "delta rounded away at bf16, merge again with --dtype fp32).",
         "label": "verified here on a tiny model (merge math and key matching vs PEFT merge_and_unload on tiny "
                  "GLM-5.3-Flash, Qwen4 and Llama models; block-FP8 dequantization, partial edge blocks included, "
                  "vs a torch reference on small tensors); the real 306-640 GB checkpoint and its wall time: to "
                  "check on the Spark"},
        {"title": "Install exllamav3",
         "where": "Spark",
         "commands": [f"git clone {EXLLAMAV3_REPO} ~/exllamav3",
                      "cd ~/exllamav3 && pip install --no-build-isolation .   # needs a CUDA build of torch for "
                      "aarch64 first"],
         "why": f"convert.py does the EXL3 quantization. The README ({EXLLAMAV3_README_URL}) lists prebuilt wheels "
                "for linux_x86_64 only; the Spark is aarch64 + CUDA 13, so build from source (torch >= 2.6, "
                "CUDA >= 12.4 per the README).",
         "label": "from official docs (README); the aarch64/sm_121 build itself: to check on the Spark"},
        {"title": "Copy the served checkpoint's layout into a recipe and a quantize script (recommended)",
         "where": "Spark",
         "commands": [f"python -m periscope.packs.lora_merge recipe-from-reference {ref_sh} --out {q(recipe_path)} "
                      f"--merged {q(merged)} --exl3-out {q(out)} --work {q(work)} --exllamav3 ~/exllamav3 "
                      f"--script {q(script_path)}"],
         "why": "The published 2.5bpw checkpoint has mul1 2.5bpw routed experts and native 5/6-bit attention, "
                "dense and lm_head, and TensorFold's kernels are tuned for exactly that. The recipe, read from its "
                "quantization_config.json (or its .trellis shapes), fixes the width of every budgeted decoder "
                "tensor. lm_head, MTP and vision widths can't be fixed by a recipe (convert.py reads only tensors, "
                "target_bpw and head_bits from it, and a -hb on its command line overrides head_bits), so the "
                "script this writes passes the reference's widths as -hb / -mb / -vb; a part the reference doesn't "
                "quantize keeps convert.py's default (MTP 4, vision: the architecture's), and the command prints "
                "which. Without the recipe, -b 2.5 lets exllamav3 choose widths per tensor.",
         "label": "recipe and command logic verified here on synthetic checkpoints; exllamav3's handling of -rcp "
                  f"/ -hb / -mb / -vb from its source (convert_model.py prepare() at {EXLLAMAV3_COMMIT[:12]}); the "
                  "real checkpoint's layout file: to check on the Spark"},
        {"title": "Quantize the merged model to EXL3",
         "where": "Spark GPU (stop the server first: ./stop.sh; it holds ~100 GiB)",
         "commands": [f"cd {repo_sh} && ./stop.sh",
                      f"bash {q(script_path)}   # with the recipe: the command step 5 wrote",
                      "cd ~/exllamav3 && " + ex["shell"] + "   # or without the recipe",
                      "cd ~/exllamav3 && " + ex["resume_shell"] + "   # after an interruption"],
         "why": f"Per {EXLLAMAV3_DOC_URL}: -i/-o/-w are the input, output and work dirs (the work dir needs room for "
                "a whole copy of the output and holds the checkpoints), -b the average bpw, -hb the lm_head bits, "
                "-cb mul1 the codebook, -rcp the recipe. On the GB10 convert.py stops swapping to system memory by "
                "itself (integrated GPU). Expect it to take hours.",
         "label": f"from official docs ({EXLLAMAV3_DOC_URL}, commit {EXLLAMAV3_COMMIT[:12]}); memory and time "
                  "for 320B on one GB10: to check on the Spark"},
        {"title": "Check the result before starting it",
         "where": "Spark",
         "commands": [f"python -m periscope.packs.lora_merge check-exl3 {q(out)}",
                      f"cd {repo_sh} && DRY_RUN=1 MODEL_SOURCE=local MODEL_DIR={q(out)} ./start.sh"],
         "why": "start.sh wants config.json with model_type glm5_next, tokenizer.json and .safetensors files; its "
                "engine admits EXL3 with bits/avg_bits 1-8 and the mcg or mul1 codebook. DRY_RUN=1 prints the plan "
                "and changes nothing.",
         "label": "checks mirror the repo's scripts/prepare.sh and engine patch 0055 (read, not run)"},
        {"title": "Serve it",
         "where": "Spark",
         "commands": [f"cd {repo_sh} && MODEL_SOURCE=local MODEL_DIR={q(out)} ./start.sh",
                      f"curl -s http://127.0.0.1:{port}/v1/models"],
         "why": f"The repo serves an OpenAI API on :{port}/v1 as model '{served}'. Keep the original checkpoint in "
                f"{data_dir}/model: switching back is a restart without MODEL_SOURCE=local.",
         "label": "from the repo's README and scripts/config.sh; the start itself: to check on the Spark"},
        {"title": "Measure it against the stock model's saved report",
         "where": "Spark",
         "commands": [f"python -m periscope.packs lora eval --url http://127.0.0.1:{port}/v1 --model {q(served)} "
                      f"--kind tensorfold --recipe-dir RECIPE_DIR --against-report latest"],
         "why": "Whether the adapter's effect survives 2.5 bpw quantization is an empirical question: this asks the "
                "merged model the same held-out tests as step 2 (the packs and settings come from the saved report) "
                "and keeps the merge only if it wins. If the verdict says don't keep, restart without "
                "MODEL_SOURCE=local to go back to the stock checkpoint.",
         "label": "to check on the Spark"},
    ]
    text = [f"From a GLM-5.3-Flash adapter to one Spark ({GLM_REPO}):"]
    for i, s in enumerate(steps, 1):
        text.append(f"{i}. {s['title']} [{s['where']}] - {s['why']} ({s['label']})")
        text += [f"     $ {c}" for c in s["commands"]]
    if glm_repo_dir and not repo["found"]:
        text.append(f"Note: {glm_repo_dir} was not found; the repo defaults above are the published ones.")
    return {"steps": steps, "text": "\n".join(text), "repo": repo, "exl3": ex, "out_dir": out, "work_dir": work,
            "adapter_on_spark": adapter_on_spark, "recipe": recipe_path, "quantize_script": script_path}


# --- a small command line (the packs CLI wires `lora merge` / `lora exl3-command` to these) ---------------------------------

def _write_script(path, cmd: list[str], notes: list[str]) -> str:
    """A small bash script that runs one command (written by recipe-from-reference for spark_plan's step 6)."""
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#!/usr/bin/env bash", "# written by periscope.packs.lora_merge recipe-from-reference: quantizes the merged "
             "model with the reference's layout", "set -euo pipefail"]
    lines += [f"# note: {n}" for n in notes]
    lines.append(shlex.join(cmd))
    p.write_text("\n".join(lines) + "\n")
    p.chmod(0o755)
    return str(p)


def main(argv=None) -> int:
    """`python -m periscope.packs.lora_merge merge|exl3-command|recipe-from-reference|check-exl3|spark-plan`.
    Exit codes: 0 fine; 1 a check failed (check-exl3 problems, or a merge --dry-run whose plan has errors); 2 refused
    or failed (MergeError / bad values)."""
    ap = argparse.ArgumentParser(prog="python -m periscope.packs.lora_merge",
                                 description="Merge a LoRA adapter shard by shard; EXL3 helpers for the GLM Spark repo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="merge a PEFT adapter into a HF checkpoint, shard by shard")
    m.add_argument("--base-hf", required=True)
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--dtype", default="bf16", help="bf16 (default), fp16, fp32 or base")
    m.add_argument("--dry-run", action="store_true", help="print the plan, write nothing; exit 1 if it has errors")
    m.add_argument("--allow-unmatched", action="store_true")
    m.add_argument("--key-map", action="append", default=[], help="REGEX=REPLACEMENT, repeatable")
    e = sub.add_parser("exl3-command", help="the exllamav3 convert.py command for the merged model")
    e.add_argument("--merged", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--bits", type=float, default=2.5)
    e.add_argument("--head-bits", type=float, default=6)
    e.add_argument("--mtp-bits", type=float)
    e.add_argument("--vision-bits", type=int)
    e.add_argument("--work")
    e.add_argument("--codebook", default="mul1")
    e.add_argument("--hq", type=int, default=0)
    e.add_argument("--recipe")
    e.add_argument("--json", action="store_true")
    r = sub.add_parser("recipe-from-reference", help="an exllamav3 recipe copying an EXL3 checkpoint's layout")
    r.add_argument("reference")
    r.add_argument("--out", required=True, help="where to write the recipe YAML")
    r.add_argument("--target-bpw", type=float)
    r.add_argument("--merged", help="with --exl3-out: also print the matching convert.py command (-rcp, -hb/-mb/-vb)")
    r.add_argument("--exl3-out")
    r.add_argument("--work")
    r.add_argument("--exllamav3", help="exllamav3 checkout holding convert.py (default: run from inside it)")
    r.add_argument("--script", help="also write that command to this bash script")
    c = sub.add_parser("check-exl3", help="would the Spark repo's start.sh accept this folder as MODEL_DIR?")
    c.add_argument("dir")
    p = sub.add_parser("spark-plan", help="the steps from a cloud-trained GLM adapter to one Spark")
    p.add_argument("--merged", required=True)
    p.add_argument("--glm-repo")
    p.add_argument("--base")
    p.add_argument("--adapter")
    p.add_argument("--out")
    p.add_argument("--work")
    p.add_argument("--reference")
    p.add_argument("--bits", type=float, default=2.5)
    p.add_argument("--head-bits", type=float, default=6)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "merge":
            km = []
            for x in a.key_map:
                if "=" not in x:
                    raise ValueError(f"--key-map {x!r}: expected REGEX=REPLACEMENT")
                km.append(tuple(x.split("=", 1)))
            rep = merge(a.base_hf, a.adapter, a.out, a.dtype, report=_stdout, dry_run=a.dry_run,
                        allow_unmatched=a.allow_unmatched, key_map=km)
            if not rep.get("ok", False):
                return 1          # a dry run with plan errors: the real run would refuse (exit 2)
        elif a.cmd == "exl3-command":
            ex = exl3_explained(a.merged, a.out, a.bits, a.head_bits, a.work, a.codebook, hq=a.hq, recipe=a.recipe,
                                mtp_bits=a.mtp_bits, vision_bits=a.vision_bits)
            if a.json:
                print(json.dumps(ex, indent=2))
            else:
                print(ex["shell"])
                print("\n".join("# " + ln for ln in ex["explanation"]))
                print("\n".join("# to check on the Spark: " + ln for ln in ex["check_on_spark"]))
        elif a.cmd == "recipe-from-reference":
            if bool(a.merged) != bool(a.exl3_out) or (a.script and not a.merged):
                raise ValueError("--merged and --exl3-out go together (and --script needs them)")
            res = recipe_from_reference(a.reference, a.out, a.target_bpw)
            print(f"{res['path']}: {res['budgeted']} tensors in {len(res['tensors'])} entries; head_bits "
                  f"{res['head_bits']}, mtp_bits {res['mtp_bits']}, vision_bits {res['vision_bits']}, codebook "
                  f"{res['codebook']}; layout reproduced exactly: {res['verified']}")
            for n in res["notes"]:
                print(f"# note: {n}")
            if a.merged:
                rc = exl3_command_for_recipe(res, a.merged, a.exl3_out, a.work, exllamav3_dir=a.exllamav3)
                for n in rc["notes"]:
                    print(f"# note: {n}")
                print(rc["shell"])
                if a.script:
                    print(f"# written to {_write_script(a.script, rc['command'], rc['notes'])}")
        elif a.cmd == "check-exl3":
            res = check_exl3_dir(a.dir)
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1
        elif a.cmd == "spark-plan":
            print(spark_plan(a.merged, a.glm_repo, base_dir=a.base, adapter_dir=a.adapter, out_dir=a.out,
                             work_dir=a.work, reference_dir=a.reference, bits=a.bits, head_bits=a.head_bits)["text"])
    except (MergeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
