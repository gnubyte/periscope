"""Checkpoint fingerprints: which exact model is this file (or set of split files), and is it the same model as
that one?

Anything compiled into weights — a LoRA delta, a strand, engram rows — belongs to one checkpoint. Moved onto another
checkpoint it means something else, even when every tensor has the same shape, and nothing warns you: it loads and
quietly pushes the wrong weights. So before Periscope reuses a compiled artefact (a pack's
`compiled/<fingerprint>/<compiler>/` folder) or applies a strand as it is, it compares fingerprints:

    from periscope.packs.fingerprint import fingerprint, lineage
    a = fingerprint("~/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf")   # opens both parts
    b = fingerprint("~/models/Qwen4-35B-A3B-Q8_0.gguf")
    a["id"]          # 'qwen4exp:3f9c0a1b2d4e'  -> the pack folder compiled/qwen4exp:3f9c0a1b2d4e/
    lineage(a, b)    # 'same-base': the same weights at another quantization

`lineage(a, b)` is one of:

- `'identical'`   the same fingerprint id: same tokenizer, tensors, tensor types and sampled bytes. The same file set
                  (a copy, a re-download, the same model split into parts or not).
- `'same-base'`   same architecture, tokenizer and tensor shapes, and the same weights underneath: another
                  quantization of the same checkpoint. A delta applies as it is (give or take quantization noise).
- `'same-shape'`  every shape matches but the weights don't (another fine-tune, a merged LoRA, an edited matrix,
                  another seed). NOT compatible: re-fit.
- `'different'`   another architecture, or other tensor names or shapes — or too little recorded to compare (a bare
                  id that differs from the other one).

How "the same weights underneath" is decided. Raw bytes change with the quantization, so two signals that survive
it are compared:

- **The norm tensors** (`weights_hint`). llama.cpp never quantizes 1-D tensors, so these hold the same values in
  every quantization of one checkpoint. A full fine-tune changes them; a merged LoRA or an edit of one matrix does
  not, which is why they are not enough on their own.
- **A matrix sample** (`weights_sample`): 64 decoded values from one row of three attention/FFN matrices (first,
  middle and last block). When both files store those matrices as floats (F32, F16, BF16), every pair of values must
  be the same number up to the rounding of the coarser format. That is exact: any fine-tune, merged LoRA or edit of
  those matrices shows up. When either side is quantized, the values must agree within the noise its quantization
  explains (worked out generously from its bits per weight). That still tells other weights apart, but a light
  fine-tune — a merged LoRA — changes weights by less than 4-bit quantization noise, so the reason then says it
  can't be ruled out. Below roughly 4 bits per weight the noise is too large to compare at all; the sample is
  skipped for that pair (and the reason says so).

And when both files hold the same tensor types unquantized, any difference in the sampled bytes already proves the
weights differ: converting floats is deterministic.

What a fingerprint holds (hashes are sha256, hex):

- `tokenizer_sha`  the tokenizer: `tokenizer.ggml.tokens`, `merges`, `token_type` and `pre`, exactly as stored (strings
                   as their bytes, numbers widened to int64 so INT32 vs UINT32 storage doesn't matter).
- `shapes_sha`     every tensor's name, shape and ggml type. `dims_sha` is the same without the type, which is what
                   two quantizations of one checkpoint share. Shapes count without trailing ones: llama-quantize writes
                   four dimensions for every tensor, the converters only a tensor's own.
- `padded`         `id`, `shapes_sha` and `dims_sha` as they come out with every shape padded to four dimensions, which
                   is what Periscope up to 0.2.0 recorded for a file llama-quantize wrote. `lineage()` accepts either
                   form, so what was fitted, scored or built with that version still finds its model.
- `sample_sha`     raw bytes read from the file: a 64-byte probe from every tensor (at an offset fixed by the tensor's
                   name) plus head, middle and tail slices of 16 tensors spread evenly through the sorted names. Raw
                   bytes depend on the quantization, so this pins the exact file set. Probing every tensor, not just
                   16, means an edit to a single matrix (a ROME-style knowledge edit, a merged LoRA) changes the id.
                   An edit to a few rows can still slip past the probes; pass `full=True` for `content_sha`, a hash
                   of every byte, when that matters.
- `weights_hint`   a hash of the values of up to three small norm tensors (`output_norm`, the first and last block's
                   norms), hashed as float32 so an F16 copy of an F32 norm still matches when the conversion was exact.
- `weights_sample` the matrix sample described above: for each matrix its name, ggml type, row, number of values and
                   the values themselves (float32, base64). None when the model has no numbered blocks.
- `engram`         if the model has token-addressed memory (engram / per-layer-embedding tables): those tensors'
                   names, shapes and types, and the `*.engram.*` / `*.ple.*` metadata (long arrays hashed, not stored).
- `general`        the file's own identity fields: name, basename, size_label, finetune, version.
- `tensor_types`   how many tensors are stored at each ggml type, e.g. {"F32": 113, "Q4_K": 216, "Q6_K": 33}.
- `id`             `"<arch>:" + sha256(tokenizer_sha + shapes_sha + sample_sha)[:12]`.
- `notes`          anything worth knowing that didn't stop the fingerprint (a missing tokenizer, a part of a split
                   model opened alone, a matrix that couldn't be decoded, a reader that had gone stale).

Fingerprints are cached by the (name, size, modification time, inode) of every file: in memory always, and on disk
under `<cache_dir>/fingerprints/` (one small JSON file per model, so threads and processes can share one cache_dir
without losing each other's entries) when you pass `cache_dir`. Computing one reads only the header and a few KB of
tensor data, whatever the model's size; the time goes on gguf-py parsing the header, mostly the tokenizer's strings
(a few seconds for a 150k-token vocabulary with its merges). Pass `reader=` an already-open GGUFReader of the same
file to skip that. A reader can outlive its file — the model re-quantized or re-downloaded to the same path while
Periscope had it loaded — so every byte read through it (the header and each sampled range) is checked against the
file on disk afterwards; if anything differs, the file is read afresh and `notes` says so.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
import struct
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from ..gguf_io import GGUF_SOURCE, GGUFSet, _gguf, _quant_name

FORMAT = "periscope.fingerprint/1"
LINEAGES = ("identical", "same-base", "same-shape", "different")
APPLY_AS_IS = ("identical", "same-base")        # lineages a compiled delta carries to unchanged

TOKENIZER_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.pre")
IDENTITY_KEYS = ("name", "basename", "size_label", "finetune", "version")
SAMPLE_TENSORS = 16       # tensors read at head, middle and tail
SAMPLE_BYTES = 256        # bytes per such slice
PROBE_BYTES = 64          # one slice of every tensor
HINT_TENSORS = 3          # norm tensors behind weights_hint
HINT_MAX_ELEMENTS = 1 << 20
MATRIX_TENSORS = 3        # matrices behind weights_sample: one each from the first, middle and last block
MATRIX_VALUES = 64        # decoded values kept from one row of each
MATRIX_SAFETY = 6.0       # two quantized samples may differ by this many times their expected quantization noise
MATRIX_MAX_TOLERANCE = 0.7   # past this the quantization is too coarse to tell other weights apart: no evidence
SUMMARY_MAX_ITEMS = 64    # engram metadata arrays longer than this are hashed instead of stored

FLOAT_TYPES = ("F32", "F16", "BF16", "F64")     # stored as plain floats: converting between them is deterministic
# Projections the matrix sample prefers, rotated per block so the three blocks cover different kinds.
_MATRIX_PREFS = ("attn_q", "attn_v", "ffn_down", "attn_output", "ffn_up", "ffn_gate", "attn_k", "attn_qkv")

CACHE_DIR = "fingerprints"   # <cache_dir>/fingerprints/<hash of the model's path>.json
CACHE_SCHEMA = 3             # raised whenever what a fingerprint holds changes; entries of another schema are recomputed

# How fingerprint() was answered, for tests and for curiosity: {"computed": n, "memory": n, "disk": n}.
stats = {"computed": 0, "memory": 0, "disk": 0}
_MEMO: dict[str, tuple[list, dict]] = {}

_ENGRAM_SEGMENT = re.compile(r"^(?:ple|engram)(?:_|$)|ngram|^per_layer_")
_ID = re.compile(r"^[^:\s]+:[0-9a-f]{12}$")


# ====================================================================================== the fingerprint


def fingerprint(path, cache_dir: str | os.PathLike | None = None, refresh: bool = False, full: bool = False,
                reader=None) -> dict:
    """The fingerprint of the model at `path` (a single .gguf, or any part of a split model: all parts are read).

    `cache_dir`: also keep fingerprints under `<cache_dir>/fingerprints/`, so they survive a restart.
    `refresh`: ignore the caches and read the files again.
    `full`: also hash every byte of every file (`content_sha`). Slow on a big model (it reads all of it); use it
    when you need to know that no row anywhere was changed. A cached fingerprint without `content_sha` is recomputed.
    `reader`: a GGUFReader already open on this same file (single-file models), to skip parsing its header again;
    Periscope passes the loaded model's. A reader of any other file is ignored, and one whose bytes no longer match
    the file on disk (the file was replaced after it was opened) is dropped and the file read afresh.
    """
    paths = GGUFSet.shard_paths(path)
    stamp = _stamp(paths)
    key = str(paths[0].resolve())
    cdir = Path(cache_dir).expanduser() if cache_dir else None
    if not refresh:
        hit = _MEMO.get(key)
        if hit and hit[0] == stamp and (not full or hit[1].get("content_sha")):
            stats["memory"] += 1
            if cdir is not None:      # computed before a caller asked for the disk cache: save it there too
                _disk_sync(cdir, key, stamp, hit[1])
            return copy.deepcopy(hit[1])
        if cdir is not None:
            fp = _disk_get(cdir, key, stamp)
            if fp and (not full or fp.get("content_sha")):
                _MEMO[key] = (stamp, fp)
                stats["disk"] += 1
                return copy.deepcopy(fp)
    fp, about_this_call = _compute(paths, full=full, reader=reader)
    stats["computed"] += 1
    try:
        unchanged = _stamp(paths) == stamp
    except OSError:
        unchanged = False
    if not unchanged:
        note = "the file changed while it was being fingerprinted: this fingerprint was not cached"
        print(f"[fingerprint] {paths[0].name}: {note}")
        fp["notes"] = about_this_call + fp["notes"] + [note]
        return fp
    _MEMO[key] = (stamp, fp)
    if cdir is not None:
        _disk_put(cdir, key, stamp, fp)
    out = copy.deepcopy(fp)
    out["notes"] = about_this_call + out["notes"]     # e.g. a stale reader: true of this call, not of the files
    return out


def signature_fields(fp: dict) -> dict:
    """The part of a fingerprint worth storing next to something fitted on the model (a strand's signature, a
    compiled artefact's manifest): enough for `lineage()` to compare against later, without the bulky lists."""
    return {"fingerprint": fp["id"], "tokenizer_sha": fp.get("tokenizer_sha"), "weights_hint": fp.get("weights_hint"),
            "shapes_sha": fp.get("shapes_sha"), "dims_sha": fp.get("dims_sha"), "sample_sha": fp.get("sample_sha"),
            "general": dict(fp.get("general") or {}), "weights_sample": copy.deepcopy(fp.get("weights_sample")),
            "tensor_types": dict(fp.get("tensor_types") or {}), "padded": dict(fp.get("padded") or {})}


class _ReadLog(GGUFSet):
    """A GGUFSet that notes every range of tensor data read through it, as (file offset, length), so a fingerprint
    taken through a reader that was already open can be checked against the file on disk afterwards."""

    def __init__(self, paths, readers):
        super().__init__(paths, readers)
        self.reads: list[tuple[int, int]] = []

    def tensor_bytes(self, name: str, start: int = 0, n: int | None = None):
        out = super().tensor_bytes(name, start, n)
        self.reads.append((int(self.tensors[name].tensor.data_offset) + int(start), int(len(out))))
        return out


def _same_file(reader, path: Path) -> bool:
    try:
        return os.path.samefile(getattr(reader.data, "filename", None) or "", path)
    except OSError:
        return False


def _reader_mismatch(reader, path: Path, reads: list[tuple[int, int]]) -> str | None:
    """None if every byte a fingerprint read through `reader` — the whole header (metadata and tensor index) and each
    sampled range — is what the file at `path` holds now. Otherwise what differs. A reader maps the file as it was
    when it was opened; if the file was since replaced (renamed over, re-downloaded), it still shows the old bytes."""
    data = reader.data
    size = path.stat().st_size
    if size != len(data):
        return f"the file is {size} bytes now; the reader maps {len(data)}"
    header = min((int(t.data_offset) for t in reader.tensors), default=len(data))
    with open(path, "rb") as f:
        for off, n in [(0, header), *reads]:
            f.seek(off)
            if f.read(n) != bytes(data[off:off + n]):
                return f"bytes {off}-{off + n} differ"
    return None


def _compute(paths: list[Path], full: bool = False, reader=None) -> tuple[dict, list[str]]:
    """The fingerprint of `paths`, read through `reader` when it is a usable reader of the same file, and notes that
    are about this call rather than the files (a reader that had gone stale)."""
    about_this_call = []
    if reader is not None and len(paths) == 1 and _same_file(reader, paths[0]):
        try:
            # Size first: reading through a map of a file that has since shrunk can crash the process.
            if paths[0].stat().st_size != len(reader.data):
                raise _Stale(f"the file is {paths[0].stat().st_size} bytes now; the reader maps {len(reader.data)}")
            g = _ReadLog(paths, [reader])
            try:
                fp = _describe(g, paths)
            finally:
                g.close()      # drops the index only; the reader stays open for its owner
            stale = _reader_mismatch(reader, paths[0], g.reads)
            if stale is not None:
                raise _Stale(stale)
            if full:
                fp["content_sha"] = _content_sha(paths)
            return fp, about_this_call
        except Exception as e:  # noqa: BLE001 — anything wrong with the borrowed reader: read the file ourselves
            why = str(e) if isinstance(e, _Stale) else f"{e.__class__.__name__}: {e}"
            note = f"the open reader passed in no longer matches {paths[0].name} on disk ({why}), so the file was read again"
            print(f"[fingerprint] {note}")
            about_this_call.append(note)
    with GGUFSet.open(paths[0]) as g:
        fp = _describe(g, paths)
    if full:
        fp["content_sha"] = _content_sha(paths)
    return fp, about_this_call


class _Stale(Exception):
    pass


def _describe(g: GGUFSet, paths: list[Path]) -> dict:
    notes: list[str] = list(g.warnings)
    arch = g.field("general.architecture", None)
    if not arch:
        notes.append("the file has no general.architecture")
        arch = "unknown"
    general = {k: _plain(g.field(f"general.{k}", None)) for k in IDENTITY_KEYS}
    names = sorted(g.tensors)
    tokenizer_sha, tok_notes = _tokenizer_sha(g)
    notes += tok_notes
    sample_sha, sampled = _sample_sha(g, names)

    def hashes(dims: int) -> dict:
        """The id and the hashes of the shapes, these padded with ones to at least `dims` dimensions."""
        shape = {n: s + [1] * (dims - len(s)) for n in names for s in [list(g.tensors[n].shape)]}
        typed = _sha_lines(f"{n}\t{shape[n]}\t{g.tensors[n].ggml_type.name}" for n in names)
        fid = hashlib.sha256((tokenizer_sha + typed + sample_sha).encode()).hexdigest()[:12]
        return {"id": f"{arch}:{fid}", "shapes_sha": typed, "dims_sha": _sha_lines(f"{n}\t{shape[n]}" for n in names)}
    own = hashes(0)
    weights_hint, hint_tensors, hint_notes = _weights_hint(g, names)
    notes += hint_notes
    weights_sample, sample_notes = _weights_sample(g, names)
    notes += sample_notes
    engram = _engram(g, names)
    ft = g.field("general.file_type", None)
    return {
        "format": FORMAT,
        "id": own["id"],
        "arch": arch,
        "name": general["name"],
        "path": str(paths[0].resolve()),
        "files": g.files(),
        "tokenizer_sha": tokenizer_sha,
        "shapes_sha": own["shapes_sha"],
        "dims_sha": own["dims_sha"],
        "padded": hashes(4),
        "sample_sha": sample_sha,
        "sampled": sampled,
        "weights_hint": weights_hint,
        "weights_hint_tensors": hint_tensors,
        "weights_sample": weights_sample,
        "engram": engram,
        "general": general,
        "quantization": _quant_name(ft) if ft is not None else None,
        "tensor_types": dict(sorted(Counter(t.ggml_type.name for t in g.tensors.values()).items())),
        "n_tensors": len(names),
        "n_params": int(sum(t.n_elements for t in g.tensors.values())),
        "notes": notes,
        "reader": GGUF_SOURCE,
    }


def _plain(v):
    """Metadata values as JSON-friendly Python values."""
    if isinstance(v, np.generic):
        return v.item()
    return v


def _sha_lines(lines) -> str:
    h = hashlib.sha256()
    for ln in lines:
        h.update(ln.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _name_hash(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def _tokenizer_sha(g: GGUFSet) -> tuple[str, list[str]]:
    h, notes = hashlib.sha256(), []
    for key in TOKENIZER_KEYS:
        h.update(key.encode() + b"\0")
        if key not in g:
            h.update(b"<absent>\n")
            if key == "tokenizer.ggml.tokens":
                notes.append("the file has no tokenizer.ggml.tokens: tokenizer_sha only records that it is missing")
            continue
        raw = g.field_raw(key)
        if isinstance(raw, bytes):
            h.update(struct.pack("<Q", len(raw)) + raw)
        elif isinstance(raw, list):           # an array of strings, as their exact bytes
            h.update(struct.pack("<Q", len(raw)))
            h.update(b"".join(struct.pack("<Q", len(b)) + b for b in raw))
        else:
            arr = np.asarray(raw)
            wide = arr.astype("<f8") if arr.dtype.kind == "f" else arr.astype("<i8")
            h.update(struct.pack("<Q", wide.size))
            h.update(wide.tobytes())
        h.update(b"\n")
    return h.hexdigest(), notes


def _evenly(names: list[str], k: int) -> list[str]:
    if len(names) <= k:
        return list(names)
    return [names[round(i * (len(names) - 1) / (k - 1))] for i in range(k)]


def _slices(name: str, n_bytes: int, wide: bool) -> list[tuple[int, int]]:
    """Byte ranges read from one tensor: a probe at an offset fixed by its name, and for the `wide` (evenly chosen)
    tensors also head, middle and tail."""
    if n_bytes <= 0:
        return []
    ln = min(PROBE_BYTES, n_bytes)
    off = _name_hash(name) % (n_bytes - ln + 1)
    out = [(off, ln)]
    if wide:
        w = min(SAMPLE_BYTES, n_bytes)
        out += [(0, w), ((n_bytes - w) // 2, w), (n_bytes - w, w)]
    return out


def _sample_sha(g: GGUFSet, names: list[str]) -> tuple[str, dict]:
    h = hashlib.sha256()
    wide = _evenly(names, SAMPLE_TENSORS)
    wide_set = set(wide)
    n_read = 0
    for n in names:
        t = g.tensors[n]
        h.update(f"{n}\t{t.ggml_type.name}\t{t.n_bytes}\n".encode())
        for off, ln in _slices(n, t.n_bytes, n in wide_set):
            h.update(bytes(g.tensor_bytes(n, off, ln)))
            n_read += ln
    return h.hexdigest(), {"wide": wide, "probed": len(names), "probe_bytes": PROBE_BYTES,
                           "slice_bytes": SAMPLE_BYTES, "bytes_read": n_read}


def _block_of(name: str) -> int | None:
    m = re.match(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _decode(raw: np.ndarray, qtype, endian: str) -> np.ndarray:
    """Raw tensor bytes (a whole number of blocks) as float32 values. Plain float types are decoded here, honouring the
    file's byte order; quantized types go through gguf-py's dequantizer (little-endian files only)."""
    T = _gguf.GGMLQuantizationType
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    if qtype == T.F32:
        return raw.view(endian + "f4").astype(np.float32)
    if qtype == T.F16:
        return raw.view(endian + "f2").astype(np.float32)
    if qtype == T.BF16:
        return (raw.view(endian + "u2").astype(np.uint32) << 16).view(np.float32)
    if qtype == getattr(T, "F64", None):
        return raw.view(endian + "f8").astype(np.float32)
    if endian == ">":
        raise ValueError("quantized data in a big-endian file can't be decoded here")
    return np.asarray(_gguf.quants.dequantize(raw, qtype), dtype=np.float32).reshape(-1)


def _weights_hint(g: GGUFSet, names: list[str]) -> tuple[str | None, list[str], list[str]]:
    T = _gguf.GGMLQuantizationType
    floats = {T.F32, T.F16, T.BF16}
    cands = [n for n in names if "norm" in n and len(g.tensors[n].shape) == 1
             and g.tensors[n].n_elements <= HINT_MAX_ELEMENTS]
    if not cands:
        return None, [], ["no small 1-D norm tensors: weights_hint unavailable, so lineage() relies on the matrix "
                          "sample and the general.* identity fields to recognise another quantization of the same "
                          "checkpoint"]
    blocks = [b for b in (_block_of(n) for n in cands) if b is not None]
    first, last = (min(blocks), max(blocks)) if blocks else (None, None)

    # Take turns between output_norm, the first block's norms and the last block's (then the rest), the larger
    # (model-width) norms first within each, so the hint spans the depth of the model.
    groups: list[list[str]] = [[], [], [], []]
    for n in cands:
        b = _block_of(n)
        groups[0 if n == "output_norm.weight" else 1 if b == first else 2 if b == last else 3].append(n)
    for grp in groups:
        grp.sort(key=lambda n: (-g.tensors[n].n_elements, n))
    order = [grp[i] for i in range(max(len(x) for x in groups)) for grp in groups if i < len(grp)]
    picked, skipped = [], []
    for n in order:
        if len(picked) == HINT_TENSORS:
            break
        if g.tensors[n].ggml_type in floats:
            picked.append(n)
        else:
            skipped.append(f"{n} ({g.tensors[n].ggml_type.name})")
    notes = [f"norm tensors not stored as F32/F16/BF16, left out of weights_hint: {', '.join(skipped)}"] if skipped else []
    if not picked:
        return None, [], notes + ["no float norm tensors: weights_hint unavailable"]
    h = hashlib.sha256()
    for n in picked:
        vals = _decode(np.asarray(g.tensor_bytes(n)), g.tensors[n].ggml_type, g.endian(n))
        h.update(n.encode() + b"\n")
        h.update(vals.astype("<f4").tobytes())
    return h.hexdigest(), picked, notes


def _matrix_choices(g: GGUFSet, names: list[str]) -> list[str]:
    """The matrices behind weights_sample, chosen by name and shape only — never by type, so every quantization of
    one checkpoint picks the same ones: an attention or FFN projection from the first, middle and last block, a
    different kind in each where the model has them (attn_q, then attn_v, then ffn_down)."""
    by_block: dict[int, list[str]] = {}
    for n in names:
        b = _block_of(n)
        if b is not None and len(g.tensors[n].shape) >= 2 and "norm" not in n and not _is_engram(n):
            by_block.setdefault(b, []).append(n)
    if not by_block:
        return []
    blocks = sorted(by_block)
    picks: list[int] = []
    for b in (blocks[0], blocks[len(blocks) // 2], blocks[-1]):
        if b not in picks:
            picks.append(b)
    out = []
    for i, b in enumerate(picks[:MATRIX_TENSORS]):
        prefs = _MATRIX_PREFS[i:] + _MATRIX_PREFS[:i]
        out.append(next((f"blk.{b}.{p}.weight" for p in prefs if f"blk.{b}.{p}.weight" in by_block[b]), by_block[b][0]))
    return out


def _spread(n: int, k: int) -> np.ndarray:
    """k indices spread evenly over range(n) (all of them when n <= k)."""
    if n <= k:
        return np.arange(n)
    return np.round(np.linspace(0, n - 1, k)).astype(np.int64)


def _weights_sample(g: GGUFSet, names: list[str]) -> tuple[dict | None, list[str]]:
    chosen = _matrix_choices(g, names)
    if not chosen:
        return None, ["no matrices in numbered blocks: no weights_sample, so lineage() leans on the norm tensors alone"]
    out, notes = [], []
    for n in chosen:
        t = g.tensors[n]
        try:
            n_rows = int(np.prod(t.shape[1:]))
            row = _name_hash(f"row:{n}") % n_rows
            rb = g.row_bytes(n)
            vals = _decode(np.asarray(g.tensor_bytes(n, row * rb, rb)), t.ggml_type, g.endian(n))
            vals = vals[_spread(int(t.shape[0]), MATRIX_VALUES)]
        except Exception as e:  # noqa: BLE001 — an undecodable type: this matrix is left out of the sample, and said so
            notes.append(f"{n} ({t.ggml_type.name}) couldn't be decoded for weights_sample "
                         f"({e.__class__.__name__}: {e}); left out")
            continue
        out.append({"name": n, "type": t.ggml_type.name, "row": int(row), "n": int(len(vals)),
                    "values": base64.b64encode(vals.astype("<f4").tobytes()).decode("ascii")})
    return ({"tensors": out, "values_per_tensor": MATRIX_VALUES} if out else None), notes


def _is_engram(name: str) -> bool:
    return any(_ENGRAM_SEGMENT.search(seg) for seg in name.split("."))


def _summarise(raw):
    """A metadata value small enough to keep in a fingerprint: short values as they are, long arrays as a count and
    a hash (saying so)."""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    if isinstance(raw, list):
        if len(raw) <= SUMMARY_MAX_ITEMS:
            return [b.decode("utf-8", "replace") for b in raw]
        return {"n": len(raw), "sha256": hashlib.sha256(b"\0".join(raw)).hexdigest(),
                "note": f"array of {len(raw)} strings: hashed, not stored"}
    if isinstance(raw, np.ndarray):
        if raw.size <= SUMMARY_MAX_ITEMS:
            return raw.tolist()
        return {"n": int(raw.size), "dtype": str(raw.dtype), "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "note": f"array of {raw.size}: hashed, not stored"}
    return _plain(raw)


def _engram(g: GGUFSet, names: list[str]) -> dict | None:
    tensors = [{"name": n, "shape": list(g.tensors[n].shape), "type": g.tensors[n].ggml_type.name}
               for n in names if _is_engram(n)]
    keys = {k: _summarise(g.field_raw(k)) for k in g.keys() if not k.startswith("GGUF.") and _is_engram(k)}
    if not tensors and not keys:
        return None
    return {"tensors": tensors, "keys": keys}


def _content_sha(paths: list[Path], chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    for i, p in enumerate(paths):   # by part number, not file name: a renamed copy has the same content
        h.update(f"\0part {i}\n".encode())
        with open(p, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    return h.hexdigest()


# ====================================================================================== comparing


def _view(x) -> dict | None:
    """The fields lineage() compares, from a full fingerprint, a `signature_fields()` record (a strand signature), a
    scorecard or anything else that keeps a fingerprint id under "fingerprint", or a bare id string (the name of a
    pack's compiled/<fingerprint>/ folder). None when there is nothing to compare."""
    if isinstance(x, str):
        x = {"fingerprint": x}
    if not isinstance(x, dict) or not x:
        return None
    if x.get("format") == FORMAT:
        fid = x.get("id")
    else:
        fid = x.get("fingerprint")
        if isinstance(fid, dict):              # a whole fingerprint stored under "fingerprint"
            return _view(fid) if fid.get("format") == FORMAT else _view({**x, "fingerprint": fid.get("id")})
        if fid is None and isinstance(x.get("id"), str) and _ID.match(x["id"]):
            fid = x["id"]                      # a fingerprint that lost its "format" key
    fid = fid if isinstance(fid, str) and fid else None

    def text(k):
        v = x.get(k)
        return v if isinstance(v, str) and v else None
    arch = text("arch") or (fid.split(":")[0] if fid and ":" in fid else None)
    return {"id": fid, "arch": arch, "tokenizer_sha": text("tokenizer_sha"), "shapes_sha": text("shapes_sha"),
            "dims_sha": text("dims_sha"), "sample_sha": text("sample_sha"), "weights_hint": text("weights_hint"),
            "weights_sample": x.get("weights_sample") if isinstance(x.get("weights_sample"), dict) else None,
            "tensor_types": x.get("tensor_types") if isinstance(x.get("tensor_types"), dict) else None,
            "padded": x.get("padded") if isinstance(x.get("padded"), dict) else {},
            "general": x.get("general") if isinstance(x.get("general"), dict) else {}}


def _quant_noise(type_name: str) -> float | None:
    """The relative error (rms, as a fraction of the values) a ggml type's quantization is expected to add: 0 for the
    plain float types, about 2^-(bits per weight - 0.8) otherwise — what the legacy quants (Q4_0 … Q8_0) measure on
    Gaussian weights; the K- and IQ-quants do better at the same size, so this errs generous. None for a type this
    copy of gguf-py doesn't know."""
    if type_name in FLOAT_TYPES:
        return 0.0
    try:
        block, size = _gguf.GGML_QUANT_SIZES[_gguf.GGMLQuantizationType[type_name]]
    except KeyError:
        return None
    return 2.0 ** -(size * 8 / block - 0.8)


def _rounding_room(v: np.ndarray, type_name: str) -> np.ndarray:
    """How far from `v` the number it was rounded from can lie, for values stored as `type_name`: half a step of
    that format (a whole step for BF16, so a converter that truncated instead of rounding still matches)."""
    a = np.abs(v.astype(np.float32))
    if type_name == "F16":
        return np.spacing(a.astype(np.float16)).astype(np.float64) / 2
    if type_name == "BF16":
        return np.spacing(a).astype(np.float64) * 65536.0     # BF16 keeps 16 fewer mantissa bits than F32
    return np.spacing(a).astype(np.float64) / 2                # F32 (and F64, kept here as float32)


def _sample_values(t: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(t["values"]), dtype="<f4").astype(np.float32)


def _compare_matrices(sa: dict | None, sb: dict | None) -> tuple[bool | None, bool, str]:
    """Compare two weights_sample records: (verdict, exact, detail).

    verdict True: every matrix both sides could compare agrees — `exact` when all of them were floats on both sides
    and agree to the last rounding step, otherwise within quantization noise. False: some matrix disagrees (detail
    says which and by how much). None: nothing could be compared (detail says why)."""
    if not sa or not sb:
        return None, False, "one record has no matrix sample"
    other = {t.get("name"): t for t in sb.get("tensors") or [] if isinstance(t, dict)}
    compared, exact, widest, skipped = 0, True, 0.0, []
    for t in sa.get("tensors") or []:
        u = other.get(t.get("name")) if isinstance(t, dict) else None
        if u is None or u.get("row") != t.get("row") or u.get("n") != t.get("n"):
            continue
        name, ka, kb = t["name"], str(t.get("type")), str(u.get("type"))
        try:
            va, vb = _sample_values(t), _sample_values(u)
        except (KeyError, TypeError, ValueError):
            skipped.append(f"{name}: unreadable values")
            continue
        if va.shape != vb.shape or not va.size:
            skipped.append(f"{name}: value counts differ")
            continue
        if ka in FLOAT_TYPES and kb in FLOAT_TYPES:
            gap = np.abs(va.astype(np.float64) - vb.astype(np.float64))
            bad = ~((va == vb) | (gap <= _rounding_room(va, ka) + _rounding_room(vb, kb)))
            if bad.any():
                return False, True, (f"{name}: {int(bad.sum())} of {va.size} sampled values differ by more than "
                                     f"{ka}/{kb} rounding allows")
            compared += 1
            continue
        ea, eb = _quant_noise(ka), _quant_noise(kb)
        if ea is None or eb is None:
            skipped.append(f"{name}: unknown type {ka if ea is None else kb}")
            continue
        tol = MATRIX_SAFETY * math.hypot(ea, eb)
        if tol >= MATRIX_MAX_TOLERANCE:
            skipped.append(f"{name}: {ka}/{kb} too coarse to compare")
            continue
        rel = float(np.linalg.norm(va - vb) / max(np.linalg.norm(va), np.linalg.norm(vb), 1e-30))
        if rel > tol:
            return False, False, (f"{name}: the sampled values differ by {rel:.1%}, more than the {tol:.1%} that "
                                  f"{ka}/{kb} quantization explains")
        compared += 1
        exact = False
        widest = max(widest, tol)
    if not compared:
        return None, False, "no matrix sample both records could compare" + (f" ({'; '.join(skipped)})" if skipped else "")
    what = f"{compared} sampled matri{'x' if compared == 1 else 'ces'}"
    if exact:
        return True, True, f"{what} agree to the last rounding step"
    return True, False, f"{what} agree within quantization noise (up to {widest:.0%})"


def _tri(a, b):
    """True / False when both sides have the value, None when either doesn't."""
    return None if a is None or b is None else a == b


def _same(A: dict, B: dict, k: str) -> bool | None:
    """_tri() of a field that depends on how many dimensions the shapes were written with: a record of 0.2.0 may hold the
    padded form of what a newer one holds as `k` and, padded, in `padded`."""
    a, b = A[k], B[k]
    return _tri(a, b) or (None if a is None or b is None else A["padded"].get(k) == b or a == B["padded"].get(k))


def _all_float(types: dict | None) -> bool | None:
    return None if not types else all(k in FLOAT_TYPES for k in types)


def explain_lineage(a, b) -> dict:
    """`lineage()` with its reasons: {"lineage": ..., "reason": "plain English", "checks": {...}}.

    `a` and `b` can be full fingerprints, `signature_fields()` records (strand signatures), scorecards or other records
    that keep the id under "fingerprint", or bare id strings.

    `checks` says which parts matched — True, False, or None when either side doesn't record that part: id, arch,
    shapes (names and shapes, ignoring type), tokenizer, types (shapes with ggml types), samples (sampled raw bytes),
    weights_hint (the norm tensors), matrices (the matrix sample) and matrices_exact (whether that comparison was to
    the last rounding step rather than within quantization noise), and identity (the general.* basename,
    size_label, finetune and version; None when neither file has a basename)."""
    A, B = _view(a), _view(b)
    if A is None or B is None:
        return {"lineage": "different", "reason": "nothing to compare: a fingerprint is missing", "checks": {}}
    if A["dims_sha"] and B["dims_sha"]:
        shapes = _same(A, B, "dims_sha")
    elif A["shapes_sha"] and B["shapes_sha"]:   # an older record without dims_sha: only the typed shapes (stricter)
        shapes = _same(A, B, "shapes_sha")
    else:
        shapes = None
    ga, gb = A["general"], B["general"]
    if ga.get("basename") or gb.get("basename"):
        identity = all(ga.get(k) == gb.get(k) for k in IDENTITY_KEYS if k != "name")
    else:
        identity = None
    matrices, exact, mdetail = (_compare_matrices(A["weights_sample"], B["weights_sample"]) if shapes
                                else (None, False, ""))
    fa, fb = _all_float(A["tensor_types"]), _all_float(B["tensor_types"])
    unquantized = fa and fb
    checks = {"id": _same(A, B, "id"), "arch": _tri(A["arch"], B["arch"]), "shapes": shapes,
              "tokenizer": _tri(A["tokenizer_sha"], B["tokenizer_sha"]), "types": _same(A, B, "shapes_sha"),
              "samples": _tri(A["sample_sha"], B["sample_sha"]), "weights_hint": _tri(A["weights_hint"], B["weights_hint"]),
              "matrices": matrices, "matrices_exact": exact if matrices is not None else None, "identity": identity}

    def out(lin, why):
        return {"lineage": lin, "reason": why, "checks": checks}
    if checks["id"]:
        return out("identical", "the same fingerprint id, which hashes the tokenizer, every tensor's name, shape and "
                                "type, and sampled bytes: the same files")
    if checks["arch"] is False:
        return out("different", f"another architecture ({A['arch']} vs {B['arch']})")
    if shapes is None:
        ids = f"{A['id'] or 'no id'} vs {B['id'] or 'no id'}"
        return out("different", f"not enough to compare: a record keeps no tensor hashes, only an id ({ids}), so "
                                "whether the shapes and weights match can't be told")
    if not shapes:
        return out("different", "the tensor names or shapes differ")
    if checks["tokenizer"] and checks["types"] and checks["samples"]:
        return out("identical", "the same tokenizer, tensors, tensor types and sampled bytes: the same files")
    if checks["tokenizer"] is None:
        return out("same-shape", "the same shapes, but a record doesn't keep the tokenizer's hash, so nothing shows "
                                 "it is the same model")
    if not checks["tokenizer"]:
        return out("same-shape", "the same shapes but another tokenizer (the vocabulary, merges or pre-tokenizer differ)")
    what = {False: "tensor types (another quantization)", True: "sampled bytes", None: "tensor types or bytes"}[checks["types"]]
    if checks["weights_hint"] is False:
        return out("same-shape", "the same shapes but other weights (the norm tensors differ): another fine-tune, "
                                 "another seed, or another checkpoint")
    if matrices is False:
        return out("same-shape", f"the same shapes but other weights ({mdetail}): another fine-tune, a merged LoRA, "
                                 "an edited matrix or another checkpoint")
    if checks["types"] and checks["samples"] is False and unquantized:
        return out("same-shape", "the same tensor types, unquantized, but different bytes: converting floats is "
                                 "deterministic, so the weights themselves differ (another fine-tune, a merged LoRA "
                                 "or an edited matrix)")
    evidence = (["the norm tensors match"] if checks["weights_hint"] else []) + ([mdetail] if matrices else [])
    if evidence:
        why = f"the same weights underneath ({'; '.join(evidence)}); differs in {what}"
        if matrices and not exact and checks["weights_hint"] is None:      # 0.2.0 saw no norms in a padded file
            why += ". One record has no norm tensors to compare: at that precision a light fine-tune can't be ruled out"
        elif matrices and not exact:
            why += (". At that precision a light fine-tune that left the norms alone (a merged LoRA) can't be "
                    "ruled out")
        elif not matrices:
            why += (f". Only the norm tensors could be compared ({mdetail}): a fine-tune that left them alone (a "
                    "merged LoRA, an edited matrix) would look the same")
        return out("same-base", why)
    if identity:
        return out("same-base", "no weights evidence on one side; taken on the files' word: general.basename, "
                                f"size_label, finetune and version match. Differs in {what}")
    return out("same-shape", "the same shapes, but nothing shows the weights are the same (no norm tensors or "
                             "matrix sample to compare, and no matching general.* identity)")


def lineage(a, b) -> str:
    """How two models are related: 'identical', 'same-base', 'same-shape' or 'different' (see the module docstring).
    Takes full fingerprints, `signature_fields()` records, scorecards or bare ids; symmetric."""
    return explain_lineage(a, b)["lineage"]


# ====================================================================================== the cache


def _stamp(paths: list[Path]) -> list:
    """What decides whether a cached fingerprint still describes the files: each one's name, size, modification time
    and inode (a file replaced at the same path gets a new inode even when its size and time are kept)."""
    out = []
    for p in paths:
        st = p.stat()
        out.append([p.name, int(st.st_size), int(st.st_mtime_ns), int(st.st_ino)])
    return out


def _entry_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / CACHE_DIR / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".json")


def _load_entry(p: Path) -> tuple[str, dict | None]:
    """One cache entry and what state it is in: ("ok", entry), ("missing", None), ("busy", None) when it couldn't be
    read just now (on Windows a file being replaced by another process can't be opened for a moment), or
    ("invalid", None) when it is corrupt or from another version of this module."""
    try:
        e = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "busy", None
    except ValueError as ex:
        print(f"[fingerprint] ignoring unreadable cache entry {p}: {ex.__class__.__name__}")
        return "invalid", None
    if not isinstance(e, dict) or e.get("format") != FORMAT or e.get("schema") != CACHE_SCHEMA:
        return "invalid", None
    return "ok", e


def _disk_get(cache_dir: Path, key: str, stamp: list) -> dict | None:
    e = _load_entry(_entry_path(cache_dir, key))[1]
    if e and e.get("key") == key and e.get("stamp") == stamp and isinstance(e.get("fingerprint"), dict):
        return e["fingerprint"]
    return None


def _disk_sync(cache_dir: Path, key: str, stamp: list, fp: dict):
    """Make sure the disk cache holds `fp` (used after a memory hit, which never touched the disk)."""
    have = _disk_get(cache_dir, key, stamp)
    if have is None or (fp.get("content_sha") and not have.get("content_sha")):
        _disk_put(cache_dir, key, stamp, fp)


def _disk_put(cache_dir: Path, key: str, stamp: list, fp: dict):
    """Write one model's entry (atomically: a reader sees the old entry or the new one, never half of one), then drop
    entries of files that no longer exist. Each model has its own file, so concurrent writers never lose each
    other's entries. A cache that can't be written is reported and skipped: the fingerprint is still returned."""
    path = _entry_path(cache_dir, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"format": FORMAT, "schema": CACHE_SCHEMA, "key": key, "stamp": stamp, "fingerprint": fp}, f)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except OSError as e:
        print(f"[fingerprint] couldn't write the cache entry {path}: {e.__class__.__name__}: {e}")
        return
    _prune(path.parent, keep=path)


def _prune(entries_dir: Path, keep: Path):
    """Delete entries of files that no longer exist, and corrupt or older-version entries. An entry that can't be
    read right now is left alone."""
    gone = invalid = 0
    for p in entries_dir.glob("*.json"):
        if p == keep:
            continue
        state, e = _load_entry(p)
        if state in ("missing", "busy"):
            continue
        if state == "ok" and isinstance(e.get("key"), str) and os.path.exists(e["key"]):
            continue
        try:
            p.unlink()
        except OSError:
            continue
        if state == "ok":
            gone += 1
        else:
            invalid += 1
    if gone or invalid:
        print(f"[fingerprint] dropped {gone} cached fingerprint(s) of files that no longer exist and {invalid} "
              "corrupt or older-version cache entr(ies)")


def clear_memory_cache():
    """Forget the in-memory fingerprints (the disk cache is left alone)."""
    _MEMO.clear()
