"""Where a Qwen4 model's engram reads from: the row-address map of its n-gram hash table, exactly as llama.cpp
computes it, read straight from the GGUF file without loading the model.

Qwen4 (llama.cpp architecture `qwen4exp`) has one layer that, at every position, looks up a few rows of a huge
table chosen by a hash of the last few token ids. llama.cpp calls it the PLE n-gram hash embedding; people call it
the engram. Change one of those rows and you change what the model recalls whenever that exact run of tokens comes
up again. Before anything can be written there, we need to know, for any token sequence, which rows it reads:

    from periscope.packs.engram_addr import EngramSpec, row_ids, read_rows, atlas
    spec = EngramSpec.from_gguf("/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")  # finds the other shards
    rows = row_ids(spec, [9707, 11, 1879])     # int64 [3 positions, spec.n_heads]: global table row ids
    vecs = read_rows(None, spec, rows)         # float32 [3, n_heads, spec.row_width], dequantized like ggml
    a = atlas(spec, [ids_fact, ids_fact_lowercase, ids_other], labels=["f1", "f1", "f2"])
    print(a.summary())

The rules, all taken from llama.cpp (see `row_ids` for the code they come from):

- Addresses are exact token ids. " Godot" and " godot" are different tokens, so they read different rows; a fact
  written for one casing is invisible to the other. `atlas` lets you group variants under one label to see that.
- Position p hashes its own token and the `ngram_size - 1` tokens before it, once for every n-gram order
  n = 2 .. ngram_size, and each order feeds `heads_per_ngram` heads. Head h reads row
  `(t[p]*m[0] ^ t[p-1]*m[1] ^ ... ^ t[p-n+1]*m[n-1]) % vocab[h] + offset[h]`, all in unsigned 64-bit arithmetic.
- A predecessor that does not exist (before the start of the sequence) or is the EOS token cuts the window: it and
  every older slot read as the EOS id. The token's own EOS does not cut its own window. There is no BOS rule: if the
  tokenizer emits a BOS it is hashed like any other token (Qwen tokenizers add none).
- Image (embedding) positions hash as the file's image token id, or as EOS when the file has none.

Which file the table comes from also follows llama.cpp. Give the model's files first and any extra files after:
`EngramSpec.from_gguf([model, "edited-ple.gguf"])`. An extra file that holds nothing but
`per_layer_token_embd.weight` (an engram overlay loaded with `--shard`) replaces the model's own table, and the
model's `per_layer_token_embd.scale`, if any, still multiplies it. Any other repeated tensor is refused, as llama.cpp
refuses it. `read_rows` documents which scale applies when you name a separate table file.

Everything here is safe to share between threads: a spec is read-only once built, and file reads name their own
position, so Periscope's server can serve one cached spec to concurrent requests.

The addressing is ported, not guessed; where llama.cpp would refuse a file, `EngramSpec.from_gguf` refuses it too (pass
`strict=False` to turn the type checks into warnings). Exact parity is checked against the C++ code itself by
engine/tests/engram_addr_test.py, which compiles engine/tests/cpp/qwen4exp_hash.cpp.

Ported from llama.cpp commit 6a72ead8115d17ffe8d37bd32d49cd1135548f96 (master on 2026-12-21; the hash and the
window rules are the same in tag b12973): src/models/qwen4exp.cpp `load_arch_hparams` (PLE block),
`load_arch_tensors` (table shape and scale), `llm_graph_input_qwen4exp_ple::set_input` (the hash) and
`build_inp_ple` (gather, then scale); src/llama-kv-cache.cpp `get_prev_tokens`; src/llama-kv-cells.h
`seq_pos_tok_le`; src/llama-model-loader.cpp `get_arr` (array type rules); ggml/src/ggml-impl.h
`ggml_f8_e4m3_to_fp32` and ggml/src/ggml-quants.c `dequantize_row_iq4_nl`.
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import numbers
import os
import re
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

log = logging.getLogger(__name__)

ARCH = "qwen4exp"
TABLE_TENSOR = "per_layer_token_embd.weight"     # llama-arch.cpp: LLM_TENSOR_PER_LAYER_TOKEN_EMBD
TABLE_SCALE_TENSOR = "per_layer_token_embd.scale"  # F32 [1], only on tables kept as FP8 by the converter
PER_HEAD_TENSOR = "ple_ngram_embd.{h}.weight"    # one tensor per head: the layout of the ENGRAFT llama.cpp fork
LLAMA_MAX_PLE_NGRAM = 8                          # llama-hparams.h
LLAMA_MAX_PLE_HEADS = 64
INT32_MAX = 2**31 - 1

# GGUF metadata value types (gguf.h)
GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16, GGUF_UINT32, GGUF_INT32, GGUF_FLOAT32, GGUF_BOOL, GGUF_STRING, \
    GGUF_ARRAY, GGUF_UINT64, GGUF_INT64, GGUF_FLOAT64 = range(13)
_GGUF_TYPE_NAMES = ["UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32", "BOOL", "STRING", "ARRAY",
                    "UINT64", "INT64", "FLOAT64"]
_SCALAR_FMT = {GGUF_UINT8: "<B", GGUF_INT8: "<b", GGUF_UINT16: "<H", GGUF_INT16: "<h", GGUF_UINT32: "<I",
               GGUF_INT32: "<i", GGUF_FLOAT32: "<f", GGUF_BOOL: "<?", GGUF_UINT64: "<Q", GGUF_INT64: "<q",
               GGUF_FLOAT64: "<d"}
_ARRAY_DTYPE = {GGUF_UINT8: "<u1", GGUF_INT8: "<i1", GGUF_UINT16: "<u2", GGUF_INT16: "<i2", GGUF_UINT32: "<u4",
                GGUF_INT32: "<i4", GGUF_FLOAT32: "<f4", GGUF_BOOL: "<u1", GGUF_UINT64: "<u8", GGUF_INT64: "<i8",
                GGUF_FLOAT64: "<f8"}
_INT_TYPES = {GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16, GGUF_UINT32, GGUF_INT32, GGUF_UINT64, GGUF_INT64}

# ggml tensor types this module knows without the gguf package (ggml.h). F8_E4M3 is newer than gguf 0.19.
GGML_F32, GGML_F16, GGML_IQ4_NL, GGML_BF16, GGML_F8_E4M3 = 0, 1, 20, 30, 43
_OWN_TYPES = {GGML_F32: ("F32", 1, 4), GGML_F16: ("F16", 1, 2), GGML_IQ4_NL: ("IQ4_NL", 32, 18),
              GGML_BF16: ("BF16", 1, 2), GGML_F8_E4M3: ("F8_E4M3", 1, 1)}

_SPLIT_RE = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
_PER_HEAD_RE = re.compile(r"^ple_ngram_embd\.\d+\.weight$")
_HAVE_PREAD = hasattr(os, "pread")                # POSIX; Windows falls back to a lock around seek + read


class EngramError(ValueError):
    """The file has no usable engram table, or llama.cpp would refuse it."""


# ====================================================================================================== GGUF files

@dataclass
class KV:
    """One metadata value. Numeric arrays are numpy arrays in their stored type (UINT64 stays exact); `type` and
    `subtype` are GGUF value types, so callers can apply llama.cpp's type rules."""
    type: int
    value: Any
    subtype: int | None = None
    count: int = 1

    def type_name(self) -> str:
        name = _GGUF_TYPE_NAMES[self.type] if 0 <= self.type < len(_GGUF_TYPE_NAMES) else str(self.type)
        if self.type == GGUF_ARRAY and self.subtype is not None:
            sub = _GGUF_TYPE_NAMES[self.subtype] if 0 <= self.subtype < len(_GGUF_TYPE_NAMES) else str(self.subtype)
            return f"ARRAY[{sub}]"
        return name


@dataclass
class TensorLoc:
    """Where one tensor's bytes are. `shape` is in ggml order (ne0, the row width, first)."""
    name: str
    ggml_type: int
    shape: tuple[int, ...]
    offset: int                    # absolute byte offset of the data in its file
    file: "GGUFIndex" = field(repr=False)
    type_field_pos: int | None = None   # byte offset of the type id in the header (the test fixture patches it)


class GGUFIndex:
    """The header of one GGUF file: metadata and tensor locations, without touching the tensor data.

    `GGUFIndex.open(path)` parses the header itself, so it works on files whose tensor types the installed gguf
    package doesn't know yet (an FP8 table, type 43, makes gguf 0.19's GGUFReader fail). `GGUFIndex.from_reader`
    wraps a `gguf.GGUFReader` you already have. Long tokenizer string arrays are skipped (their length is kept).

    `read` is safe to call from several threads at once (Periscope's server shares one cached spec between
    requests): each read names its own file position (`os.pread`), so one thread can't move another's.
    """

    def __init__(self, path: str | None, kv: dict[str, KV], tensors: dict[str, TensorLoc], version: int = 3,
                 alignment: int = 32, reader: Any = None):
        self.path = path
        self.kv = kv
        self.tensors = tensors
        self.version = version
        self.alignment = alignment
        self._reader = reader
        self._fh = None
        self._lock = threading.Lock()

    def __repr__(self):
        return f"GGUFIndex({self.path!r}, {len(self.kv)} keys, {len(self.tensors)} tensors)"

    def __getstate__(self):                       # copy/pickle without the open handle and the lock
        state = self.__dict__.copy()
        state["_fh"] = None
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ open
    @classmethod
    def open(cls, path: str | os.PathLike) -> "GGUFIndex":
        path = str(path)
        with open(path, "rb", buffering=1 << 20) as f:
            def take(n: int) -> bytes:
                b = f.read(n)
                if len(b) != n:
                    raise EngramError(f"{path}: truncated GGUF header")
                return b

            def u32() -> int:
                return struct.unpack("<I", take(4))[0]

            def u64() -> int:
                return struct.unpack("<Q", take(8))[0]

            def string() -> str:
                return take(u64()).decode("utf-8", errors="replace")

            def value(vt: int, key: str, depth: int = 0) -> KV:
                if vt in _SCALAR_FMT:
                    fmt = _SCALAR_FMT[vt]
                    return KV(vt, struct.unpack(fmt, take(struct.calcsize(fmt)))[0])
                if vt == GGUF_STRING:
                    return KV(vt, string())
                if vt != GGUF_ARRAY or depth > 2:
                    raise EngramError(f"{path}: unknown GGUF value type {vt} for key {key!r}")
                st, n = u32(), u64()
                if st in _ARRAY_DTYPE:
                    dt = np.dtype(_ARRAY_DTYPE[st])
                    arr = np.frombuffer(take(n * dt.itemsize), dtype=dt).copy()
                    if st == GGUF_BOOL:
                        arr = arr.astype(bool)
                    return KV(vt, arr, st, n)
                if st == GGUF_STRING:
                    if key.startswith("tokenizer.") and n > 4096:
                        for _ in range(n):           # skip, keep the count
                            f.seek(u64(), 1)
                        return KV(vt, None, st, n)
                    return KV(vt, [string() for _ in range(n)], st, n)
                if st == GGUF_ARRAY:
                    return KV(vt, [value(GGUF_ARRAY, key, depth + 1).value for _ in range(n)], st, n)
                raise EngramError(f"{path}: unknown GGUF array element type {st} for key {key!r}")

            if take(4) != b"GGUF":
                raise EngramError(f"{path} is not a GGUF file")
            version = u32()
            if version > 0xFFFF:
                raise EngramError(f"{path}: big-endian GGUF files are not supported")
            if version < 2:
                raise EngramError(f"{path}: GGUF version {version} is too old")
            n_tensors, n_kv = u64(), u64()
            if n_kv > 10_000_000 or n_tensors > 10_000_000:
                raise EngramError(f"{path}: implausible GGUF header ({n_kv} keys, {n_tensors} tensors)")
            kv: dict[str, KV] = {}
            for _ in range(n_kv):
                key = string()
                kv[key] = value(u32(), key)
            infos = []
            for _ in range(n_tensors):
                name = string()
                nd = u32()
                if nd > 8:
                    raise EngramError(f"{path}: tensor {name!r} has {nd} dimensions")
                dims = tuple(u64() for _ in range(nd))
                while len(dims) > 1 and dims[-1] == 1:       # llama-quantize pads every tensor to four dimensions
                    dims = dims[:-1]
                tpos = f.tell()
                ttype, rel = u32(), u64()
                infos.append((name, ttype, dims, rel, tpos))
            end = f.tell()
        align = int(kv["general.alignment"].value) if "general.alignment" in kv else 32
        if align <= 0:
            raise EngramError(f"{path}: bad general.alignment {align}")
        data_start = (end + align - 1) // align * align
        idx = cls(path, kv, {}, version, align)
        for name, ttype, dims, rel, tpos in infos:
            idx.tensors[name] = TensorLoc(name, ttype, dims, data_start + rel, idx, tpos)
        return idx

    @classmethod
    def from_reader(cls, reader: Any) -> "GGUFIndex":
        """Wrap a `gguf.GGUFReader` (its memory map is used for reading rows)."""
        kv: dict[str, KV] = {}
        for key, fld in reader.fields.items():
            if key.startswith("GGUF.") or not fld.types:
                continue
            vt = int(fld.types[0])
            if vt == GGUF_ARRAY:
                st = int(fld.types[1]) if len(fld.types) > 1 else None
                if st == GGUF_STRING:
                    val = [bytes(fld.parts[i]).decode("utf-8", errors="replace") for i in fld.data]
                elif st in _ARRAY_DTYPE:
                    val = np.array([fld.parts[i][0] for i in fld.data], dtype=np.dtype(_ARRAY_DTYPE[st]))
                    if st == GGUF_BOOL:
                        val = val.astype(bool)
                else:
                    val = None
                kv[key] = KV(vt, val, st, len(fld.data))
            elif vt == GGUF_STRING:
                kv[key] = KV(vt, bytes(fld.parts[fld.data[0]]).decode("utf-8", errors="replace"))
            else:
                kv[key] = KV(vt, fld.parts[fld.data[0]][0].item())
        path = getattr(getattr(reader, "data", None), "filename", None) or getattr(reader, "path", None)
        idx = cls(str(path) if path else None, kv, {}, alignment=int(getattr(reader, "alignment", 32)), reader=reader)
        for t in reader.tensors:
            idx.tensors[t.name] = TensorLoc(t.name, int(t.tensor_type), tuple(int(x) for x in t.shape),
                                            int(t.data_offset), idx)
        return idx

    # ------------------------------------------------------------------ data
    def read(self, offset: int, n: int) -> bytes:
        """`n` bytes at absolute file offset `offset`. Thread-safe."""
        if self._reader is not None:
            b = bytes(self._reader.data[offset:offset + n])      # a memory map: slicing has no shared position
        else:
            if self.path is None:
                raise EngramError("this GGUF index has no file to read from")
            b = self._read_file(offset, n)
        if len(b) != n:
            raise EngramError(f"{self.path}: tried to read {n} bytes at {offset}, file is too short")
        return b

    def _read_file(self, offset: int, n: int) -> bytes:
        with self._lock:                          # the lazy open, and seek + read where there is no pread
            if self._fh is None:
                self._fh = open(self.path, "rb", buffering=0)
            fh = self._fh
            if not _HAVE_PREAD:
                fh.seek(offset)
                return fh.read(n)
        fd, chunks, got = fh.fileno(), [], 0
        while got < n:                            # pread may return fewer bytes than asked; stop at end of file
            b = os.pread(fd, n - got, offset + got)
            if not b:
                break
            chunks.append(b)
            got += len(b)
        return b"".join(chunks)

    def close(self):
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def arch(self) -> str | None:
        v = self.kv.get("general.architecture")
        return v.value if v is not None and v.type == GGUF_STRING else None

    def split_no(self) -> int | None:
        v = self.kv.get("split.no")
        return int(v.value) if v is not None and v.type in _INT_TYPES else None

    def split_count(self) -> int:
        """How many files the model is split into (`split.count`), 1 for a single-file model."""
        v = self.kv.get("split.count")
        return int(v.value) if v is not None and v.type in _INT_TYPES and int(v.value) > 0 else 1

    def is_table_only(self) -> bool:
        """llama.cpp's `is_ple_only`: the file holds exactly one tensor, the PLE table. Loaded next to a model
        (`--shard`), such a file replaces the model's own table."""
        return len(self.tensors) == 1 and TABLE_TENSOR in self.tensors


def split_paths(path: str | os.PathLike) -> tuple[list[str], list[str]]:
    """All shard paths of a split model (llama.cpp names them `<stem>-00001-of-00003.gguf`), and the missing ones.
    A path that isn't a shard name comes back alone."""
    p = Path(path)
    m = _SPLIT_RE.match(p.name)
    if not m:
        return [str(p)], []
    count = int(m.group("count"))
    found, missing = [], []
    for i in range(1, count + 1):
        q = p.with_name(f"{m.group('stem')}-{i:05d}-of-{count:05d}.gguf")
        (found if q.exists() else missing).append(str(q))
    return found, missing


def open_gguf(source: Any) -> tuple[list[GGUFIndex], list[str]]:
    """Turn whatever describes a model's files into GGUF indexes, plus the shard paths that are missing.

    Accepts: a path (a shard path brings in its sibling shards), a `gguf.GGUFReader`, Periscope's `GGUFFile`
    (gguf_io), a `GGUFIndex`, an object listing its files in `.indexes`, `.readers`, `.files`, `.shards`, `.parts`
    or `.paths` (such as a GGUF set of split files), or a list of any of these. The same file given twice is kept once.
    """
    out: list[GGUFIndex] = []
    missing: list[str] = []
    seen: set[str] = set()

    def add(idx: GGUFIndex):
        key = os.path.realpath(idx.path) if idx.path else f"id:{id(idx)}"
        if key not in seen:
            seen.add(key)
            out.append(idx)

    def walk(s: Any, depth: int = 0):
        if depth > 4:
            raise TypeError("GGUF source is nested too deeply")
        if s is None:
            return
        if isinstance(s, GGUFIndex):
            add(s)
        elif isinstance(s, (str, os.PathLike)):
            found, miss = split_paths(s)
            missing.extend(m for m in miss if m not in missing)
            for p in found:
                if os.path.realpath(p) not in seen:
                    add(GGUFIndex.open(p))
        elif hasattr(s, "fields") and hasattr(s, "tensors"):
            add(GGUFIndex.from_reader(s))
        elif hasattr(s, "reader") and hasattr(getattr(s, "reader"), "fields"):
            add(GGUFIndex.from_reader(s.reader))
        elif isinstance(s, (list, tuple)):
            for x in s:
                walk(x, depth + 1)
        else:
            for attr in ("indexes", "readers", "files", "shards", "parts", "paths"):
                v = getattr(s, attr, None)
                if v is not None and not callable(v):
                    walk(list(v), depth + 1)
                    return
            if isinstance(s, Iterable):
                walk(list(s), depth + 1)
                return
            raise TypeError(f"don't know how to read GGUF files from {type(s).__name__}")

    walk(source)
    if not out:
        if missing:
            raise FileNotFoundError(f"none of the model's files exist: {', '.join(missing)}")
        raise EngramError("no GGUF files given")
    return out, missing


def _meta_index(indexes: list[GGUFIndex]) -> GGUFIndex:
    """The model's main file, which llama.cpp takes the metadata from: the first shard (`split.no` 0), else the first
    file that names an architecture, else simply the first file. A table-only file (an overlay meant for --shard)
    is passed over while there is another candidate, so the order the files are given in doesn't matter."""
    tests = (lambda i: i.split_no() == 0 and not i.is_table_only(), lambda i: bool(i.arch()) and not i.is_table_only(),
             lambda i: i.split_no() == 0, lambda i: bool(i.arch()))
    for ok in tests:
        hit = next((i for i in indexes if ok(i)), None)
        if hit is not None:
            return hit
    return indexes[0]


def _partition(indexes: list[GGUFIndex], meta: GGUFIndex) -> tuple[list[GGUFIndex], list[GGUFIndex]]:
    """(the model's own files, extra files), as llama.cpp's loader sees them: the model's own files are `meta` and
    the other shards of its numbered split set (matched by file name, like llama_get_list_splits, so shards may sit
    in different folders); everything else is an extra, loaded after them in the order given."""
    n_split = meta.split_count()
    names: set[str] | None = None
    if n_split > 1 and meta.path:
        m = _SPLIT_RE.match(Path(meta.path).name)
        if m and int(m.group("count")) == n_split:
            names = {f"{m.group('stem')}-{k:05d}-of-{n_split:05d}.gguf" for k in range(1, n_split + 1)}

    def own(i: GGUFIndex) -> bool:
        if i is meta:
            return True
        if n_split <= 1:
            return False
        if names is not None and i.path:
            return Path(i.path).name in names
        return i.split_no() is not None and i.split_count() == n_split      # no file names to go by

    backbone = sorted((i for i in indexes if own(i)), key=lambda i: (i is not meta, i.split_no() or 0))
    return backbone, [i for i in indexes if not own(i)]


def _is_engram_tensor(name: str) -> bool:
    return name in (TABLE_TENSOR, TABLE_SCALE_TENSOR) or bool(_PER_HEAD_RE.match(name))


def _resolve_tensors(indexes: list[GGUFIndex], meta: GGUFIndex | None = None
                     ) -> tuple[dict[str, TensorLoc], list[str], list[tuple[str, str]]]:
    """Which file each tensor is loaded from, by llama.cpp's rules (src/llama-model-loader.cpp, the split loop).

    The model's own files come first; a tensor in two of them is refused. Then each extra file: if it holds only
    `per_layer_token_embd.weight` (`GGUFIndex.is_table_only`), its table replaces the model's own ("an external PLE
    table replaces the one in the model, if any"), but never another extra's; any other repeated tensor is refused.
    The model's `per_layer_token_embd.scale` stays, so llama.cpp multiplies the replacement table by it.

    Returns (name -> TensorLoc, notes about replaced tables, refused duplicates as (name, message)). For a refused
    duplicate the first file's tensor is kept in the map, so a caller that only warns still reads something defined.
    """
    meta = meta if meta is not None else _meta_index(indexes)
    backbone, extras = _partition(indexes, meta)
    own_files = {id(i) for i in backbone}
    out: dict[str, TensorLoc] = {}
    notes: list[str] = []
    refused: list[tuple[str, str]] = []
    for i in backbone:
        for name, t in i.tensors.items():
            if name in out:
                refused.append((name, f"tensor {name!r} is in both {out[name].file.path} and {i.path}; llama.cpp "
                                      "refuses a model with duplicated tensors"))
            else:
                out[name] = t
    for i in extras:
        replaces = i.is_table_only()
        for name, t in i.tensors.items():
            if name in out:
                if not replaces or id(out[name].file) not in own_files:
                    why = ("only a file holding nothing but the table may replace a tensor" if not replaces else
                           "a table file may replace only the model's own table, not another extra file's")
                    refused.append((name, f"tensor {name!r} is in both {out[name].file.path} and {i.path}; {why} "
                                          "(llama.cpp refuses this as a duplicated tensor)"))
                    continue
                notes.append(f"{name} in {i.path} replaces the one in {out[name].file.path}, as llama.cpp does for "
                             "a table-only file loaded with --shard")
            out[name] = t
    return out, notes, refused


def _settle_duplicates(refused: list[tuple[str, str]], soft=None):
    """Refused duplicates of the engram's own tensors always raise (which rows llama.cpp reads would be unknown);
    others go to `soft` (raise when strict, warn when lenient), or are logged when there is no `soft`."""
    for name, msg in refused:
        if _is_engram_tensor(name):
            raise EngramError(msg)
    for name, msg in refused:
        if soft is not None:
            soft(msg)
        else:
            log.warning("engram: %s", msg)


def ggml_type_info(type_id: int) -> tuple[str, int, int]:
    """(name, values per block, bytes per block) for a ggml tensor type id."""
    try:
        from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
        q = GGMLQuantizationType(type_id)
        bs, ts = GGML_QUANT_SIZES[q]
        return q.name, int(bs), int(ts)
    except (ImportError, ValueError, KeyError):
        pass
    if type_id in _OWN_TYPES:
        return _OWN_TYPES[type_id]
    raise EngramError(f"unknown ggml tensor type id {type_id}")


# ====================================================================================================== the spec

@dataclass
class EngramSpec:
    """The engram's addressing constants and table location for one model, as llama.cpp loads them.

    Build it with `EngramSpec.from_gguf(path_or_reader_or_list)`. `row_ids` only needs the constants (a spec saved
    with `to_dict` and restored with `from_dict` works); `read_rows` also needs the files.
    """
    arch: str
    layer: int                       # the one layer that reads the table (0-based, from <arch>.ple.layers)
    ngram_size: int                  # longest n-gram hashed; orders 2..ngram_size are each hashed
    heads_per_ngram: int             # heads per order
    multipliers: tuple[int, ...]     # the first ngram_size of <arch>.ple.layer_multipliers (unsigned 64-bit)
    head_offsets: tuple[int, ...]    # first global row of each head
    head_vocab_sizes: tuple[int, ...]  # rows owned by each head
    eos_token_id: int
    image_token_id: int = 0          # 0 = the file has none; image positions then hash as EOS
    row_width: int = 0               # values per row (<arch>.embedding_length_per_layer_input)
    conv_kernel: int = 0
    block_count: int | None = None
    table_name: str | None = None    # the table tensor, None if not in the files given
    table_type: int | None = None    # ggml type id of the table
    table_type_name: str | None = None
    table_rows: int | None = None
    table_scale: float | None = None  # per_layer_token_embd.scale; llama.cpp multiplies it in after the gather
    layout: str = "none"             # "merged" (llama.cpp's one table), "per_head" (ENGRAFT fork) or "none"
    files: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    _sources: list = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        _normalise(self)
        _check_hard(self)

    # ------------------------------------------------------------------ derived
    @property
    def n_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def embd_token(self) -> int:
        """The id hashed at image (embedding) positions: the image token, or EOS if the file has none."""
        return self.image_token_id if self.image_token_id != 0 else self.eos_token_id

    @property
    def head_orders(self) -> tuple[int, ...]:
        """The n-gram order each head hashes (2 for the first `heads_per_ngram` heads, then 3, ...)."""
        return tuple(2 + h // self.heads_per_ngram for h in range(self.n_heads))

    @property
    def rows_needed(self) -> int:
        """One past the highest row any head can read."""
        return max(o + v for o, v in zip(self.head_offsets, self.head_vocab_sizes))

    @property
    def address_fingerprint(self) -> str:
        """Same fingerprint, same rows for the same tokens. Two files (another quantisation, a fine-tune that kept
        the hash) with equal fingerprints address identically; what is stored in the rows can still differ."""
        d = {"arch": self.arch, "ngram_size": self.ngram_size, "heads_per_ngram": self.heads_per_ngram,
             "multipliers": list(self.multipliers), "head_offsets": list(self.head_offsets),
             "head_vocab_sizes": list(self.head_vocab_sizes), "eos": self.eos_token_id, "embd": self.embd_token}
        h = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
        return f"{self.arch}-ple:{h}"

    def head_of_row(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """(head, local index) for global row ids; head is -1 for padding rows no head reads. If heads overlap
        (a corrupt file read with strict=False), a row is given to the last head that owns it."""
        r = _as_row_ids(rows)
        head = np.full(r.shape, -1, dtype=np.int64)
        local = np.full(r.shape, -1, dtype=np.int64)
        for h, (o, v) in enumerate(zip(self.head_offsets, self.head_vocab_sizes)):
            m = (r >= o) & (r < o + v)
            head[m] = h
            local[m] = r[m] - o
        return head, local

    def summary(self) -> dict:
        return {"arch": self.arch, "layer": self.layer, "ngram_size": self.ngram_size,
                "heads_per_ngram": self.heads_per_ngram, "n_heads": self.n_heads, "row_width": self.row_width,
                "rows_needed": self.rows_needed, "table": self.table_name, "table_type": self.table_type_name,
                "table_rows": self.table_rows, "table_scale": self.table_scale, "layout": self.layout,
                "eos_token_id": self.eos_token_id, "image_token_id": self.image_token_id,
                "address_fingerprint": self.address_fingerprint, "files": list(self.files),
                "warnings": list(self.warnings)}

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if not k.startswith("_")}
        for k in ("multipliers", "head_offsets", "head_vocab_sizes", "files", "warnings"):
            d[k] = list(d[k])
        d["address_fingerprint"] = self.address_fingerprint
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EngramSpec":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and not k.startswith("_")}
        for k in ("multipliers", "head_offsets", "head_vocab_sizes", "files", "warnings"):
            if k in known:
                known[k] = tuple(known[k])            # values are checked (integers only) in __post_init__
        spec = cls(**known)
        _check_overlap(spec, soft=lambda msg: log.warning("engram spec: %s", msg))
        return spec

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_gguf(cls, source: Any, *, strict: bool = True, arch: str | None = None) -> "EngramSpec":
        """Read the engram constants and find the table in a model's GGUF file(s).

        `source` is anything `open_gguf` accepts: a path (a shard path pulls in its siblings), a `gguf.GGUFReader`,
        Periscope's `GGUFFile`, or a list of these (for example the model plus a separate table file written with
        the converter's `--ple-only`). Metadata comes from the first shard (`split.no` 0), as in llama.cpp. The
        table is taken from the file llama.cpp would load it from: a table-only extra file replaces the model's
        own table (see the module docstring), and `warnings` says so.

        Every check llama.cpp makes while loading (src/models/qwen4exp.cpp `load_arch_hparams` and
        `load_arch_tensors`, src/llama-model-loader.cpp `get_arr` and its duplicated-tensor rule) raises
        `EngramError` here too. With `strict=False` the metadata type checks, the head-overlap check (added after
        tag b12973), the architecture check and duplicated tensors that are not the engram's own become warnings;
        checks without which the addresses or the table would be undefined still raise. All shards missing raises
        FileNotFoundError; some missing is a warning.
        """
        indexes, missing = open_gguf(source)
        warnings: list[str] = []
        if missing:
            warnings.append(f"missing shard files: {', '.join(missing)}")
        meta = _meta_index(indexes)
        if meta.split_no() != 0 and meta.arch() is None:
            raise EngramError("none of the given files has general.architecture (is the first shard missing?)")
        arch = arch or meta.arch()

        def soft(msg: str):
            if strict:
                raise EngramError(msg)
            warnings.append(msg)
            log.warning("engram spec: %s", msg)

        if arch != ARCH:
            soft(f"This is a {arch} model. The rows of an n-gram table can be worked out for Qwen4 35B-A3B; nearly every other "
                 f"model has no such table. (By its code: only {ARCH}'s PLE hash is ported; deepseek41's Engram uses a token map "
                 "and per-layer hash sets.)")
        pre = f"{arch}."

        def kv(name: str, required: bool = True) -> KV | None:
            v = meta.kv.get(pre + name)
            if v is None and required:
                raise EngramError(f"{pre + name} is missing")
            return v

        def u32(name: str, required: bool = True) -> int | None:
            v = kv(name, required)
            if v is None:
                return None
            if v.type not in _INT_TYPES:
                raise EngramError(f"{pre + name} is {v.type_name()}, not an integer")
            if v.type != GGUF_UINT32:
                soft(f"{pre + name} is {v.type_name()}; llama.cpp requires UINT32")
            return int(v.value)

        def arr(name: str, allowed: set[int], need: str, n_min: int, n_max: int) -> list[int]:
            v = kv(name)
            if v.type != GGUF_ARRAY or v.subtype not in _INT_TYPES or v.value is None:
                raise EngramError(f"{pre + name} is {v.type_name()}, not an integer array")
            if v.subtype not in allowed:
                soft(f"{pre + name} is {v.type_name()}; llama.cpp requires {need}")
            vals = [int(x) for x in v.value]
            if len(vals) < n_min:
                raise EngramError(f"{pre + name} has {len(vals)} entries, but at least {n_min} are required")
            if len(vals) > n_max:
                soft(f"{pre + name} has {len(vals)} entries; llama.cpp allows at most {n_max}")
            return vals

        # qwen4exp.cpp load_arch_hparams, PLE block
        if kv("ple.layers", required=False) is None:
            raise EngramError(f"{pre}ple.layers is missing: this model has no n-gram hash table (engram)")
        layers = arr("ple.layers", {GGUF_UINT32, GGUF_INT32}, "INT32 or UINT32", 1, 1 << 30)
        if len(layers) != 1:
            raise EngramError(f"{pre}ple.layers lists {len(layers)} layers, but only one PLE layer is supported")
        block_count = u32("block_count", required=False)
        if block_count is not None and not 0 <= layers[0] < block_count:
            raise EngramError(f"PLE layer {layers[0]} is out of range")
        ngram_size = u32("ple.ngram_size")
        heads_per_ngram = u32("ple.heads_per_ngram")
        conv_kernel = u32("ple.conv_kernel")
        eos = u32("ple.eos_token_id")
        image = u32("ple.image_token_id", required=False) or 0
        row_width = u32("embedding_length_per_layer_input")
        if conv_kernel == 0:
            raise EngramError(f"{pre}ple.conv_kernel must be greater than zero, got 0")
        if row_width == 0:
            raise EngramError(f"{pre}embedding_length_per_layer_input must be greater than zero, got 0")
        if ngram_size < 2 or ngram_size > LLAMA_MAX_PLE_NGRAM:
            raise EngramError(f"PLE n-gram size {ngram_size} is out of range")
        n_heads = (ngram_size - 1) * heads_per_ngram
        if n_heads == 0 or n_heads > LLAMA_MAX_PLE_HEADS:
            raise EngramError(f"PLE head count {n_heads} is out of range")
        mult = arr("ple.layer_multipliers", {GGUF_UINT64}, "UINT64", ngram_size, LLAMA_MAX_PLE_NGRAM)
        offsets = arr("ple.head_offsets", {GGUF_UINT64}, "UINT64", n_heads, LLAMA_MAX_PLE_HEADS)
        vocabs = arr("ple.head_vocab_sizes", {GGUF_UINT64}, "UINT64", n_heads, LLAMA_MAX_PLE_HEADS)
        spec = cls(arch=arch, layer=layers[0], ngram_size=ngram_size, heads_per_ngram=heads_per_ngram,
                   multipliers=tuple(mult[:ngram_size]), head_offsets=tuple(offsets[:n_heads]),
                   head_vocab_sizes=tuple(vocabs[:n_heads]), eos_token_id=eos, image_token_id=image,
                   row_width=row_width, conv_kernel=conv_kernel, block_count=block_count)
        _check_overlap(spec, soft)
        _check_layer_kind(meta, pre, spec, warnings)

        # qwen4exp.cpp load_arch_tensors: the table and its optional scale, from the file llama.cpp would load it from
        _find_table(spec, indexes, meta, warnings, soft)
        spec.files = tuple(i.path or "<reader>" for i in indexes)
        spec.warnings = tuple(warnings)
        spec._sources = indexes
        return spec


def _as_int(name: str, x: Any) -> int:
    """A plain Python int from an int, a numpy integer, or a float holding an exact integer below 2^53. Anything
    else raises: a hash constant rounded through a float would give wrong addresses without any error."""
    if isinstance(x, (bool, np.bool_)):
        raise EngramError(f"{name} must be an integer, got {x!r}")
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, (float, np.floating)) and float(x).is_integer() and abs(float(x)) < 2**53:
        return int(x)
    raise EngramError(f"{name} must be an integer, got {x!r}")


def _normalise(spec: EngramSpec):
    """Turn numpy scalars (natural when a spec is built by hand from arrays) into plain Python values, so the
    fingerprint, summary() and atlas can be written as JSON."""
    for k in ("layer", "ngram_size", "heads_per_ngram", "eos_token_id", "image_token_id", "row_width", "conv_kernel"):
        setattr(spec, k, _as_int(k, getattr(spec, k)))
    for k in ("block_count", "table_type", "table_rows"):
        if getattr(spec, k) is not None:
            setattr(spec, k, _as_int(k, getattr(spec, k)))
    for k in ("multipliers", "head_offsets", "head_vocab_sizes"):
        setattr(spec, k, tuple(_as_int(k, x) for x in getattr(spec, k)))
    if spec.table_scale is not None:
        spec.table_scale = float(spec.table_scale)
    spec.arch = str(spec.arch)
    spec.files = tuple(str(f) for f in spec.files)
    spec.warnings = tuple(str(w) for w in spec.warnings)


def _check_hard(spec: EngramSpec):
    """The checks of load_arch_hparams without which the addresses are undefined; always errors."""
    if not 2 <= spec.ngram_size <= LLAMA_MAX_PLE_NGRAM:
        raise EngramError(f"PLE n-gram size {spec.ngram_size} is out of range")
    if spec.heads_per_ngram < 1 or spec.n_heads > LLAMA_MAX_PLE_HEADS:
        raise EngramError(f"PLE head count {spec.n_heads} is out of range")
    if len(spec.multipliers) < spec.ngram_size:
        raise EngramError(f"{len(spec.multipliers)} multipliers for n-gram size {spec.ngram_size}")
    if any(not 0 <= int(m) < 1 << 64 for m in spec.multipliers):
        raise EngramError("PLE multipliers must be unsigned 64-bit integers")
    if len(spec.head_offsets) < spec.n_heads or len(spec.head_vocab_sizes) < spec.n_heads:
        raise EngramError(f"head offsets / vocab sizes do not cover {spec.n_heads} heads")
    for h in range(spec.n_heads):
        o, v = spec.head_offsets[h], spec.head_vocab_sizes[h]
        if v <= 0 or o < 0 or o > INT32_MAX or v > INT32_MAX or o + v > INT32_MAX:
            raise EngramError(f"PLE head {h} range does not fit the int32 row index")
    if not 0 <= spec.eos_token_id <= INT32_MAX or not 0 <= spec.image_token_id <= INT32_MAX:
        raise EngramError("PLE EOS / image token ids must fit llama_token (int32)")


def _check_overlap(spec: EngramSpec, soft=None):
    """Each head owns its own rows (load_arch_hparams, added after tag b12973); `soft` decides how it fails."""
    for a in range(spec.n_heads):
        for b in range(a + 1, spec.n_heads):
            oa, va, ob, vb = spec.head_offsets[a], spec.head_vocab_sizes[a], spec.head_offsets[b], spec.head_vocab_sizes[b]
            if oa < ob + vb and ob < oa + va:
                msg = (f"PLE heads {a} and {b} have overlapping row ranges [{oa}, {oa + va}) and [{ob}, {ob + vb}); "
                       "the PLE metadata is corrupt (integers rounded through a float type during conversion?)")
                if soft is None:
                    raise EngramError(msg)
                soft(msg)


def _check_layer_kind(meta: GGUFIndex, pre: str, spec: EngramSpec, warnings: list[str]):
    """llama.cpp also refuses a PLE layer that isn't a linear-attention layer. Not needed for addressing, so this
    only warns, and only when the file says enough to decide."""
    if spec.block_count is None:
        return
    nextn = meta.kv.get(pre + "nextn_predict_layers")
    n_layer = spec.block_count - (int(nextn.value) if nextn is not None and nextn.type in _INT_TYPES else 0)
    rec = meta.kv.get(pre + "attention.recurrent_layers")
    il = spec.layer
    if rec is not None:
        if rec.type == GGUF_ARRAY and rec.value is not None and len(rec.value) > il:
            is_recr = bool(rec.value[il])
        elif rec.type != GGUF_ARRAY:
            is_recr = bool(rec.value)
        else:
            return
    else:
        fai = meta.kv.get(pre + "full_attention_interval")
        interval = int(fai.value) if fai is not None and fai.type in _INT_TYPES else 4
        if interval == 0:
            return
        is_recr = il < n_layer and (il + 1) % interval != 0
    if not is_recr:
        warnings.append(f"PLE layer {il} is not a linear attention layer; llama.cpp will refuse this file")


def _check_merged_table(spec: EngramSpec, t: TensorLoc) -> str:
    """llama.cpp's checks on the one-table layout (load_arch_tensors); returns the ggml type name."""
    where = f" in {t.file.path}" if t.file.path else ""
    if len(t.shape) != 2 or t.shape[0] != spec.row_width:
        raise EngramError(f"{TABLE_TENSOR}{where} has shape {list(t.shape)}, expected [{spec.row_width}, rows]")
    if t.shape[1] < spec.rows_needed:
        raise EngramError(f"{TABLE_TENSOR}{where} has {t.shape[1]} rows, too few for the PLE head ranges "
                          f"({spec.rows_needed})")
    name, bs, _ = ggml_type_info(t.ggml_type)
    if spec.row_width % bs:
        raise EngramError(f"row width {spec.row_width} is not a multiple of {name}'s block size {bs}")
    return name


def _check_head_table(spec: EngramSpec, h: int, th: TensorLoc | None) -> TensorLoc:
    """The per-head layout's checks: head h's tensor exists and is [row_width, head_vocab_sizes[h]]."""
    name = PER_HEAD_TENSOR.format(h=h)
    if th is None:
        raise EngramError(f"per-head table: {name} is missing")
    if len(th.shape) != 2 or th.shape[0] != spec.row_width or th.shape[1] != spec.head_vocab_sizes[h]:
        where = f" in {th.file.path}" if th.file.path else ""
        raise EngramError(f"{name}{where} has shape {list(th.shape)}, expected "
                          f"[{spec.row_width}, {spec.head_vocab_sizes[h]}]")
    tname, bs, _ = ggml_type_info(th.ggml_type)
    if spec.row_width % bs:
        raise EngramError(f"row width {spec.row_width} is not a multiple of {tname}'s block size {bs}")
    return th


def _read_scale(s: TensorLoc) -> float:
    if s.ggml_type != GGML_F32 or int(np.prod(s.shape)) != 1:
        raise EngramError(f"{TABLE_SCALE_TENSOR} must be F32 with one value")
    return float(np.frombuffer(s.file.read(s.offset, 4), dtype="<f4")[0])


def _find_table(spec: EngramSpec, indexes: list[GGUFIndex], meta: GGUFIndex, warnings: list[str], soft):
    tensors, notes, refused = _resolve_tensors(indexes, meta)
    _settle_duplicates(refused, soft)
    warnings.extend(notes)

    t = tensors.get(TABLE_TENSOR)
    if t is not None:
        name = _check_merged_table(spec, t)
        spec.layout, spec.table_name, spec.table_type, spec.table_type_name = "merged", TABLE_TENSOR, t.ggml_type, name
        spec.table_rows = int(t.shape[1])
        s = tensors.get(TABLE_SCALE_TENSOR)
        if s is not None:
            spec.table_scale = _read_scale(s)
            backbone, _ = _partition(indexes, meta)
            if not any(t.file is i for i in backbone):        # an extra file's table replaced the model's own
                warnings.append(f"the table in {t.file.path} is multiplied by the model's {TABLE_SCALE_TENSOR} "
                                f"({spec.table_scale}) in {s.file.path}, as llama.cpp does")
        return

    if tensors.get(PER_HEAD_TENSOR.format(h=0)) is not None:
        types = set()
        for h in range(spec.n_heads):
            types.add(_check_head_table(spec, h, tensors.get(PER_HEAD_TENSOR.format(h=h))).ggml_type)
        spec.layout, spec.table_name = "per_head", PER_HEAD_TENSOR
        spec.table_rows = spec.rows_needed
        if len(types) == 1:
            spec.table_type = types.pop()
            spec.table_type_name = ggml_type_info(spec.table_type)[0]
        else:
            warnings.append(f"per-head table tensors have mixed types {sorted(types)}")
        warnings.append("table uses the per-head layout of the ENGRAFT llama.cpp fork, not upstream llama.cpp's "
                        f"single {TABLE_TENSOR}")
        return

    warnings.append(f"no {TABLE_TENSOR} in the files given (a file converted with --no-ple keeps only the "
                    "metadata: pass the table's GGUF too to read rows)")


# ====================================================================================================== addresses

def _as_tokens(token_ids) -> np.ndarray:
    t = np.asarray(token_ids)
    if t.ndim != 1:
        raise ValueError(f"token_ids must be one sequence (1-D), got shape {t.shape}")
    if t.size == 0:
        return np.zeros(0, dtype=np.int64)
    if not np.issubdtype(t.dtype, np.integer):
        if np.issubdtype(t.dtype, np.floating) and np.all(np.floor(t) == t):
            t = t.astype(np.int64)
        else:
            raise ValueError("token ids must be integers")
    t = t.astype(np.int64)
    if t.min() < 0 or t.max() > INT32_MAX:
        raise ValueError("token ids must be in 0 .. 2^31-1 (llama_token is int32)")
    return t


def ngram_contexts(spec: EngramSpec, token_ids, embd_mask=None) -> np.ndarray:
    """int64 [T, ngram_size]: what each position hashes. Column 0 is the position's own token, column s the token s
    places back, after llama.cpp's window rules.

    Port of the window loop in src/models/qwen4exp.cpp `llm_graph_input_qwen4exp_ple::set_input`:

        ctx[0] = tok_of(i);  bool cut = false;
        for s in 1..n_gram-1:  t = cut ? LLAMA_TOKEN_NULL : prev[s back];
                               cut = cut || t < 0 || t == eos;   ctx[s] = cut ? eos : t;

    `prev` is the token s positions earlier, or LLAMA_TOKEN_NULL (-1) before the sequence start. For one text
    sequence with consecutive positions, llama.cpp's two sources of `prev` (the KV cells via `get_prev_tokens` /
    `seq_pos_tok_le`, or the ubatch itself when there is no memory) both give exactly that, however the prompt is
    split into ubatches. `embd_mask` marks image (embedding) positions, which hash as `spec.embd_token` both as
    their own token and as a later position's predecessor (`tok_of` and the KV cell's `ext.tok`).
    """
    tok = _as_tokens(token_ids)
    if embd_mask is not None:
        mask = np.asarray(embd_mask, dtype=bool)
        if mask.shape != tok.shape:
            raise ValueError(f"embd_mask has shape {mask.shape}, tokens have {tok.shape}")
        tok = np.where(mask, np.int64(spec.embd_token), tok)
    T, n, eos = tok.shape[0], spec.ngram_size, np.int64(spec.eos_token_id)
    ctx = np.empty((T, n), dtype=np.int64)
    ctx[:, 0] = tok
    cut = np.zeros(T, dtype=bool)
    for s in range(1, n):
        prev = np.full(T, -1, dtype=np.int64)        # LLAMA_TOKEN_NULL
        if s < T:
            prev[s:] = tok[:T - s]
        cut = cut | (prev < 0) | (prev == eos)
        ctx[:, s] = np.where(cut, eos, prev)
    return ctx


def rows_from_contexts(spec: EngramSpec, ctx: np.ndarray) -> np.ndarray:
    """int64 [T, n_heads] global row ids for contexts from `ngram_contexts`.

    Port of the hash loop in `llm_graph_input_qwen4exp_ple::set_input` (all unsigned 64-bit, wrapping):

        for n in 2..n_gram:  mixed = (uint64)ctx[0]*m[0];  for j in 1..n-1: mixed ^= (uint64)ctx[j]*m[j];
                             for g in 0..per_gram-1: h = (n-2)*per_gram + g;
                                                     idx[i*n_heads + h] = (int32)(mixed % vocab[h] + offset[h]);
    """
    ctx = np.asarray(ctx, dtype=np.int64)
    if ctx.ndim != 2 or ctx.shape[1] != spec.ngram_size:
        raise ValueError(f"contexts must be [T, {spec.ngram_size}], got {ctx.shape}")
    u = ctx.astype(np.uint64)                         # tokens are >= 0, so the bits are unchanged
    m = np.asarray(spec.multipliers[:spec.ngram_size], dtype=np.uint64)
    prod = u * m[None, :]                             # numpy wraps uint64 products modulo 2^64, like C
    out = np.empty((ctx.shape[0], spec.n_heads), dtype=np.int64)
    for n in range(2, spec.ngram_size + 1):
        mixed = prod[:, 0].copy()
        for j in range(1, n):
            mixed ^= prod[:, j]
        base = (n - 2) * spec.heads_per_ngram
        for g in range(spec.heads_per_ngram):
            h = base + g
            out[:, h] = (mixed % np.uint64(spec.head_vocab_sizes[h]) + np.uint64(spec.head_offsets[h])).astype(np.int64)
    return out


def row_ids(spec: EngramSpec, token_ids, embd_mask=None) -> np.ndarray:
    """int64 [T, n_heads]: the global table rows each position reads, in llama.cpp's head order (heads of order 2
    first). Pass the whole sequence the model sees (the prompt and the answer) and slice the positions you want:
    a position's rows depend on the tokens before it."""
    return rows_from_contexts(spec, ngram_contexts(spec, token_ids, embd_mask))


# ====================================================================================================== rows

_F8_E4M3_LUT: np.ndarray | None = None
_KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def _f8_e4m3_lut() -> np.ndarray:
    """All 256 FP8 E4M3 values, per ggml_f8_e4m3_to_fp32 (ggml-impl.h): 0x7F/0xFF are NaN, exponent 0 is
    subnormal (M * 2^-9), otherwise (1 + M/8) * 2^(E-7)."""
    global _F8_E4M3_LUT
    if _F8_E4M3_LUT is None:
        lut = np.empty(256, dtype=np.float32)
        for x in range(256):
            ax = x & 0x7F
            if ax == 0x7F:
                v = float("nan")
            else:
                e, mant = (ax >> 3) & 0xF, ax & 0x7
                v = mant / 512.0 if e == 0 else (1.0 + mant / 8.0) * 2.0 ** (e - 7)
                if x & 0x80:
                    v = -v
            lut[x] = v
        _F8_E4M3_LUT = lut
    return _F8_E4M3_LUT


def dequantize_iq4_nl(raw: np.ndarray, width: int) -> np.ndarray:
    """IQ4_NL rows to float32, per dequantize_row_iq4_nl (ggml-quants.c): blocks of 32 values in 18 bytes, an fp16
    scale then 16 bytes of nibbles; y[j] = d*kvalues[qs[j] & 15], y[j+16] = d*kvalues[qs[j] >> 4]."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    n, nb = raw.shape[0], width // 32
    blocks = raw.reshape(n, nb, 18)
    d = blocks[:, :, :2].copy().view("<f2").astype(np.float32)          # [n, nb, 1]
    qs = blocks[:, :, 2:]
    y = np.concatenate([_KVALUES_IQ4NL[qs & 0x0F], _KVALUES_IQ4NL[qs >> 4]], axis=2) * d
    return y.reshape(n, width).astype(np.float32)


def dequantize_rows(raw: np.ndarray, ggml_type: int, width: int) -> np.ndarray:
    """uint8 [n, row_bytes] rows of any ggml type to float32 [n, width]. F32, F16, BF16 and F8_E4M3 are decoded
    here; quantized types go through the gguf package's `quants.dequantize` (IQ4_NL falls back to our own port when
    the installed gguf lacks it). Values match ggml's get_rows to float rounding (a few ulp), not bit for bit."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    n = raw.shape[0]
    if ggml_type == GGML_F32:
        return raw.view("<f4").reshape(n, width).astype(np.float32)
    if ggml_type == GGML_F16:
        return raw.view("<f2").reshape(n, width).astype(np.float32)
    if ggml_type == GGML_BF16:
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(n, width)
    if ggml_type == GGML_F8_E4M3:
        return _f8_e4m3_lut()[raw].reshape(n, width)
    try:
        from gguf import GGMLQuantizationType, quants
        q = GGMLQuantizationType(ggml_type)
        return np.asarray(quants.dequantize(raw, q), dtype=np.float32).reshape(n, width)
    except (ImportError, ValueError, NotImplementedError) as e:
        if ggml_type == GGML_IQ4_NL:
            return dequantize_iq4_nl(raw, width)
        raise EngramError(f"can't dequantize ggml type {ggml_type} ({e})") from e


def _table_tensors(spec: EngramSpec, indexes: list[GGUFIndex], own: bool) -> tuple[str, dict[str, TensorLoc]]:
    """(layout, name -> TensorLoc) for the engram table in `indexes`, resolved by llama.cpp's loading rules. The
    layout is the spec's when the files hold it, else whichever table the files hold (the one-table layout first).
    `own` says these are the files the spec was read from, whose duplicate problems are already in spec.warnings."""
    tensors, _notes, refused = _resolve_tensors(indexes)
    _settle_duplicates(refused, (lambda msg: None) if own else None)
    has = {"merged": TABLE_TENSOR in tensors, "per_head": PER_HEAD_TENSOR.format(h=0) in tensors}
    if has.get(spec.layout):
        return spec.layout, tensors
    for layout in ("merged", "per_head"):
        if has[layout]:
            return layout, tensors
    raise EngramError(f"no engram table in the files given ({', '.join(i.path or '<reader>' for i in indexes)})")


def _row_reader(spec: EngramSpec, layout: str, tensors: dict[str, TensorLoc]):
    """A function sorted unique rows -> [(ggml type, positions in rows, uint8 [n, row_bytes])], after checking the
    table tensors against the spec (the same checks as `EngramSpec.from_gguf`, so a table from another file can't be
    read with the wrong width or past a head's end)."""
    def row_bytes(t: TensorLoc) -> int:
        _, bs, ts = ggml_type_info(t.ggml_type)
        return spec.row_width // bs * ts

    def read_runs(t: TensorLoc, local: np.ndarray) -> np.ndarray:
        """Read sorted unique local rows of tensor t, one file read per run of consecutive rows."""
        rb = row_bytes(t)
        out = np.empty((local.size, rb), dtype=np.uint8)
        if local.size == 0:
            return out
        breaks = np.flatnonzero(np.diff(local) != 1) + 1
        for seg in np.split(np.arange(local.size), breaks):
            r0, k = int(local[seg[0]]), seg.size
            buf = t.file.read(t.offset + r0 * rb, k * rb)
            out[seg[0]:seg[0] + k] = np.frombuffer(buf, dtype=np.uint8).reshape(k, rb)
        return out

    if layout == "merged":
        t = tensors[TABLE_TENSOR]
        _check_merged_table(spec, t)

        def read(uniq: np.ndarray):
            if uniq.size and uniq[-1] >= t.shape[1]:
                raise IndexError(f"row {int(uniq[-1])} is past the end of the table ({t.shape[1]} rows)")
            return [(t.ggml_type, np.arange(uniq.size), read_runs(t, uniq))]
        return read

    heads = [_check_head_table(spec, h, tensors.get(PER_HEAD_TENSOR.format(h=h))) for h in range(spec.n_heads)]

    def read(uniq: np.ndarray):
        head, local = spec.head_of_row(uniq)
        if (head < 0).any():
            bad = int(uniq[head < 0][0])
            raise IndexError(f"row {bad} belongs to no head (the per-head layout has no padding rows)")
        parts = []
        for h in np.unique(head):
            sel = np.flatnonzero(head == h)
            if local[sel].max() >= heads[h].shape[1]:           # shapes were checked; this guards the read itself
                raise IndexError(f"local row {int(local[sel].max())} is past the end of head {int(h)}")
            parts.append((heads[h].ggml_type, sel, read_runs(heads[h], local[sel])))
        return parts
    return read


def _table_scale(spec: EngramSpec, layout: str, tensors: dict[str, TensorLoc], own: bool) -> float | None:
    """The scale llama.cpp multiplies the gathered rows by (see `read_rows`)."""
    if layout != "merged":
        return None                       # the per-head layout (ENGRAFT) has no scale tensor
    if own:
        return spec.table_scale
    s = tensors.get(TABLE_SCALE_TENSOR)
    if s is not None:
        return _read_scale(s)
    if tensors[TABLE_TENSOR].file.is_table_only():
        return spec.table_scale           # a --shard table file next to the spec's model keeps the model's scale
    return None                           # a whole model without a scale: its values are final


def _as_row_ids(rows) -> np.ndarray:
    """Row ids as int64, keeping their shape. Integers, or floats holding exact integers; booleans and fractions
    raise ValueError (a float row id of 3.9 must not quietly read row 3)."""
    r = np.asarray(rows)
    if r.dtype == bool:
        raise ValueError("row ids must be integers, not booleans")
    if r.size == 0:
        return r.astype(np.int64)
    if np.issubdtype(r.dtype, np.integer):
        if r.dtype == np.uint64 and int(r.max()) > np.iinfo(np.int64).max:
            raise IndexError(f"row id {int(r.max())} is past any table")
        return r.astype(np.int64)
    if np.issubdtype(r.dtype, np.floating):
        if not np.all(np.isfinite(r)) or np.any(np.floor(r) != r):
            raise ValueError("row ids must be whole numbers")
        if np.abs(r).max() >= 2**62:
            raise IndexError(f"row id {float(np.abs(r).max())} is past any table")
        return r.astype(np.int64)
    raise ValueError(f"row ids must be integers, got {r.dtype}")


def read_rows(table_source: Any, spec: EngramSpec, rows, *, apply_scale: bool = True) -> np.ndarray:
    """float32 [*rows.shape, row_width]: the table rows, dequantized the way ggml's get_rows does it, then multiplied
    by `per_layer_token_embd.scale` the way llama.cpp's build_inp_ple does.

    `table_source` is anything `open_gguf` accepts, or None to use the files the spec was read from. The table is
    taken from those files by llama.cpp's loading rules: a file holding nothing but `per_layer_token_embd.weight`,
    given after a model, replaces the model's own table (an engram overlay loaded with `--shard`).

    Which scale applies, as in llama.cpp:
    - table_source None: the spec's own (`spec.table_scale`).
    - table_source with a `per_layer_token_embd.scale` tensor: that one.
    - table_source is a table-only file (one tensor, the table) without a scale: the spec's scale, because
      llama.cpp loads such a file next to the spec's model and keeps the model's scale tensor.
    - any other table_source (a whole model, another quantisation): no scale; its converter folded any scale
      into the values, so applying the spec's would scale twice.

    Only the rows asked for are read from disk (each distinct row once, consecutive rows in one read), so this is
    cheap on a 100 GB table, and safe to call from several threads on one spec. Row ids must be integers; ids
    outside the table raise IndexError. A table whose shape doesn't match the spec raises EngramError.
    """
    own = table_source is None
    indexes = spec._sources if own else open_gguf(table_source)[0]
    if not indexes:
        raise EngramError("no files to read rows from: pass table_source (this spec was restored from a dict)")
    ids = _as_row_ids(rows)
    flat = ids.reshape(-1)
    if flat.size and flat.min() < 0:
        raise IndexError(f"negative row id {int(flat.min())}")
    layout, tensors = _table_tensors(spec, indexes, own)
    read = _row_reader(spec, layout, tensors)
    uniq, inverse = np.unique(flat, return_inverse=True)
    vals = np.empty((uniq.size, spec.row_width), dtype=np.float32)
    for ggml_type, sel, raw in read(uniq):
        vals[sel] = dequantize_rows(raw, ggml_type, spec.row_width)
    scale = _table_scale(spec, layout, tensors, own)
    if apply_scale and scale is not None:
        vals = vals * np.float32(scale)
    return vals[inverse.reshape(-1)].reshape(ids.shape + (spec.row_width,))


# ====================================================================================================== atlas

_PACK_LIMIT = 1 << 62


def _unique_counts(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sorted distinct values, how often each occurs) of an int64 array, flattened. A plain sort, which is several
    times faster than np.unique's hash table on tens of millions of random row ids (numpy >= 2.3), and keeps only
    one full-size temporary."""
    s = np.sort(a.reshape(-1))
    if s.size == 0:
        return s, np.zeros(0, dtype=np.int64)
    first = np.empty(s.size, dtype=bool)
    first[0] = True
    np.not_equal(s[1:], s[:-1], out=first[1:])
    starts = np.flatnonzero(first)
    del first
    vals = s[starts]
    del s
    counts = np.empty_like(starts)
    np.subtract(starts[1:], starts[:-1], out=counts[:-1])
    counts[-1] = a.size - starts[-1]
    return vals, counts


def _pair_ids(a: np.ndarray, b: np.ndarray, b_size: int) -> tuple[np.ndarray, int]:
    """A dense id (0 .. G-1, in sorted order) for each (a[i], b[i]) pair of non-negative int64 values, and G."""
    if a.size == 0:
        return np.zeros(0, dtype=np.int64), 0
    if int(a.max()) < _PACK_LIMIT // max(b_size, 1):
        u, inv = np.unique(a * np.int64(b_size) + b, return_inverse=True)
    else:                                           # too big to pack into one int64: compare rows instead
        u, inv = np.unique(np.column_stack([a, b]), axis=0, return_inverse=True)
    return inv.reshape(-1).astype(np.int64), int(u.shape[0])


def _distinct_pairs(a: np.ndarray, b: np.ndarray, b_size: int) -> tuple[np.ndarray, np.ndarray]:
    """The distinct (a, b) pairs of non-negative int64 values, as two 1-D arrays sorted by a, then b. `a` and `b`
    broadcast against each other (pass b as a column to pair it with every entry of a row of a). Packs each pair
    into one int64 and sorts in place, so the only full-size temporary is the packed key."""
    shape = np.broadcast_shapes(np.shape(a), np.shape(b))
    if int(np.prod(shape)) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if int(np.max(a)) < _PACK_LIMIT // max(b_size, 1):
        key = np.multiply(np.broadcast_to(a, shape), np.int64(b_size), dtype=np.int64).reshape(-1)
        key += np.broadcast_to(b, shape).reshape(-1)
        key.sort()
        k = key[np.concatenate(([True], key[1:] != key[:-1]))]
        del key
        lo = k % b_size
        k //= b_size
        return k, lo
    p = np.unique(np.column_stack([np.broadcast_to(a, shape).reshape(-1), np.broadcast_to(b, shape).reshape(-1)]),
                  axis=0)
    return p[:, 0].copy(), p[:, 1].copy()


@dataclass(eq=False)
class EngramAtlas:
    """Which rows a set of token sequences reads, how often, and where they collide.

    A collision is a row reached by two or more distinct n-grams (the hash folds a huge n-gram space into each
    head's rows), so writing that row affects every one of them. A shared row is one read by two or more labels
    (facts), so writing it for one fact touches the other. An n-gram is a run of tokens of one order: (a, b) and
    (a, b, c) are different n-grams, and the same n-gram read by two heads that land on the same row counts once.

    The counts live in numpy arrays aligned with `rows` (the distinct rows read, sorted): `reads_per_row`,
    `ngrams_per_row` and `labels_per_row`. Use those for big corpora. `row_reads`, `row_ngrams`, `row_labels` and
    `per_label` are plain dicts built from them the first time you touch them; they cost a few hundred bytes per
    distinct row (gigabytes for a million-token corpus on a 16-head model, which reads up to 16 million rows), so
    `summary()`, `collisions()` and `shared_rows()` never build them and `to_dict(detail=False)` skips them.

    `per_order` counts within one n-gram order: reads, distinct rows the order's heads read, distinct n-grams of
    that order, and rows two or more of them hash to. `warnings` says when the spec's heads overlap; then a row can
    be read by two orders and is counted in each order's figures.
    """
    address_fingerprint: str
    n_sequences: int
    n_positions: int                  # positions counted (inside the spans)
    n_reads: int                      # positions x heads
    per_order: dict[int, dict]        # n-gram order -> heads, reads, distinct rows, distinct n-grams, collided rows
    rows: np.ndarray                  # int64 [R]: distinct rows read, sorted
    reads_per_row: np.ndarray         # int64 [R]: reads of each row
    ngrams_per_row: np.ndarray        # int64 [R]: distinct n-grams (in this corpus) that hash to each row
    labels_per_row: np.ndarray        # int64 [R]: distinct labels whose sequences read each row
    labels: list                      # the distinct labels, in the order they first appear in `labels`
    label_reads: np.ndarray           # int64 [L]: reads per label
    pair_label: np.ndarray            # int64 [K]: label index of each distinct (label, row) pair, sorted by label
    pair_row: np.ndarray              # int64 [K]: its row (sorted within each label)
    skipped_positions: int = 0        # positions outside the spans (hashed as context, not counted)
    warnings: tuple[str, ...] = ()

    # ------------------------------------------------------------------ dict views (built on first use)
    @functools.cached_property
    def row_reads(self) -> dict[int, int]:
        """row -> reads."""
        return dict(zip(self.rows.tolist(), self.reads_per_row.tolist()))

    @functools.cached_property
    def row_ngrams(self) -> dict[int, int]:
        """row -> distinct n-grams (in this corpus) that hash to it."""
        return dict(zip(self.rows.tolist(), self.ngrams_per_row.tolist()))

    @functools.cached_property
    def row_labels(self) -> dict[int, list]:
        """row -> labels whose sequences read it (in label order)."""
        return self._labels_of(np.ones(self.rows.size, dtype=bool))

    @functools.cached_property
    def per_label(self) -> dict[Any, dict]:
        """label -> {"rows": sorted distinct rows, "n_rows", "reads", "shared": rows another label also reads,
        "collided": rows more than one distinct n-gram hashes to}. Every label given appears, even with no rows."""
        L = len(self.labels)
        bounds = np.searchsorted(self.pair_label, np.arange(L + 1))
        at = np.searchsorted(self.rows, self.pair_row)
        shared = np.bincount(self.pair_label[self.labels_per_row[at] > 1], minlength=L)
        collided = np.bincount(self.pair_label[self.ngrams_per_row[at] > 1], minlength=L)
        out = {}
        for i, lab in enumerate(self.labels):
            b0, b1 = int(bounds[i]), int(bounds[i + 1])
            out[lab] = {"rows": self.pair_row[b0:b1].tolist(), "n_rows": b1 - b0, "reads": int(self.label_reads[i]),
                        "shared": int(shared[i]), "collided": int(collided[i])}
        return out

    def _labels_of(self, row_mask: np.ndarray) -> dict[int, list]:
        """row -> labels, for the rows where row_mask is set."""
        keep = row_mask[np.searchsorted(self.rows, self.pair_row)]
        pr, pl = self.pair_row[keep], self.pair_label[keep]
        order = np.lexsort((pl, pr))                       # by row, then label
        pr, pl = pr[order], pl[order]
        out: dict[int, list] = {}
        if pr.size == 0:
            return out
        starts = np.flatnonzero(np.r_[True, pr[1:] != pr[:-1]])
        for s, e in zip(starts.tolist(), np.r_[starts[1:], pr.size].tolist()):
            out[int(pr[s])] = [self.labels[j] for j in pl[s:e].tolist()]
        return out

    # ------------------------------------------------------------------ queries
    def collisions(self) -> dict[int, int]:
        """Rows reached by more than one distinct n-gram, with how many."""
        m = self.ngrams_per_row > 1
        return dict(zip(self.rows[m].tolist(), self.ngrams_per_row[m].tolist()))

    def shared_rows(self) -> dict[int, list]:
        """Rows read by more than one label, with the labels."""
        return self._labels_of(self.labels_per_row > 1)

    def summary(self) -> dict:
        R = int(self.rows.size)
        coll = int((self.ngrams_per_row > 1).sum())
        return {"address_fingerprint": self.address_fingerprint, "sequences": self.n_sequences,
                "positions": self.n_positions, "skipped_positions": self.skipped_positions, "reads": self.n_reads,
                "distinct_rows": R, "max_reads_per_row": int(self.reads_per_row.max()) if R else 0,
                "collided_rows": coll, "collision_rate": round(coll / R, 6) if R else 0.0,
                "shared_rows": int((self.labels_per_row > 1).sum()), "labels": len(self.labels),
                "per_order": self.per_order, "warnings": list(self.warnings)}

    def to_dict(self, detail: bool = True) -> dict:
        """JSON-ready. `detail=False` gives only the summary (cheap for any corpus size)."""
        if not detail:
            return {"summary": self.summary()}
        return {"summary": self.summary(), "row_reads": {str(k): v for k, v in self.row_reads.items()},
                "row_ngrams": {str(k): v for k, v in self.row_ngrams.items()},
                "row_labels": {str(k): v for k, v in self.row_labels.items()},
                "per_label": {str(k): v for k, v in self.per_label.items()}}


def atlas(spec: EngramSpec, token_id_seqs: Sequence, labels: Sequence | None = None,
          spans: Sequence | None = None, embd_masks: Sequence | None = None) -> EngramAtlas:
    """Map the rows a corpus reads.

    `token_id_seqs` is a list of token-id sequences (for example each fact's statement, or a prompt plus answer).
    `labels` (default: the sequence's index) groups sequences: give casing or wording variants of one fact the same
    label and its rows are the union. `spans` optionally limits, per sequence, which positions are counted, as
    (start, end) — the tokens before `start` still shape the hash — use it to count only the answer of a
    prompt+answer sequence. `None` for a sequence counts all its positions.

    Per label you get `rows` (sorted distinct rows), `reads`, `shared` (rows another label also reads) and
    `collided` (rows that more than one distinct n-gram in the corpus hashes to). See `EngramAtlas`.

    Cost: everything is counted with numpy sorts, nothing per row in Python. Measured on a Qwen4-like 16-head spec,
    one million tokens take about 5 seconds; peak memory is about 1.4 GB for random tokens (the worst case: almost
    every read lands on a new row) and 0.8 GB for text-like tokens, of which the result keeps about half. Memory
    grows linearly with the number of counted positions. Counts are exact for any spec, including one whose heads
    overlap (see `EngramAtlas.warnings`).
    """
    seqs = list(token_id_seqs)
    labels = list(range(len(seqs))) if labels is None else list(labels)
    if len(labels) != len(seqs):
        raise ValueError(f"{len(labels)} labels for {len(seqs)} sequences")
    if spans is not None and len(spans) != len(seqs):
        raise ValueError(f"{len(spans)} spans for {len(seqs)} sequences")
    if embd_masks is not None and len(embd_masks) != len(seqs):
        raise ValueError(f"{len(embd_masks)} embd masks for {len(seqs)} sequences")

    label_index: dict[Any, int] = {}
    seq_label = [label_index.setdefault(lab, len(label_index)) for lab in labels]
    distinct_labels = list(label_index)
    L, H, n = len(distinct_labels), spec.n_heads, spec.ngram_size

    # which positions of each sequence are counted (validated before any work)
    bounds = []
    for i, seq in enumerate(seqs):
        try:
            T = len(seq)
        except TypeError:
            raise ValueError(f"sequence {i} is not a sequence of token ids") from None
        lo, hi = 0, T
        if spans is not None and spans[i] is not None:
            lo, hi = (int(x) for x in spans[i])
            if not 0 <= lo <= hi <= T:
                raise ValueError(f"span {spans[i]} is outside sequence {i} of length {T}")
        bounds.append((lo, hi))
    P = sum(hi - lo for lo, hi in bounds)
    skipped = sum(len(s) for s in seqs) - P

    # contexts, rows and label of every counted position, written into arrays sized once
    ctx = np.empty((P, n), dtype=np.int64)
    rows = np.empty((P, H), dtype=np.int64)
    pos_label = np.empty(P, dtype=np.int64)
    at = 0
    for i, seq in enumerate(seqs):
        lo, hi = bounds[i]
        c = ngram_contexts(spec, seq, None if embd_masks is None else embd_masks[i])[lo:hi]
        ctx[at:at + hi - lo] = c
        rows[at:at + hi - lo] = rows_from_contexts(spec, c)      # rows depend only on each position's context
        pos_label[at:at + hi - lo] = seq_label[i]
        at += hi - lo

    # reads per row
    rows_u, reads = _unique_counts(rows)

    # distinct n-grams per row. Each order's n-grams get dense ids, built up one column at a time (the id of a
    # prefix, then the next token); a (row, order, n-gram) key is then a (row, id) pair. Different orders are
    # different n-grams, so per-row counts add up across orders, and pairs repeated by two heads count once.
    per_order: dict[int, dict] = {}
    ngram_rows = []
    if P:
        tok_ids, dense = np.unique(ctx, return_inverse=True)
        dense = dense.reshape(P, n).astype(np.int64)
        U, prefix = int(tok_ids.size), dense[:, 0]
    per = spec.heads_per_ngram
    for order in range(2, n + 1):
        heads = slice((order - 2) * per, (order - 1) * per)            # an order's heads are consecutive
        o = per_order[order] = {"heads": per, "reads": P * per, "distinct_rows": 0,
                                "distinct_ngrams": 0, "collided_rows": 0}
        if not P:
            continue
        prefix, G = _pair_ids(prefix, dense[:, order - 1], U)
        o["distinct_ngrams"] = G
        pr, _ = _distinct_pairs(rows[:, heads], prefix[:, None], G)        # (row, n-gram id) per head and position
        r_o, k_o = _unique_counts(pr)
        o["distinct_rows"], o["collided_rows"] = int(r_o.size), int((k_o > 1).sum())
        ngram_rows.append(pr)
    if ngram_rows:
        r_ng, ngrams = _unique_counts(np.concatenate(ngram_rows))
        assert np.array_equal(r_ng, rows_u)         # every read has an n-gram, so both list the same rows
        del r_ng
    else:
        ngrams = np.zeros(0, dtype=np.int64)
    del ngram_rows
    ctx = dense = prefix = None                     # not needed any more: free them before the label pass

    # labels per row, and each label's distinct rows
    pair_label, pair_row = _distinct_pairs(pos_label[:, None], rows, spec.rows_needed)
    _, labels_per_row = _unique_counts(pair_row)
    label_reads = np.bincount(pos_label, minlength=L).astype(np.int64) * H

    overlaps: list[str] = []
    _check_overlap(spec, soft=overlaps.append)
    warnings: list[str] = []
    if overlaps:
        more = f" (and {len(overlaps) - 1} more overlapping head pairs)" if len(overlaps) > 1 else ""
        warnings += [overlaps[0] + more, "heads overlap, so a row can be read by heads of two orders; per-row counts "
                     "are exact, but per_order figures then count such a row in each order"]
    return EngramAtlas(spec.address_fingerprint, len(seqs), int(P), int(P) * H, dict(sorted(per_order.items())),
                       rows_u, reads, ngrams, labels_per_row, distinct_labels, label_reads, pair_label, pair_row,
                       int(skipped), tuple(warnings))


# ====================================================================================================== CLI

def main(argv: list[str] | None = None) -> int:
    """python -m periscope.packs.engram_addr MODEL.gguf [--tokens 1,2,3] [--rows] : print the spec (and rows)."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m periscope.packs.engram_addr", description=main.__doc__)
    ap.add_argument("files", nargs="+", help="GGUF file(s); a shard path brings in its siblings")
    ap.add_argument("--tokens", default="", help="comma-separated token ids to address")
    ap.add_argument("--rows", action="store_true", help="also read and print the first values of each row")
    ap.add_argument("--lenient", action="store_true", help="turn llama.cpp's metadata type checks into warnings")
    a = ap.parse_args(argv)
    spec = EngramSpec.from_gguf(a.files, strict=not a.lenient)
    print(json.dumps(spec.summary(), indent=2))
    if a.tokens:
        toks = [int(x) for x in a.tokens.replace(" ", "").split(",") if x]
        rows = row_ids(spec, toks)
        vecs = read_rows(None, spec, rows) if a.rows and spec.layout != "none" else None
        for p, t in enumerate(toks):
            line = {"pos": p, "token": t, "rows": rows[p].tolist()}
            if vecs is not None:
                line["first_values"] = [[round(float(x), 4) for x in v[:4]] for v in vecs[p]]
            print(json.dumps(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
