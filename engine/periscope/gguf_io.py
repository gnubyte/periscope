"""GGUF reading/writing and Ollama model discovery."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np


def import_gguf():
    """The `gguf` package to use: Periscope's pinned copy of llama.cpp's gguf-py (periscope/vendor/gguf, see
    VENDORED.md) first, because it reads the newest ggml types and keys the PyPI release may not know yet; the
    installed `gguf` package if the vendored copy can't be imported. Returns the module."""
    global GGUF_SOURCE
    try:
        from .vendor import gguf as mod
        GGUF_SOURCE = "vendored llama.cpp b12973"
    except Exception as e:   # pragma: no cover - only when the vendored copy is broken or its deps are missing
        import gguf as mod
        GGUF_SOURCE = f"installed gguf (vendored copy failed: {e.__class__.__name__}: {e})"
    return mod


GGUF_SOURCE = ""
_gguf = import_gguf()
GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType = (_gguf.GGUFReader, _gguf.GGUFWriter, _gguf.GGUFValueType,
                                                              _gguf.GGMLQuantizationType)
dequantize = _gguf.quants.dequantize

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA


def ollama_api(path: str, payload: dict | None = None, timeout: float = 10.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(OLLAMA + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ollama_model_dirs() -> list[Path]:
    """Folders that may hold Ollama's model store: $OLLAMA_MODELS, the default ~/.ollama/models, folders listed in
    $PERISCOPE_MODEL_DIRS, and any OLLAMA_MODELS location Ollama itself has logged (covers a store on an external
    drive that Ollama missed because the drive mounted after Ollama started)."""
    cands = [os.environ.get("OLLAMA_MODELS"), str(Path.home() / ".ollama" / "models")]
    cands += (os.environ.get("PERISCOPE_MODEL_DIRS") or "").split(os.pathsep)
    logs = Path.home() / ".ollama" / "logs"
    if not logs.exists() and os.environ.get("LOCALAPPDATA"):
        logs = Path(os.environ["LOCALAPPDATA"]) / "Ollama"
    try:
        for f in sorted(logs.glob("server*.log")):
            for mm in re.finditer(r"OLLAMA_MODELS:([^ \]]+)", f.read_text(errors="ignore")):
                cands.append(mm.group(1).strip())
    except Exception:
        pass
    out = []
    for c in cands:
        if c and (Path(c) / "manifests").is_dir() and Path(c).resolve() not in [o.resolve() for o in out]:
            out.append(Path(c))
    return out


class _CutShort(ValueError):
    """The file ends before what its header says must come."""


class _Header:
    """A GGUF's header read front to back, for the picker: the scalar metadata, and what the tensor list adds up to,
    without the vocabulary, the memory map or the numpy views a real open makes.

    The slow part of a header is its vocabulary: half a million short strings, each found only by the length of the one
    before. So a long list of strings is jumped over by looking for the metadata key (or tensor) that has to follow it.
    What is read from there on must then agree with the counts at the top of the file and with where each tensor's data
    starts (also when only the metadata was asked for); if anything doesn't, the header is read again string by string."""

    CHUNK, MOST = 1 << 20, 1 << 29          # bytes read at a time; more header than this is a damaged file
    SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    AFTER = tuple(b"\0\0\0\0\0\0\0" + k for k in (b"tokenizer.", b"general.", b"split.", b"quantize.", b"token_embd.",
                                                  b"output", b"blk.0."))

    def __init__(self, fh, size: int):
        self.fh, self.size, self.buf, self.at, self.jumped = fh, size, bytearray(), 0, False

    def need(self, end: int):
        if end > min(self.size, self.MOST):
            raise _CutShort("the header runs past the end of the file")
        while len(self.buf) < end:
            more = self.fh.read(max(self.CHUNK if self.buf else self.CHUNK >> 2, end - len(self.buf)))
            if not more:
                raise _CutShort("the file ends inside its header")
            self.buf += more

    def nums(self, fmt: str) -> tuple:
        st = struct.Struct("<" + fmt)
        self.need(self.at + st.size)
        out = st.unpack_from(self.buf, self.at)
        self.at += st.size
        return out

    def text(self) -> str:
        n, = self.nums("Q")
        self.need(self.at + n)
        self.at += n
        return self.buf[self.at - n:self.at].decode("utf-8", "replace")

    def _is_entry(self, at: int) -> bool:
        """Whether what is at `at` reads as a metadata key and its type, or as a tensor's name and dimensions."""
        n = self.buf[at]
        self.need(min(at + 8 + n + 4, self.size))
        name, kind = bytes(self.buf[at + 8:at + 8 + n]), int.from_bytes(self.buf[at + 8 + n:at + 12 + n], "little")
        tensor = name.startswith((b"token_embd.", b"output", b"blk."))
        return bool(re.fullmatch(rb"[\w.-]+", name)) and (1 <= kind <= 4 if tensor else kind <= 12)

    def skip_strings(self, n: int, jump: bool):
        self.need(self.at + 8 * n)
        if jump and n > 1000:
            lo = self.at + 8 * n
            far = lo + 40 * n                       # a vocabulary's strings are shorter than this on average
            while lo < far:
                hits = [i for i in (self.buf.find(k, lo) for k in self.AFTER) if i > 0]
                if hits and self._is_entry(min(hits) - 1):
                    self.at, self.jumped = min(hits) - 1, True
                    return
                if hits:
                    lo = min(hits) + 1
                    continue
                lo = max(lo, len(self.buf) - 32)
                if len(self.buf) >= self.size:
                    break
                self.need(len(self.buf) + 1)
        buf, at = self.buf, self.at
        for _ in range(n):
            if at + 8 > len(buf):
                self.need(at + 8)
            at += 8 + int.from_bytes(buf[at:at + 8], "little")
        self.at = at

    def read(self, tensors: bool = True, jump: bool = True, index: bool = False) -> dict:
        """{meta: {key: value} without the lists, and if `tensors`: params (elements of all tensors), kinds ({ggml type:
        elements of the layers' tensors}), end (bytes the whole file must have)}. index: also `index`, {tensor: (its shape,
        ggml type, bytes)}, and in `meta` the lists of numbers that aren't as long as a vocabulary."""
        self.at, self.jumped = 0, False
        if self.size < 24 or self.nums("4s")[0] != b"GGUF":
            return {"meta": {}}
        _version, n_tensors, n_keys = self.nums("IQQ")
        meta: dict = {}
        for _ in range(n_keys):
            key = self.text()
            if not key:
                raise ValueError("not a metadata list")      # the padding behind it, read as a key
            t, = self.nums("I")
            if t == 8:
                meta[key] = self.text()
            elif t != 9:
                meta[key], = self.nums(self.FMT[t])
            else:
                et, n = self.nums("IQ")
                if et == 8:
                    self.skip_strings(n, jump)
                elif index and n <= 4096:
                    meta[key] = list(self.nums(f"{n}{self.FMT[et]}"))
                else:
                    self.at += self.SIZES[et] * n
        out = {"meta": meta}
        if not tensors and not self.jumped:     # after a jump the tensor list has to agree too: a key that sits between
            return out                          # two lists of strings would be missing here, and a tensor read as a key
        align, params, kinds, spans, names = int(meta.get("general.alignment") or 32), 0, {}, [], {}
        for _ in range(n_tensors):
            name = self.text()
            dims, = self.nums("I")
            if not name or not 0 < dims <= 4:
                raise ValueError("not a tensor list")
            *shape, kind, start = self.nums(f"{dims}QIQ")
            n = math.prod(shape)
            params += n
            if name.startswith("blk."):
                kinds[kind] = kinds.get(kind, 0) + n
            block, size = _gguf.GGML_QUANT_SIZES.get(kind, (1, None))    # a dict keyed by an IntEnum
            spans.append((start, None if size is None else n // block * size))
            if index:
                names[name] = (shape, kind, spans[-1][1] or 0)
        data, at = -(-self.at // align) * align, 0
        for start, size in spans:
            if start != at and at is not None or start % align:
                raise ValueError("the tensors aren't where they should be")
            at = None if size is None else start + -(-size // align) * align
        start, size = spans[-1] if spans else (0, 0)
        end = self.at if not spans else None if size is None else data + start + size
        if tensors:
            out.update(params=params, kinds=kinds, end=end, **({"index": names} if index else {}))
        return out


def read_header(path: str, tensors: bool = True, index: bool = False) -> dict:
    with open(path, "rb", buffering=0) as fh:
        h = _Header(fh, os.fstat(fh.fileno()).st_size)
        try:
            return h.read(tensors, index=index)
        except (ValueError, KeyError, struct.error):
            pass
        try:
            return h.read(tensors, jump=False, index=index)
        except (ValueError, KeyError, struct.error) as e:
            if not tensors:
                raise
            cut = isinstance(e, _CutShort)
        return {**h.read(False, jump=False), "cut": cut}       # the metadata at least


def quick_meta(path: str, max_kv: int = 64) -> dict:
    """Read scalar metadata from a GGUF header without loading tensor info or big arrays (fast)."""
    return read_header(path, tensors=False)["meta"]


class HeaderOnly:
    """A model as the headers of its files say it is, in a few milliseconds: `meta`, `tensors`, `where`, `hp` and `arch` as an
    open one has them (without the vocabulary), for what is worked out about a model before it is opened (memory.plan)."""

    def __init__(self, parts: list):
        self.paths, self.meta, self.tensors, self._bytes = [Path(p) for p in parts], {}, {}, {}
        for p in self.paths:
            h = read_header(str(p), index=True)
            if "index" not in h:
                raise ValueError(f"{p.name} is damaged or cut short")
            self.meta = {**h["meta"], **self.meta}
            for name, (shape, kind, size) in h["index"].items():
                shape = _own_shape(name, shape)
                self.tensors[name] = TensorInfo(name, _kind_name(kind), shape, math.prod(shape))
                self._bytes[name] = size

    @property
    def path(self) -> str:
        return str(self.paths[0])

    def arch(self) -> str:
        return self.meta.get("general.architecture", "")

    def hp(self, key: str, default=None):
        return self.meta.get(f"{self.arch()}.{key}", default)

    def where(self, name: str):
        return SimpleNamespace(n_bytes=self._bytes[name], shape=tuple(self.tensors[name].shape))


def disk_models(stores: list[Path] | None = None) -> list[dict]:
    """Read Ollama's manifests straight from disk (no Ollama server needed). `stores`: these model folders of Ollama's
    instead of the ones that can be found."""
    out = []
    for root in ollama_model_dirs() if stores is None else stores:
        for mf in (root / "manifests").rglob("*"):
            if not mf.is_file():
                continue
            parts = mf.relative_to(root / "manifests").parts
            if len(parts) < 4:
                continue
            host, ns, model, tag = parts[0], parts[-3], parts[-2], parts[-1]
            name = f"{model}:{tag}" if (host == "registry.ollama.ai" and ns == "library") else f"{ns}/{model}:{tag}"
            try:
                man = json.loads(mf.read_text())
            except Exception:
                continue
            item = {"name": name, "path": None, "arch": None, "source": "disk", "parameters": ""}
            files = []          # a split model has one layer per part, in order

            def blob(d):
                return root / "blobs" / d["digest"].replace(":", "-")
            for ly in man.get("layers", []):
                mt, b = ly.get("mediaType", ""), blob(ly)
                try:
                    if mt.endswith("image.model"):
                        files.append(str(b))
                    elif mt.endswith("image.template"):
                        item["template"] = b.read_text()
                    elif mt.endswith("image.system"):
                        item["system"] = b.read_text()
                    elif mt.endswith("image.params"):
                        pr = json.loads(b.read_text())
                        lines = []
                        for k, v in pr.items():
                            for x in (v if isinstance(v, list) else [v]):
                                lines.append(f"{k} {json.dumps(x) if isinstance(x, str) and ' ' in x else x}")
                        item["parameters"] = "\n".join(lines)
                except Exception:
                    pass
            try:
                cfg = json.loads(blob(man["config"]).read_text())
                item["renderer"], item["parser"] = cfg.get("renderer"), cfg.get("parser")
                item["quantization"] = cfg.get("file_type")
            except Exception:
                pass
            if not files or not os.path.exists(files[0]):
                continue
            here = [f for f in files if os.path.exists(f)]
            _add_facts(item, here, [os.path.basename(f) for f in files if f not in here], name)
            out.append(item)
    return out


def list_ollama_models(cache_dir=None) -> list[dict]:
    """Every locally pulled Ollama model, with its GGUF path and basic architecture facts. Uses the Ollama API and
    also reads Ollama's model folders directly, so models still show when Ollama is not running or cannot see them.
    `cache_dir`: where `local_models` keeps what the headers said (it writes them; here they are only used)."""
    if cache_dir:
        _kept_headers(cache_dir)
    try:
        tags = ollama_api("/api/tags")["models"]
    except Exception:
        tags = []
    out, disk = [], disk_models()
    by_file = {os.path.realpath(d["path"]): d for d in disk}    # Ollama's API names only the first file of a split model
    for m in tags:
        name = m["name"]
        item = {"name": name, "size": m.get("size", 0), "family": m.get("details", {}).get("family"),
                "parameter_size": m.get("details", {}).get("parameter_size"),
                "quantization": m.get("details", {}).get("quantization_level"), "path": None, "arch": None}
        try:
            show = ollama_api("/api/show", {"model": name})
            mf = show.get("modelfile", "")
            fm = re.search(r"^FROM (.+)$", mf, re.M)
            if fm and os.path.exists(fm.group(1).strip()):
                item["path"] = fm.group(1).strip()
            info = show.get("model_info", {})
            arch = info.get("general.architecture")
            item["arch"] = arch
            item["layers"] = info.get(f"{arch}.block_count")
            item["d_model"] = info.get(f"{arch}.embedding_length")
            item["experts"] = info.get(f"{arch}.expert_count")
            item["renderer"] = show.get("renderer")
            item["parser"] = show.get("parser")
            item["parameters"] = show.get("parameters", "")
            item["system"] = show.get("system")
            item["template"] = show.get("template")
        except Exception:
            pass
        item["source"] = "ollama"
        if item["path"]:
            if os.path.realpath(item["path"]) not in by_file:       # a store that wasn't found: ask the one it is in
                by_file.update((os.path.realpath(d["path"]), d) for d in disk_models([Path(item["path"]).parent.parent]))
            d = by_file.setdefault(os.path.realpath(item["path"]), {})
            _add_facts(item, d.get("parts") or [item["path"]], d.get("missing_parts") or [], name)
        out.append(item)
    seen = {m["name"] for m in out} | {m["name"].removesuffix(":latest") for m in out}
    paths = {os.path.realpath(m["path"]) for m in out if m.get("path")}
    for d in disk:
        if d["name"] not in seen and os.path.realpath(d["path"]) not in paths:
            seen.add(d["name"])
            paths.add(os.path.realpath(d["path"]))
            out.append(d)
    return out


class _ArrayParts:
    """The `parts` of a metadata array, made when they are looked at. gguf's reader makes two numpy views per string,
    which for a 150k-token vocabulary with its merges takes seconds and hundreds of MB before anyone asked for it."""

    def __init__(self, head: list, data, starts, lengths=None):
        self.head, self.data, self.starts, self.lengths = head, data, starts, lengths
        self.per = 1 if lengths is None else 2           # a string is two parts: its length and its bytes
        self.count = len(data) if lengths is None else len(starts)

    def __len__(self):
        return len(self.head) + self.per * self.count

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        i = int(i) + (len(self) if i < 0 else 0)
        if i < len(self.head):
            return self.head[i]
        j, k = divmod(i - len(self.head), self.per)
        if not 0 <= j < self.count:
            raise IndexError(i)
        if self.lengths is None:
            return self.data[j:j + 1]
        if k == 0:
            return self.lengths[j:j + 1]
        return self.data[self.starts[j]:self.starts[j] + int(self.lengths[j])]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


# Tensors whose own shape ends in a 1, and their dimensions as the converters write them: Qwen's gate for the shared
# expert is a matrix with one output, [D, 1], and GLM's convolutions are [kernel, 1, channels, 1].
_ENDS_IN_ONE = {"ffn_gate_inp_shexp.weight": 2, "ssm_conv1d_q.weight": 4, "ssm_conv1d_k.weight": 4, "ssm_conv1d_v.weight": 4}


def _own_shape(name: str, shape) -> list[int]:
    """A tensor's dimensions without the ones that llama-quantize fills them up to four with (see `_Reader._own_dims`)."""
    n = len(shape)
    while n > 1 and int(shape[n - 1]) == 1:
        n -= 1
    n = max(n, _ENDS_IN_ONE.get(name.split(".", 2)[-1], 1))
    return [int(x) for x in shape[:n]] + [1] * (n - len(shape))


class _Reader(GGUFReader):
    """gguf's reader, except that metadata arrays are indexed in one go instead of element by element. Same fields,
    same values, same errors for a damaged file; opening a model with a big vocabulary takes tenths of a second."""

    MOST = 1 << 30           # gguf.cpp's limit on array elements and string bytes

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.tensors = [self._own_dims(t) for t in self.tensors]

    @classmethod
    def _own_dims(cls, t):
        """llama-quantize writes four dimensions for every tensor (a matrix as [in, out, 1, 1]), the converters only a
        tensor's own. The same model must look the same either way, and as the converter wrote it: fingerprints hash the
        shapes, and an adapter must fit them."""
        n = len(_own_shape(t.name, t.shape))
        if n == len(t.shape):
            return t
        shape = np.ones(n, dtype=t.shape.dtype)
        shape[:len(t.shape)] = t.shape[:n]                 # (in `data`, the last axis counts bytes when it is quantized)
        return t._replace(shape=shape, data=t.data.reshape(*(int(x) for x in shape[:0:-1]), t.data.shape[-1]))

    def _build_fields(self, offs: int, count: int) -> int:
        if self.byte_order != "I" or sys.byteorder != "little":
            return super()._build_fields(offs, count)
        for _ in range(int(count)):
            start = offs
            klen, kdata = self._get_str(offs)
            offs += int(klen.nbytes + kdata.nbytes)
            key = str(bytes(kdata), encoding="utf-8")
            if "\0" in key:
                raise ValueError(f"Key {key!r} contains a NUL byte")
            kind = self._get(offs, np.uint32)
            offs += 4
            head = [klen, kdata, kind]
            item = self._get(offs, np.uint32) if int(kind[0]) == GGUFValueType.ARRAY else None
            if item is not None and int(item[0]) != GGUFValueType.ARRAY:
                size, parts, data, types = self._array(offs, item, head)
            else:
                size, more, idx, types = self._get_field_parts(offs, kind[0])
                parts, data = head + more, [i + len(head) for i in idx]
            self._push_field(_gguf.ReaderField(start, key, parts, data, types), skip_sum=True)
            offs += size
        return offs

    def _array(self, offs: int, item, head: list):
        n = self._get(offs + 4, np.uint64)
        count, start, et = int(n[0]), offs + 12, GGUFValueType(int(item[0]))
        if count > self.MOST:
            raise ValueError(f"Array length {count} exceeds maximum {self.MOST}")
        head, types = [*head, item, n], [GGUFValueType.ARRAY] + ([et] if count else [])
        raw = np.asarray(self.data)
        if et != GGUFValueType.STRING:
            dt = np.dtype(self.gguf_scalar_to_np[et])
            if start + count * dt.itemsize > raw.nbytes:
                raise ValueError(f"An array of {count} {et.name} values exceeds the file's size ({raw.nbytes} bytes)")
            vals = raw[start:start + count * dt.itemsize].view(dt)
            return 12 + vals.nbytes, _ArrayParts(head, vals, None), range(len(head), len(head) + count), types
        starts, lengths = np.empty(count, np.int64), np.empty(count, np.uint64)
        buf, end, at = memoryview(raw), raw.nbytes, start
        for i in range(count):
            if at + 8 > end:
                raise ValueError(f"An array of {count} strings exceeds the file's size ({end} bytes)")
            ln = int.from_bytes(buf[at:at + 8], "little")
            if ln > self.MOST:
                raise ValueError(f"String length {ln} exceeds maximum {self.MOST}")
            if at + 8 + ln > end:
                raise ValueError(f"String length {ln} exceeds remaining file size {end - at - 8}")
            starts[i], lengths[i] = at + 8, ln
            at += 8 + ln
        return at - offs, _ArrayParts(head, raw, starts, lengths), range(len(head) + 1, len(head) + 1 + 2 * count, 2), types


def _open_reader(path) -> _Reader:
    """A reader, or a ValueError that names the file: of a split model's many parts, the one that is damaged."""
    name = Path(path).name
    try:
        return _Reader(str(path))
    except (ValueError, IndexError) as e:
        if "magic" in str(e):
            raise ValueError(f"{name} is not a GGUF file") from e
        short = isinstance(e, IndexError) or any(w in str(e) for w in ("exceeds", "empty file", "reshape", "larger dtype"))
        raise ValueError(f"{name} " + ("is cut short or damaged (an interrupted download or copy?)" if short else
                                       "can't be read") + f": {e}") from e


# Not in `meta`: long, and the tokenizer asks for them with `field`.
_LONG_KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores",
              "tokenizer.chat_template")


def _read_meta(reader, meta: dict) -> dict:
    for k, f in reader.fields.items():
        if k in _LONG_KEYS or k in meta:
            continue
        try:
            meta[k] = f.contents()
        except Exception:
            pass
    return meta


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: list[int]  # ggml order: ne0 (fastest / input dim) first
    n: int


class Place(NamedTuple):
    """Where a tensor's bytes are, for code that reads them itself instead of through the memory map."""
    path: str
    offset: int               # from the start of the file
    n_bytes: int
    ggml_type: Any            # GGMLQuantizationType
    shape: tuple              # ggml order: ne0 (row length) first


@dataclass
class GGUFFile:
    path: str
    reader: GGUFReader = field(repr=False)
    meta: dict
    tensors: dict[str, TensorInfo]

    @classmethod
    def open(cls, path: str) -> "GGUFFile":
        r = _open_reader(path)
        tensors = {}
        for t in r.tensors:
            shape = [int(x) for x in t.shape]
            tensors[t.name] = TensorInfo(t.name, t.tensor_type.name, shape, int(np.prod(shape)))
        return cls(path, r, _read_meta(r, {}), tensors)

    @property
    def paths(self) -> list[Path]:
        return [Path(self.path)]

    def arch(self) -> str:
        return self.meta["general.architecture"]

    def hp(self, key: str, default=None):
        return self.meta.get(f"{self.arch()}.{key}", default)

    def raw(self, name: str):
        return self._index()[name]

    def where(self, name: str) -> Place:
        t = self._index()[name]
        return Place(str(self.path), int(t.data_offset), int(t.n_bytes), t.tensor_type, tuple(int(x) for x in t.shape))

    def load(self, name: str) -> np.ndarray:
        """Dequantize a tensor to float32 numpy, shape reversed from ggml (rows=ne1, cols=ne0)."""
        t = self._index()[name]
        a = dequantize(t.data, t.tensor_type)
        return np.asarray(a, dtype=np.float32)

    def _index(self):
        if not hasattr(self, "_idx"):
            self._idx = {t.name: t for t in self.reader.tensors}
        return self._idx

    def close(self):
        """Let go of the memory map: on Windows a file can't be deleted or replaced as long as it is mapped. (It is unmapped
        once no slice taken from `raw` is still alive.)"""
        self.tensors, self._idx, self.reader = {}, {}, None

    def field(self, key: str):
        return self.reader.fields[key].contents()

    def merged(self):
        """What a writer copies from: `fields`, `tensors` and `endianess` of the whole model (see GGUFSet.merged)."""
        return self.reader


class GGUFSet:
    """A GGUF model the way llama.cpp sees it: one `.gguf` file, or every part of a split model
    (`name-00001-of-00003.gguf`, `name-00002-of-00003.gguf`, …) read together as one. Files are memory-mapped, so
    opening is quick and nothing is read from disk until you look at it.

        with GGUFSet.open("Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf") as g:   # any part opens all of them
            g.arch()                                     # 'qwen4exp'
            g.field("general.name")                      # decoded: str, int, float, bool or a list
            g.field_raw("qwen4exp.ple.head_offsets")     # exact: a numpy array, uint64 stays uint64
            t = g.tensors["blk.0.attn_q.weight"]         # GGUFSet.Tensor(shard, tensor, ggml_type, shape, n_bytes)
            g.tensor_bytes("blk.0.attn_q.weight", 0, 4096)   # its first 4 KB, raw (still quantized)
            g.row_bytes("blk.0.attn_q.weight")           # bytes per row at its quantization

    `tensors` is the merged index of every part, by tensor name. Shapes are in ggml order (ne0, the row length,
    first), as in `TensorInfo`. Problems that don't stop reading (a part whose `split.no` doesn't match its
    position, a tensor count that disagrees with `split.tensors.count`) are logged in `warnings`; missing parts and
    a tensor that appears in two parts raise.

    It also offers all of `GGUFFile` (path, meta, hp, raw, load, field, where, and tensors with dtype, shape and n), so
    code that takes a model file takes a set.
    """

    class Tensor(NamedTuple):
        """One tensor in the merged index."""
        shard: int                # which file of the set it's in (0 = the first)
        tensor: Any               # the gguf ReaderTensor (name, tensor_type, data_offset, data …)
        ggml_type: Any            # GGMLQuantizationType, e.g. GGMLQuantizationType.Q4_K
        shape: tuple              # ggml order: ne0 (row length) first
        n_bytes: int              # bytes on disk, at its quantization

        @property
        def name(self) -> str:
            return self.tensor.name

        @property
        def n_elements(self) -> int:
            return int(self.tensor.n_elements)

        @property
        def dtype(self) -> str:
            return self.ggml_type.name

        @property
        def n(self) -> int:
            return int(self.tensor.n_elements)

    _MISSING = object()

    def __init__(self, paths: list, readers: list):
        self.paths = [Path(p) for p in paths]
        self.readers = list(readers)
        self.warnings: list[str] = []
        self._meta: dict | None = None
        self.tensors: dict[str, GGUFSet.Tensor] = {}
        for i, r in enumerate(self.readers):
            for t in r.tensors:
                if t.name in self.tensors:
                    first = self.paths[self.tensors[t.name].shard].name
                    raise ValueError(f"Tensor {t.name} is in two parts of the model: {first} and {self.paths[i].name}")
                self.tensors[t.name] = GGUFSet.Tensor(i, t, t.tensor_type, tuple(int(x) for x in t.shape), int(t.n_bytes))
        self._check_split()

    # ------------------------------------------------------------------ opening and closing
    @staticmethod
    def shard_paths(path) -> list[Path]:
        """Every file of the model `path` belongs to, in order: `[path]` for a single file, all N parts for a split
        one (whichever part `path` names). Raises FileNotFoundError, naming them, if any part is missing."""
        p = Path(path).expanduser()
        m = _SPLIT.search(p.name)
        if not m or int(m.group(2)) < 1:
            if not p.exists():
                raise FileNotFoundError(f"No such GGUF file: {p}")
            return [p]
        n, prefix, ext = int(m.group(2)), p.name[:m.start()], p.name[-5:]
        paths = [p.with_name(f"{prefix}-{i:05d}-of-{m.group(2)}{ext}") for i in range(1, n + 1)]
        missing = [q.name for q in paths if not q.exists()]
        if missing:
            raise FileNotFoundError(f"Split model {prefix} is missing {len(missing)} of its {n} parts: {', '.join(missing)}")
        return paths

    @classmethod
    def open(cls, path) -> "GGUFSet":
        """Open a single GGUF, or all parts of a split one (pass any part)."""
        paths = cls.shard_paths(path)
        readers = [_open_reader(p) for p in paths]
        return cls(paths, readers)

    def close(self):
        """Let go of the memory maps. (They are unmapped once no slice you took from `tensor_bytes` or `field_raw`
        is still alive.)"""
        self.tensors = {}
        self.readers = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"<GGUFSet {self.paths[0].name if self.paths else '?'} · {len(self.paths)} file(s) · {len(self.tensors)} tensors>"

    def __len__(self):
        return len(self.tensors)

    def __contains__(self, key: str) -> bool:
        """`key in g`: whether the metadata has that key (use `name in g.tensors` for tensors)."""
        return self._field(key) is not None

    def _check_split(self):
        def own(r, key):
            f = r.fields.get(key)
            return None if f is None else f.contents()
        count = own(self.readers[0], "split.count") if self.readers else None
        if count is not None and int(count) != len(self.readers):
            if len(self.readers) == 1:
                self.warnings.append(f"{self.paths[0].name} says it is part of a {count}-part split model, but its name "
                                     "doesn't follow the -00001-of-0000N.gguf pattern, so only this part was opened")
            else:
                self.warnings.append(f"split.count says {count} parts; {len(self.readers)} were opened")
        for i, r in enumerate(self.readers):
            no = own(r, "split.no")
            if no is not None and int(no) != i:
                self.warnings.append(f"{self.paths[i].name} has split.no {no} but is part {i} by its name")
        total = own(self.readers[0], "split.tensors.count") if self.readers else None
        if total is not None and int(total) != len(self.tensors):
            self.warnings.append(f"split.tensors.count says {total} tensors; the parts hold {len(self.tensors)}")
        for w in self.warnings:
            print(f"[gguf] {w}")

    # ------------------------------------------------------------------ metadata
    def files(self) -> list[dict]:
        """[{name, size}] of every file in the set, in order."""
        return [{"name": p.name, "size": p.stat().st_size} for p in self.paths]

    def keys(self) -> list[str]:
        """Every metadata key, in file order (the first part's first; a key repeated in later parts is listed once)."""
        out, seen = [], set()
        for r in self.readers:
            for k in r.fields:
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        return out

    def _field(self, key: str):
        for r in self.readers:
            f = r.fields.get(key)
            if f is not None:
                return f
        return None

    def field(self, key: str, default=_MISSING):
        """A metadata value, decoded (str, int, float, bool, or a list of them), from the first part that has it.
        Raises KeyError if no part has it, unless you give a `default`."""
        f = self._field(key)
        if f is None:
            if default is GGUFSet._MISSING:
                raise KeyError(key)
            return default
        return f.contents()

    def field_raw(self, key: str):
        """A metadata value exactly as stored: a numpy scalar for a number (np.uint64, np.float32 …), a numpy array
        of the stored dtype for a numeric array (int64/uint64 are never turned into floats), `bytes` for a string and
        a list of `bytes` for an array of strings (not decoded). Raises KeyError if no part has the key."""
        f = self._field(key)
        if f is None:
            raise KeyError(key)
        vt = f.types[0]
        if vt == GGUFValueType.STRING:
            return bytes(f.parts[-1])
        if vt != GGUFValueType.ARRAY:
            return f.parts[-1][0]
        if len(f.types) == 1:   # an empty array: only its element type and length (0) are stored
            # The reader's parts for an array are [key length, key, value type, element type, count, …elements], so
            # the element type is parts[3] (parts[0] is the key's length).
            et = GGUFValueType(int(f.parts[3][0]))
            if et == GGUFValueType.STRING:
                return []
            return np.empty(0, dtype=GGUFReader.gguf_scalar_to_np.get(et, np.uint8))
        if f.types[-1] == GGUFValueType.STRING:
            return [bytes(f.parts[i]) for i in f.data]
        return np.concatenate([f.parts[i] for i in f.data])

    def arch(self) -> str:
        return self.field("general.architecture")

    @property
    def path(self) -> str:
        """The first part (the whole model when there is one file)."""
        return str(self.paths[0])

    @property
    def meta(self) -> dict:
        """Every metadata value except the long tokenizer lists, as `GGUFFile.meta`. The first part that has a key
        counts, as in `field`."""
        if self._meta is None:
            meta: dict = {}
            for r in self.readers:
                _read_meta(r, meta)
            self._meta = meta
        return self._meta

    def hp(self, key: str, default=None):
        return self.meta.get(f"{self.arch()}.{key}", default)

    @property
    def reader(self):
        """The file's reader, when the model is one file. A split model has none (AttributeError): its parts are in
        `readers`, and `merged()` shows them as one."""
        if len(self.readers) != 1:
            raise AttributeError(f"a model of {len(self.readers)} files has no single reader; use .readers or .merged()")
        return self.readers[0]

    def merged(self):
        """`fields`, `tensors` and `endianess` of all parts together, for code that writes a copy of the model as one
        file. The split.* keys are left out: they are about the parts."""
        if len(self.readers) == 1:
            return self.readers[0]
        fields: dict = {}
        for r in self.readers:
            for k, f in r.fields.items():
                if not k.startswith("split."):
                    fields.setdefault(k, f)
        return SimpleNamespace(fields=fields, tensors=[t.tensor for t in self.tensors.values()],
                               endianess=self.readers[0].endianess, alignment=self.readers[0].alignment)

    # ------------------------------------------------------------------ tensors
    def raw(self, name: str):
        """The gguf ReaderTensor of a tensor: name, tensor_type, shape, data (memory-mapped, still quantized)."""
        return self.tensors[name].tensor

    def load(self, name: str) -> np.ndarray:
        """Dequantize a tensor to float32 numpy, shape reversed from ggml (rows=ne1, cols=ne0)."""
        t = self.tensors[name].tensor
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    def where(self, name: str) -> Place:
        t = self.tensors[name]
        return Place(str(self.paths[t.shard]), int(t.tensor.data_offset), t.n_bytes, t.ggml_type, t.shape)

    def tensor_bytes(self, name: str, start: int = 0, n: int | None = None) -> np.ndarray:
        """`n` raw bytes of a tensor starting `start` bytes in (all of it from `start` when `n` is None), as a uint8
        memory-mapped slice: still quantized, nothing decoded or copied. Asking for bytes outside the tensor raises
        ValueError rather than quietly returning fewer."""
        t = self.tensors[name]
        if n is None:
            n = t.n_bytes - start
        if start < 0 or n < 0 or start + n > t.n_bytes:
            raise ValueError(f"{name} has {t.n_bytes} bytes; asked for {n} from byte {start}")
        off = int(t.tensor.data_offset) + int(start)
        return self.readers[t.shard].data[off:off + int(n)]

    def row_bytes(self, name: str) -> int:
        """Bytes one row (ne0 elements) of a tensor takes at its quantization."""
        t = self.tensors[name]
        block, size = _gguf.GGML_QUANT_SIZES[t.ggml_type]
        if t.shape[0] % block:
            raise ValueError(f"{name}: row length {t.shape[0]} is not a whole number of {t.ggml_type.name} blocks of {block}")
        return t.shape[0] // block * size

    def endian(self, name: str) -> str:
        """'<' or '>': the byte order of the part a tensor is in (for viewing its raw bytes as numbers)."""
        return ">" if self.readers[self.tensors[name].shard].endianess == _gguf.GGUFEndian.BIG else "<"


class _Writer(GGUFWriter):
    """GGUFWriter that can also write empty metadata arrays (present in some Ollama GGUFs)."""

    def _pack_val(self, val, vtype, add_vtype, sub_type=None):
        if vtype == GGUFValueType.ARRAY and hasattr(val, "__len__") and len(val) == 0:
            out = bytearray()
            if add_vtype:
                out += self._pack("I", vtype)
            out += self._pack("I", sub_type if sub_type is not None else GGUFValueType.INT32)
            out += self._pack("Q", 0)
            return bytes(out)
        return super()._pack_val(val, vtype, add_vtype, sub_type)


def item_type(f) -> GGUFValueType | None:
    """The type of a metadata list's items; None for anything but a list. gguf's reader takes it from the first item, so for an
    empty list it is looked up in the file: llama.cpp refuses a model whose empty list of texts is said to hold numbers."""
    if f.types[0] != GGUFValueType.ARRAY:
        return None
    return f.types[1] if len(f.types) > 1 else GGUFValueType(int(f.parts[-2][0]))         # (before the list's length)


STACK_8BIT = 1 << 29        # weights: a stack of experts with at least this many is stored as 8-bit numbers when edited


def edited_type(at: Place) -> GGMLQuantizationType:
    """How a tensor with edits is stored in a new file: as 16-bit numbers, so the copy computes what Periscope showed. A
    stack of experts that would be 1 GB or more that way (one edited expert drags hundreds along, since a tensor has one
    type) as 8-bit ones: twice the size of the 4-bit original instead of four times. What the converter left as 32-bit
    numbers (norms, biases, routers) stays so: llama.cpp can't calculate with some of those in another type."""
    if at.ggml_type == GGMLQuantizationType.F32:
        return GGMLQuantizationType.F32
    if len(at.shape) == 3 and math.prod(at.shape) >= STACK_8BIT and at.shape[0] % 32 == 0:
        return GGMLQuantizationType.Q8_0
    return GGMLQuantizationType.F16


def _type_bytes(kind, n: int) -> int:
    block, size = _gguf.GGML_QUANT_SIZES[kind]
    return n // block * size


def edited_gguf_size(src, replaced) -> int:
    """Bytes the file `write_edited_gguf` writes will have, within a few MB (its metadata)."""
    total = 1 << 20
    for f in src.merged().fields.values():
        total += sum(int(p.nbytes) for p in f.parts) if not isinstance(f.parts, _ArrayParts) else \
            int(f.parts.data.nbytes if f.parts.lengths is None else f.parts.lengths.sum() + 8 * f.parts.count)
    for name, t in src.tensors.items():
        at = src.where(name)
        total += _type_bytes(edited_type(at), t.n) if name in replaced else at.n_bytes
    return total


def _encoded(a, kind, swap: bool) -> np.ndarray:
    """float32 weights [.., width] as numbers of `kind`: F32, F16, or Q8_0 with the same bytes gguf's quantizer gives."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) if isinstance(a, np.ndarray) else a.detach().float().cpu()
    if kind != GGMLQuantizationType.Q8_0:
        out = (t.half() if kind == GGMLQuantizationType.F16 else t).numpy()
        return out.byteswap() if swap else out
    x = t.reshape(-1, 32)
    d = x.abs().amax(1, keepdim=True) / 127
    q = x * torch.where(d == 0, d, 1 / d)
    q = (torch.sign(q) * (q.abs() + 0.5).floor()).to(torch.int8)
    d = d.half().numpy()
    return np.concatenate([(d.byteswap() if swap else d).view(np.uint8), q.numpy().view(np.uint8)], 1)


def write_edited_gguf(src, out_path: str, replaced: dict, progress=None) -> dict:
    """Copy a model (a GGUFFile, or a GGUFSet of one or more parts) into one new GGUF, with some tensors replaced. All
    metadata and every other tensor are copied byte for byte, a few MB at a time, so a file of any size takes little
    memory. An edited tensor changes its type (`edited_type`).

    `replaced`: tensor name -> its new weights in numpy order, or, for a stack of experts, {expert: weights} with only
    those that changed; the others are taken from the file, one at a time. Weights may be given as a function that
    makes them when they are needed. `progress(bytes done, bytes in all)` is called as it goes and may raise to stop.
    The file gets its name when it is whole. Returns {"path", "bytes", "types": {tensor: how it was stored}}."""
    from .big.quants import expand
    whole, out = src.merged(), Path(out_path)
    unknown = [n for n in replaced if n not in src.tensors]
    if unknown:
        raise RuntimeError(f"This model has no tensor {unknown[0]}")
    part = out.with_name(out.name + ".partial")
    w = _Writer(str(part), arch=src.arch(), endianess=whole.endianess)
    w.data_alignment = int(getattr(whole, "alignment", 0) or w.data_alignment)
    swap = (whole.endianess == _gguf.GGUFEndian.BIG) != (sys.byteorder == "big")
    for f in whole.fields.values():
        if f.name == "general.architecture" or f.name.startswith(("GGUF.", "split.")):
            continue
        w.add_key_value(f.name, f.contents(), f.types[0], sub_type=item_type(f))
    todo, total = [], 0
    for name, t in src.tensors.items():
        at = src.where(name)
        kind = edited_type(at) if name in replaced else at.ggml_type
        size = _type_bytes(kind, t.n) if name in replaced else at.n_bytes
        shape = (*src.raw(name).data.shape[:-1], at.shape[0])             # (the last axis of `data` counts bytes)
        w.add_tensor_info(name, [int(n) for n in shape], np.dtype(np.float16), size, kind)
        todo.append((name, at, kind, size))
        total += size
    done, files, buf = 0, {}, memoryview(bytearray(8 << 20))
    make = lambda v: v() if callable(v) else v                                                     # noqa: E731

    def write(fo, data):
        nonlocal done
        fo.write(data)
        done += len(data)
        if progress:
            progress(done, total)

    def copy(fo, at, start, n):
        f = files.get(at.path) or files.setdefault(at.path, open(at.path, "rb", buffering=0))
        f.seek(at.offset + start)
        while n:
            got = f.readinto(buf[:min(n, len(buf))])
            if not got:
                raise RuntimeError(f"{Path(at.path).name} ends too early: was it changed or moved?")
            write(fo, buf[:got])
            n -= got
    try:
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        fo = w.fout[0]
        w.write_padding(fo, fo.tell())
        for name, at, kind, size in todo:
            new = replaced.get(name)
            if new is None:
                copy(fo, at, 0, size)
            elif isinstance(new, dict):
                E, each = at.shape[-1], at.n_bytes // at.shape[-1]
                for e in range(E):
                    if e in new:
                        a = make(new[e])
                    elif kind == at.ggml_type:
                        copy(fo, at, e * each, each)
                        continue
                    else:
                        raw = np.array(src.raw(name).data[e])          # in memory: the file is a read-only map
                        if swap:
                            a = np.asarray(dequantize(raw, at.ggml_type), dtype=np.float32)
                        else:
                            import torch
                            a = expand(torch.from_numpy(raw.view(np.uint8).reshape(at.shape[1], -1)), at.ggml_type)
                    write(fo, memoryview(_encoded(a, kind, swap)).cast("B"))
            else:
                a = make(new)
                if a.size != src.tensors[name].n:
                    raise RuntimeError(f"The new weights of {name} are {list(a.shape)}; the tensor is {list(reversed(at.shape))}")
                write(fo, memoryview(_encoded(a, kind, swap)).cast("B"))
            w.write_padding(fo, size)
        w.close()
        os.replace(part, out)
    except BaseException:
        for f in w.fout or []:
            f.close()
        part.unlink(missing_ok=True)
        raise
    finally:
        for f in files.values():
            f.close()
    return {"path": str(out), "bytes": out.stat().st_size, "types": {n: k.name for n, _, k, _ in todo if n in replaced}}


def room_for(path, need: int, what: str = "The new file") -> int:
    """Free bytes on the drive of `path`; RuntimeError, with the numbers, if `need` bytes don't fit on it."""
    d = Path(path)
    while not d.exists():
        d = d.parent
    free = shutil.disk_usage(d).free
    if free < need + (1 << 28):                                         # the system needs some to breathe
        raise RuntimeError(f"{what} would be {need / 1e9:.1f} GB, and the drive with {d} has {free / 1e9:.1f} GB free. "
                           "Make room there first.")
    return free


# Where Ollama's installers put its program. An app started from the Mac's Dock doesn't look in the first three: they are
# only on the PATH of a terminal.
_OLLAMA_PLACES = ("/usr/local/bin", "/opt/homebrew/bin", "/Applications/Ollama.app/Contents/Resources",
                  "~/Applications/Ollama.app/Contents/Resources", "~/.local/bin", "%LOCALAPPDATA%/Programs/Ollama")
NO_OLLAMA = "Ollama isn't on this computer, so the new model wasn't added to it"


def ollama_program() -> str | None:
    """Ollama's command line, or None where it isn't installed."""
    found = shutil.which("ollama")
    for d in _OLLAMA_PLACES if not found else ():
        p = Path(os.path.expandvars(os.path.expanduser(d))) / ("ollama.exe" if os.name == "nt" else "ollama")
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return found


def ollama_create(name: str, gguf_path: str, renderer: str | None, parser: str | None, params: str,
                  template: str | None = None, system: str | None = None) -> str:
    """Register a GGUF with Ollama as a new model via the CLI (works for local file paths).
    Carries over the source model's chat handling: RENDERER/PARSER when it has them, else TEMPLATE/SYSTEM."""
    lines = [f"FROM {gguf_path}"]
    if renderer:
        lines.append(f"RENDERER {renderer}")
    if parser:
        lines.append(f"PARSER {parser}")
    if template and not renderer and '"""' not in template:
        lines.append(f'TEMPLATE """{template}"""')
    if system and '"""' not in system:
        lines.append(f'SYSTEM """{system}"""')
    for ln in params.splitlines():
        ln = ln.strip()
        if ln:
            k, _, v = ln.partition(" ")
            lines.append(f"PARAMETER {k} {v.strip()}")
    mf = Path(gguf_path).with_suffix(".Modelfile")
    mf.write_text("\n".join(lines) + "\n")
    program = ollama_program()
    if program is None:
        raise RuntimeError(f"{NO_OLLAMA}. The file is finished: {gguf_path}")
    p = subprocess.run([program, "create", name, "-f", str(mf)], capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(f"The new file is finished ({gguf_path}), but Ollama didn't take it: "
                           f"{p.stderr.strip() or p.stdout.strip() or f'it ended with code {p.returncode}'}")
    return p.stdout.strip()


# ---------------------------------------------------------------------------- GGUF files outside Ollama
# Other apps keep plain .gguf files on disk: the Hugging Face cache, Atomic Chat and Jan (both keep a settings.json
# whose data_folder holds llamacpp/models/<org>/<model>/model.gguf), LM Studio, GPT4All and llama.cpp's own cache.

def _app_support_dirs() -> list[Path]:
    h = Path.home()
    out = [h / "Library" / "Application Support", h / ".config", h / ".local" / "share"]
    for env in ("APPDATA", "LOCALAPPDATA"):
        if os.environ.get(env):
            out.append(Path(os.environ[env]))
    return out


def known_model_folders() -> list[dict]:
    """Model folders of common local-AI apps that exist on this machine: [{label, path}]."""
    h, out = Path.home(), []

    def add(label, p):
        p = Path(p)
        try:
            if p.is_dir() and all(Path(o["path"]).resolve() != p.resolve() for o in out):
                out.append({"label": label, "path": str(p)})
        except OSError:
            pass
    for env in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(env):
            add("Hugging Face", os.environ[env])
    if os.environ.get("HF_HOME"):
        add("Hugging Face", Path(os.environ["HF_HOME"]) / "hub")
    add("Hugging Face", h / ".cache" / "huggingface" / "hub")
    for base in _app_support_dirs():
        for app_dir, label in (("Atomic-Chat", "Atomic Chat"), ("chat.atomic.app", "Atomic Chat"), ("Atomic Chat", "Atomic Chat"),
                               ("Jan", "Jan"), ("jan.ai.app", "Jan")):
            d = base / app_dir
            datas = [d / "data", d]
            try:
                df = json.loads((d / "settings.json").read_text()).get("data_folder")
                if df:
                    datas.insert(0, Path(df))
            except Exception:
                pass
            for data in datas:
                add(label, data / "llamacpp" / "models")
        add("GPT4All", base / "nomic.ai" / "GPT4All")
        add("llama.cpp", base / "llama.cpp")
    add("LM Studio", h / ".lmstudio" / "models")
    add("LM Studio", h / ".cache" / "lm-studio" / "models")
    add("llama.cpp", h / "Library" / "Caches" / "llama.cpp")
    add("llama.cpp", h / ".cache" / "llama.cpp")
    add("Downloaded", Path(os.environ.get("PERISCOPE_DATA") or h / ".periscope").expanduser() / "models")      # (hub.default_folder)
    return out


def total_memory() -> int:
    """Physical memory in bytes (unified memory on Apple Silicon), or 0 if unknown."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        pass
    try:   # Windows
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                        ("total", "avail", "tpage", "apage", "tvirt", "avirt", "aext")]
        m = MS(); m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.total)
    except Exception:
        return 0


def _params_from_label(label) -> float:
    """'2B' -> 2e9, '1B-a400M' -> 1e9, '8x7B' -> 56e9, '461M' -> 4.61e8; 0 when unknown."""
    m = re.match(r"\s*(?:(\d+)x)?([\d.]+)\s*([KMBT])", str(label or ""), re.I)
    if not m:
        return 0.0
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(3).upper()]
    return float(m.group(2)) * mult * (int(m.group(1)) if m.group(1) else 1)


_FILE_TYPE = {}


def _quant_name(ft) -> str | None:
    if ft is None:
        return None
    if not _FILE_TYPE:
        try:      # in one step: several threads read headers. 143 is newer than the vendored list
            _FILE_TYPE.update({143: "PTQ1_0", **{int(e.value): e.name.replace("MOSTLY_", "") for e in _gguf.LlamaFileType}})
        except Exception:
            pass
    return _FILE_TYPE.get(int(ft), f"type {ft}")


def _known_quant(ft) -> str | None:
    """The file type's name, or None if there is none, or none that means anything here."""
    q = _quant_name(ft)
    return None if q is None or q == "GUESSED" or q.startswith("type ") else q


def _kind_name(kind: int) -> str:
    try:
        return GGMLQuantizationType(kind).name
    except ValueError:
        return {143: "PTQ1_0"}.get(kind, f"type {kind}")


def _human(n: float) -> str:
    """1.9e9 -> '1.9B', 3.2e11 -> '320B'."""
    for div, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{n / div:.1f}".removesuffix(".0") + unit if n < 10 * div else f"{n / div:.0f}{unit}"
    return str(int(n))


_META_CACHE: dict = {}


# What these do isn't in their metadata, so it is written here by the names llama.cpp gives them. (A model that isn't listed
# says it itself when it is opened.)
_SILENT = {
    **dict.fromkeys(("t5", "t5encoder", "cohere_asr_v2", "eagle3", "dflash", "gemma4-assistant"), "encoder"),
    **dict.fromkeys(("dream", "llada", "llada-moe", "rnd1"), "whole"),
    **dict.fromkeys(("bert", "eurobert", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert", "nomic-bert", "nomic-bert-moe",
                     "gemma-embedding", "gemma-embedding2", "llama-embed"), "compares"),
    **dict.fromkeys(("wavtokenizer-dec", "kokoro", "tiny-voca", "qwen3tts", "pockettts", "zonos3"), "speaks"),
    "moshi": "listens"}


def _silent(meta: dict) -> str | None:
    """Of a model that doesn't write text word by word, what it does instead: "compares" texts (embeddings, judges), fills in a
    "whole" text at once, "speaks" or "listens", is an "encoder" (or a helper) of another, or has no words ("wordless"). None: nothing here says so."""
    arch = meta.get("general.architecture")
    if arch in _SILENT:
        return _SILENT[arch]
    if meta.get(f"{arch}.pooling_type") in (1, 2, 3, 4):             # mean, first, last, judge
        return "compares"
    if meta.get("tokenizer.ggml.model") in ("none", "no_vocab"):
        return "wordless"
    return "whole" if meta.get(f"{arch}.attention.causal") is False else None


def gguf_file_info(path: str) -> dict:
    """Header facts about one .gguf file (cached by path, size and time of change). Keys starting with _ are for
    `_model_facts`, which adds up the parts of a split model."""
    st = os.stat(path)
    key = (path, st.st_mtime, st.st_size)
    if key not in _META_CACHE:
        info = {}
        try:
            h = read_header(path)
            f = h["meta"].get
            arch, ft = f("general.architecture"), f("general.file_type")
            info = {"arch": arch, "layers": f(f"{arch}.block_count"), "d_model": f(f"{arch}.embedding_length"),
                    "experts": f(f"{arch}.expert_count"), "parameter_size": f("general.size_label"),
                    "title": f("general.name"), "gguf_type": f("general.type"),
                    "quantization": _known_quant(ft),
                    "silent": _silent(h["meta"]),
                    "_params": h.get("params"), "_stated": f("general.parameter_count"), "_kinds": h.get("kinds") or {},
                    "_split": f("split.count") or 1}
            if not h["meta"]:
                info["error"] = (f"{os.path.basename(path)} isn’t a GGUF model, whatever its name says. Download it again: a failed "
                                 "download can leave an empty file or a web page in its place.")
            elif h.get("cut"):
                info["error"] = (f"{os.path.basename(path)} is cut short: it ends inside its list of weights. Download or "
                                 "copy it again.")
            elif h.get("end") and st.st_size < h["end"]:
                gone = (h["end"] - st.st_size) / h["end"]
                info["error"] = (f"{os.path.basename(path)} is cut short: {f'{gone:.0%}' if gone >= 0.01 else 'less than 1%'} of it "
                                 "is missing. Download or copy it again.")
        except Exception as e:
            why = "it is damaged or cut short" if isinstance(e, _CutShort) else e.__class__.__name__
            info = {"error": f"Not a readable GGUF file ({why})"}
            if isinstance(e, OSError):      # the drive's trouble, or a permission's: look again next time
                return info
        _META_CACHE[key] = info
    return dict(_META_CACHE[key])


# Unsloth's dynamic quantizations: the file's own type is only the nearest standard one (UD-Q4_K_XL says Q4_K_M).
_UD = re.compile(r"(?<![A-Za-z0-9])UD-(?:I|T|PT)?Q\d[A-Z0-9_]*", re.I)


def _model_facts(parts: list[str], missing: list[str] = (), named: str = "") -> dict:
    """What a model's files say it is, from their headers alone (`parts` in order; `missing`: names of parts that aren't
    there; `named`: its file name or tag). Whether it can be opened is not decided here (Engine.why_not).

    size, size_bytes_total   bytes on disk, all parts that are there together
    n_params                 how many weights it has. `n_params_from` says how that is known: "shapes" (every tensor of
                             every part counted), "metadata" (general.parameter_count), "label" (the 35B of its name)
                             or "estimate" (parts are missing: as many weights in each as in those that are there)
    empty                    True where there are no weights in it at all (only a vocabulary)
    silent                   None, or what it does instead of writing text word by word (see `_silent`)
    mem_need                 bytes to hold all of it as 8-bit numbers, a tenth added for working room. A model that is
                             read from disk piece by piece needs far less
    parts, missing_parts     of a split model: its files' paths, and the names of those that aren't there"""
    infos = [gguf_file_info(p) for p in parts]
    facts = {k: v for k, v in infos[0].items() if not k.startswith("_")}
    err = next((i["error"] for i in infos if i.get("error")), None)
    if err:
        facts["error"] = err
    facts["size"] = facts["size_bytes_total"] = sum(os.path.getsize(p) for p in parts)
    count = max(int(infos[0].get("_split") or 1), len(parts) + len(missing))
    if count > 1:
        facts["parts"], facts["missing_parts"] = list(parts), list(missing)
        if len(parts) + len(missing) < count:        # it says it is a part, and its name doesn't lead to the others
            more = count - len(parts) - len(missing)
            facts["missing_parts"].append(f"{more} more, which this file's name doesn't lead to")
        facts["split"] = count
    label = facts.get("parameter_size")
    said, stated = int(_params_from_label(label)), int(infos[0].get("_stated") or 0)
    counted = sum(i.get("_params") or 0 for i in infos)
    # The converter's own label for experts is "experts x (shared weights + one expert)": 512x1.2B. That is no size.
    product = bool(re.match(r"\s*\d+x", str(label or "")))
    if counted and len(parts) == count and all(i.get("_params") is not None for i in infos):
        n, how = counted, "shapes"
    elif stated:
        n, how = stated, "metadata"
    elif said and not (product and counted):
        n, how = said, "label"
    else:
        n, how = (counted * count // len(parts), "estimate") if counted else (None, None)
    facts["n_params"], facts["n_params_from"] = n, how
    if not counted and len(parts) == count and all(i.get("_params") == 0 for i in infos):
        facts["empty"] = True
    if n and (not label or product and not 0.5 < said / n < 2):
        facts["parameter_size"] = _human(n)
    kinds: dict = {}
    for i in infos:
        for k, c in (i.get("_kinds") or {}).items():
            kinds[k] = kinds.get(k, 0) + c
    ud = _UD.search(named)
    if ud:
        facts["quantization"] = ud.group(0).upper()
    elif not facts.get("quantization") and kinds:     # no file type, or one newer than this list: what most of it is in
        facts["quantization"] = _kind_name(max(kinds, key=kinds.get))
    facts["mem_need"] = int((n or facts["size"] * 2) * 1.1)     # int8 in memory ≈ 1 byte per weight
    return facts


def _add_facts(item: dict, parts: list[str], missing: list[str], named: str):
    """`_model_facts` for an Ollama model: what Ollama itself says about it (size, label, quantization) stays."""
    item["path"] = parts[0]
    try:
        facts = _model_facts(parts, missing, named)
    except OSError:
        return
    facts.pop("title", None)
    for k, v in facts.items():
        if item.get(k) in (None, "", 0, "unknown"):
            item[k] = v


_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
_GENERIC = {"model", "ggml-model", "weights", "main"}


def _display_name(p: Path, root: Path, label: str) -> str:
    try:
        rel = p.relative_to(root).parts
    except ValueError:
        rel = p.parts[-3:]
    stem = _SPLIT.sub("", p.name) if _SPLIT.search(p.name) else p.stem      # without -00001-of-00003
    if label == "Hugging Face" and rel and rel[0].startswith("models--"):   # models--org--repo/snapshots/<rev>/file
        repo = rel[0][len("models--"):].replace("--", "/")
        return f"{repo} · {stem}"
    if stem.lower() in _GENERIC and len(rel) >= 2:
        return "/".join(rel[-3:-1]) if len(rel) >= 3 else rel[-2]
    return stem


def split_parts(path) -> tuple[list[Path], list[str], int]:
    """(the files of the model that `path` belongs to, the names of parts that aren't there, how many there should be)."""
    p = Path(path)
    m = _SPLIT.search(p.name)
    n = int(m.group(2)) if m else 1
    if n < 2:
        return [p], [], 1
    names = [f"{p.name[:m.start()]}-{i:05d}-of-{m.group(2)}{p.name[-5:]}" for i in range(1, n + 1)]
    there = {x for x in names if p.with_name(x).exists()}
    return [p.with_name(x) for x in names if x in there] or [p], [x for x in names if x not in there], n


def describe_file(path: str, label: str = "File", root: str | None = None) -> dict:
    """A picker entry for one model on disk: a .gguf file, or a split one by any of its parts (`path` is then its first
    part and `split` the number of parts). See `_model_facts` for what it says."""
    parts, missing, _ = split_parts(path)
    p = parts[0]
    return {"name": _display_name(p, Path(root) if root else p.parent, label), "path": str(p), "source": "file",
            "where": label, **_model_facts([str(q) for q in parts], missing, p.name)}


def _walk_gguf(root: Path, max_depth: int = 7, limit: int = 1000, published: list | None = None):
    """Every model under a folder, once: its file, or the first part there is of a split one. `published`: a list that gets the
    folders of models as their makers publish them (.safetensors), which convert.py makes a GGUF of."""
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if len(Path(dirpath).parts) - root_depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "blobs"]
        if published is not None and "config.json" in filenames and any(f.endswith(".safetensors") for f in filenames) and \
                not any(f.lower().endswith(".gguf") for f in filenames) and not (Path(dirpath).parent / "model_index.json").exists():
            published.append(Path(dirpath))                # (with a model_index.json above it: a part of what makes pictures)
        seen = set()
        for fn in sorted(filenames):
            if not fn.lower().endswith(".gguf") or fn.startswith("._"):     # what macOS writes beside files on exFAT
                continue
            m = _SPLIT.search(fn)
            if m:
                if (fn[:m.start()], m.group(2)) in seen:
                    continue
                seen.add((fn[:m.start()], m.group(2)))
            yield Path(dirpath) / fn
            limit -= 1
            if limit <= 0:
                return


def _published(folders: list[Path], root: Path, label: str) -> list[dict]:
    """Picker entries for models that come as .safetensors: convert.py has to make a GGUF of them first. Of a model in Hugging
    Face's cache that is there in several versions, the newest."""
    newest: dict = {}
    for d in folders:
        cached = d.parent.name == "snapshots" and d.parent.parent.name.startswith("models--")
        try:
            key, when = d.parent.parent if cached else d, d.stat().st_mtime
            if key not in newest or when > newest[key][0]:
                newest[key] = when, d, cached
        except OSError:
            pass
    out = []
    for key, (_, d, cached) in newest.items():
        rel = d.relative_to(root).parts
        try:
            size = sum(f.stat().st_size for f in d.iterdir() if f.name.endswith(".safetensors"))
        except OSError:                        # (taken away meanwhile, or a link to a file that isn't here any more)
            continue
        out.append({"name": key.name[len("models--"):].replace("--", "/") if cached else "/".join(rel[-2:]) or d.name, "path": str(d),
                    "source": "file", "where": label, "format": "safetensors", "kind": "safetensors", "needs": "convert", "size": size})
    return out


_HEADERS = {"file": "model-headers.json", "version": 2, "most": 5000}
_KEPT: dict = {}                    # cache folder -> (how many headers its file holds, the newest one's file)


def _kept_headers(cache_dir):
    """Take in the headers read by earlier runs. Hundreds of them take gigabytes of reading, which an external drive
    makes everyone wait for at each start; a file that changed since has another time or size and is read again."""
    if cache_dir in _KEPT:
        return
    _KEPT[cache_dir] = (0, None)
    try:
        d = json.loads((Path(cache_dir) / _HEADERS["file"]).read_text())
        rows = d["models"] if d["version"] == _HEADERS["version"] else []
        for path, when, size, info in rows:
            info["_kinds"] = {int(k): n for k, n in info["_kinds"].items()}
            _META_CACHE.setdefault((path, when, size), info)
        _KEPT[cache_dir] = (len(rows), rows[-1][:3] if rows else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass                        # none yet, or not one of ours: it is written anew


def _keep_headers(cache_dir):
    rows = [[*k, i] for k, i in list(_META_CACHE.items()) if not i.get("error")][-_HEADERS["most"]:]
    newest = (len(rows), rows[-1][:3] if rows else None)
    if newest == _KEPT.get(cache_dir):
        return
    out = Path(cache_dir) / _HEADERS["file"]
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps({"version": _HEADERS["version"], "models": rows}))
        os.replace(tmp, out)
        _KEPT[cache_dir] = newest
    except (OSError, TypeError, ValueError):
        tmp.unlink(missing_ok=True)


def _read_ahead(path: Path):
    try:
        for q in split_parts(path)[0]:
            gguf_file_info(str(q))
    except OSError:
        pass


def local_models(extra_folders: list[str] = (), recent_files: list[str] = (), cache_dir=None) -> list[dict]:
    """GGUF models found outside Ollama: known app folders, folders the user added, and files they opened before; and models
    that come as .safetensors, which need converting first ("needs": "convert").
    `cache_dir`: a folder to keep what the headers said in, so that the next start needn't read them again."""
    out, seen = [], set()
    if cache_dir:
        _kept_headers(cache_dir)

    def push(item):
        rp = os.path.realpath(item["path"])
        if rp in seen:
            return
        seen.add(rp)
        out.append(item)
    folders = known_model_folders() + [{"label": "Your folder", "path": f, "custom": True} for f in extra_folders]
    for fd in folders:
        root = Path(fd["path"])
        if not root.is_dir():
            continue
        published: list = []
        found = list(_walk_gguf(root, published=published))
        with ThreadPoolExecutor(8) as pool:       # reading headers is mostly waiting for the drive
            list(pool.map(_read_ahead, found))
        for p in found:
            try:
                it = describe_file(str(p), fd["label"], str(root))
            except OSError:
                continue
            if (it.get("gguf_type") in ("mmproj", "imatrix", "adapter") or it.get("arch") == "clip"
                    or "mmproj" in p.name.lower()):
                continue   # a vision projector, importance data or an adapter for another model, not a model itself
            push(it)
        for it in _published(published, root, fd["label"]):
            push(it)
    for f in recent_files:
        if os.path.isfile(f):
            try:
                push(describe_file(f, "Opened before"))
            except OSError:
                pass
    if cache_dir:
        _keep_headers(cache_dir)
    return out
