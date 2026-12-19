"""GGUF reading/writing and Ollama model discovery."""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType
from gguf.quants import dequantize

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


def quick_meta(path: str, max_kv: int = 64) -> dict:
    """Read scalar metadata from a GGUF header without loading tensor info or big arrays (fast)."""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    out = {}
    with open(path, "rb") as fh:
        rd = fh.read
        if rd(4) != b"GGUF":
            return out
        ver, = struct.unpack("<I", rd(4))
        _n_t, n_kv = struct.unpack("<QQ", rd(16))

        def rstr():
            n, = struct.unpack("<Q", rd(8))
            return rd(n).decode("utf-8", "replace")
        for _ in range(min(n_kv, 10_000)):
            key = rstr()
            t, = struct.unpack("<I", rd(4))
            if t == 8:
                out[key] = rstr()
            elif t == 9:
                at, n = struct.unpack("<IQ", rd(12))
                if at == 8:
                    for _ in range(n):
                        ln, = struct.unpack("<Q", rd(8))
                        fh.seek(ln, 1)
                else:
                    fh.seek(sizes[at] * n, 1)
            else:
                out[key], = struct.unpack("<" + fmt[t], rd(sizes[t]))
    return out


_DISK_CACHE: dict = {}


def disk_models() -> list[dict]:
    """Read Ollama's manifests straight from disk (no Ollama server needed)."""
    out = []
    for root in ollama_model_dirs():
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

            def blob(d):
                return root / "blobs" / d["digest"].replace(":", "-")
            for ly in man.get("layers", []):
                mt, b = ly.get("mediaType", ""), blob(ly)
                try:
                    if mt.endswith("image.model"):
                        item["path"], item["size"] = str(b), ly.get("size", 0)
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
            if not item["path"] or not os.path.exists(item["path"]):
                continue
            key = (item["path"], os.path.getmtime(item["path"]))
            if key not in _DISK_CACHE:
                try:
                    meta = quick_meta(item["path"])
                    f = meta.get
                    arch = f("general.architecture")
                    _DISK_CACHE[key] = {"arch": arch, "layers": f(f"{arch}.block_count"), "d_model": f(f"{arch}.embedding_length"),
                                        "experts": f(f"{arch}.expert_count"), "parameter_size": f("general.size_label")}
                except Exception:
                    _DISK_CACHE[key] = {}
            item.update(_DISK_CACHE[key])
            out.append(item)
    return out


def list_ollama_models() -> list[dict]:
    """Every locally pulled Ollama model, with its GGUF path and basic architecture facts. Uses the Ollama API and
    also reads Ollama's model folders directly, so models still show when Ollama is not running or cannot see them."""
    try:
        tags = ollama_api("/api/tags")["models"]
    except Exception:
        tags = []
    out = []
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
        out.append(item)
    seen = {m["name"] for m in out} | {m["name"].removesuffix(":latest") for m in out}
    paths = {m["path"] for m in out if m.get("path")}
    for d in disk_models():
        if d["name"] not in seen and d["path"] not in paths:
            seen.add(d["name"])
            paths.add(d["path"])
            out.append(d)
    return out


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: list[int]  # ggml order: ne0 (fastest / input dim) first
    n: int


@dataclass
class GGUFFile:
    path: str
    reader: GGUFReader = field(repr=False)
    meta: dict
    tensors: dict[str, TensorInfo]

    @classmethod
    def open(cls, path: str) -> "GGUFFile":
        r = GGUFReader(path)
        meta = {}
        for k, f in r.fields.items():
            if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
                     "tokenizer.ggml.scores", "tokenizer.chat_template"):
                continue
            try:
                meta[k] = f.contents()
            except Exception:
                pass
        tensors = {}
        for t in r.tensors:
            shape = [int(x) for x in t.shape]
            tensors[t.name] = TensorInfo(t.name, t.tensor_type.name, shape, int(np.prod(shape)))
        return cls(path, r, meta, tensors)

    def arch(self) -> str:
        return self.meta["general.architecture"]

    def hp(self, key: str, default=None):
        return self.meta.get(f"{self.arch()}.{key}", default)

    def raw(self, name: str):
        for t in self.reader.tensors:
            if t.name == name:
                return t
        raise KeyError(name)

    def load(self, name: str) -> np.ndarray:
        """Dequantize a tensor to float32 numpy, shape reversed from ggml (rows=ne1, cols=ne0)."""
        t = self._index()[name]
        a = dequantize(t.data, t.tensor_type)
        return np.asarray(a, dtype=np.float32)

    def _index(self):
        if not hasattr(self, "_idx"):
            self._idx = {t.name: t for t in self.reader.tensors}
        return self._idx

    def field(self, key: str):
        return self.reader.fields[key].contents()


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


def write_edited_gguf(src: GGUFFile, out_path: str, replaced: dict[str, np.ndarray]) -> None:
    """Copy a GGUF, replacing some tensors with float16 data (edited tensors are written as F16 so
    the edit is exact). All metadata and untouched tensors are copied byte-for-byte."""
    r = src.reader
    w = _Writer(out_path, arch=src.arch(), endianess=r.endianess)
    for f in r.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."):
            continue
        vtype = f.types[0]
        sub = (f.types[1] if len(f.types) > 1 else GGUFValueType.INT32) if vtype == GGUFValueType.ARRAY else None
        w.add_key_value(f.name, f.contents(), vtype, sub_type=sub)
    idx = src._index()
    for t in r.tensors:
        if t.name in replaced:
            arr = replaced[t.name].astype(np.float16)
            w.add_tensor(t.name, arr, raw_dtype=GGMLQuantizationType.F16)
        else:
            w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()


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
    p = subprocess.run(["ollama", "create", name, "-f", str(mf)], capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip() or p.stdout.strip())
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
        try:
            from gguf import LlamaFileType
            _FILE_TYPE.update({int(e.value): e.name.replace("MOSTLY_", "") for e in LlamaFileType})
        except Exception:
            pass
    return _FILE_TYPE.get(int(ft), f"type {ft}")


_META_CACHE: dict = {}


def gguf_file_info(path: str) -> dict:
    """Header facts about one .gguf file (cached by path + mtime)."""
    key = (path, os.path.getmtime(path))
    if key not in _META_CACHE:
        info = {}
        try:
            meta = quick_meta(path)
            f = meta.get
            arch = f("general.architecture")
            info = {"arch": arch, "layers": f(f"{arch}.block_count"), "d_model": f(f"{arch}.embedding_length"),
                    "experts": f(f"{arch}.expert_count"), "parameter_size": f("general.size_label"),
                    "title": f("general.name"), "gguf_type": f("general.type"), "quantization": _quant_name(f("general.file_type"))}
        except Exception as e:
            info = {"error": f"Not a readable GGUF file ({e.__class__.__name__})"}
        _META_CACHE[key] = info
    return dict(_META_CACHE[key])


_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
_GENERIC = {"model", "ggml-model", "weights", "main"}


def _display_name(p: Path, root: Path, label: str) -> str:
    try:
        rel = p.relative_to(root).parts
    except ValueError:
        rel = p.parts[-3:]
    if label == "Hugging Face" and rel and rel[0].startswith("models--"):   # models--org--repo/snapshots/<rev>/file
        repo = rel[0][len("models--"):].replace("--", "/")
        return f"{repo} · {p.stem}"
    if p.stem.lower() in _GENERIC and len(rel) >= 2:
        return "/".join(rel[-3:-1]) if len(rel) >= 3 else rel[-2]
    return p.stem


def describe_file(path: str, label: str = "File", root: str | None = None) -> dict:
    """A picker entry for one .gguf file."""
    p = Path(path)
    item = {"name": _display_name(p, Path(root) if root else p.parent, label), "path": str(p), "source": "file",
            "where": label, "size": p.stat().st_size if p.exists() else 0}
    item.update(gguf_file_info(str(p)))
    sm = _SPLIT.search(p.name)
    if sm:
        item["split"] = int(sm.group(2))
    need = _params_from_label(item.get("parameter_size")) or item["size"] * 2   # int8 in memory ≈ 1 byte per weight
    item["mem_need"] = int(need * 1.1)
    return item


def _walk_gguf(root: Path, max_depth: int = 7, limit: int = 400):
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if len(Path(dirpath).parts) - root_depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "blobs"]
        for fn in filenames:
            if fn.lower().endswith(".gguf"):
                yield Path(dirpath) / fn
                limit -= 1
                if limit <= 0:
                    return


def _hf_safetensors(root: Path) -> list[dict]:
    """Hugging Face repos in the cache that hold only .safetensors weights (listed so people know why they can't open)."""
    out = []
    try:
        repos = [d for d in root.iterdir() if d.name.startswith("models--")]
    except OSError:
        return out
    for repo in repos:
        snaps = sorted((repo / "snapshots").glob("*"), key=lambda s: s.stat().st_mtime, reverse=True) if (repo / "snapshots").is_dir() else []
        for s in snaps[:1]:
            files = [f.name for f in s.iterdir()]
            if any(f.endswith(".safetensors") for f in files) and not any(f.lower().endswith(".gguf") for f in files):
                out.append({"name": repo.name[len("models--"):].replace("--", "/"), "path": str(s), "source": "file",
                            "where": "Hugging Face", "format": "safetensors", "size": 0})
    return out


def local_models(extra_folders: list[str] = (), recent_files: list[str] = ()) -> list[dict]:
    """GGUF models found outside Ollama: known app folders, folders the user added, and files they opened before."""
    out, seen = [], set()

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
        for p in _walk_gguf(root):
            sm = _SPLIT.search(p.name)
            if sm and sm.group(1) != "00001":
                continue   # list a split model once, by its first part
            try:
                it = describe_file(str(p), fd["label"], str(root))
            except OSError:
                continue
            if it.get("gguf_type") == "mmproj" or it.get("arch") == "clip" or "mmproj" in p.name.lower():
                continue   # vision projector that belongs to another model, not a model itself
            push(it)
        if fd["label"] == "Hugging Face":
            for it in _hf_safetensors(root):
                push(it)
    for f in recent_files:
        if os.path.isfile(f):
            try:
                push(describe_file(f, "Opened before"))
            except OSError:
                pass
    return out
