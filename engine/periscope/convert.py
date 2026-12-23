"""Other kinds of model files made into GGUF, the one Periscope opens, and GGUF files made smaller.

    look(path)                                      what a folder from Hugging Face (or a .gguf) is, and which sizes it can be made in
    convert(path, "auto", folder=..., job=job)      -> {"path": the new .gguf, ...}
    quantize(src, dst, "Q4_K_M", job)               a .gguf with its weights in fewer bits
    choices(gf)                                     the sizes an open model can be saved in (Engine.export)

A model as its makers publish it is a folder: config.json (what it is built of), .safetensors files (its weights, usually 16
bits each) and its vocabulary. llama.cpp's own converter reads it, from the same version as the program that opens the
result (engine/native/build.py puts both side by side), and llama.cpp's quantizer inside periscope-graph makes it smaller. Both
run as processes of their own, so a crash there is an error here, and stopping is ending them. Nothing that came with the
model is ever run (convert_hf.py). A new file gets its name when it is whole and llama.cpp has opened it.
"""
from __future__ import annotations

import ast
import importlib.util
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from .gguf_io import _SILENT, _known_quant, describe_file, read_header, room_for, split_parts, total_memory

CONVERTER = "llama-convert"


class ConvertError(RuntimeError, ValueError):
    """What a person should know: why something can't be converted, in plain words. (A ValueError too: that is how server.py tells
    it from a bug.)"""


class Size(NamedTuple):
    bits: float          # per weight, all in all
    uneven: float        # ... where the rows of a matrix aren't a multiple of 256 weights: llama.cpp takes another type then
    ends: float          # ... in the matrix the next word is read from, which stays finer
    text: str


SIZES = {
    "BF16": Size(16, 16, 16, "16 bits per weight, as it was published: nothing is lost"),
    "F16": Size(16, 16, 16, "16 bits per weight, as it was published: nothing is lost"),
    "Q8_0": Size(8.5, 8.5, 8.5, "8 bits per weight: half the size, and hardly ever a difference"),
    "Q6_K": Size(6.5625, 8.5, 6.5625, "6 bits per weight: very close to the original"),
    "Q5_K_M": Size(5.7, 6.4, 6.5625, "5 bits per weight: close to the original"),
    "Q4_K_M": Size(4.87, 5.7, 6.5625, "4 bits per weight: the usual choice, about 30% of the size and a little less exact"),
    "Q3_K_M": Size(3.95, 4.75, 6.5625, "3 bits per weight: clearly less exact, for a model that is too big otherwise"),
    "Q2_K": Size(2.93, 4.6, 6.5625, "2 to 3 bits per weight: the smallest, and it shows in the answers"),
}
WHOLE = ("F32", "F16", "BF16")                       # types that aren't "made smaller"
DIRECT = {"F16": "f16", "BF16": "bf16", "Q8_0": "q8_0"}         # what the converter writes itself (Q8_0 byte for byte as the quantizer)
TRAINS = 0.6         # the share of the memory for weights that a model may take if there is to be room for training it
# How weights can be packed in a published model that llama.cpp's converter unpacks. (`dequant_model` in conversion/base.py)
UNPACKS = {"bitnet", "fp8", "bsgemm-moe", "mxfp8", "mxfp4", "gptq", "compressed-tensors", "modelopt", "modelopt_mixed"}
WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
OTHER_PARTS = re.compile(r"(model\.)?(visual|vision_tower|vision_model|vision_embedder|multi_modal_projector|mm_projector|audio_tower|"
                         r"audio_model|embed_vision|embed_audio)\.")         # what sees and hears: not in the language model's file
GET_GGUF = "Look for a GGUF version of it under “Get a model”: there is one of nearly every model."


# ------------------------------------------------------------------------------------------------------------- the tools
def converter() -> str:
    """The folder with llama.cpp's converter: PERISCOPE_CONVERTER, next to the packaged engine, or where engine/native/build.py
    puts it."""
    asked = os.environ.get("PERISCOPE_CONVERTER")
    build = Path(__file__).resolve().parents[1] / "native" / "build" / CONVERTER
    frozen = getattr(sys, "frozen", False)
    for p in [Path(asked)] if asked else [*([Path(sys.executable).resolve().parent / CONVERTER] if frozen else []), build]:
        if (p / "convert_hf_to_gguf.py").is_file():
            return str(p)
    maker = build.parents[1] / "build.py"
    if asked or frozen or not maker.is_file():
        raise ConvertError(f"A part of Periscope is missing: {asked or CONVERTER}, which converts models. Install Periscope again.")
    raise ConvertError(f"Converting models needs a part that isn't built yet. In a terminal, run: \"{sys.executable}\" \"{maker}\"")


def _missing() -> str | None:
    """What a source checkout with older packages lacks, in plain words. (The packaged app has all of it.)"""
    gone = [] if getattr(sys, "frozen", False) else [n for n in ("transformers", "sentencepiece") if importlib.util.find_spec(n) is None]
    if gone:
        req = Path(__file__).resolve().parents[1] / "requirements.txt"
        return f"Converting needs {' and '.join(gone)}, which this Python doesn't have. In a terminal, run: \"{sys.executable}\" -m pip install -r \"{req}\""
    try:
        converter()
    except RuntimeError as e:
        return str(e)
    return None


@lru_cache(4)
def _known(where: str) -> dict:
    """{a model's class in its config.json: the converter's module for it}, read from the converter's text, not by running it."""
    for node in ast.parse((Path(where) / "conversion" / "__init__.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "TEXT_MODEL_MAP":
            return ast.literal_eval(node.value)
    return {}


@lru_cache(4)
def _names(where: str) -> dict:
    """{"LLAMA": "llama", ...}: llama.cpp's architectures, by what the converter calls them."""
    for node in ast.parse((Path(where) / "gguf-py" / "gguf" / "constants.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "MODEL_ARCH_NAMES":
            return {k.attr: v.value for k, v in zip(node.value.keys, node.value.values)}
    return {}


@lru_cache(64)
def _module(where: str, name: str) -> tuple[dict, dict]:
    """A module of the converter: ({class: its definition}, {a name it takes from another module: that module})."""
    tree = ast.parse((Path(where) / "conversion" / f"{name}.py").read_text(encoding="utf-8"))
    return ({n.name: n for n in tree.body if isinstance(n, ast.ClassDef)},
            {a.asname or a.name: n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module for a in n.names})


@lru_cache(512)
def arch_of(where: str, wanted: str) -> str | None:
    """llama.cpp's name for the architecture that a model class ("LlamaForCausalLM") becomes; None when it can't be told."""
    def follow(module: str, name: str, deep=0):
        if deep > 8 or not (Path(where) / "conversion" / f"{module}.py").is_file():
            return None
        classes, taken = _module(where, module)
        if name not in classes:
            return follow(taken[name], name, deep + 1) if name in taken else None
        for n in classes[name].body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "model_arch" and isinstance(n.value, ast.Attribute):
                return _names(where).get(n.value.attr)
        return next((a for b in classes[name].bases if isinstance(b, ast.Name) and (a := follow(module, b.id, deep + 1))), None)
    module = _known(where).get(wanted)
    if module is None:
        return None
    for name, c in _module(where, module)[0].items():
        if any(isinstance(d, ast.Call) and any(isinstance(a, ast.Constant) and a.value == wanted for a in d.args) for d in c.decorator_list):
            return follow(module, name)
    return None


# -------------------------------------------------------------------------------------------------- what a folder holds
def model_folder(path) -> Path:
    """The folder of a published model, given it, a file in it, or its folder in Hugging Face's cache (the newest version)."""
    p = Path(path).expanduser()
    if p.is_file():
        p = p.parent
    if (p / "snapshots").is_dir():
        kept = [d for d in (p / "snapshots").iterdir() if d.is_dir()]
        if kept:
            p = max(kept, key=lambda d: d.stat().st_mtime)
    return p


def title(folder, models=None) -> tuple[str | None, str]:
    """(who made a model, what it is called), from where it lies: Hugging Face's cache says both, other folders at least one.
    `models`: the folder new models go to, as <maker>/<model>."""
    p = Path(os.path.abspath(folder))
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        who, _, what = p.parent.parent.name[len("models--"):].partition("--")
        return (who, what) if what else (None, who)
    who, top = p.parent.name, p.parent.parent
    ours = top.name == "models" or models is not None and top == Path(os.path.abspath(Path(models).expanduser()))
    return (who if ours and re.fullmatch(r"[\w.-]+", who) else None), p.name


_HEADS: dict = {}


def _head(path: Path) -> dict:
    """The header of a .safetensors file: {tensor: {"dtype", "shape"}}. ConvertError if it is damaged or cut short."""
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime)
    if key not in _HEADS:
        bad = ConvertError(f"{path.name} is damaged or cut short. Download it again.")
        with open(path, "rb") as f:
            first = f.read(8)
            n = struct.unpack("<Q", first)[0] if len(first) == 8 else 0
            if not 2 <= n <= min(st.st_size - 8, 1 << 28):
                raise bad
            try:
                head = json.loads(f.read(n))
                end = max((t["data_offsets"][1] for k, t in head.items() if k != "__metadata__"), default=0)
            except (ValueError, KeyError, TypeError, AttributeError):
                raise bad from None
        if 8 + n + end > st.st_size:
            raise bad
        _HEADS[key] = {k: {"dtype": t["dtype"], "shape": t["shape"]} for k, t in head.items() if k != "__metadata__"}
    return _HEADS[key]


def _json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def weight_files(folder: Path) -> tuple[list[Path], list[str]]:
    """(the .safetensors files the converter reads, the names of those that should be there and aren't)."""
    index = _json(folder / "model.safetensors.index.json").get("weight_map")
    names = sorted({str(x) for x in index.values()}) if isinstance(index, dict) else \
        sorted(p.name for p in folder.glob("model*.safetensors") if not p.name.startswith("._"))
    return [folder / n for n in names if (folder / n).is_file()], [n for n in names if not (folder / n).is_file()]


def architecture(cfg: dict) -> str | None:
    """The class the converter goes by (`get_model_architecture` in its base.py): a model that also sees keeps the class
    of its language part inside."""
    inner = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    top = (cfg.get("architectures") or [None])[0]
    return top if not inner.get("architectures") else inner["architectures"][0]


def _refusal(p: Path, cfg: dict, files: list[Path], missing: list[str], where: str | None) -> str | None:
    """Why the model in this folder can't be converted, in plain words; None when nothing speaks against it."""
    here = {f.name for f in p.iterdir()}
    pickled = sorted(n for n in here if n.endswith((".bin", ".pt", ".pth", ".ckpt")) and n != "training_args.bin")
    if "adapter_config.json" in here:
        return ("This is an adapter: only what a model learned, without the model. Open the model it was made for, then import "
                "the adapter there (Strands).")
    if "model_index.json" in here:
        return "This model makes pictures or sound out of several parts. Periscope works with models that read and write text."
    if not cfg:
        if "params.json" in here and any(n.endswith(".safetensors") for n in here):
            return f"This model is laid out the way Mistral does it for its own programs, which the converter here can't read. {GET_GGUF}"
        return "There is no config.json in this folder, or it can't be read, so it isn't a model from Hugging Face, or not all of it is here."
    if missing:
        return (f"{len(missing)} of this model's {len(missing) + len(files)} weight files {'is' if len(missing) == 1 else 'are'} missing: "
                f"{', '.join(missing[:3])}{' …' if len(missing) > 3 else ''}. Download the rest (if a download is still running, wait for it).")
    if not files:
        if pickled:
            return (f"Its weights are in {pickled[0]}, an old kind of file that can hold any program and would run it when it is opened. "
                    f"Periscope only reads .safetensors files. {GET_GGUF}")
        if any(n.lower().endswith(".gguf") for n in here):
            return "This folder holds a GGUF file. It can be opened as it is."
        return "There are no weights (model.safetensors) in this folder. Perhaps only a part of the model was downloaded."
    pack = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else {}
    how = pack.get("quant_method")
    if isinstance(cfg.get("quantization"), dict) or (pack and how is None and {"bits", "group_size"} & pack.keys()):
        return (f"This copy was already made smaller for Apple's MLX, in a form that only MLX reads. Take the original model instead, or a GGUF. {GET_GGUF}")
    if how is not None and how not in UNPACKS:
        return f"This copy was already made smaller, in a way (“{how}”) that llama.cpp's converter can't undo. Take the original model instead, or a GGUF. {GET_GGUF}"
    what = architecture(cfg)
    if not what:
        return "Its config.json doesn't say what kind of model it is (“architectures”)."
    if where is None:
        return None
    if what not in _known(where):
        return (f"It is a “{what}”, a kind of model that the llama.cpp in this version of Periscope can't convert. A newer Periscope may. {GET_GGUF}")
    silent = _SILENT.get(arch_of(where, what))
    if silent:
        from .engine import SILENT
        return f"This model (“{what}”) {SILENT[silent]}. Periscope works with models that read a text and write the next word."
    words = _json(p / "tokenizer_config.json").get("auto_map")
    words = words.get("AutoTokenizer") if isinstance(words, dict) else words
    if "tokenizer.json" not in here and "tokenizer.model" not in here:
        if words:
            code = next((str(w).split("--")[-1].split(".")[0] for w in (words if isinstance(words, list) else [words]) if w), "tokenizer")
            return (f"How it cuts text into words is a program that comes with it ({code}.py), and Periscope never runs programs that "
                    f"come with a download. {GET_GGUF}")
        if not here & {"vocab.json", "vocab.txt", "tokenizer.jsonl"} and not any("vocab" in n or n.endswith(".tiktoken") for n in here):
            return "Its vocabulary (tokenizer.json) isn't in this folder. Download the whole model, not only its weights."
    return None


def _fit(size: float, device=None, total: float | None = None) -> dict:
    """{"fits": "memory"|"drive", "trains": is there room for teaching it too, "text"} for weights of `size` bytes."""
    from .big import memory
    room = memory.budget(device, total)
    room -= memory.ahead(room)
    if size <= TRAINS * room:
        return {"fits": "memory", "trains": True, "text": "Fits in this computer's memory, with room for training."}
    if size <= room:
        return {"fits": "memory", "trains": False, "text": "Fits in this computer's memory. Training it is slower: there is little room left."}
    return {"fits": "drive", "trains": False, "text": f"Larger than the {room / 1e9:.0f} GB of memory it could have here: it runs from the drive, more slowly."}


def estimate(heads: list[dict], kind: str, tied: bool, words: int = 0) -> int:
    """About how many bytes the GGUF of a model with these weights has (within a few percent), without the parts that see
    or hear."""
    k, bits = SIZES[kind], 8.0 * words
    for name, t in itertools.chain.from_iterable(h.items() for h in heads):
        shape, n = t["shape"], math.prod(t["shape"])
        if OTHER_PARTS.match(name):
            continue
        if len(shape) < 2 or n < 1 << 10:
            bits += 32 * n
        elif name.endswith("lm_head.weight") or tied and re.search(r"embed_tokens\.weight$|wte\.weight$|word_embeddings\.weight$", name):
            bits += n * (k.ends if shape[-1] % 256 == 0 or k.ends > 8 else 8.5)
        else:
            bits += n * (k.uneven if shape[-1] % 256 else k.bits)
    return int(bits / 8)


def _choices(sizes: dict, device, total, have=lambda kind: None) -> tuple[list[dict], str]:
    """([{"quant", "size", "text", "fits", "trains", "have"}], the one to take when nobody chooses)."""
    out = []
    for kind, n in sizes.items():
        f = _fit(n, device, total)
        out.append({"quant": kind, "size": n, "fits": f["fits"], "trains": f["trains"], "text": f"{SIZES[kind].text}. {f['text']}", "have": have(kind)})
    trains = {c["quant"] for c in out if c["trains"]}             # 8 bits answer as well as 16, in half the memory and time
    first = next((kind for kind in ("Q8_0", "Q4_K_M", "F16", "BF16") if kind in trains), None)
    return out, first or next((c["quant"] for c in out if c["quant"] == "Q4_K_M"), out[-1]["quant"])


def _why(best: str) -> str:
    return {"F16": "Nothing is lost, and there is room for training.", "BF16": "Nothing is lost, and there is room for training.",
            "Q8_0": "It answers as well as the original at half the size, and there is room for training."}.get(
                best, "The usual choice when a model is large for the computer: small, and still close to the original.")


def why_not(folder) -> str | None:
    """Why the published model in this folder can't be made into a GGUF, from its description alone (None: it can, as far as that
    says). Quick enough for the list of models."""
    p = model_folder(folder)
    try:
        return _refusal(p, _json(p / "config.json"), *weight_files(p), None if _missing() else converter())
    except (OSError, RuntimeError) as e:
        return f"It can't be read: {e}"


def look(path, *, folder=None, device=None, total: float | None = None, made: list[str] = ()) -> dict:
    """What a published model (or a .gguf file) is and what can be made of it, from its headers alone:
    {"path", "name", "maker", "kind": "safetensors"|"gguf", "arch", "architecture", "supported", "why", "size", "n_params", "type", "choices": [{"quant",
    "size", "text", "fits", "trains", "have"}], "recommended", "why_recommended", "notes": [...]}. `folder`: where new models go; `made`: files made of it before (`made_of`), for "have"."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ConvertError(f"There is nothing at {p}. Was it moved, or is its drive not connected?")
    if p.is_file() and p.suffix.lower() == ".gguf":
        return _look_gguf(p, device, total, made)
    p = Path(os.path.abspath(model_folder(p)))
    cfg, who = _json(p / "config.json"), title(p, folder)
    files, missing = weight_files(p)
    lacks = _missing()
    where = None if lacks else converter()
    out = {"path": str(p), "name": who[1], "maker": who[0], "kind": "safetensors", "architecture": architecture(cfg), "arch": None,
           "supported": False, "why": None, "size": sum(f.stat().st_size for f in files), "n_params": None, "type": None, "choices": [],
           "recommended": None, "why_recommended": None, "notes": []}
    out["why"] = _refusal(p, cfg, files, missing, where)
    if out["why"]:
        return out
    try:
        heads = [_head(f) for f in files]
    except RuntimeError as e:
        return {**out, "why": str(e)}
    kinds: dict = {}
    for h in heads:
        for name, t in h.items():
            if len(t["shape"]) > 1 and not OTHER_PARTS.match(name):
                kinds[t["dtype"]] = kinds.get(t["dtype"], 0) + math.prod(t["shape"])
    most = max(kinds, key=kinds.get) if kinds else "F32"
    packed = isinstance(cfg.get("quantization_config"), dict)
    out["n_params"] = None if packed and most in ("I32", "U8", "I8") else sum(math.prod(t["shape"]) for h in heads for n, t in h.items() if not OTHER_PARTS.match(n))
    out["type"] = most
    if where:
        out["arch"] = arch_of(where, out["architecture"])
    inner = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    tied = inner.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True)) and not any("lm_head.weight" in h for h in heads)
    words = next((int(x * (p / n).stat().st_size) for n, x in (("tokenizer.json", 0.7), ("tokenizer.model", 1.2)) if (p / n).is_file()), 1 << 20)
    whole = "F16" if most in ("F16", "F32", "F64") else "BF16"
    if out["n_params"] is None:                       # packed into other numbers: what is in the file says little about each weight
        sizes = {k: int(out["size"] * s.bits / (8 * (cfg["quantization_config"].get("bits") or 8) / 8)) for k, s in SIZES.items()}
    else:
        sizes = {k: estimate(heads, k, tied, words) for k in SIZES}
    sizes.pop("BF16" if whole == "F16" else "F16")
    out["choices"], out["recommended"] = _choices(sizes, device, total, lambda kind: _have(made, kind, files))
    out["why_recommended"] = _why(out["recommended"])
    own = sorted(f.name for f in p.glob("*.py"))
    if own:
        out["notes"].append(f"It comes with programs of its own ({', '.join(own[:3])}{' …' if len(own) > 3 else ''}). They aren't run: the converter knows this "
                            "kind of model without them.")
    if any(OTHER_PARTS.match(n) for h in heads for n in h):
        out["notes"].append("The parts that see pictures or hear sound are left out: Periscope works with the text part.")
    if packed:
        out["notes"].append(f"This copy was already made smaller ({cfg['quantization_config'].get('quant_method')}). What was lost then stays lost.")
    out["why"] = lacks
    return {**out, "supported": lacks is None}


def _look_gguf(p: Path, device, total, made) -> dict:
    info = describe_file(str(p))
    p = Path(info["path"])
    kind, name = info.get("quantization"), _plain_name(p)
    out = {"path": str(p), "name": name, "maker": None, "kind": "gguf", "architecture": None, "arch": info.get("arch"), "supported": False, "why": None,
           "size": info["size"], "n_params": info.get("n_params"), "type": kind, "choices": [], "recommended": None, "why_recommended": None, "notes": []}
    if info.get("error") or info.get("missing_parts"):
        gone = info.get("missing_parts") or []
        return {**out, "why": info.get("error") or f"{len(gone)} of its files {'is' if len(gone) == 1 else 'are'} missing: {', '.join(gone[:3])}"}
    try:
        sizes = {k: _dry(p, k)[0] for k in SIZES if k != kind and SIZES[k].bits < 8 * info["size"] / max(1, info.get("n_params") or 1) - 0.3}
    except RuntimeError as e:
        return {**out, "why": str(e)}
    if not sizes:
        return {**out, "why": "It is as small already as Periscope makes models."}
    out["choices"], out["recommended"] = _choices(sizes, device, total, lambda kind: _have(made, kind, [p]))
    if again := twice(kind):
        out["notes"].append(again)
    return {**out, "supported": True, "why_recommended": _why(out["recommended"])}


_ENDING = re.compile(r"[-._ ](?:UD-)?(?:I?Q\d\w*|B?F16|F32|FP16)$", re.I)


def _plain_name(p: Path) -> str:
    """A .gguf file's name without its part number and its size: "SmolLM2-135M-Instruct-F16.gguf" -> "SmolLM2-135M-Instruct"."""
    return _ENDING.sub("", re.sub(r"-\d{5}-of-\d{5}$", "", p.stem)) or p.stem


def twice(kind: str | None) -> str | None:
    """What to know before a file that was made smaller is made smaller again."""
    if kind is None or kind in WHOLE:
        return None
    return (f"This model was already made smaller once ({kind}). Going from one small size to another loses a bit of quality each time; "
            "a copy made from a 16-bit file of the same model would be better.")


# --------------------------------------------------------------------------------------------------- where new files go
def _safe(name: str) -> str:
    """A name for files that every system takes."""
    name = re.sub(r"[^\w.() +-]+", "-", str(name or "")).strip(" .-")[:120]
    return name + "_" if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", name) else name


def new_file(folder, who: tuple[str | None, str], kind: str) -> Path:
    """<folder>/<maker>/<model>-GGUF/<model>-Q4_K_M.gguf: beside the original, so that this can be deleted on its own."""
    maker, name = _safe(who[0] or "converted"), _safe(who[1]) or "model"
    return Path(folder).expanduser() / maker / f"{name}-GGUF" / f"{name}-{kind}.gguf"


def _have(made: list[str], kind: str, made_from: list[Path]) -> str | None:
    """The one of the files made before that has this size, if it is whole and newer than what it was made from."""
    for path in map(Path, made):
        try:
            if _known_quant(read_header(str(path))["meta"].get("general.file_type")) == kind and not _broken(path) and \
                    path.stat().st_mtime >= max(f.stat().st_mtime for f in made_from):
                return str(path)
        except (OSError, ValueError):
            pass
    return None


def _free(path: Path, made: list[str]) -> Path:
    """`path`, or one with a number where there is already a file that wasn't made here of the same model: nothing is lost."""
    if not path.exists() or str(path) in made:
        return path
    return next(p for i in itertools.count(2) if not (p := path.with_name(f"{path.stem}-{i}{path.suffix}")).exists() or str(p) in made)


def _broken(path: Path) -> str | None:
    h = read_header(str(path))
    if not h["meta"] or h.get("cut") or (h.get("end") or 0) > path.stat().st_size:
        return "the new file isn't whole"
    return None


_NUMBER = itertools.count(1)


def part_beside(path) -> Path:
    """A name for a file that is being made. (Plain letters: llama.cpp can't write other names on Windows. And not .gguf, so
    that no list of models shows it.)"""
    return Path(path).with_name(f"converting-{os.getpid()}-{next(_NUMBER)}.part")


def sweep(folder) -> list[str]:
    """Deletes what conversions into this folder left behind that ended with their computer or their Periscope."""
    gone, folder = [], Path(folder).expanduser()
    for p in itertools.chain(folder.glob("converting-*"), folder.glob("*/*/converting-*")):
        m = re.fullmatch(r"converting-(\d+)-\d+\.part(\.partial)?", p.name)
        if m and not _alive(int(m.group(1))):
            try:
                p.unlink()
                gone.append(str(p))
            except OSError:
                pass
    return gone


def _alive(pid: int) -> bool:
    if os.name == "nt":                     # (a file that is still being written can't be deleted there)
        return pid == os.getpid()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


# ------------------------------------------------------------------------------------------------------------- the work
class Share:
    """The part of a job from `a` to `b`, as if it were a whole one."""

    def __init__(self, job, a: float = 0.0, b: float = 1.0):
        self.job, self.a, self.b = job, a, b

    def step(self, progress=None, msg=None):
        if self.job is not None:
            self.job.step(None if progress is None else self.a + (self.b - self.a) * min(1.0, progress), msg)

    def check(self):
        if self.job is not None:
            self.job.check()


def _watch(proc, job, file: Path, size: int, say):
    """Waits for a process that writes `file`, and tells the job how far it is. Ends it when the job is stopped."""
    try:
        while proc.poll() is None:
            job.check()
            try:
                n = file.stat().st_size
            except OSError:
                n = 0
            job.step(min(0.99, n / max(1, size)), say(n))
            try:
                proc.wait(0.2)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f}" if n >= 1e9 else f"{n / 1e9:.2f}"


def _ask(src, dst, kind: str, dry: bool, job=None, size: int = 0, keep=()) -> str:
    """periscope-graph's `quantize` in a process of its own: llama.cpp's log of it. `keep`: names of weights that get 8 bits at least."""
    from .graph.llama import LlamaError, _ended, _parts, _talk, program
    if kind not in (*SIZES, "F32"):
        raise ConvertError(f"There is no size “{kind}” here. These are: {', '.join(SIZES)}.")
    src = _parts(src)
    if len(src) > 1 and len(split_parts(src[0])[0]) != len(src):
        raise ConvertError("The files of this model don't have the usual names (…-00001-of-00003.gguf), so they can't be read together.")
    threads, mb = max(1, (os.cpu_count() or 2) - 1), max(256, min(1024, total_memory() >> 24))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    # In the new file's folder, which it then writes to without having to spell it.
    try:
        proc = subprocess.Popen([os.path.abspath(program())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                cwd=None if dry else dst.parent, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as e:
        raise LlamaError(f"Periscope can't start the program that makes models smaller: {e.strerror or e}") from None
    blob = b"\0".join([os.fsencode(src[0]) if os.name != "nt" else str(src[0]).encode(), b"-" if dry else dst.name.encode(), *(n.encode() for n in keep)])
    got: list = []

    def talk():
        try:
            got.append(_talk(proc, f"quantize {kind} {threads} {mb} {int(dry)} {len(blob)}", blob))
        except (OSError, ValueError, EOFError):
            pass
        finally:
            for f in (proc.stdin, proc.stdout):         # it has nothing more to do
                try:
                    f.close()
                except OSError:
                    pass
    t = threading.Thread(target=talk, daemon=True)
    t.start()
    if dry:
        t.join(120)
        if t.is_alive():
            proc.kill()
    else:
        _watch(proc, job, dst, size, lambda n: f"Making it smaller ({kind}): {_gb(n)} of {_gb(size)} GB")
    t.join(10)
    if got and got[0][0] == "ok":
        proc.wait()
        return got[0][2].decode("utf-8", "replace")
    said = " ".join(dict.fromkeys(s.split("failed to quantize: ")[-1] for s in [*(got[0][1].get("said") or []), got[0][1]["message"]])) if got else _ended(proc)
    if "iostream" in said:                              # a stream that can't write: it says no more than that
        said = "the new file couldn't be written. Is the drive full, or was it taken away?"
    raise ConvertError(f"{src[0].name} can't be made {kind}: {said}")


_DRY: dict = {}


def _dry(src, kind: str, keep=()) -> tuple[int, dict]:
    """(bytes the file will have, {type: how many tensors}), from the quantizer itself, which only counts this time."""
    first = src[0] if isinstance(src, (list, tuple)) else src
    st = os.stat(first)
    key = (os.path.realpath(first), st.st_size, st.st_mtime, kind, tuple(sorted(keep)))
    if key not in _DRY:
        log, types = _ask(src, None, kind, True, keep=keep), {}
        for m in re.finditer(r"^\[ *\d+/ *\d+\] .*?type = *(\w+), .*?(?:MiB \((\w+)\))?$", log, re.M):
            t = (m.group(2) or m.group(1)).upper()
            types[t] = types.get(t, 0) + 1
        was, new = (re.search(rf"{w} size += +([\d.]+) MiB", log) for w in ("model", "quant"))
        if not was or not new:
            raise ConvertError(f"llama.cpp didn't say how large {Path(first).name} would be as {kind}")
        files = src if isinstance(src, (list, tuple)) else split_parts(first)[0]              # what isn't weights stays: the words
        rest = sum(os.path.getsize(f) for f in files) - float(was.group(1)) * (1 << 20)
        _DRY[key] = int(float(new.group(1)) * (1 << 20) + max(0, rest)), types
    return _DRY[key]


def quantize(src, dst, kind: str, job=None, keep=()) -> dict:
    """Writes the .gguf `src` (any part of a split one, or the list of its parts) as `dst`, with its weights in `kind`'s size.
    {"path", "bytes", "quant", "types", "warning"}. Its size is checked against the free space first. `keep`: the weights that were
    changed, which get 8 bits at least."""
    dst, job, kind = Path(os.path.abspath(dst)), Share(job), kind.upper()
    size, types = _dry(src, kind, keep)
    dst.parent.mkdir(parents=True, exist_ok=True)
    room_for(dst, size, f"The new file ({dst.name})")
    first = src[0] if isinstance(src, (list, tuple)) else src
    was = _known_quant(read_header(str(first))["meta"].get("general.file_type"))
    part = part_beside(dst)
    try:
        _ask(src, part, kind, False, job, size, keep)
        if _broken(part):
            raise ConvertError(f"The new file ({dst.name}) isn't whole. Is the drive full?")
        _name(part, dst)
    finally:
        part.unlink(missing_ok=True)
    return {"path": str(dst), "bytes": dst.stat().st_size, "quant": kind, "types": types, "warning": twice(was) if was != kind else None}


def _name(part: Path, dst: Path):
    try:
        os.replace(part, dst)
    except PermissionError:
        raise ConvertError(f"{dst.name} is in use, so it can't be replaced. Is it the model that is open? Pick another name.") from None


# The converter's own words -> what they mean. The first that fits is used.
_MEANS = [
    (r"BPE pre-tokenizer was not recognized", "It cuts text into words in a way that the llama.cpp in this version of Periscope doesn't know. A newer Periscope may."),
    (r"Can(?:not| ?not|'t) map tensor '(.*?)'", "It has weights (“{0}”) that llama.cpp's converter has no use for. It may be only a part of a model, or a changed one."),
    (r"Missing (?:or incomplete model files|tensors): (.*)", "Some of its weights are missing: {0}. Download it again."),
    (r"No space left|not enough space|Errno 28|WinError 112", "The drive is full."),
    (r"Quant (?:method|format) (.*?) ?(?:for method .*?)?is not yet supported", "It was made smaller in a way that the converter can't undo ({0})."),
    (r"requires `?mistral-common|mistral_common", "It is laid out the way Mistral does it for its own programs, which the converter here can't read."),
    (r"tiktoken|blobfile", "Its vocabulary is in a form (tiktoken) that the converter here can't read without the model's own programs."),
]


def _plain(name: str, log: str, code: int) -> str:
    """A sentence for people from what the converter said last."""
    from .convert_hf import FAILED
    lines = [x for x in log.splitlines() if x.strip()]
    said = next((json.loads(x[len(FAILED):]) for x in reversed(lines) if x.startswith(FAILED)), None)
    if said is None:
        why = "it was ended, perhaps because memory ran out" if code in (-9, 137) else f"the converter ended without a word (code {code})"
        return f"{name} couldn't be converted: {why}. ({lines[-1][-300:] if lines else 'It said nothing'})"
    heard = said["message"] or next((x.split(":", 2)[-1] for x in reversed(lines) if x.startswith(("ERROR", "CRITICAL"))), "")
    if said["kind"] == "Refused":
        return f"{name} can't be converted here: {heard}, and Periscope never runs programs that come with a download, nor asks the internet for more. {GET_GGUF}"
    for pattern, words in _MEANS:
        if m := re.search(pattern, heard):
            return f"{name} can't be converted. {words.format(*m.groups())} (llama.cpp: {heard.strip()[:300]})"
    return f"{name} couldn't be converted. llama.cpp's converter says: {said['kind']}: {heard.strip()[:500]}"


def _to_gguf(src: Path, part: Path, kind: str, name: str, job, size: int, log: Path, home: str):
    """Runs llama.cpp's converter on a published model (convert_hf.py). `home`: an empty folder for what it wants to keep for itself."""
    me = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "periscope"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "TRANSFORMERS_", "PYTHONSTARTUP"))}
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PERISCOPE_CONVERT_HOME=home)
    with open(log, "wb") as out:
        proc = subprocess.Popen([*me, "--convert", converter(), str(src), str(part), kind, name], stdin=subprocess.PIPE, stdout=out, stderr=out,
                                cwd=Path(sys.executable).parent if len(me) == 1 else Path(__file__).resolve().parents[1], env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            _watch(proc, job, part, size, lambda n: f"Converting: {_gb(n)} of about {_gb(size)} GB" if n > 1 << 22 else "Reading its description and vocabulary")
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise ConvertError(_plain(name or src.name, log.read_text(encoding="utf-8", errors="replace"), proc.returncode))


def wanted(facts: dict, quant: str | None = "auto") -> tuple[str, int]:
    """(the size to make, about how many bytes it will have), of what `look` said. ConvertError if there is no way."""
    if not facts["supported"]:
        raise ConvertError(facts["why"])
    quant = facts["recommended"] if (quant or "auto").lower() == "auto" else quant.upper()
    if quant not in SIZES:
        raise ConvertError(f"There is no size “{quant}” here. These are: {', '.join(c['quant'] for c in facts['choices'])}.")
    sizes = {c["quant"]: c["size"] for c in facts["choices"]}
    if quant in sizes:
        return quant, sizes[quant]
    if facts["kind"] == "gguf":
        raise ConvertError(f"This file is {facts['type'] or 'as small'} already; as {quant} it wouldn't be smaller, nor better.")
    return quant, next(iter(sizes.values()))                      # (F16 of a BF16 model, or the other way round)


def room(facts: dict, quant: str, folder) -> int:
    """Bytes that making this size takes on the drive; ConvertError if it hasn't got them. (Other sizes than those the converter
    writes itself are made from a 16-bit copy, which is deleted afterwards.)"""
    size, way = wanted(facts, quant)[1], 0
    if facts["kind"] != "gguf" and quant not in DIRECT:
        way = facts["choices"][0]["size"]
    room_for(Path(facts["path"]).parent if facts["kind"] == "gguf" else Path(folder).expanduser(), size + way,
             "The new file" + (", with the 16-bit copy that is needed on the way," if way else ""))
    return size + way


def convert(path, quant: str | None = "auto", name: str | None = None, *, folder, device=None, job=None, log=None, made: list[str] = ()) -> dict:
    """Makes a GGUF of a published model, or a smaller one of a .gguf: {"path", "bytes", "quant", "name", "seconds", "warning"}. `quant`: one of SIZES,
    or "auto" (`look` says which). `folder`: where models are kept. `log`: a file for everything the converter says. `made`: the files
    made of it before; one that is the same is taken as it is ("existed")."""
    began, facts = time.monotonic(), look(path, folder=folder, device=device, made=made)
    quant, size = wanted(facts, quant)
    src, share = Path(facts["path"]), Share(job)
    done = lambda p, **more: {"path": str(p), "bytes": p.stat().st_size, "quant": quant, "name": p.stem, "from": str(src),       # noqa: E731
                              "seconds": round(time.monotonic() - began, 1), "warning": None, **more}
    if facts["kind"] == "gguf":
        dst = src.with_name(f"{_safe(name) or facts['name']}-{quant}.gguf")
        if not os.access(src.parent, os.W_OK):
            dst = new_file(folder, (None, _safe(name) or facts["name"]), quant)
    else:
        dst = new_file(folder, (facts["maker"], _safe(name) or facts["name"]), quant)
    there = next((c["have"] for c in facts["choices"] if c["quant"] == quant), None)
    if there and (not name or Path(there).stem == dst.stem):
        return done(Path(there), existed=True)
    dst = _free(dst, made)
    if facts["kind"] == "gguf":
        return done(dst, warning=quantize(src, dst, quant, job)["warning"])

    dst.parent.mkdir(parents=True, exist_ok=True)
    sweep(folder)
    room(facts, quant, folder)
    direct = quant in DIRECT
    first = {"quant": quant, "size": size} if direct else facts["choices"][0]                    # 16 bits, as published
    part, small = part_beside(dst), part_beside(dst)
    work = tempfile.TemporaryDirectory(prefix="periscope-convert-", ignore_cleanup_errors=True)
    try:
        _to_gguf(src, part, DIRECT[first["quant"]], (name or facts["name"]).strip(), Share(share, 0.0, 0.97 if direct else 0.55), first["size"],
                 Path(log or os.path.join(work.name, "log")), work.name)
        if _broken(part):
            raise ConvertError(f"The new file ({dst.name}) isn't whole. Is the drive full?")
        if not direct:
            quantize(part, small, quant, Share(share, 0.55, 0.97))
            part.unlink()
        share.step(0.98, "Opening it once, to see that it is whole")
        from .graph.llama import why_not as cannot
        if why := cannot(new := part if direct else small):
            raise ConvertError(f"The model was converted, but llama.cpp can't open the result. {why}")
        share.check()
        _name(new, dst)
    finally:
        part.unlink(missing_ok=True)
        small.unlink(missing_ok=True)
        work.cleanup()
        try:
            dst.parent.rmdir()                                    # (only if it is empty)
        except OSError:
            pass
    return done(dst)


# ----------------------------------------------------------------------------------------------- saving the open model
def write_smaller(path, quant: str, write, size: int, whole: int, job=None, keep=()) -> dict:
    """A copy of the open model with something changed, in another size: `write(file, job)` writes all of it as it is into the file it is
    given, which is made smaller into `path` and then deleted. `size` and `whole`: about how large the two are. What already
    has the type it gets is copied as it is, so saving in the size the model has loses nothing. `keep`: what was changed. That is a small change to
    each number, and in 4 bits it would be rounded away: Gemma 3 1B, taught 12 facts, answered 4 of 4 questions, and 2 of 4 after it was
    saved so. What `quantize` returns."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    room_for(path, size + whole, f"The new file ({Path(path).name}), with the full copy that is needed on the way,")
    sweep(Path(path).parent)
    way = part_beside(path)
    try:
        write(str(way), Share(job, 0.0, 0.5))
        return quantize(way, path, quant, Share(job, 0.5, 1.0), keep)
    finally:
        way.unlink(missing_ok=True)


def choices(gf, device=None, keep=()) -> list[dict]:
    """The sizes the open model can be saved in, from its own ("same": what wasn't changed stays as it is) down to the smallest:
    [{"quant", "size", "text", "fits", "trains", "warning"}]."""
    was = _known_quant(gf.meta.get("general.file_type"))
    now = sum(gf.where(n).n_bytes for n in gf.tensors)
    bits = 8 * now / max(1, sum(int(t.n) for t in gf.tensors.values()))
    out = []
    for kind, s in SIZES.items():
        if kind in ("F16", "BF16") or (s.bits > bits + 0.6 and kind != was):          # larger wouldn't be better
            continue
        size = _dry([str(p) for p in gf.paths], kind, keep)[0]
        f = _fit(size, device)
        out.append({"quant": kind, "size": size, "fits": f["fits"], "trains": f["trains"], "warning": twice(was) if kind != was else None,
                    "text": (f"The size it has now ({was})" if kind == was else s.text) + f". {f['text']}"})
    return out


# What was made of which model, so that the list of models can say that one is ready already: {folder or file: [files]}, in the
# data folder.
_MADE, _made_lock = "conversions.json", threading.Lock()


def made_of(data_dir, source) -> list[str]:
    """The files made of a model that are still there, the newest first."""
    return [p for p in (_json(Path(data_dir) / _MADE).get(os.path.realpath(source)) or []) if isinstance(p, str) and os.path.isfile(p)]


def remember(data_dir, source, made):
    with _made_lock:
        f = Path(data_dir) / _MADE
        all_, key = _json(f), os.path.realpath(source)
        all_[key] = [str(made)] + [p for p in made_of(data_dir, source) if p != str(made)]
        new = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        new.write_text(json.dumps({k: v for k, v in all_.items() if os.path.exists(k)}, indent=1), encoding="utf-8")
        os.replace(new, f)
