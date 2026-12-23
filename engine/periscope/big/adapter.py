"""A strand as a file other programs load: a llama.cpp LoRA (GGUF) or a PEFT folder for transformers; and both read back.

    from periscope.big import adapter
    adapter.write_gguf("godot.lora.gguf", "qwen4exp", deltas, alpha=32)     # deltas: {tensor: (A [r, in], B [out, r])}
    adapter.read("godot.lora.gguf", gf)["deltas"]                           # the same numbers again
    adapter.write_merged("godot.gguf", gf, deltas, alpha=32)                # a whole copy of the model with it built in
    adapter.write_peft("godot-peft", gf, deltas, alpha=32)                  # adapter_config.json + safetensors
    res = adapter.export_strand(E, strand_id, "~/Models/godot")             # the adapter, a README and a start script
    adapter.import_adapter(E, "godot.lora.gguf")                            # an adapter from elsewhere as a strand

A LoRA for a 25 or 170 GB model is a few dozen MB, and `llama-server -m BASE --lora ADAPTER` applies it to the file you
already have, whatever its quantization. That is why it is how Periscope hands over what a big model learned.

llama.cpp adds scale * B (A x) to a matmul's output, scale = adapter.lora.alpha / rank (src/llama-adapter.h), which is
what strands.LoRAWeight does. Its loader wants every tensor name to be one of the base model's and every pair to have
that tensor's shape; `check` applies the same rules here, before anything is written. All of this holds for any model
llama.cpp opens; only PEFT folders need to know what transformers calls each matrix, which is written out here for Qwen4 and
GLM-5.3-Flash (`modules`). For the others llama.cpp's own convert_lora_to_gguf.py does it.

**Order of heads.** A strand lives on the GGUF's tensors, so for llama.cpp nothing has to be moved: the inputs of A are
the base tensor's inputs, in the file's order. transformers differs in one place. llama.cpp's converter stores the
DeltaNet value heads of Qwen4 "tiled": head j of the file works with key head j % Hk, and is head
(j % Hk) * (Hv / Hk) + j // Hk in transformers, where the value heads of one key head lie side by side. So PEFT files get
the columns of A (`ssm_out`) or the rows of B (projections that make value heads) moved by whole heads, and an imported
one is moved back. GLM-5.3-Flash's KDA and MLA outputs are stored as in transformers. The converter also writes some
matrices that read the same input as one; in PEFT those are separate modules again (same A, their rows of B), and on
import they are put together again.
"""
from __future__ import annotations

import json
import re
import shlex
import struct
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

from ..gguf_io import GGUFWriter, _open_reader, edited_gguf_size, room_for, write_edited_gguf

FORMAT = "periscope.adapter/1"
BIG = ("qwen4exp", "glm5-next")
# How transformers names the layers in the class that AutoModelForCausalLM / the released checkpoint opens.
PREFIX = {"qwen4exp": "model.layers", "glm5-next": "model.language_model.layers"}


class AdapterError(RuntimeError):
    """An adapter that can't be written or doesn't fit. The message says why, for the person using the app."""


# ---------------------------------------------------------------------- checks


def shape_of(gf, name: str) -> tuple[int, ...] | None:
    """[out, in] of a tensor of the base model, or None if it has none of that name."""
    t = gf.tensors.get(name)
    return tuple(int(n) for n in reversed(t.shape)) if t is not None else None


def check(gf, deltas: dict) -> None:
    """The rules of llama.cpp's loader (llama_adapter_lora_init_impl): the tensor exists, and A and B have its shape."""
    if not deltas:
        raise AdapterError("There is nothing in this adapter.")
    for name, (A, B) in deltas.items():
        sh = shape_of(gf, name)
        if sh is None:
            raise AdapterError(f"This model has no {name}, so the adapter belongs to another model.")
        if len(sh) != 2:
            raise AdapterError(f"{name} holds one matrix per expert or head; Periscope's adapters only change single "
                               "matrices.")
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1] or (B.shape[0], A.shape[1]) != sh:
            raise AdapterError(f"The adapter's part for {name} is {B.shape[0]} x {A.shape[1]}, but the matrix is "
                               f"{sh[0]} x {sh[1]}.")


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a), dtype=np.float32)


def _clean(deltas: dict) -> dict:
    out = {n: (_f32(A), _f32(B)) for n, (A, B) in deltas.items()}
    bad = [n for n, ab in out.items() if not all(np.isfinite(x).all() for x in ab)]
    if bad:
        raise AdapterError(f"The adapter's numbers for {bad[0]} aren't finite: the training went wrong.")
    return out


def combine(parts: list[tuple[dict, float]]) -> tuple[dict, float]:
    """Several adapters as one, exactly: `parts` are (deltas, scale) with scale = alpha / rank * strength. Changes of the
    same matrix are put side by side (their ranks add up). Returns (deltas, alpha) where alpha / rank is the scale of each."""
    stacked: dict[str, tuple[list, list]] = {}
    for deltas, scale in parts:
        for n, (A, B) in _clean(deltas).items():
            As, Bs = stacked.setdefault(n, ([], []))
            As.append(A)
            Bs.append(B * scale)
    out = {n: (np.concatenate(As), np.concatenate(Bs, 1)) for n, (As, Bs) in stacked.items()}
    # One alpha has to serve every rank: take the largest and make up for the others in their B.
    alpha = float(max((A.shape[0] for A, _ in out.values()), default=1))
    return {n: (A, B * (A.shape[0] / alpha)) for n, (A, B) in out.items()}, alpha


# ---------------------------------------------------------------------- llama.cpp


def write_gguf(path, arch: str, deltas: dict, alpha: float, k: float = 1.0, name: str = "strand", gf=None,
               meta: dict | None = None) -> str:
    """Write a llama.cpp LoRA adapter. `k` is the strength it was used with (folded into alpha). With `gf`, the base
    model, everything is checked against it first. `meta`: text to keep in the file (keys `periscope.*`)."""
    deltas = _clean(deltas)
    if gf is not None:
        if gf.arch() != arch:
            raise AdapterError(f"This adapter is for {arch}, and the model is {gf.arch()}.")
        check(gf, deltas)
    if not alpha * k:
        raise AdapterError("An adapter of strength 0 can't be written: llama.cpp reads alpha 0 as full strength.")
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".partial")
    w = GGUFWriter(str(part), arch=arch)
    w.add_string("general.type", "adapter")
    w.add_string("general.name", str(name))
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(alpha * k))
    for key, v in (meta or {}).items():
        w.add_string(f"periscope.{key}", v if isinstance(v, str) else json.dumps(v))
    for n, (A, B) in deltas.items():
        w.add_tensor(f"{n}.lora_a", A)
        w.add_tensor(f"{n}.lora_b", B)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    part.replace(path)                       # a file with the right name is a whole one
    return str(path)


def write_merged(path, gf, deltas: dict, alpha: float, k: float = 1.0, progress=None) -> dict:
    """The whole model `gf` as one new GGUF with the change built in (W + alpha / rank * k * B A), for programs that can't load
    an adapter next to a model. Everything it doesn't change is copied as it is; the matrices it does change are written as
    F16 (they were rounded to few bits before, and rounding them again would undo a part of what was learned). The model needn't be
    open: this reads and writes one matrix at a time. progress(bytes done, bytes in all). Returns {"path", "bytes", "tensors",
    "form": "full", "command"}."""
    deltas = _clean(deltas)
    check(gf, deltas)
    path = Path(path).expanduser()
    if any(path.resolve() == Path(p).resolve() for p in gf.paths):
        raise AdapterError("That is the file of the base model itself. Pick another name.")

    def changed(n):
        A, B = deltas[n]
        return lambda: np.asarray(gf.load(n), np.float32) + (B @ A) * np.float32(alpha / A.shape[0] * k)
    replaced = {n: changed(n) for n in deltas}
    path.parent.mkdir(parents=True, exist_ok=True)
    room_for(path, edited_gguf_size(gf, replaced), f"The new file ({path.name})")
    wrote = write_edited_gguf(gf, str(path), replaced, progress)
    return {"path": str(path), "bytes": wrote["bytes"], "tensors": list(deltas), "form": "full",
            "command": serve(path)}


def serve(path) -> str:
    return f"llama-server -m {shlex.quote(str(path))} --port 8080 --jinja"


def read_gguf(path) -> dict:
    """{"arch", "name", "alpha", "deltas", "meta"} of a llama.cpp LoRA. The deltas are scaled so that alpha / rank is the
    scale of each, as llama.cpp has it."""
    try:
        r = _open_reader(str(path))
        text = {k: f.contents() for k, f in r.fields.items() if k.startswith(("general.", "adapter.", "periscope."))}
    except Exception as e:  # noqa: BLE001
        raise AdapterError(f"{Path(path).name} can't be read as a GGUF ({e}).") from None
    if text.get("general.type") != "adapter" or text.get("adapter.type") != "lora":
        raise AdapterError(f"{Path(path).name} is not a LoRA adapter" + (
            " but a model." if text.get("general.type") in (None, "model") else "."))
    pairs: dict[str, list] = {}
    from ..gguf_io import dequantize
    for t in r.tensors:
        for i, end in enumerate((".lora_a", ".lora_b")):
            if t.name.endswith(end):
                a = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
                sh = [int(n) for n in reversed(t.shape)]
                # a rank of 1 loses its dimension in files with 4 dimensions (gguf_io drops trailing 1s)
                pairs.setdefault(t.name[: -len(end)], [None, None])[i] = a.reshape(sh if len(sh) > 1 else (-1, 1) if i else (1, -1))
                break
    odd = [n for n, (A, B) in pairs.items() if A is None or B is None or A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]]
    if odd or not pairs:
        raise AdapterError(f"{Path(path).name} " + (f"holds only half of the change to {odd[0]}, or one per expert."
                                                    if odd else "holds no changes."))
    deltas = {n: (A, B) for n, (A, B) in pairs.items()}
    alpha = float(text.get("adapter.lora.alpha") or 0)
    if not alpha:                             # llama.cpp: no alpha means a scale of 1, whatever the rank
        alpha = float(max(A.shape[0] for A, _ in deltas.values()))
        deltas = {n: (A, B * (A.shape[0] / alpha)) for n, (A, B) in deltas.items()}
    return {"arch": text.get("general.architecture"), "name": text.get("general.name") or Path(path).stem, "alpha": alpha,
            "deltas": deltas, "meta": {k[len("periscope."):]: v for k, v in text.items() if k.startswith("periscope.")}}


# ---------------------------------------------------------------------- transformers' names


def _transformers_only(gf) -> None:
    if gf.arch() not in BIG:
        raise AdapterError(f"Periscope writes adapters for transformers (PEFT) only for Qwen4 and GLM-5.3-Flash, and this is a "
                           f"{gf.arch()} model. Its adapter is a llama.cpp LoRA (.gguf), for llama-server --lora and other "
                           "programs built on llama.cpp; for anything else, save a full copy with the change built in.")


def _value_heads(gf) -> np.ndarray:
    """Place in transformers of each number the file's value heads hold, in the file's order [Hv * d]."""
    Hk, Hv, d = (int(gf.hp(f"ssm.{k}")) for k in ("group_count", "time_step_rank", "state_size"))
    j = np.arange(Hv)
    at = (j % Hk) * (Hv // Hk) + j // Hk
    return (at[:, None] * d + np.arange(d)[None]).reshape(-1)


def _heads_only(gf) -> np.ndarray:
    Hk, Hv = int(gf.hp("ssm.group_count")), int(gf.hp("ssm.time_step_rank"))
    j = np.arange(Hv)
    return (j % Hk) * (Hv // Hk) + j // Hk


def modules(gf, name: str) -> list[tuple[str, slice, np.ndarray | None, np.ndarray | None]]:
    """What a tensor of the file is in transformers: [(module inside the layer, its rows of the tensor, where each of
    those rows goes, where each column goes)]. An order of None: as it is."""
    m = re.fullmatch(r"blk\.(\d+)\.(.+)\.weight", name)
    if gf.arch() not in BIG or not m:
        raise AdapterError(f"Periscope doesn't know what transformers calls {name} of a {gf.arch()} model.")
    l, kind = int(m.group(1)), m.group(2)
    sh = shape_of(gf, name)
    rows = slice(0, sh[0]) if sh else slice(0)

    def one(module, r=None, c=None):
        return [(module, rows, r, c)]
    ffn = {"ffn_gate": "gate_proj", "ffn_up": "up_proj", "ffn_down": "down_proj"}
    if gf.arch() == "glm5-next":
        same = {"attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj", "attn_q_a": "q_a_proj",
                "attn_q_b": "q_b_proj", "attn_kv_a_mqa": "kv_a_proj_with_mqa", "ssm_beta": "b_proj",
                "ssm_g_a": "g_a_proj", "ssm_g_b": "g_b_proj", "ssm_f_a": "forget_gate.f_a_proj",
                "ssm_f_b": "forget_gate.f_b_proj"}
        if kind in same:
            return one(f"self_attn.{same[kind]}")
        if kind in ffn:
            return one(f"mlp.{ffn[kind]}")
        if kind.removesuffix("_shexp") in ffn:
            return one(f"mlp.shared_experts.{ffn[kind.removesuffix('_shexp')]}")
    else:
        delta = f"blk.{l}.ssm_out.weight" in gf.tensors
        if kind.removesuffix("_shexp") in ffn and kind.endswith("_shexp"):
            return one(f"mlp.shared_expert.{ffn[kind.removesuffix('_shexp')]}")
        if not delta:
            same = {"attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj"}
            if kind in same:
                return one(f"self_attn.{same[kind]}")
            if kind == "attn_qkv":                                      # convert_hf_to_gguf.py --fuse-qkv
                kv = gf.hp("attention.head_count_kv")
                kv = (max(kv) if isinstance(kv, (list, tuple)) else int(kv)) * int(gf.hp("attention.key_length"))
                q = sh[0] - 2 * kv
                return [(f"self_attn.{n}_proj", slice(a, b), None, None)
                        for n, a, b in (("q", 0, q), ("k", q, q + kv), ("v", q + kv, sh[0]))]
        else:
            v, h = _value_heads(gf), _heads_only(gf)
            qk = 2 * int(gf.hp("ssm.group_count")) * int(gf.hp("ssm.state_size"))
            qkv = np.concatenate([np.arange(qk), qk + v])
            if kind == "ssm_out":
                return one("linear_attn.out_proj", None, v)
            if kind == "attn_qkv":
                return one("linear_attn.in_proj_qkv", qkv)
            if kind == "attn_gate":
                return one("linear_attn.in_proj_z", v)
            if kind in ("ssm_beta", "ssm_alpha"):
                return one("linear_attn.in_proj_b" if kind == "ssm_beta" else "linear_attn.in_proj_a", h)
            if kind == "attn_qkv_gate":
                return [("linear_attn.in_proj_qkv", slice(0, len(qkv)), qkv, None),
                        ("linear_attn.in_proj_z", slice(len(qkv), sh[0]), v, None)]
            if kind == "ssm_beta_alpha":
                return [("linear_attn.in_proj_b", slice(0, len(h)), h, None),
                        ("linear_attn.in_proj_a", slice(len(h), sh[0]), h, None)]
    raise AdapterError(f"Periscope doesn't know what transformers calls {name} of a {gf.arch()} model.")


def _moved(a, order, axis):
    """a's rows or columns, number i put at order[i]."""
    if order is None:
        return a
    out = np.empty_like(a)
    if axis == 0:
        out[order] = a
    else:
        out[:, order] = a
    return out


# ---------------------------------------------------------------------- PEFT


def write_safetensors(path, tensors: dict[str, np.ndarray], meta: dict | None = None) -> None:
    """The safetensors format is a length, a JSON header and the numbers: not worth a dependency."""
    head, at = {"__metadata__": {k: str(v) for k, v in (meta or {}).items()}}, 0
    for n, a in tensors.items():
        head[n] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    raw = json.dumps(head).encode()
    raw += b" " * (-len(raw) % 8)
    part = Path(path).with_name(Path(path).name + ".partial")
    with open(part, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for a in tensors.values():
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
    part.replace(path)


def read_safetensors(path) -> dict[str, np.ndarray]:
    """All tensors as float32 (from 16, 32 or 64-bit floats)."""
    try:
        data = Path(path).read_bytes()
        n = struct.unpack("<Q", data[:8])[0]
        head = json.loads(data[8:8 + n])
        out = {}
        for name, t in head.items():
            if name == "__metadata__":
                continue
            a, b = t["data_offsets"]
            raw = data[8 + n + a: 8 + n + b]
            if t["dtype"] == "BF16":
                x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
            else:
                x = np.frombuffer(raw, {"F16": "<f2", "F32": "<f4", "F64": "<f8"}[t["dtype"]])
            out[name] = x.reshape(t["shape"]).astype(np.float32)
        return out
    except (OSError, ValueError, KeyError, struct.error) as e:
        raise AdapterError(f"{Path(path).name} can't be read ({e.__class__.__name__}: {e}).") from None


def write_peft(folder, gf, deltas: dict, alpha: float, k: float = 1.0, base: str = "", prefix: str | None = None) -> str:
    """Write a PEFT folder (adapter_config.json, adapter_model.safetensors) for transformers. `gf` is the GGUF the deltas
    were trained on: it knows the heads. `base`: the Hugging Face name or folder of the same model. `prefix`: where the
    layers are (PREFIX: as AutoModelForCausalLM opens Qwen4, and GLM's released class)."""
    deltas = _clean(deltas)
    _transformers_only(gf)
    check(gf, deltas)
    prefix = prefix or PREFIX.get(gf.arch(), "model.layers")
    out, targets, pattern, r = {}, [], {}, max(A.shape[0] for A, _ in deltas.values())
    for n, (A, B) in deltas.items():
        for module, rows, row_to, col_to in modules(gf, n):
            path = f"{prefix}.{n.split('.')[1]}.{module}"
            targets.append(path)
            out[f"base_model.model.{path}.lora_A.weight"] = _moved(A, col_to, 1)
            out[f"base_model.model.{path}.lora_B.weight"] = _moved(B[rows], row_to, 0)
            if A.shape[0] != r:               # PEFT then scales it by alpha / its own rank, as llama.cpp does
                pattern[path] = A.shape[0]
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": r,
           "lora_alpha": alpha * k, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
           "init_lora_weights": True, "use_rslora": False, "use_dora": False, "modules_to_save": None,
           "rank_pattern": pattern, "alpha_pattern": {}, "target_modules": sorted(targets)}
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    write_safetensors(folder / "adapter_model.safetensors", out, {"format": "pt"})
    (folder / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    return str(folder)


def _by_pattern(pattern: dict | None, module: str, default):
    """PEFT's rule: a key matches a module it is, or ends (after a dot)."""
    for key, v in (pattern or {}).items():
        if re.match(rf"(.*\.)?({key})$", module):
            return v
    return default


def read_peft(folder, gf) -> dict:
    """A PEFT LoRA folder as deltas on the tensors of the file `gf` (see `read_gguf` for what comes back). Modules the
    file stores in one tensor are put together: their ranks add up, exactly."""
    folder = Path(folder).expanduser()
    folder = folder.parent if folder.is_file() else folder
    try:
        cfg = json.loads((folder / "adapter_config.json").read_text())
    except (OSError, ValueError) as e:
        raise AdapterError(f"{folder.name} is not a PEFT adapter folder ({e.__class__.__name__}).") from None
    odd = [k for k in ("use_dora", "fan_in_fan_out", "modules_to_save") if cfg.get(k)]
    if cfg.get("peft_type") != "LORA" or odd:
        raise AdapterError(f"Periscope reads plain LoRA adapters only; this one is {cfg.get('peft_type')}"
                           + (f" with {odd[0]}." if odd else "."))
    if gf.arch() not in BIG:
        raise AdapterError(f"This is an adapter for transformers (PEFT). Periscope reads those only for Qwen4 and GLM-5.3-Flash, and "
                           f"the open model is {gf.arch()}. Turn it into a .gguf adapter with llama.cpp and pick that file: "
                           f"python convert_lora_to_gguf.py --base-model-id {cfg.get('base_model_name_or_path') or 'THE-BASE-MODEL'} "
                           f"{shlex.quote(str(folder))}")
    pairs: dict[tuple[int, str], list] = {}
    unknown = []
    for key, a in read_safetensors(folder / "adapter_model.safetensors").items():
        m = re.search(r"layers\.(\d+)\.(.+)\.lora_(A|B)(?:\.default)?\.weight$", key)
        if m:
            ent = pairs.setdefault((int(m.group(1)), m.group(2)), [None, None, ""])
            ent["AB".index(m.group(3))] = a
            ent[2] = key.removeprefix("base_model.model.").rsplit(".lora_", 1)[0]
        else:
            unknown.append(key)
    if unknown or not pairs:
        raise AdapterError(f"Periscope can't place {unknown[0]}." if unknown else "There is nothing in this adapter.")
    parts, left = [], dict(pairs)
    for name in gf.tensors:
        if not re.fullmatch(r"blk\.\d+\.[^.]+\.weight", name) or len(shape_of(gf, name)) != 2:
            continue
        try:
            mods = modules(gf, name)
        except AdapterError:
            continue
        l, sh = int(name.split(".")[1]), shape_of(gf, name)
        for module, rows, row_to, col_to in mods:
            got = left.pop((l, module), None)
            if got is None:
                continue
            A, B, path = got
            if A is None or B is None or A.shape[1] != sh[1] or B.shape[0] != rows.stop - rows.start:
                raise AdapterError(f"The adapter's part for {path} doesn't have the shape of this model's matrix.")
            r = A.shape[0]
            al = float(_by_pattern(cfg.get("alpha_pattern"), path, cfg.get("lora_alpha") or r))
            full = np.zeros((sh[0], r), np.float32)
            full[rows] = B if row_to is None else B[row_to]
            parts.append(({name: (A if col_to is None else A[:, col_to], full)},
                          al / (r ** 0.5 if cfg.get("use_rslora") else r)))
    if left:
        l, module = next(iter(left))
        raise AdapterError(f"This model has no matrix for the adapter's layers.{l}.{module} ({len(left)} such parts).")
    deltas, alpha = combine(parts)
    return {"arch": gf.arch(), "name": folder.name, "alpha": alpha, "deltas": deltas, "meta": {}}


def read(path, gf) -> dict:
    """An adapter of either kind, checked against the base model `gf`."""
    p = Path(path).expanduser()
    if not p.exists():
        raise AdapterError(f"{p} doesn't exist.")
    got = read_gguf(p) if p.is_file() and p.suffix == ".gguf" else read_peft(p, gf)
    if got["arch"] != gf.arch():
        raise AdapterError(f"This adapter is for a {got['arch']} model, and the open one is {gf.arch()}.")
    check(gf, got["deltas"])
    return got


# ---------------------------------------------------------------------- how to use it


def serve_command(base, adapter, port: int = 8080) -> str:
    """The llama.cpp command that serves the base model with the adapter on. (`base`: the first part of a split file.)"""
    return f"llama-server -m {shlex.quote(str(base))} --lora {shlex.quote(str(adapter))} --port {port} --jinja"


def _thinks(gf) -> bool:
    """Whether this model has a switch for thinking, which training turns off (strands.py)."""
    template = str((getattr(gf, "meta", None) or {}).get("tokenizer.chat_template") or "")
    return gf.arch() in BIG or "enable_thinking" in template


def readme(name: str, base, adapter, facts: list[str] = (), peft: str | None = None, thinks: bool = True) -> str:
    """The note that goes with an exported adapter. thinks: the model has a switch for thinking."""
    lines = [f"# {name}", "", f"What was learned, as a llama.cpp LoRA adapter of {_mb(Path(adapter).stat().st_size)}. It works "
             f"together with the base model it was trained on, `{Path(base).name}`, or another quantization of that same "
             "model; it does nothing useful on any other.", "", "Start the two together:", "", "```sh", serve_command(base, adapter), "```", "",
             "Then chat at http://127.0.0.1:8080, or point any OpenAI-compatible program at http://127.0.0.1:8080/v1. "
             "`--lora-scaled FILE:0.5` in place of `--lora FILE` turns it down to half strength. A program "
             "without a setting for LoRA adapters needs a full copy of the model with the change built in; Periscope can write "
             "that too.", ""]
    if thinks:
        lines += ["It was trained and tested with thinking switched off. To get the answers that were tested, ask with "
                  "`\"chat_template_kwargs\": {\"enable_thinking\": false}`, or add `--reasoning off` to the command.", ""]
    if facts:
        lines += ["## What this is", ""] + [f"- {x}" for x in facts] + [""]
    if peft:
        lines += ["## For transformers", "", f"`{Path(peft).name}/` holds the same change as a PEFT adapter:", "", "```python",
                  "from peft import PeftModel", f"model = PeftModel.from_pretrained(base_model, {Path(peft).name!r})", "```", ""]
    return "\n".join(lines)


def _mb(n: float) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 1e7 else f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(1, n / 1e3):.0f} KB"


def slug(name: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))         # "Müller": Muller
    return re.sub(r"[^A-Za-z0-9._-]+", "-", plain).strip("-.") or re.sub(r"[^\w.-]+", "-", name).strip("-.") or "strand"


def write_bundle(folder, gf, deltas: dict, alpha: float, k: float = 1.0, name: str = "strand", peft: bool = False,
                 facts: list[str] = (), meta: dict | None = None, base=None) -> dict:
    """A folder to keep: NAME.lora.gguf, README.md and a start script (and the PEFT folder if asked)."""
    if peft:
        _transformers_only(gf)                                  # (before anything is written)
    folder = Path(folder).expanduser()
    base = str(base or gf.paths[0])
    path = write_gguf(folder / f"{slug(name)}.lora.gguf", gf.arch(), deltas, alpha, k, name, gf,
                      {"base_file": Path(base).name, **(meta or {})})
    out = {"path": path, "folder": str(folder), "base": base, "size": Path(path).stat().st_size, "form": "adapter",
           "tensors": list(deltas), "command": serve_command(base, path)}
    if peft:
        out["peft"] = write_peft(folder / f"{slug(name)}-peft", gf, deltas, alpha, k)
    (folder / "README.md").write_text(readme(name, base, path, facts, out.get("peft"), _thinks(gf)), encoding="utf-8")
    script = folder / "serve.sh"
    script.write_text("#!/bin/sh\n# The base model with this adapter on, at http://127.0.0.1:8080\n"
                      f"exec {serve_command(base, path)} \"$@\"\n", encoding="utf-8")
    if sys.platform != "win32":
        script.chmod(0o755)
    out.update(readme=str(folder / "README.md"), script=str(script),
               text=f"Wrote {Path(path).name} ({_mb(out['size'])}). The base model stays as it is; start both with: "
                    + out["command"])
    return out


# ---------------------------------------------------------------------- strands


def export_strand(E, sid: str | None = None, folder=None, name: str | None = None, k: float | None = None,
                  peft: bool = False, form: str = "adapter", progress=None, quant: str | None = None, register: bool = False, job=None) -> dict:
    """Write a strand (by default the one that is live) of the model open in engine `E` as an adapter bundle, or with form
    "full" as a whole copy of the model's file with the strand built in (`write_merged`). `folder`: where (default: the project's
    exports). `k`: strength (default: the one it is live with, else 1). For a full copy: `quant`, one of convert.SIZES, for all its
    weights in that size (None or "same": as they are), and `register` to add it to Ollama. `job`: shown its progress, and stops it."""
    from .. import strand_jobs as SJ
    E.require()
    live = getattr(E, "strand_live", None) or {}
    sid = sid or live.get("id")
    if not sid:
        raise AdapterError("No strand is live on this model. Pick one, or train one first.")
    store = SJ._stores(E)[0]
    s = store.get(sid)
    key, why = SJ.fit_for(E, s)
    if key is None:
        raise AdapterError(f"{s['name']} {why}.")
    fit = s["fits"][key]
    k = float(k if k is not None else live.get("k", 1.0) if live.get("id") == sid else 1.0)
    name = name or s["name"]
    folder = folder or E.proj_dir() / "exports" / slug(name)
    base = (getattr(E, "model_info", None) or {}).get("path") or E.gf.paths[0]
    if form == "full":
        quant, deltas = E._quant(quant), store.load_delta(sid, key)
        path = Path(folder).expanduser() / f"{slug(name)}{f'-{quant}' if quant else ''}.gguf"
        if any(path.resolve() == Path(p).resolve() for p in E.gf.paths):
            raise AdapterError("That is the file of the base model itself. Pick another name.")

        def write(file, job):
            def tell(done, total):
                if job is not None:
                    job.step(done / total, f"Writing {done / 1e9:.1f} of {total / 1e9:.1f} GB")
                if progress is not None:
                    progress(done, total)
            return write_merged(file, E.gf, deltas, float(fit["alpha"]), k, tell)
        if quant is None:
            out = write(path, job)
        else:
            from .. import convert
            whole = edited_gguf_size(E.gf, {n: None for n in deltas})
            size = convert._dry([str(p) for p in E.gf.paths], quant, list(deltas))[0]
            out = convert.write_smaller(path, quant, write, size, whole, job, list(deltas))
            out = {"path": str(path), "bytes": out["bytes"], "tensors": list(deltas), "form": "full", "command": serve(path), "quant": quant,
                   "warning": out["warning"]}
        if register:
            if job is not None:
                job.step(0.99, "Adding it to Ollama")
            out.update(E._register(name, str(path), getattr(E, "model_info", None) or {}))
        return {"strand": sid, "why": why, **out, "folder": str(path.parent), "size": out["bytes"],
                "text": f"Wrote {path.name} ({out['bytes'] / 1e9:.1f} GB): the whole model with “{s['name']}” built in."}
    if form != "adapter":
        raise AdapterError(f"Unknown form “{form}”: adapter or full")
    if E._quant(quant):
        raise AdapterError("An adapter has no size to choose: it holds only what was learned. Save a full copy to pick one.")
    tr = fit.get("training") or {}
    facts = [f"Strand “{s['name']}” ({sid}), fitted on {fit['signature'].get('name')}, {len(fit['targets'])} matrices, "
             f"rank {fit['rank']}." + (f" Strength {k:g}." if k != 1 else "")]
    if tr.get("text"):
        facts.append(tr["text"])
    if fit["signature"].get("edits"):
        facts.append(f"{fit['signature']['edits']} other weight edits were active in Periscope while it was trained. They are "
                     "not in this adapter, so answers can differ from what you saw there.")
    return {"strand": sid, "why": why,
            **write_bundle(folder, E.gf, store.load_delta(sid, key), float(fit["alpha"]), k, name, peft, facts,
                           {"strand": sid, "fingerprint": str(fit["signature"].get("fingerprint") or ""),
                            "format": FORMAT}, base)}


def import_adapter(E, path, name: str | None = None) -> dict:
    """A LoRA made elsewhere (llama.cpp GGUF or PEFT folder: a rented GPU, Unsloth) as a strand of the open model, so it
    can be tried, scored and merged like one trained here. Returns the strand's summary."""
    import uuid
    from .. import strand_jobs as SJ
    from .. import strands as st
    m = E.require()
    got = read(path, E.gf)
    known = set(st.attachable(m))
    missing = [n for n in got["deltas"] if n not in known]
    if missing:                                     # llama.cpp would apply it: leaving it out would show another model
        raise AdapterError(f"Periscope can't apply a change to {missing[0]}" + (
            f" (nor to {len(missing) - 1} other of the {len(got['deltas'])} matrices in this adapter)" if missing[1:] else "") +
            ": an adapter that also changes the vocabulary, the experts or what picks them works in llama.cpp, but can't be tried here.")
    # one rank for the whole strand: pad with zeros what has less
    r = max(A.shape[0] for A, _ in got["deltas"].values())
    deltas = {}
    for n, (A, B) in got["deltas"].items():
        more = r - A.shape[0]
        deltas[n] = (np.pad(A, ((0, more), (0, 0))), np.pad(B, ((0, 0), (0, more))) * (r / A.shape[0]))
    sig = st.model_signature(m, E.gf, E.model_name, edits=(E.project or {}).get("edits"))
    sig["shapes"].update({n: list(m.W[n].shape) for n in deltas})
    key, store = st.sig_key(sig), SJ._stores(E)[0]
    s = {"id": uuid.uuid4().hex[:10], "name": name or got["name"], "created": time.time(), "evidence": {}, "config": {},
         "sources": {"adapter": str(path)}, "analysis": {}, "note": f"Imported from {Path(path).name}.",
         "fits": {key: {"signature": sig, "targets": list(deltas), "rank": r, "alpha": got["alpha"], "curve": [],
                        "created": time.time(), "how": "imported"}}}
    lws = {n: st.LoRAWeight(_Shape(m.W[n].shape), r, got["alpha"], "cpu", *(_torch(x) for x in ab))
           for n, ab in deltas.items()}
    store.write_examples(s["id"], [])
    store.save_delta(s["id"], key, lws)
    store.save(s)
    return store.summary(s)


class _Shape:
    def __init__(self, shape):
        self.shape = tuple(shape)


def _torch(a):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a))
