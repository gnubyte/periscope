"""Merging a LoRA adapter shard by shard, and the EXL3 / Spark helpers around it.

Two groups:

- Plain tests (numpy only; torch is used where present for independent bf16/FP8 references): tiny hand-built
  checkpoints in 2 shards with an index; merged values against W + scale * B @ A, resume (including after a
  key_map / adapter_config change), leftover files in the output folder, refusals (base-rewriting inits such as
  PiSSA, KaSA, Arrow, DoRA), dry runs and their CLI exit codes, rsLoRA, patterns, block FP8 (partial edge blocks
  against a torch repeat-and-crop reference; modules_to_save over FP8), key remapping; exl3_command and the
  recipe's matching command; recipe_from_reference; check_exl3_dir; spark_plan (every command shlex-splits).
- PEFT parity (skipped unless transformers, peft and safetensors import): tiny Llama, GLM-5.3-Flash
  (Glm5NextForConditionalGeneration) and Qwen4 (Qwen4ExpForCausalLM) models built from transformers' configs; the
  merged checkpoint's logits against PEFT's merge_and_unload(); a PiSSA adapter (refused raw, matching once PEFT
  converts it) and VeLoRA / MonteCLoRA adapters.

    cd engine && .venv/bin/python -m unittest tests/lora_merge_test.py -v
    cd engine && /path/to/lora-venv/bin/python -m unittest tests/lora_merge_test.py -v   # with the PEFT parity tests
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import shlex
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

# Everything is built locally: never reach the Hub (set before anything imports huggingface_hub).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from periscope.packs import lora_merge as lm  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _has(*mods) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


HAVE_HF = torch is not None and _has("transformers", "peft", "safetensors")
HF_REASON = "needs transformers + peft + safetensors (the lora-venv), not installed here"
GLM_REPOS = [Path(p) for p in (os.environ.get("PERISCOPE_GLM_REPO", ""),
                                "/home/user/gnubyte/glm-5.3-flash-1210-dgx-spark",
                                "/home/user/glm-5.3-flash-1210-dgx-spark") if p]
GLM_REPO = next((p for p in GLM_REPOS if (p / "scripts" / "config.sh").exists()), None)

HID, INTER, VOCAB = 32, 48, 64


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quiet():
    return lambda line: None


def bf16_bytes(a: np.ndarray) -> bytes:
    if torch is not None:
        return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(torch.bfloat16).view(torch.int16).numpy().tobytes()
    return lm.encode(a, "BF16")


def bf16_round(a: np.ndarray) -> np.ndarray:
    return lm.decode(bf16_bytes(a), "BF16").reshape(a.shape)


def read_tensor(d: Path, name: str) -> tuple[np.ndarray, str]:
    idx = d / lm.INDEX_NAME
    shard = json.loads(idx.read_text())["weight_map"][name] if idx.exists() else "model.safetensors"
    hdr, _m, start, _r = lm.read_safetensors_header(d / shard)
    info = hdr[name]
    with open(d / shard, "rb") as f:
        f.seek(start + info["data_offsets"][0])
        raw = f.read(info["data_offsets"][1] - info["data_offsets"][0])
    return lm.decode(raw, info["dtype"]).reshape(info["shape"]), info["dtype"]


def raw_tensor(d: Path, name: str) -> bytes:
    idx = d / lm.INDEX_NAME
    shard = json.loads(idx.read_text())["weight_map"][name] if idx.exists() else "model.safetensors"
    hdr, _m, start, _r = lm.read_safetensors_header(d / shard)
    b0, b1 = hdr[name]["data_offsets"]
    with open(d / shard, "rb") as f:
        f.seek(start + b0)
        return f.read(b1 - b0)


def make_base(d: Path, dtype: str = "F32", prefix: str = "model", seed: int = 0, extra: dict | None = None,
              bias: bool = False, config: dict | None = None) -> dict[str, np.ndarray]:
    """A tiny llama-like checkpoint (hidden 32, 2 layers) in two shards with an index. Returns the stored values."""
    rs = np.random.RandomState(seed)
    d.mkdir(parents=True, exist_ok=True)
    t = {f"{prefix}.embed_tokens.weight": rs.randn(VOCAB, HID)}
    for layer in range(2):
        p = f"{prefix}.layers.{layer}"
        t[f"{p}.input_layernorm.weight"] = 1 + 0.1 * rs.randn(HID)
        for m in ("q_proj", "k_proj", "v_proj", "o_proj"):
            t[f"{p}.self_attn.{m}.weight"] = 0.2 * rs.randn(HID, HID)
        if bias:
            t[f"{p}.self_attn.q_proj.bias"] = 0.1 * rs.randn(HID)
        t[f"{p}.mlp.gate_proj.weight"] = 0.2 * rs.randn(INTER, HID)
        t[f"{p}.mlp.up_proj.weight"] = 0.2 * rs.randn(INTER, HID)
        t[f"{p}.mlp.down_proj.weight"] = 0.2 * rs.randn(HID, INTER)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + 0.1 * rs.randn(HID)
    t[f"{prefix}.norm.weight"] = np.ones(HID)
    t["lm_head.weight"] = 0.2 * rs.randn(VOCAB, HID)
    for k, v in (extra or {}).items():
        t[k] = v
    stored, packed = {}, {}
    for k, v in t.items():
        v = np.asarray(v, np.float32)
        if isinstance(v, np.ndarray) and dtype == "BF16":
            packed[k] = ("BF16", list(v.shape), bf16_bytes(v))
            stored[k] = bf16_round(v)
        elif dtype == "F16":
            packed[k] = v.astype(np.float16)
            stored[k] = v.astype(np.float16).astype(np.float32)
        else:
            packed[k] = v
            stored[k] = v
    first = {k: v for k, v in packed.items() if ".layers.1." not in k and k not in ("lm_head.weight",
                                                                                     f"{prefix}.norm.weight")}
    second = {k: v for k, v in packed.items() if k not in first}
    names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    lm.save_safetensors(d / names[0], first, {"format": "pt"})
    lm.save_safetensors(d / names[1], second, {"format": "pt"})
    wm = {k: names[0] for k in first} | {k: names[1] for k in second}
    total = sum((d / n).stat().st_size for n in names)
    (d / lm.INDEX_NAME).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=2))
    (d / "config.json").write_text(json.dumps(config or {"model_type": "tiny", "hidden_size": HID}))
    (d / "tokenizer.json").write_text("{}")
    (d / "generation_config.json").write_text("{}")
    (d / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    (d / "original").mkdir(exist_ok=True)
    (d / "original" / "consolidated.pth").write_bytes(b"x")
    return stored


def make_adapter(d: Path, modules: list[str], r: int = 4, alpha: float = 8, seed: int = 1, b_scale: float = 0.05,
                 shapes: dict | None = None, cfg: dict | None = None, extra: dict | None = None,
                 prefix: str = "base_model.model.") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A PEFT-style adapter folder; B is random and non-zero. Returns {module: (A, B)}."""
    rs = np.random.RandomState(seed)
    d.mkdir(parents=True, exist_ok=True)
    tensors, ab = {}, {}
    for m in modules:
        out_f, in_f = (shapes or {}).get(m, (HID, HID))
        rr = (cfg or {}).get("_ranks", {}).get(m, r)
        A = (0.1 * rs.randn(rr, in_f)).astype(np.float32)
        B = (b_scale * rs.randn(out_f, rr)).astype(np.float32)
        tensors[f"{prefix}{m}.lora_A.weight"] = A
        tensors[f"{prefix}{m}.lora_B.weight"] = B
        ab[m] = (A, B)
    for k, v in (extra or {}).items():
        tensors[k] = v
    lm.save_safetensors(d / "adapter_model.safetensors", tensors, {"format": "pt"})
    c = {"peft_type": "LORA", "r": r, "lora_alpha": alpha, "use_rslora": False, "fan_in_fan_out": False,
         "target_modules": sorted({m.rsplit(".", 1)[-1] for m in modules}), "modules_to_save": None,
         "rank_pattern": {}, "alpha_pattern": {}, "lora_bias": False, "use_dora": False}
    c.update({k: v for k, v in (cfg or {}).items() if not k.startswith("_")})
    (d / "adapter_config.json").write_text(json.dumps(c, indent=2))
    return ab


QV = [f"model.layers.{i}.self_attn.{m}" for i in (0, 1) for m in ("q_proj", "v_proj")]
FP8_SHARD = "model-00003-of-00003.safetensors"


def add_fp8(base: Path, key: str, w: np.ndarray, blk: int, seed: int = 0) -> np.ndarray:
    """Add `key` to the base checkpoint as block-FP8 e4m3 with blk x blk scale blocks (in a shard of its own), the
    way Z.AI / DeepSeek store weights. Returns what a loader dequantizes it to: torch's e4m3 decode times the scale
    grid expanded by whole blocks and cropped (the rule of transformers' finegrained_fp8 and exllamav3 linear.py),
    so the reference never touches lora_merge's own FP8 code."""
    rows, cols = w.shape
    rs = np.random.RandomState(seed)
    scale = (np.abs(rs.randn(-(-rows // blk), -(-cols // blk))) * 0.01 + 0.002).astype(np.float32)
    full = np.repeat(np.repeat(scale, blk, 0), blk, 1)[:rows, :cols]
    q = torch.from_numpy(np.ascontiguousarray(w / full, np.float32)).to(torch.float8_e4m3fn)
    path = base / FP8_SHARD
    tensors = {}
    if path.exists():
        hdr, meta, start, _ = lm.read_safetensors_header(path)
        with open(path, "rb") as f:
            for name, info in hdr.items():
                f.seek(start + info["data_offsets"][0])
                tensors[name] = (info["dtype"], info["shape"], f.read(info["data_offsets"][1] - info["data_offsets"][0]))
    sk = key[: -len("weight")] + "weight_scale_inv"
    tensors[key] = ("F8_E4M3", [rows, cols], q.view(torch.uint8).numpy().tobytes())
    tensors[sk] = scale
    lm.save_safetensors(path, tensors, {"format": "pt"})
    idx = json.loads((base / lm.INDEX_NAME).read_text())
    idx["weight_map"][key] = idx["weight_map"][sk] = FP8_SHARD
    (base / lm.INDEX_NAME).write_text(json.dumps(idx))
    return q.float().numpy() * full


def fp8_config(blk: int) -> dict:
    return {"model_type": "tiny", "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                                                          "weight_block_size": [blk, blk]}}


def to_single_file(src: Path, dst: Path) -> None:
    """The same checkpoint as one model.safetensors with no index (another shard layout)."""
    dst.mkdir(parents=True)
    idx = json.loads((src / lm.INDEX_NAME).read_text())
    tensors = {}
    for shard in sorted(set(idx["weight_map"].values())):
        hdr, _m, start, _ = lm.read_safetensors_header(src / shard)
        with open(src / shard, "rb") as f:
            for name, info in hdr.items():
                f.seek(start + info["data_offsets"][0])
                tensors[name] = (info["dtype"], info["shape"], f.read(info["data_offsets"][1] - info["data_offsets"][0]))
    lm.save_safetensors(dst / "model.safetensors", tensors, {"format": "pt"})
    for name in ("config.json", "tokenizer.json"):
        (dst / name).write_text((src / name).read_text())


class MergeMathTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_fp32_merge_matches_formula_and_copies_the_rest(self):
        base = self.tmp / "base"
        stored = make_base(base)
        ab = make_adapter(self.tmp / "ad", QV, r=4, alpha=8)
        out = self.tmp / "out"
        rep = lm.merge(base, self.tmp / "ad", out, dtype="fp32", report=quiet())
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["scale"], 2.0)
        for m, (A, B) in ab.items():
            got, dt = read_tensor(out, m + ".weight")
            self.assertEqual(dt, "F32")
            want = stored[m + ".weight"] + (B @ A) * 2.0
            self.assertLess(float(np.abs(got - want).max()), 1e-6, m)
        for name in stored:
            if not any(name == m + ".weight" for m in QV):
                self.assertEqual(raw_tensor(out, name), raw_tensor(base, name), name)
        idx = json.loads((out / lm.INDEX_NAME).read_text())
        self.assertEqual(set(idx["weight_map"]), set(stored))
        self.assertEqual(idx["metadata"]["total_size"], rep["plan"]["out_bytes"] - sum(
            len(lm.read_safetensors_header(out / s["name"])[3]) + 8 for s in rep["plan"]["shards"]))
        self.assertEqual(sorted(rep["copied_files"]), ["config.json", "generation_config.json", "tokenizer.json"])
        skipped = {s["file"] for s in rep["skipped_files"]}
        self.assertIn(".gitattributes", skipped)
        self.assertIn("original/", skipped)
        self.assertEqual(len(rep["merged"]), 4)
        for s in rep["merged"]:
            self.assertGreater(s["delta_rel"], 0)
            self.assertAlmostEqual(s["retained"], 1.0, places=4)
        on_disk = json.loads((out / lm.REPORT_NAME).read_text())
        self.assertEqual(on_disk["format"], lm.FORMAT)
        self.assertEqual(rep["plan"]["out_bytes"], sum((out / s["name"]).stat().st_size for s in rep["plan"]["shards"]))
        self.assertFalse(list(out.glob("*.partial")))

    def test_shards_are_well_formed_and_aligned(self):
        base = self.tmp / "base"
        make_base(base)
        make_adapter(self.tmp / "ad", QV)
        out = self.tmp / "out"
        lm.merge(base, self.tmp / "ad", out, dtype="bf16", report=quiet())   # F32 base, BF16 merged: mixed sizes
        for shard in sorted(out.glob("*.safetensors")):
            hdr, meta, start, _raw = lm.read_safetensors_header(shard)
            self.assertEqual(meta, {"format": "pt"})
            self.assertEqual(start % 8, 0)
            spans = sorted(tuple(v["data_offsets"]) for v in hdr.values())
            self.assertEqual(spans[0][0], 0)
            for (a0, a1), (b0, _b1) in zip(spans, spans[1:]):
                self.assertEqual(a1, b0)
            self.assertEqual(start + spans[-1][1], shard.stat().st_size)
            for v in hdr.values():
                self.assertEqual((start + v["data_offsets"][0]) % lm._ITEMSIZE[v["dtype"]], 0)

    def test_row_blocks_do_not_change_the_result(self):
        base = self.tmp / "base"
        make_base(base)
        make_adapter(self.tmp / "ad", QV)
        lm.merge(base, self.tmp / "ad", self.tmp / "a", dtype="bf16", report=quiet())
        lm.merge(base, self.tmp / "ad", self.tmp / "b", dtype="bf16", report=quiet(), chunk_elems=40)
        for shard in sorted((self.tmp / "a").glob("*.safetensors")):
            self.assertEqual(sha(shard), sha(self.tmp / "b" / shard.name))

    @unittest.skipIf(torch is None, "needs torch for an independent bf16 reference")
    def test_bf16_base_is_bit_exact_against_torch(self):
        base = self.tmp / "base"
        stored = make_base(base, dtype="BF16")
        ab = make_adapter(self.tmp / "ad", QV)
        out = self.tmp / "out"
        rep = lm.merge(base, self.tmp / "ad", out, report=quiet())
        self.assertEqual(rep["warnings"], [])
        for m, (A, B) in ab.items():
            w = torch.from_numpy(stored[m + ".weight"])
            d = (torch.from_numpy(B) @ torch.from_numpy(A)) * 2.0
            want = (w + d).to(torch.bfloat16).view(torch.int16).numpy().tobytes()
            self.assertEqual(raw_tensor(out, m + ".weight"), want, m)

    def test_fp16_base_kept_with_dtype_base(self):
        base = self.tmp / "base"
        make_base(base, dtype="F16")
        make_adapter(self.tmp / "ad", QV)
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="base", report=quiet())
        self.assertEqual({m["out_dtype"] for m in rep["merged"]}, {"F16"})
        rep2 = lm.merge(base, self.tmp / "ad", self.tmp / "out2", dtype="fp16", report=quiet())
        self.assertEqual(rep2["warnings"], [])
        rep3 = lm.merge(base, self.tmp / "ad", self.tmp / "out3", dtype="bf16", report=quiet())
        self.assertFalse(any("F16" in w and "BF16" in w for w in rep3["warnings"]))  # same size: no narrowing note

    def test_narrowing_dtype_is_flagged(self):
        base = self.tmp / "base"
        make_base(base)   # F32
        make_adapter(self.tmp / "ad", QV)
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="bf16", report=quiet())
        self.assertTrue(any("F32" in w and "dtype='base'" in w for w in rep["warnings"]))

    def test_rslora_scale(self):
        base = self.tmp / "base"
        stored = make_base(base)
        ab = make_adapter(self.tmp / "ad", QV, r=4, alpha=8, cfg={"use_rslora": True})
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertAlmostEqual(rep["scale"], 8 / math.sqrt(4))   # 4.0, not alpha / r = 2.0
        A, B = ab[QV[0]]
        got, _ = read_tensor(self.tmp / "out", QV[0] + ".weight")
        self.assertLess(float(np.abs(got - (stored[QV[0] + ".weight"] + (B @ A) * 4.0)).max()), 1e-6)

    def test_rank_and_alpha_patterns(self):
        base = self.tmp / "base"
        stored = make_base(base)
        v1 = "model.layers.1.self_attn.v_proj"
        ab = make_adapter(self.tmp / "ad", QV, r=4, alpha=8,
                          cfg={"rank_pattern": {"layers.1.self_attn.v_proj": 2}, "alpha_pattern": {"q_proj": 16},
                               "_ranks": {v1: 2}})
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertIsNone(rep["scale"])
        want_scale = {QV[0]: 16 / 4, QV[1]: 8 / 4, QV[2]: 16 / 4, v1: 8 / 2}
        self.assertEqual(rep["scales"], want_scale)
        for m, (A, B) in ab.items():
            got, _ = read_tensor(self.tmp / "out", m + ".weight")
            self.assertLess(float(np.abs(got - (stored[m + ".weight"] + (B @ A) * want_scale[m])).max()), 1e-6)

    def test_rank_disagreeing_with_config_is_refused(self):
        base = self.tmp / "base"
        make_base(base)
        make_adapter(self.tmp / "ad", QV, r=4, cfg={"r": 8})
        with self.assertRaisesRegex(lm.MergeError, "rank 4"):
            lm.merge(base, self.tmp / "ad", self.tmp / "out", report=quiet())

    def test_fan_in_fan_out(self):
        base = self.tmp / "base"
        stored = make_base(base)
        m = "model.layers.0.mlp.gate_proj"           # stored (48, 32); with fan_in_fan_out the layer is (in=48, out=32)
        ab = make_adapter(self.tmp / "ad", [m], shapes={m: (HID, INTER)}, cfg={"fan_in_fan_out": True})
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        A, B = ab[m]
        got, _ = read_tensor(self.tmp / "out", m + ".weight")
        self.assertLess(float(np.abs(got - (stored[m + ".weight"] + (B @ A).T * 2.0)).max()), 1e-6)
        self.assertEqual(rep["plan"]["merged"], 1)

    def test_embedding_lora(self):
        base = self.tmp / "base"
        stored = make_base(base)
        rs = np.random.RandomState(3)
        A = (0.1 * rs.randn(4, VOCAB)).astype(np.float32)     # lora_embedding_A: (r, num_embeddings)
        B = (0.1 * rs.randn(HID, 4)).astype(np.float32)       # lora_embedding_B: (embedding_dim, r)
        make_adapter(self.tmp / "ad", [], extra={"base_model.model.model.embed_tokens.lora_embedding_A": A,
                                                 "base_model.model.model.embed_tokens.lora_embedding_B": B})
        lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        got, _ = read_tensor(self.tmp / "out", "model.embed_tokens.weight")
        self.assertLess(float(np.abs(got - (stored["model.embed_tokens.weight"] + (B @ A).T * 2.0)).max()), 1e-6)

    def test_modules_to_save_and_lora_bias(self):
        base = self.tmp / "base"
        stored = make_base(base, bias=True)
        rs = np.random.RandomState(4)
        head = rs.randn(VOCAB, HID).astype(np.float32)
        bias_b = (0.1 * rs.randn(HID)).astype(np.float32)
        q0 = QV[0]
        ab = make_adapter(self.tmp / "ad", [q0], cfg={"modules_to_save": ["lm_head"], "lora_bias": True},
                          extra={"base_model.model.lm_head.weight": head,
                                 f"base_model.model.{q0}.lora_B.bias": bias_b})
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        got, _ = read_tensor(self.tmp / "out", "lm_head.weight")
        np.testing.assert_array_equal(got, head)
        got_b, _ = read_tensor(self.tmp / "out", q0 + ".bias")
        self.assertLess(float(np.abs(got_b - (stored[q0 + ".bias"] + bias_b * 2.0)).max()), 1e-6)
        A, B = ab[q0]
        got_w, _ = read_tensor(self.tmp / "out", q0 + ".weight")
        self.assertLess(float(np.abs(got_w - (stored[q0 + ".weight"] + (B @ A) * 2.0)).max()), 1e-6)
        self.assertEqual([r["key"] for r in rep["replaced"]], ["lm_head.weight"])
        self.assertEqual([b["key"] for b in rep["biases"]], [q0 + ".bias"])

    def test_rounding_away_is_reported(self):
        base = self.tmp / "base"
        make_base(base, dtype="BF16")
        make_adapter(self.tmp / "ad", QV, b_scale=1e-5)       # a delta far below bf16's step
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="bf16", report=quiet())
        self.assertTrue(any("dtype='fp32'" in w for w in rep["warnings"]))
        self.assertGreater(rep["summary"]["delta_rel_median"], 0)
        rep32 = lm.merge(base, self.tmp / "ad", self.tmp / "out32", dtype="fp32", report=quiet())
        self.assertFalse(any("rounded away" in w for w in rep32["warnings"]))
        for s in rep32["merged"]:
            self.assertAlmostEqual(s["retained"], 1.0, places=2)


class MergeSafetyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.base = self.tmp / "base"
        self.stored = make_base(self.base)

    def tearDown(self):
        self._tmp.cleanup()

    def test_unmatched_keys_are_refused_unless_allowed(self):
        mods = QV + ["model.layers.0.self_attn.rotary_proj"]
        make_adapter(self.tmp / "ad", mods)
        out = self.tmp / "out"
        with self.assertRaises(lm.MergeError) as cm:
            lm.merge(self.base, self.tmp / "ad", out, report=quiet())
        self.assertIn("match no base tensor", str(cm.exception))
        self.assertEqual([u["adapter_key"] for u in cm.exception.report["unmatched"]],
                         ["model.layers.0.self_attn.rotary_proj.lora_A/lora_B"])
        self.assertFalse(out.exists())
        rep = lm.merge(self.base, self.tmp / "ad", out, report=quiet(), allow_unmatched=True)
        self.assertEqual(len(rep["unmatched"]), 1)
        self.assertEqual(len(rep["merged"]), 4)
        self.assertTrue(any("allow_unmatched" in w for w in rep["warnings"]))

    def test_dry_run_reports_problems_without_raising(self):
        make_adapter(self.tmp / "ad", QV + ["model.layers.0.self_attn.rotary_proj"])
        rep = lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet(), dry_run=True)
        self.assertFalse(rep["ok"])
        self.assertTrue(rep["errors"])
        self.assertFalse((self.tmp / "out").exists())

    def test_shape_mismatch_is_refused(self):
        m = "model.layers.0.self_attn.q_proj"
        make_adapter(self.tmp / "ad", [m], shapes={m: (INTER, HID)})
        with self.assertRaisesRegex(lm.MergeError, "delta"):
            lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet())

    def test_dora_and_other_variants_are_refused(self):
        make_adapter(self.tmp / "ad", QV, cfg={"use_dora": True})
        with self.assertRaisesRegex(lm.MergeError, "DoRA"):
            lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet())
        make_adapter(self.tmp / "ad2", QV, extra={f"base_model.model.{QV[0]}.lora_magnitude_vector":
                                                  np.ones(HID, np.float32)})
        with self.assertRaisesRegex(lm.MergeError, "DoRA"):
            lm.merge(self.base, self.tmp / "ad2", self.tmp / "out", report=quiet())
        make_adapter(self.tmp / "ad3", QV, cfg={"alora_invocation_tokens": [1, 2]})
        with self.assertRaisesRegex(lm.MergeError, "activated LoRA"):
            lm.merge(self.base, self.tmp / "ad3", self.tmp / "out", report=quiet())

    def test_routed_expert_lora_is_refused_with_a_reason(self):
        rs = np.random.RandomState(5)
        make_adapter(self.tmp / "ad", QV, extra={
            "base_model.model.model.layers.1.mlp.experts.lora_A.weight": rs.randn(4, 4, HID).astype(np.float32),
            "base_model.model.model.layers.1.mlp.experts.lora_B.weight": rs.randn(4, INTER, 4).astype(np.float32)})
        with self.assertRaises(lm.MergeError) as cm:
            lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet())
        reasons = " ".join(u["reason"] for u in cm.exception.report["unmatched"])
        self.assertIn("routed experts", reasons)

    def test_inits_that_rewrite_the_base_are_refused(self):
        """PiSSA, OLoRA, CorDA, Astra, LoRA-GA and LoftQ overwrite base_layer.weight at init, so their A/B are not a
        delta on the checkpoint being merged into (PEFT tuners/lora/layer.py)."""
        for i, init in enumerate(("pissa", "pissa_niter_4", "olora", "corda", "astra", "lora_ga", "PiSSA")):
            make_adapter(self.tmp / f"ad{i}", QV, cfg={"init_lora_weights": init})
            with self.assertRaises(lm.MergeError, msg=init) as cm:
                lm.merge(self.base, self.tmp / f"ad{i}", self.tmp / "out", report=quiet(), dry_run=True)
            self.assertIn("init_lora_weights", str(cm.exception))
            self.assertIn("path_initial_model_for_weight_conversion", str(cm.exception))
        make_adapter(self.tmp / "lq", QV, cfg={"init_lora_weights": "loftq"})
        with self.assertRaisesRegex(lm.MergeError, "LoftQ residual base"):
            lm.merge(self.base, self.tmp / "lq", self.tmp / "out", report=quiet())
        make_adapter(self.tmp / "unk", QV, cfg={"init_lora_weights": "spectral_magic"})
        with self.assertRaisesRegex(lm.MergeError, "not an initialisation Periscope knows"):
            lm.merge(self.base, self.tmp / "unk", self.tmp / "out", report=quiet())
        self.assertFalse((self.tmp / "out").exists())

    def test_inits_that_leave_the_base_alone_merge(self):
        for i, init in enumerate((True, False, None, "gaussian", "eva", "orthogonal", "nora", "mica")):
            make_adapter(self.tmp / f"ad{i}", QV, cfg={"init_lora_weights": init})
            rep = lm.merge(self.base, self.tmp / f"ad{i}", self.tmp / f"out{i}", report=quiet(), dry_run=True)
            self.assertTrue(rep["ok"], init)

    def test_kasa_and_arrow_are_refused(self):
        make_adapter(self.tmp / "k", QV, cfg={"kasa_config": {"beta": 0.0001}})
        with self.assertRaisesRegex(lm.MergeError, "KaSA"):
            lm.merge(self.base, self.tmp / "k", self.tmp / "out", report=quiet())
        make_adapter(self.tmp / "k2", QV, extra={f"base_model.model.{QV[0]}.lora_diag.default":
                                                 np.ones(4, np.float32)})
        with self.assertRaisesRegex(lm.MergeError, "KaSA"):
            lm.merge(self.base, self.tmp / "k2", self.tmp / "out", report=quiet(), allow_unmatched=True)
        make_adapter(self.tmp / "a", QV, cfg={"arrow_config": {"top_k": 2}})
        with self.assertRaisesRegex(lm.MergeError, "Arrow"):
            lm.merge(self.base, self.tmp / "a", self.tmp / "out", report=quiet())

    def test_velora_and_monteclora_training_state_is_listed_not_merged(self):
        """PEFT merges VeLoRA and MonteCLoRA as plain LoRA; their extra tensors are training-only (variants.py)."""
        q0 = QV[0]
        extra = {f"base_model.model.{q0}.lora_velora_embed": np.ones((4, 4), np.float32),
                 f"base_model.model.{q0}.lora_monteclora_sampler.std_prior": np.ones(3, np.float32)}
        make_adapter(self.tmp / "v", QV, cfg={"velora_config": {"rank": 4}, "monteclora_config": {"n": 2}},
                     extra=extra)
        rep = lm.merge(self.base, self.tmp / "v", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertEqual(rep["unmatched"], [])
        self.assertEqual(sorted(i["adapter_key"] for i in rep["ignored"]), sorted(extra))
        self.assertEqual(len(rep["merged"]), 4)
        # the same tensors without the variant in the config are not explained away: they are unmatched
        make_adapter(self.tmp / "nv", QV, extra=extra)
        with self.assertRaisesRegex(lm.MergeError, "match no base tensor"):
            lm.merge(self.base, self.tmp / "nv", self.tmp / "out2", report=quiet())

    def test_output_inside_base_is_refused(self):
        make_adapter(self.tmp / "ad", QV)
        with self.assertRaisesRegex(lm.MergeError, "overlaps"):
            lm.merge(self.base, self.tmp / "ad", self.base / "merged", report=quiet())

    def test_pickled_adapter_is_refused(self):
        (self.tmp / "ad").mkdir()
        (self.tmp / "ad" / "adapter_model.bin").write_bytes(b"\x80\x04")
        (self.tmp / "ad" / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))
        with self.assertRaisesRegex(lm.MergeError, "pickle"):
            lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet())

    def test_not_enough_disk_is_refused(self):
        make_adapter(self.tmp / "ad", QV)
        real = lm.shutil.disk_usage
        lm.shutil.disk_usage = lambda p: real(p)._replace(free=1000)
        try:
            with self.assertRaisesRegex(lm.MergeError, "not enough disk"):
                lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet())
            rep = lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=quiet(), check_disk=False)
            self.assertTrue(rep["ok"])
        finally:
            lm.shutil.disk_usage = real

    def test_dry_run_prints_the_plan_and_writes_nothing(self):
        make_adapter(self.tmp / "ad", QV)
        out = self.tmp / "out"
        lines = []
        rep = lm.merge(self.base, self.tmp / "ad", out, report=lines.append, dry_run=True)
        self.assertFalse(out.exists())
        text = "\n".join(lines)
        for word in ("plan:", "disk:", "memory:", "dry run: nothing written", "4 merged"):
            self.assertIn(word, text)
        self.assertTrue(rep["dry_run"])
        real = lm.merge(self.base, self.tmp / "ad", out, report=quiet())
        self.assertEqual(rep["plan"]["out_bytes"], real["plan"]["out_bytes"])
        on_disk = sum((out / s["name"]).stat().st_size for s in rep["plan"]["shards"])
        self.assertEqual(rep["plan"]["out_bytes"], on_disk)          # the up-front estimate is exact
        self.assertLess(rep["plan"]["peak_memory_bytes"], 256 << 20)

    def test_report_path_gets_the_json(self):
        make_adapter(self.tmp / "ad", QV)
        lines, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(lines), contextlib.redirect_stdout(out):
            rep = lm.merge(self.base, self.tmp / "ad", self.tmp / "out", report=self.tmp / "r" / "merge.json",
                           dry_run=True)
        self.assertIn("disk:", lines.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(json.loads((self.tmp / "r" / "merge.json").read_text())["plan"], rep["plan"])

    def test_progress_goes_to_stderr_by_default(self):
        """E2E bug: with report=None the plan and progress lines went to stdout, into the JSON a script printed
        there. The library prints them to stderr; the module's own `merge` command keeps them on stdout."""
        make_adapter(self.tmp / "ad", QV)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rep = lm.merge(self.base, self.tmp / "ad", self.tmp / "out", dtype="fp32")
            print(json.dumps({"ok": rep["ok"]}))
        self.assertEqual(json.loads(out.getvalue()), {"ok": True}, "stdout holds only what the caller printed")
        self.assertIn("disk:", err.getvalue())
        self.assertIn("done", err.getvalue().lower())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = lm.main(["merge", "--base-hf", str(self.base), "--adapter", str(self.tmp / "ad"), "--out",
                          str(self.tmp / "out2"), "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("dry run: nothing written", out.getvalue())
        self.assertNotIn("disk:", err.getvalue())


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.base = self.tmp / "base"
        make_base(self.base)
        make_adapter(self.tmp / "ad", QV)
        self.ref = self.tmp / "ref"
        lm.merge(self.base, self.tmp / "ad", self.ref, report=quiet())
        self.shards = sorted(p.name for p in self.ref.glob("*.safetensors"))

    def tearDown(self):
        self._tmp.cleanup()

    def assertSameAsRef(self, out):
        for s in self.shards:
            self.assertEqual(sha(out / s), sha(self.ref / s), s)

    def test_second_run_skips_everything(self):
        rep = lm.merge(self.base, self.tmp / "ad", self.ref, report=quiet())
        self.assertEqual(rep["shards_written"], [])
        self.assertEqual(rep["shards_skipped"], self.shards)
        self.assertEqual(len(rep["merged"]), 4)       # stats come back from the state file
        self.assertIsNotNone(rep["merged"][0].get("delta_rel"))

    def test_a_changed_shard_is_written_again(self):
        f = self.ref / self.shards[1]
        good = sha(f)
        b = bytearray(f.read_bytes())
        b[-1] ^= 0xFF
        f.write_bytes(bytes(b))
        rep = lm.merge(self.base, self.tmp / "ad", self.ref, report=quiet())
        self.assertEqual(rep["shards_written"], [self.shards[1]])
        self.assertEqual(rep["shards_skipped"], [self.shards[0]])
        self.assertEqual(sha(f), good)

    def test_interrupted_run_picks_up_where_it_stopped(self):
        out = self.tmp / "out"
        real = lm._write_shard
        calls = []

        def crash_on_second(sp, *a, **k):
            calls.append(sp["name"])
            if len(calls) == 2:
                (out / (sp["name"] + ".partial")).write_bytes(b"half a shard")
                raise KeyboardInterrupt("simulated power cut")
            return real(sp, *a, **k)

        lm._write_shard = crash_on_second
        try:
            with self.assertRaises(KeyboardInterrupt):
                lm.merge(self.base, self.tmp / "ad", out, report=quiet())
        finally:
            lm._write_shard = real
        self.assertFalse((out / lm.REPORT_NAME).exists())
        rep = lm.merge(self.base, self.tmp / "ad", out, report=quiet())
        self.assertEqual(rep["shards_skipped"], [self.shards[0]])
        self.assertEqual(rep["shards_written"], [self.shards[1]])
        self.assertFalse(list(out.glob("*.partial")))
        self.assertSameAsRef(out)

    def test_copy_only_shards_survive_a_new_adapter(self):
        layer0 = [m for m in QV if ".layers.0." in m]             # shard 2 holds layer 1 only: copied, not merged
        out = self.tmp / "out0"
        make_adapter(self.tmp / "a0", layer0, seed=3)
        lm.merge(self.base, self.tmp / "a0", out, report=quiet())
        make_adapter(self.tmp / "a1", layer0, seed=4)
        rep = lm.merge(self.base, self.tmp / "a1", out, report=quiet())
        self.assertEqual(rep["shards_written"], [self.shards[0]])
        self.assertEqual(rep["shards_skipped"], [self.shards[1]])

    def test_another_adapter_rewrites_the_shards(self):
        make_adapter(self.tmp / "ad2", QV, seed=9)
        rep = lm.merge(self.base, self.tmp / "ad2", self.ref, report=quiet())
        self.assertEqual(rep["shards_skipped"], [])
        self.assertEqual(rep["shards_written"], self.shards)

    def test_a_fixed_key_map_rewrites_the_shard(self):
        """Same adapter file, same target tensors, same scale; only which module feeds which tensor changes."""
        make_adapter(self.tmp / "km", ["blk.0.a", "blk.0.b"])
        wrong = [(r"^blk\.0\.a$", "model.layers.0.self_attn.k_proj"), (r"^blk\.0\.b$", "model.layers.0.self_attn.q_proj")]
        right = [(r"^blk\.0\.a$", "model.layers.0.self_attn.q_proj"), (r"^blk\.0\.b$", "model.layers.0.self_attn.k_proj")]
        out, fresh = self.tmp / "out", self.tmp / "fresh"
        lm.merge(self.base, self.tmp / "km", out, dtype="fp32", report=quiet(), key_map=wrong)
        rep = lm.merge(self.base, self.tmp / "km", out, dtype="fp32", report=quiet(), key_map=right)
        self.assertEqual(rep["shards_written"], [self.shards[0]])          # layer 0 lives in the first shard
        self.assertEqual(rep["shards_skipped"], [self.shards[1]])
        lm.merge(self.base, self.tmp / "km", fresh, dtype="fp32", report=quiet(), key_map=right)
        for s in self.shards:
            self.assertEqual(sha(out / s), sha(fresh / s), s)

    def test_a_changed_adapter_config_rewrites_the_shards(self):
        """fan_in_fan_out flipped on square q/v_proj: same tensor file, same shapes, a different delta."""
        out, fresh = self.tmp / "out", self.tmp / "fresh"
        make_adapter(self.tmp / "ff", QV)
        lm.merge(self.base, self.tmp / "ff", out, dtype="fp32", report=quiet())
        cfg_path = self.tmp / "ff" / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["fan_in_fan_out"] = True
        cfg_path.write_text(json.dumps(cfg))
        rep = lm.merge(self.base, self.tmp / "ff", out, dtype="fp32", report=quiet())
        self.assertEqual(rep["shards_written"], self.shards)
        lm.merge(self.base, self.tmp / "ff", fresh, dtype="fp32", report=quiet())
        for s in self.shards:
            self.assertEqual(sha(out / s), sha(fresh / s), s)
        # whitespace-only edits to the config don't matter (it is compared as parsed JSON)
        cfg_path.write_text(json.dumps(cfg, indent=4))
        rep = lm.merge(self.base, self.tmp / "ff", out, dtype="fp32", report=quiet())
        self.assertEqual(rep["shards_skipped"], self.shards)

    def test_a_new_code_version_rewrites_everything(self):
        before = {s: sha(self.ref / s) for s in self.shards}
        real = lm.CODE_VERSION
        lm.CODE_VERSION = real + "-next"
        try:
            rep = lm.merge(self.base, self.tmp / "ad", self.ref, report=quiet())
        finally:
            lm.CODE_VERSION = real
        self.assertEqual(rep["shards_written"], self.shards)
        self.assertEqual({s: sha(self.ref / s) for s in self.shards}, before)     # same math, same bytes


class OutputFolderTest(unittest.TestCase):
    """Leftover .safetensors in the output folder: exllamav3 and prepare.sh load every *.safetensors there."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sharded = self.tmp / "base2"
        self.stored = make_base(self.sharded)
        self.single = self.tmp / "base1"
        to_single_file(self.sharded, self.single)
        self.ab = make_adapter(self.tmp / "ad", QV)
        self.out = self.tmp / "out"

    def tearDown(self):
        self._tmp.cleanup()

    def files(self):
        return sorted(p.name for p in self.out.iterdir() if p.suffix in (".safetensors", ".json", ".partial")
                      and not p.name.startswith("."))

    def check_values(self):
        for m, (A, B) in self.ab.items():
            got, _ = read_tensor(self.out, m + ".weight")
            self.assertLess(float(np.abs(got - (self.stored[m + ".weight"] + (B @ A) * 2.0)).max()), 1e-6)

    def test_an_earlier_merge_with_another_layout_is_cleaned_up(self):
        lm.merge(self.sharded, self.tmp / "ad", self.out, dtype="fp32", report=quiet())
        self.assertIn(lm.INDEX_NAME, self.files())
        lines = []
        dry = lm.merge(self.single, self.tmp / "ad", self.out, dtype="fp32", report=lines.append, dry_run=True)
        self.assertTrue(dry["ok"])
        self.assertEqual(sorted(dry["plan"]["stale_to_delete"]),
                         sorted(["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                                 lm.INDEX_NAME]))
        self.assertTrue(any("will be deleted" in ln for ln in lines))
        self.assertIn("model-00001-of-00002.safetensors", self.files())          # a dry run deletes nothing
        rep = lm.merge(self.single, self.tmp / "ad", self.out, dtype="fp32", report=quiet())
        self.assertNotIn(lm.INDEX_NAME, self.files())
        self.assertEqual([f for f in self.files() if f.endswith(".safetensors")], ["model.safetensors"])
        deleted = {n["file"] for n in rep["notes"] if "deleted" in n.get("reason", "")}
        self.assertEqual(deleted, set(dry["plan"]["stale_to_delete"]))
        self.check_values()
        # and back again: the single file is the leftover now
        rep2 = lm.merge(self.sharded, self.tmp / "ad", self.out, dtype="fp32", report=quiet())
        self.assertNotIn("model.safetensors", self.files())
        self.assertIn("model.safetensors", {n["file"] for n in rep2["notes"]})
        self.check_values()

    def test_files_no_periscope_merge_wrote_stop_the_merge(self):
        lm.merge(self.sharded, self.tmp / "ad", self.out, report=quiet())
        stray = self.out / "model-00003-of-00003.safetensors"
        lm.save_safetensors(stray, {"model.layers.0.self_attn.q_proj.weight": np.zeros((HID, HID), np.float32)})
        rep = lm.merge(self.sharded, self.tmp / "ad", self.out, report=quiet(), dry_run=True)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["plan"]["stale_foreign"], [stray.name])
        self.assertIn(stray.name, " ".join(rep["errors"]))
        with self.assertRaisesRegex(lm.MergeError, "model-00003-of-00003"):
            lm.merge(self.sharded, self.tmp / "ad", self.out, report=quiet())
        self.assertTrue(stray.exists())                                         # never deleted

    def test_a_foreign_index_stops_a_single_file_merge(self):
        self.out.mkdir()
        (self.out / lm.INDEX_NAME).write_text(json.dumps({"weight_map": {"x": "model-00001-of-00009.safetensors"}}))
        with self.assertRaisesRegex(lm.MergeError, lm.INDEX_NAME):
            lm.merge(self.single, self.tmp / "ad", self.out, report=quiet())
        self.assertTrue((self.out / lm.INDEX_NAME).exists())

    def test_a_renamed_or_resized_shard_is_not_taken_for_ours(self):
        lm.merge(self.sharded, self.tmp / "ad", self.out, report=quiet())
        f = self.out / "model-00002-of-00002.safetensors"
        f.write_bytes(f.read_bytes() + b"x")        # recorded name, but not the size Periscope wrote
        with self.assertRaisesRegex(lm.MergeError, "model-00002-of-00002"):
            lm.merge(self.single, self.tmp / "ad", self.out, report=quiet())

    def test_unfinished_partials_are_deleted_and_noted(self):
        self.out.mkdir()
        (self.out / "model-00001-of-00002.safetensors.partial").write_bytes(b"half")
        rep = lm.merge(self.sharded, self.tmp / "ad", self.out, report=quiet())
        self.assertFalse(list(self.out.glob("*.partial")))
        self.assertIn("model-00001-of-00002.safetensors.partial", {n["file"] for n in rep["notes"]})


class RemapTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_text_only_adapter_on_a_multimodal_checkpoint(self):
        """Qwen4: the adapter says model.layers.N..., the checkpoint model.language_model.layers.N..."""
        base = self.tmp / "base"
        stored = make_base(base, prefix="model.language_model")
        ab = make_adapter(self.tmp / "ad", QV)
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertEqual(len(rep["remapped"]), 4)
        for m, (A, B) in ab.items():
            key = m.replace("model.layers", "model.language_model.layers") + ".weight"
            self.assertIn({"adapter_module": m, "base_tensor": key,
                           "rule": "same last name and layer numbers, path contained in the other"}, rep["remapped"])
            got, _ = read_tensor(self.tmp / "out", key)
            self.assertLess(float(np.abs(got - (stored[key] + (B @ A) * 2.0)).max()), 1e-6)

    def test_two_modules_on_one_tensor_are_refused(self):
        base = self.tmp / "base"
        make_base(base, prefix="model.language_model")
        make_adapter(self.tmp / "ad", ["model.layers.0.self_attn.q_proj", "model.language_model.layers.0.self_attn.q_proj"])
        with self.assertRaisesRegex(lm.MergeError, "both map to"):
            lm.merge(base, self.tmp / "ad", self.tmp / "out", report=quiet())

    def test_glm_forget_gate_module_path(self):
        """GLM-5.3-Flash: transformers names self_attn.f_a_proj as self_attn.forget_gate.f_a_proj."""
        base = self.tmp / "base"
        key = "model.language_model.layers.0.self_attn.f_a_proj.weight"
        stored = make_base(base, prefix="model.language_model", extra={key: 0.1 * np.ones((8, HID))})
        m = "model.language_model.layers.0.self_attn.forget_gate.f_a_proj"
        ab = make_adapter(self.tmp / "ad", [m], shapes={m: (8, HID)})
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertEqual(rep["remapped"][0]["base_tensor"], key)
        A, B = ab[m]
        got, _ = read_tensor(self.tmp / "out", key)
        self.assertLess(float(np.abs(got - (stored[key] + (B @ A) * 2.0)).max()), 1e-6)

    def test_ambiguous_match_is_refused(self):
        base = self.tmp / "base"
        make_base(base, extra={"a.layers.0.x.q_proj.weight": np.zeros((HID, HID)),
                               "b.layers.0.y.q_proj.weight": np.zeros((HID, HID))})
        make_adapter(self.tmp / "ad", ["layers.0.q_proj"])
        with self.assertRaises(lm.MergeError) as cm:
            lm.merge(base, self.tmp / "ad", self.tmp / "out", report=quiet())
        self.assertIn("ambiguous", cm.exception.report["unmatched"][0]["reason"])

    def test_key_map(self):
        base = self.tmp / "base"
        stored = make_base(base, prefix="transformer")
        ab = make_adapter(self.tmp / "ad", ["model.blocks.0.attn.q"], shapes={})
        with self.assertRaises(lm.MergeError):
            lm.merge(base, self.tmp / "ad", self.tmp / "out", report=quiet())
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet(),
                       key_map=[(r"^model\.blocks\.(\d+)\.attn\.q$", r"transformer.layers.\1.self_attn.q_proj")])
        self.assertTrue(rep["remapped"][0]["rule"].startswith("key_map"))
        A, B = ab["model.blocks.0.attn.q"]
        key = "transformer.layers.0.self_attn.q_proj.weight"
        got, _ = read_tensor(self.tmp / "out", key)
        self.assertLess(float(np.abs(got - (stored[key] + (B @ A) * 2.0)).max()), 1e-6)


@unittest.skipIf(torch is None, "needs torch to write FP8 test weights")
class Fp8BaseTest(unittest.TestCase):
    def test_block_fp8_weights_are_dequantized_merged_and_written_bf16(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base = tmp / "base"
            rs = np.random.RandomState(7)
            key = "model.layers.0.self_attn.q_proj.weight"
            w = (0.3 * rs.randn(HID, HID)).astype(np.float32)
            scale = (np.abs(rs.randn(2, 2)) * 0.01 + 0.002).astype(np.float32)       # 16 x 16 blocks
            full = np.repeat(np.repeat(scale, 16, 0), 16, 1)
            q = torch.from_numpy(w / full).to(torch.float8_e4m3fn)
            qbytes = q.view(torch.uint8).numpy().tobytes()
            deq = q.float().numpy() * full
            stored = make_base(base, config={"model_type": "tiny", "quantization_config": {
                "quant_method": "fp8", "weight_block_size": [16, 16], "fmt": "e4m3"}})
            idx = json.loads((base / lm.INDEX_NAME).read_text())
            shard = base / idx["weight_map"][key]
            hdr, meta, start, _ = lm.read_safetensors_header(shard)
            tensors = {}
            with open(shard, "rb") as f:
                for name, info in hdr.items():
                    f.seek(start + info["data_offsets"][0])
                    tensors[name] = (info["dtype"], info["shape"],
                                     f.read(info["data_offsets"][1] - info["data_offsets"][0]))
            tensors[key] = ("F8_E4M3", [HID, HID], qbytes)
            tensors[key.replace("weight", "weight_scale_inv")] = scale
            lm.save_safetensors(shard, tensors, meta)
            idx["weight_map"][key.replace("weight", "weight_scale_inv")] = shard.name
            (base / lm.INDEX_NAME).write_text(json.dumps(idx))
            ab = make_adapter(tmp / "ad", ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.q_proj"])
            out = tmp / "out"
            rep = lm.merge(base, tmp / "ad", out, report=quiet())
            A, B = ab["model.layers.0.self_attn.q_proj"]
            got_raw = raw_tensor(out, key)
            want = (torch.from_numpy(deq) + torch.from_numpy((B @ A) * 2.0)).to(torch.bfloat16)
            self.assertEqual(got_raw, want.view(torch.int16).numpy().tobytes())
            self.assertEqual(read_tensor(out, key)[1], "BF16")
            new_idx = json.loads((out / lm.INDEX_NAME).read_text())
            self.assertNotIn(key.replace("weight", "weight_scale_inv"), new_idx["weight_map"])
            self.assertEqual([d["tensor"] for d in rep["dropped"]], [key.replace("weight", "weight_scale_inv")])
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["quantization_config"]["modules_to_not_convert"], ["model.layers.0.self_attn.q_proj"])
            other = "model.layers.1.self_attn.q_proj"
            A1, B1 = ab[other]
            got1, dt1 = read_tensor(out, other + ".weight")
            self.assertEqual(dt1, "BF16")
            np.testing.assert_array_equal(got1, bf16_round(stored[other + ".weight"] + (B1 @ A1) * 2.0))

    def test_partial_edge_blocks_match_repeat_and_crop(self):
        """Rows/cols that aren't a multiple of the block: 36 x 40 with 16 x 16 blocks, and the MLA
        kv_a_proj_with_mqa shape class (512 + 64 = 576 rows) with Z.AI's 128 x 128 blocks."""
        for rows, cols, blk in ((36, 40, 16), (576, 256, 128), (32, 32, 16)):
            for chunk in (lm.CHUNK_ELEMS, cols * 20):          # one row block, and blocks that cut scale blocks
                with self.subTest(rows=rows, cols=cols, blk=blk, chunk=chunk), tempfile.TemporaryDirectory() as td:
                    tmp = Path(td)
                    base = tmp / "base"
                    make_base(base, config=fp8_config(blk))
                    key = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
                    w = (0.3 * np.random.RandomState(rows).randn(rows, cols)).astype(np.float32)
                    deq = add_fp8(base, key, w, blk)
                    m = key[: -len(".weight")]
                    ab = make_adapter(tmp / "ad", [m], shapes={m: (rows, cols)})
                    rep = lm.merge(base, tmp / "ad", tmp / "out", dtype="fp32", report=quiet(), chunk_elems=chunk)
                    A, B = ab[m]
                    got, dt = read_tensor(tmp / "out", key)
                    self.assertEqual(dt, "F32")
                    self.assertLess(float(np.abs(got - (deq + (B @ A) * 2.0)).max()), 1e-6)
                    self.assertEqual([d["tensor"] for d in rep["dropped"]], [m + ".weight_scale_inv"])

    def test_modules_to_save_over_an_fp8_tensor_drops_its_scale(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base = tmp / "base"
            make_base(base, config=fp8_config(16))
            key = "model.layers.0.mlp.router.weight"
            add_fp8(base, key, (0.3 * np.random.RandomState(1).randn(8, HID)).astype(np.float32), 16)
            new = np.random.RandomState(2).randn(8, HID).astype(np.float32)
            make_adapter(tmp / "ad", QV, cfg={"modules_to_save": ["router"]}, extra={"base_model.model." + key: new})
            rep = lm.merge(base, tmp / "ad", tmp / "out", report=quiet())
            got, dt = read_tensor(tmp / "out", key)
            self.assertEqual(dt, "BF16")
            np.testing.assert_array_equal(got, bf16_round(new))
            sk = "model.layers.0.mlp.router.weight_scale_inv"
            self.assertNotIn(sk, json.loads((tmp / "out" / lm.INDEX_NAME).read_text())["weight_map"])
            self.assertIn(sk, [d["tensor"] for d in rep["dropped"]])
            cfg = json.loads((tmp / "out" / "config.json").read_text())
            self.assertIn("model.layers.0.mlp.router", cfg["quantization_config"]["modules_to_not_convert"])

    def test_fp8_lookup_tables_match_torch(self):
        b = torch.arange(256, dtype=torch.uint8)
        for name, lut in (("float8_e4m3fn", lm._E4M3), ("float8_e5m2", lm._E5M2)):
            ref = b.view(getattr(torch, name)).float().numpy()
            np.testing.assert_array_equal(np.isnan(ref), np.isnan(lut))
            np.testing.assert_array_equal(ref[~np.isnan(ref)], lut[~np.isnan(lut)])


class Exl3CommandTest(unittest.TestCase):
    def test_default_shape(self):
        cmd = lm.exl3_command("/m/glm-merged", "/m/glm-exl3")
        self.assertEqual(cmd[:2], ["python", "convert.py"])
        flags = dict(zip(cmd[2::2], cmd[3::2]))
        self.assertEqual(flags, {"-i": "/m/glm-merged", "-o": "/m/glm-exl3", "-w": "/m/glm-exl3-work", "-b": "2.5",
                                 "-hb": "6", "-cb": "mul1"})

    def test_paths_with_spaces_are_quoted_in_the_shell_form(self):
        ex = lm.exl3_explained("/m/my merged", "/m/out dir", work_dir="/scratch/work dir")
        self.assertIn("'/m/my merged'", ex["shell"])
        self.assertIn("'/scratch/work dir'", ex["shell"])
        self.assertEqual(shlex.split(ex["shell"]), ex["command"])
        self.assertEqual(shlex.split(ex["resume_shell"]), ["python", "convert.py", "-w", "/scratch/work dir", "-r"])

    def test_resume_form(self):
        self.assertEqual(lm.exl3_command("/a", "/b", resume=True, exllamav3_dir="/opt/exllamav3"),
                         ["python", "/opt/exllamav3/convert.py", "-w", "/b-work", "-r"])

    def test_values_are_checked_like_convert_py(self):
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", bits=9)
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", codebook="q4")
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", head_bits=2.5, codebook="mcg")
        self.assertIn("2.5", lm.exl3_command("/a", "/b", head_bits=2.5))   # half rates are fine with mul1
        self.assertEqual(lm.exl3_command("/a", "/b", head_bits=16)[-3], "16")
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", vision_bits=2.5)
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", extra=["-b", "4"])
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", extra=["--bits=4"])
        with self.assertRaises(ValueError):
            lm.exl3_command("/a", "/b", bits=None)
        self.assertEqual(lm.exl3_command("/a", "/b", extra=["-mae", "0.01"])[-2:], ["-mae", "0.01"])

    def test_optional_flags(self):
        cmd = lm.exl3_command("/a", "/b", hq=1, mtp_bits=16, vision_bits=6, devices=[0, 1])
        self.assertIn("-hq", cmd)
        self.assertNotIn("1", cmd[cmd.index("-hq") + 1:cmd.index("-hq") + 2])
        self.assertEqual(cmd[cmd.index("-mb") + 1], "16")
        self.assertEqual(cmd[cmd.index("-vb") + 1], "6")
        self.assertEqual(cmd[cmd.index("-d") + 1], "0,1")
        cmd2 = lm.exl3_command("/a", "/b", hq=2)
        self.assertEqual(cmd2[cmd2.index("-hq") + 1], "2")

    def test_head_bits_none_leaves_hb_to_the_recipe(self):
        cmd = lm.exl3_command("/a", "/b", head_bits=None, recipe="/r.yaml")
        self.assertNotIn("-hb", cmd)
        ex = lm.exl3_explained("/a", "/b", head_bits=None, recipe="/r.yaml")
        self.assertTrue(any("-hb not passed" in ln for ln in ex["explanation"]))

    def test_recipe_with_a_target_drops_bits(self):
        with tempfile.TemporaryDirectory() as td:
            r1 = Path(td) / "r1.yaml"
            r1.write_text('target_bpw: 2.5\ntensors:\n  "*": 2.5\n')
            cmd = lm.exl3_command("/a", "/b", recipe=r1)
            self.assertNotIn("-b", cmd)
            self.assertEqual(cmd[cmd.index("-rcp") + 1], str(r1))
            r2 = Path(td) / "r2.yaml"
            r2.write_text('tensors:\n  "*": 2.5\n')
            self.assertIn("-b", lm.exl3_command("/a", "/b", recipe=r2))

    def test_explained_names_its_sources(self):
        ex = lm.exl3_explained("/a", "/b", hq=1, recipe="/r.yaml")
        text = "\n".join(ex["explanation"])
        self.assertIn(lm.EXLLAMAV3_DOC_URL, text)
        self.assertIn(lm.EXLLAMAV3_COMMIT[:12], text)
        self.assertIn("-hq", text)
        self.assertIn("-rcp", text)
        self.assertEqual(ex["source"]["commit"], lm.EXLLAMAV3_COMMIT)
        self.assertTrue(any("aarch64" in c for c in ex["check_on_spark"]))
        self.assertTrue(ex["verified"])


def _storage(bits, mul1=True):
    d = {"quant_format": "exl3", "bits_per_weight": bits, "stored_tensors": {}}
    d["mul1_multiplier" if mul1 else "mcg_multiplier"] = 12345
    return d


class RecipeTest(unittest.TestCase):
    def reference(self, d: Path) -> dict:
        """A GLM-shaped EXL3 checkpoint description: 2 layers + an MTP layer, 4 experts, vision, lm_head."""
        p = "model.language_model.layers"
        ts = {}
        for layer in (0, 1, 2):                       # layer 2 is the MTP head (num_hidden_layers = 2)
            for m in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
                ts[f"{p}.{layer}.self_attn.{m}"] = _storage(6 if m == "o_proj" else 5)
            for e in range(4):
                for m in ("gate_proj", "up_proj", "down_proj"):
                    ts[f"{p}.{layer}.mlp.experts.{e}.{m}"] = _storage(2.5)
            for m in ("gate_proj", "up_proj", "down_proj"):
                ts[f"{p}.{layer}.mlp.shared_experts.{m}"] = _storage(6)
            ts[f"{p}.{layer}.input_layernorm"] = {"stored_tensors": {}}
        ts[f"{p}.1.mlp.experts.3.down_proj"] = _storage(3)       # one odd tensor
        ts["model.visual.blocks.0.attn.qkv"] = _storage(6)
        ts["lm_head"] = _storage(6)
        for k in list(ts):
            if ".layers.2." in k and "experts.0" in k:
                ts[k] = _storage(4)                                   # the MTP layer at its own width
        d.mkdir(parents=True, exist_ok=True)
        (d / "quantization_config.json").write_text(json.dumps({"quant_method": "exl3", "tensor_storage": ts}))
        (d / "config.json").write_text(json.dumps({"model_type": "glm5_next", "text_config": {"num_hidden_layers": 2},
                                                   "quantization_config": {"quant_method": "exl3", "avg_bits": 2.6,
                                                                           "codebook": "mul1"}}))
        return ts

    def test_recipe_reproduces_the_reference_layout(self):
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref"
            ts = self.reference(ref)
            res = lm.recipe_from_reference(ref, Path(td) / "recipe.yaml")
            self.assertTrue(res["verified"])
            self.assertEqual(res["source"], "quantization_config.json")
            self.assertEqual(res["codebook"], "mul1")
            self.assertEqual(res["head_bits"], 6)
            self.assertEqual(res["vision_bits"], 6)
            self.assertEqual(res["mtp_bits"], 2.5)                # most common width in the MTP layer
            self.assertEqual(res["mixed"]["mtp"], [2.5, 4, 5, 6])
            self.assertTrue(any("-mb" in n for n in res["notes"]))
            self.assertEqual(res["target_bpw"], 2.6)
            budget = {k: v["bits_per_weight"] for k, v in ts.items() if "bits_per_weight" in v
                      and ".layers.2." not in k and "visual" not in k and k != "lm_head"}
            self.assertEqual(res["budgeted"], len(budget))
            # 5 attention + 3 expert + 3 shared-expert wildcard defaults, and one exact override for the odd tensor
            self.assertEqual(len(res["tensors"]), 12)
            look = lm._recipe_lookup(res["tensors"])
            for k, v in budget.items():
                self.assertEqual(look(k), v, k)
            self.assertIn(('model.language_model.layers.1.mlp.experts.3.down_proj', 3), res["tensors"])
            text = (Path(td) / "recipe.yaml").read_text()
            self.assertIn("target_bpw: 2.6", text)
            if importlib.util.find_spec("yaml"):
                import yaml
                y = yaml.safe_load(text)
                self.assertEqual(list(y["tensors"].items()), [(k, v) for k, v in res["tensors"]])
                self.assertEqual(y["head_bits"], 6)
            cmd = lm.exl3_command("/merged", "/out", recipe=res["path"], head_bits=res["head_bits"],
                                  mtp_bits=res["mtp_bits"], vision_bits=res["vision_bits"])
            self.assertNotIn("-b", cmd)

    def test_layout_from_trellis_headers(self):
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td)
            p = "model.language_model.layers.0"
            t = {}
            for m, bits in (("self_attn.o_proj", 6), ("mlp.experts.0.up_proj", 2.5), ("mlp.experts.1.up_proj", 2.5)):
                t[f"{p}.{m}.trellis"] = np.zeros((2, 2, int(bits * 16)), np.int16)
                t[f"{p}.{m}.mul1"] = np.zeros((1,), np.int32)
                t[f"{p}.{m}.suh"] = np.zeros((32,), np.float16)
            t["lm_head.trellis"] = np.zeros((2, 2, 96), np.int16)
            t["lm_head.mul1"] = np.zeros((1,), np.int32)
            lm.save_safetensors(ref / "model.safetensors", t)
            (ref / "config.json").write_text(json.dumps({"model_type": "glm5_next",
                                                         "text_config": {"num_hidden_layers": 1}}))
            lay = lm.reference_layout(ref)
            self.assertEqual(lay["source"], "safetensors headers")
            self.assertEqual(lay["codebook"], "mul1")
            self.assertEqual(lay["layout"][f"{p}.self_attn.o_proj"], 6)
            self.assertEqual(lay["layout"][f"{p}.mlp.experts.0.up_proj"], 2.5)
            res = lm.recipe_from_reference(ref, target_bpw=2.5)
            self.assertEqual(res["head_bits"], 6)
            self.assertTrue(res["verified"])
            self.assertIn(("model.language_model.layers.*.mlp.experts.*.up_proj", 2.5), res["tensors"])

    def test_no_exl3_tensors(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(lm.MergeError):
                lm.reference_layout(td)

    def test_command_for_a_recipe_passes_head_mtp_and_vision_widths(self):
        """convert.py reads only tensors / target_bpw / head_bits from a recipe and a -hb on its command line
        overrides head_bits, so the reference's lm_head, MTP and vision widths go on the command line."""
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref"
            self.reference(ref)
            res = lm.recipe_from_reference(ref, Path(td) / "recipe.yaml")
            rc = lm.exl3_command_for_recipe(res, "/m/merged x", "/m/out", "/m/work")
            cmd = rc["command"]
            self.assertEqual(cmd[cmd.index("-rcp") + 1], res["path"])
            self.assertEqual(cmd[cmd.index("-hb") + 1], "6")
            self.assertEqual(cmd[cmd.index("-mb") + 1], "2.5")
            self.assertEqual(cmd[cmd.index("-vb") + 1], "6")
            self.assertEqual(cmd[cmd.index("-cb") + 1], "mul1")
            self.assertNotIn("-b", cmd)                     # the recipe names target_bpw
            self.assertEqual(shlex.split(rc["shell"]), cmd)
            self.assertEqual(rc["notes"], [])
            with self.assertRaises(ValueError):
                lm.exl3_command_for_recipe({k: v for k, v in res.items() if k != "path"}, "/m", "/o")

    def test_command_for_a_recipe_without_mtp_or_vision_says_so(self):
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref"
            ts = {f"model.layers.0.self_attn.{m}": _storage(5) for m in ("q_proj", "o_proj")}
            ts["lm_head"] = _storage(5)
            ref.mkdir()
            (ref / "quantization_config.json").write_text(json.dumps({"tensor_storage": ts}))
            (ref / "config.json").write_text(json.dumps({"model_type": "glm5_next", "num_hidden_layers": 1}))
            res = lm.recipe_from_reference(ref, Path(td) / "r.yaml")
            rc = lm.exl3_command_for_recipe(res, "/m", "/o")
            self.assertEqual(rc["command"][rc["command"].index("-hb") + 1], "5")    # 5-bit head kept, not 6
            self.assertNotIn("-mb", rc["command"])
            self.assertNotIn("-vb", rc["command"])
            self.assertIn("-b", rc["command"])                # no target in the reference: -b for reporting
            text = " ".join(rc["notes"])
            for word in ("MTP", "vision", "-b 2.5"):
                self.assertIn(word, text)

    def test_cli_writes_the_quantize_script(self):
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref"
            self.reference(ref)
            script = Path(td) / "q dir" / "quantize.sh"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = lm.main(["recipe-from-reference", str(ref), "--out", f"{td}/recipe.yaml", "--merged", "/m/a b",
                              "--exl3-out", "/m/out", "--work", "/m/w", "--exllamav3", "/opt/exllamav3",
                              "--script", str(script)])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertTrue(os.access(script, os.X_OK))
            last = script.read_text().strip().splitlines()[-1]
            cmd = shlex.split(last)
            self.assertEqual(cmd[:2], ["python", "/opt/exllamav3/convert.py"])
            self.assertEqual(cmd[cmd.index("-i") + 1], "/m/a b")
            self.assertEqual(cmd[cmd.index("-mb") + 1], "2.5")
            self.assertIn(last, buf.getvalue())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(lm.main(["recipe-from-reference", str(ref), "--out", f"{td}/r2.yaml",
                                          "--script", f"{td}/s.sh"]), 2)


class CheckAndPlanTest(unittest.TestCase):
    def test_check_exl3_dir(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(json.dumps({"model_type": "glm5_next", "vision_config": {},
                                                       "quantization_config": {"quant_method": "exl3", "bits": 2.53,
                                                                               "codebook": "mul1"}}))
            lm.save_safetensors(d / "model-00001-of-00001.safetensors", {"x": np.zeros(2, np.float32)})
            (d / "tokenizer.json").write_text("{}")
            res = lm.check_exl3_dir(d)
            self.assertTrue(res["ok"], res)
            (d / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "quantization_config": {
                "quant_method": "exl3", "bits": 12, "codebook": "3inst"}}))
            (d / "tokenizer.json").unlink()
            res = lm.check_exl3_dir(d)
            self.assertFalse(res["ok"])
            text = " ".join(res["problems"])
            for word in ("glm5_next", "tokenizer.json", "1 to 8", "'mcg' or 'mul1'"):
                self.assertIn(word, text)

    def test_spark_plan_with_a_repo(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "glm-spark"
            (repo / "scripts").mkdir(parents=True)
            (repo / "scripts" / "config.sh").write_text('PORT="${PORT:-9999}"\nSERVED_NAME="${SERVED_NAME:-GLM-X}"\n'
                                                        'MODEL_SOURCE="${MODEL_SOURCE:-download}"\n'
                                                        'DATA_DIR="${DATA_DIR:-/data/glm}"\n# local\n')
            (repo / "start.sh").write_text("#!/bin/sh\n")
            (repo / "README.md").write_text("Optional: MODEL_SOURCE=local with MODEL_DIR\n")
            plan = lm.spark_plan("/m/GLM merged", repo)
            self.assertTrue(plan["repo"]["found"])
            self.assertEqual(plan["repo"]["port"], "9999")
            out = plan["out_dir"]
            self.assertEqual(out, "/m/GLM merged-exl3-2.5bpw")
            self.assertIn(f"MODEL_SOURCE=local MODEL_DIR={shlex.quote(out)} ./start.sh", plan["text"])
            self.assertIn("DRY_RUN=1 MODEL_SOURCE=local", plan["text"])
            self.assertIn(":9999/v1", plan["text"])
            self.assertIn("/data/glm/model", plan["text"])
            labels = [s["label"] for s in plan["steps"]]
            self.assertTrue(any("verified here on a tiny model" in x for x in labels))
            self.assertTrue(any("from official docs" in x for x in labels))
            self.assertTrue(any("to check on the Spark" in x for x in labels))
            for s in plan["steps"]:
                self.assertTrue(s["where"] and s["commands"] and s["why"], s["title"])
            self.assertIn(lm.EXLLAMAV3_DOC_URL, plan["text"])

    @unittest.skipIf(GLM_REPO is None, "the GLM Spark repo clone isn't on this machine")
    def test_spark_plan_reads_the_real_repo(self):
        plan = lm.spark_plan("/m/merged", GLM_REPO)
        self.assertEqual(plan["repo"]["port"], "8888")
        self.assertEqual(plan["repo"]["served_name"], "GLM-5.3-Flash")
        self.assertTrue(plan["repo"]["start_sh"])
        self.assertTrue(plan["repo"]["readme_mentions_local"])

    def test_spark_plan_commands_are_valid_shell_and_fit_together(self):
        plan = lm.spark_plan("/data/GLM merged", base_dir="/data/GLM 5.3 base", adapter_dir="/workspace/out/godot adapter/",
                             reference_dir="/srv/ref model")
        toks = {}
        for i, s in enumerate(plan["steps"], 1):
            toks[i] = []
            for c in s["commands"]:
                t = shlex.split(c, comments=True)          # raises on unbalanced quotes
                for w in t:
                    self.assertFalse(w.startswith("<") or w.endswith(">"), f"step {i}: placeholder {w!r} is a "
                                     "redirection in a shell")
                toks[i].append(t)
        rsync = next(t for t in toks[1] if t and t[0] == "rsync")
        self.assertIn("you@cloud-host:/workspace/out/godot adapter", rsync)     # one word, no trailing slash
        self.assertEqual(rsync[-1], "~/adapters/")
        self.assertEqual(plan["adapter_on_spark"], "~/adapters/godot adapter")
        self.assertTrue(any("/data/GLM 5.3 base/config.json" in t for t in toks[1]))    # the base is checked
        for t in toks[3]:
            self.assertEqual(t[t.index("--adapter") + 1], plan["adapter_on_spark"])  # merges what step 1 fetched
            self.assertEqual(t[t.index("--base-hf") + 1], "/data/GLM 5.3 base")
            self.assertEqual(t[t.index("--out") + 1], "/data/GLM merged")
        rec = toks[5][0]
        self.assertEqual(rec[rec.index("recipe-from-reference") + 1], "/srv/ref model")
        self.assertEqual(rec[rec.index("--script") + 1], plan["quantize_script"])
        self.assertEqual(rec[rec.index("--out") + 1], plan["recipe"])
        self.assertIn(["bash", plan["quantize_script"]], toks[6])
        self.assertNotIn("keeps every tensor at the width", plan["text"])
        # one Spark: the stock model is scored and saved before the merge, the merged one compared with that report
        save, = toks[2]
        self.assertIn("--save-base-report", save)
        self.assertEqual(save[save.index("--recipe-dir") + 1], "RECIPE_DIR")
        against = toks[max(toks)][0]
        self.assertEqual(against[against.index("--against-report") + 1], "latest")
        self.assertEqual(against[against.index("--recipe-dir") + 1], "RECIPE_DIR")
        self.assertNotIn("STOCK_HOST", plan["text"])
        # both parse with the packs CLI
        from periscope.packs import cli as packs_cli
        for argv in (save, against):
            i = argv.index("lora")
            packs_cli.build_parser().parse_args(argv[i:])

    def test_spark_plan_with_an_adapter_already_here(self):
        with tempfile.TemporaryDirectory() as td:
            ad = Path(td) / "my adapter"
            make_adapter(ad, QV)
            plan = lm.spark_plan("/m/merged", adapter_dir=ad)
            cmds = [c for s in plan["steps"] for c in s["commands"]]
            self.assertFalse(any(c.startswith("rsync") for c in cmds))
            self.assertEqual(plan["adapter_on_spark"], str(ad))
            merge_cmd = shlex.split(plan["steps"][2]["commands"][1])
            self.assertEqual(merge_cmd[merge_cmd.index("--adapter") + 1], str(ad))

    def test_spark_plan_cli(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lm.main(["spark-plan", "--merged", "/m/merged", "--adapter", "/cloud/ad", "--base", "/m/base",
                          "--bits", "4"])
        self.assertEqual(rc, 0)
        self.assertIn("--adapter ~/adapters/ad", buf.getvalue())
        self.assertIn("/m/merged-exl3-4bpw", buf.getvalue())

    def test_spark_plan_without_a_repo(self):
        plan = lm.spark_plan("/m/merged", "/nonexistent/repo")
        self.assertFalse(plan["repo"]["found"])
        self.assertIn("was not found", plan["text"])
        self.assertIn("MODEL_SOURCE=local MODEL_DIR=/m/merged-exl3-2.5bpw ./start.sh", plan["text"])

    def test_command_line(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lm.main(["exl3-command", "--merged", "/a b", "--out", "/c"])
        self.assertEqual(rc, 0)
        self.assertTrue(buf.getvalue().startswith("python convert.py -i '/a b' -o /c -w /c-work -b 2.5 -hb 6 -cb mul1"))
        with tempfile.TemporaryDirectory() as td:
            make_base(Path(td) / "base")
            make_adapter(Path(td) / "ad", QV)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = lm.main(["merge", "--base-hf", f"{td}/base", "--adapter", f"{td}/ad", "--out", f"{td}/out",
                              "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertIn("dry run: nothing written", buf.getvalue())
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = lm.main(["merge", "--base-hf", f"{td}/nope", "--adapter", f"{td}/ad", "--out", f"{td}/out"])
            self.assertEqual(rc, 2)

    def test_merge_dry_run_exit_code_follows_the_plan(self):
        """A dry run whose plan has errors exits 1 (the real run would refuse with 2), so scripts can gate on it."""
        with tempfile.TemporaryDirectory() as td:
            make_base(Path(td) / "base")
            make_adapter(Path(td) / "ad", QV + ["model.layers.0.self_attn.rotary_proj"])
            args = ["merge", "--base-hf", f"{td}/base", "--adapter", f"{td}/ad", "--out", f"{td}/out"]
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                self.assertEqual(lm.main(args + ["--dry-run"]), 1)
                self.assertEqual(lm.main(args), 2)
                self.assertEqual(lm.main(args + ["--dry-run", "--allow-unmatched"]), 0)
                self.assertEqual(lm.main(args + ["--key-map", "no-equals-sign"]), 2)
            self.assertIn("--allow-unmatched", buf.getvalue())
            self.assertIn("allow_unmatched=True", buf.getvalue())
            self.assertFalse((Path(td) / "out").exists())


# --- PEFT parity: the merged checkpoint against PEFT's own merge_and_unload() -----------------------------------------------

def _save_sharded(model, d: Path, shards: int = 2):
    """save_pretrained with a shard size that gives `shards` files (transformers writes the checkpoint names)."""
    total = sum(p.numel() * p.element_size() for p in model.state_dict().values())
    model.save_pretrained(d, max_shard_size=int(total / shards * 1.05) + 1)


def _random_b(peft_model, seed: int, scale: float = 0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(peft_model.named_parameters()):
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * scale)
            elif "lora_A" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


@unittest.skipUnless(HAVE_HF, HF_REASON)
class PeftParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings("ignore")
        import logging
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        logging.getLogger("transformers").setLevel(logging.ERROR)
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        cls.ids = torch.tensor([[1, 5, 7, 9, 11, 3, 17, 2]])

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _peft_merged_logits(self, cls, base_dir, lora_cfg, dtype, seed, adapter_dir, extra=None):
        from peft import get_peft_model
        torch.manual_seed(0)
        m = cls.from_pretrained(base_dir, dtype=dtype).eval()
        pm = get_peft_model(m, lora_cfg)
        _random_b(pm, seed)
        if extra:
            extra(pm)
        pm.save_pretrained(adapter_dir)
        merged = pm.merge_and_unload().eval()
        with torch.no_grad():
            return merged, merged(input_ids=self.ids).logits.float()

    def _ours(self, cls, out_dir, dtype):
        m = cls.from_pretrained(out_dir, dtype=dtype).eval()
        with torch.no_grad():
            return m, m(input_ids=self.ids).logits.float()

    def _llama(self, dtype):
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                          tie_word_embeddings=False)
        torch.manual_seed(0)
        model = LlamaForCausalLM(cfg).to(dtype).eval()
        base = self.tmp / "base"
        _save_sharded(model, base)
        shards = sorted(base.glob("*.safetensors"))
        self.assertEqual(len(shards), 2)
        self.assertTrue((base / lm.INDEX_NAME).exists())
        return LlamaForCausalLM, base

    def test_llama_fp32_matches_merge_and_unload(self):
        from peft import LoraConfig
        cls, base = self._llama(torch.float32)

        def train_head(pm):
            with torch.no_grad():
                g = torch.Generator().manual_seed(11)
                for name, p in pm.named_parameters():
                    if "modules_to_save" in name:
                        p.add_(torch.randn(p.shape, generator=g) * 0.01)

        cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                         lora_dropout=0.0, modules_to_save=["lm_head"])
        peft_m, want = self._peft_merged_logits(cls, base, cfg, torch.float32, 1, self.tmp / "ad", train_head)
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertEqual(len(rep["merged"]), 8)
        self.assertEqual([r["key"] for r in rep["replaced"]], ["lm_head.weight"])
        ours_m, got = self._ours(cls, self.tmp / "out", torch.float32)
        self.assertLess(float((got - want).abs().max()), 1e-4)
        with torch.no_grad():
            base_logits = cls.from_pretrained(base, dtype=torch.float32)(input_ids=self.ids).logits
        self.assertGreater(float((want - base_logits).abs().max()), 1e-2)   # the adapter really changes the model

    def test_llama_bf16_within_one_step(self):
        from peft import LoraConfig
        cls, base = self._llama(torch.bfloat16)
        cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                         lora_dropout=0.0)
        peft_m, _ = self._peft_merged_logits(cls, base, cfg, torch.bfloat16, 2, self.tmp / "ad")
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="bf16", report=quiet())
        self.assertEqual({m["out_dtype"] for m in rep["merged"]}, {"BF16"})
        ours_m, _ = self._ours(cls, self.tmp / "out", torch.bfloat16)
        sd_p, sd_o = peft_m.state_dict(), ours_m.state_dict()
        for k, v in sd_p.items():
            a, b = v.float(), sd_o[k].float()
            step = torch.clamp(a.abs(), min=1e-30) * 2.0 ** -7          # one bf16 step at that magnitude
            self.assertTrue(bool(((a - b).abs() <= step * 1.0001).all()), k)
        with torch.no_grad():
            lp = peft_m.float()(input_ids=self.ids).logits
            lo = ours_m.float()(input_ids=self.ids).logits
        self.assertLess(float((lp - lo).abs().max()), 2e-2)

    def test_rslora_and_patterns_match_peft(self):
        from peft import LoraConfig
        cls, base = self._llama(torch.float32)
        for i, cfg in enumerate([
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], use_rslora=True, lora_dropout=0.0),
            LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                       rank_pattern={"layers.1.self_attn.v_proj": 2}, alpha_pattern={"q_proj": 32}),
        ]):
            ad, out = self.tmp / f"ad{i}", self.tmp / f"out{i}"
            _, want = self._peft_merged_logits(cls, base, cfg, torch.float32, 3 + i, ad)
            rep = lm.merge(base, ad, out, dtype="fp32", report=quiet())
            _, got = self._ours(cls, out, torch.float32)
            self.assertLess(float((got - want).abs().max()), 1e-4, f"case {i}")
            if i == 0:
                self.assertAlmostEqual(rep["scale"], 4.0)
            else:
                self.assertEqual(rep["scales"]["model.layers.1.self_attn.v_proj"], 4.0)
                self.assertEqual(rep["scales"]["model.layers.0.self_attn.q_proj"], 8.0)

    def test_pissa_is_refused_raw_and_matches_once_peft_converts_it(self):
        """PiSSA rewrites the base to W - B0 @ A0, so its raw adapter can't go on the original base. PEFT's
        path_initial_model_for_weight_conversion turns it into a plain rank-2r LoRA, which must then match the
        PiSSA model's own merge_and_unload()."""
        from peft import LoraConfig, get_peft_model
        cls, base = self._llama(torch.float32)
        m = cls.from_pretrained(base, dtype=torch.float32).eval()
        pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                                          init_lora_weights="pissa"))
        init_dir = self.tmp / "pissa_init"
        pm.peft_config["default"].init_lora_weights = True        # PEFT's recipe: the initial adapter says True
        pm.save_pretrained(init_dir)
        pm.peft_config["default"].init_lora_weights = "pissa"
        g = torch.Generator().manual_seed(21)
        with torch.no_grad():                                    # "training"
            for name, p in pm.named_parameters():
                if "lora_" in name:
                    p.add_(torch.randn(p.shape, generator=g) * 0.02)
        pm.save_pretrained(self.tmp / "raw")                     # the config says init_lora_weights: pissa
        pm.save_pretrained(self.tmp / "conv", path_initial_model_for_weight_conversion=str(init_dir))
        with torch.no_grad():
            want = pm.merge_and_unload().eval()(input_ids=self.ids).logits.float()
        self.assertEqual(json.loads((self.tmp / "raw" / "adapter_config.json").read_text())["init_lora_weights"],
                         "pissa")
        with self.assertRaisesRegex(lm.MergeError, "path_initial_model_for_weight_conversion"):
            lm.merge(base, self.tmp / "raw", self.tmp / "out-raw", dtype="fp32", report=quiet())
        rep = lm.merge(base, self.tmp / "conv", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertEqual({m["r"] for m in rep["merged"]}, {8})
        _, got = self._ours(cls, self.tmp / "out", torch.float32)
        self.assertLess(float((got - want).abs().max()), 1e-4)

    def test_velora_and_monteclora_match_merge_and_unload(self):
        from peft import LoraConfig
        from peft.tuners.lora.config import MontecloraConfig, VeloraConfig
        cls, base = self._llama(torch.float32)
        for i, extra in enumerate((dict(velora_config=VeloraConfig()), dict(monteclora_config=MontecloraConfig()))):
            cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0, **extra)
            ad, out = self.tmp / f"ad{i}", self.tmp / f"out{i}"
            _, want = self._peft_merged_logits(cls, base, cfg, torch.float32, 30 + i, ad)
            rep = lm.merge(base, ad, out, dtype="fp32", report=quiet())
            self.assertEqual(rep["unmatched"], [])
            self.assertTrue(rep["ignored"], f"case {i}: the variant's training state is listed")
            _, got = self._ours(cls, out, torch.float32)
            self.assertLess(float((got - want).abs().max()), 1e-4, f"case {i}")

    def test_glm5_next_tiny_matches_merge_and_unload(self):
        from peft import LoraConfig
        from transformers import Glm5NextConfig, Glm5NextForConditionalGeneration
        tc = dict(vocab_size=128, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                  num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, n_shared_experts=1,
                  n_routed_experts=4, num_experts_per_tok=2, kv_lora_rank=8, q_lora_rank=16, qk_rope_head_dim=0,
                  v_head_dim=8, qk_nope_head_dim=8, index_topk=8, index_head_dim=8, index_n_heads=2,
                  linear_head_dim=8, linear_num_heads=2, layer_types=["linear_attention", "deepseek_sparse_attention"],
                  mlp_layer_types=["dense", "sparse"], hc_mult=2, index_kpool=4, pad_token_id=0,
                  max_position_embeddings=256)
        vc = dict(depth=1, hidden_size=16, num_heads=2, intermediate_size=32, out_hidden_size=32,
                  projection_intermediate_size=32, patch_size=2, image_size=8)
        cfg = Glm5NextConfig(text_config=tc, vision_config=vc, image_token_id=120, video_token_id=121,
                             image_start_token_id=122, image_end_token_id=123, video_start_token_id=124,
                             video_end_token_id=125)
        torch.manual_seed(0)
        model = Glm5NextForConditionalGeneration(cfg).eval()
        base = self.tmp / "base"
        _save_sharded(model, base, shards=3)
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
                   "f_a_proj", "g_a_proj"]
        lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=targets, lora_dropout=0.0,
                          exclude_modules=r".*visual.*")
        _, want = self._peft_merged_logits(Glm5NextForConditionalGeneration, base, lcfg, torch.float32, 5,
                                           self.tmp / "ad")
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        self.assertEqual(rep["unmatched"], [])
        remapped = {r["adapter_module"]: r["base_tensor"] for r in rep["remapped"]}
        self.assertEqual(remapped, {"model.language_model.layers.0.self_attn.forget_gate.f_a_proj":
                                    "model.language_model.layers.0.self_attn.f_a_proj.weight"})
        _, got = self._ours(Glm5NextForConditionalGeneration, self.tmp / "out", torch.float32)
        self.assertLess(float((got - want).abs().max()), 1e-4)

    def test_qwen4_tiny_matches_merge_and_unload(self):
        from peft import LoraConfig
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        cfg = Qwen4ExpTextConfig(
            vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
            linear_num_value_heads=4, moe_intermediate_size=16, shared_expert_intermediate_size=16,
            num_experts_per_tok=2, num_experts=4, layer_types=["linear_attention", "full_attention"], hc_count=2,
            hc_lowrank=8, ngram_vocab_size_base=512, make_ngram_vocab_size_divisible_by=8, heads_per_ngram=2,
            split_ngram_parts=2, max_position_embeddings=128, pad_token_id=0, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=16, indexer_budget=4, indexer_compress_ratio=2)
        torch.manual_seed(0)
        model = Qwen4ExpForCausalLM(cfg).eval()
        base = self.tmp / "base"
        _save_sharded(model, base)
        # Unsloth's Qwen4 guide: attention-only LoRA (DeltaNet in_proj_qkv / in_proj_z included), experts frozen
        targets = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"]
        lcfg = LoraConfig(r=4, lora_alpha=4, target_modules=targets, lora_dropout=0.0)
        _, want = self._peft_merged_logits(Qwen4ExpForCausalLM, base, lcfg, torch.float32, 7, self.tmp / "ad")
        rep = lm.merge(base, self.tmp / "ad", self.tmp / "out", dtype="fp32", report=quiet())
        merged = {m["key"] for m in rep["merged"]}
        self.assertIn("model.layers.0.linear_attn.in_proj_qkv.weight", merged)
        self.assertIn("model.layers.0.linear_attn.in_proj_z.weight", merged)
        _, got = self._ours(Qwen4ExpForCausalLM, self.tmp / "out", torch.float32)
        self.assertLess(float((got - want).abs().max()), 1e-4)

        # The same adapter on the multimodal layout (model.language_model.layers...): remapped, same tensors.
        mm = self.tmp / "base-mm"
        mm.mkdir()
        idx = json.loads((base / lm.INDEX_NAME).read_text())
        for f in set(idx["weight_map"].values()):
            hdr, meta, start, _ = lm.read_safetensors_header(base / f)
            ts = {}
            with open(base / f, "rb") as fh:
                for name, info in hdr.items():
                    fh.seek(start + info["data_offsets"][0])
                    ts[name.replace("model.", "model.language_model.", 1)] = (
                        info["dtype"], info["shape"], fh.read(info["data_offsets"][1] - info["data_offsets"][0]))
            lm.save_safetensors(mm / f, ts, meta)
        idx["weight_map"] = {k.replace("model.", "model.language_model.", 1): v for k, v in idx["weight_map"].items()}
        (mm / lm.INDEX_NAME).write_text(json.dumps(idx))
        (mm / "config.json").write_text((base / "config.json").read_text())
        rep2 = lm.merge(mm, self.tmp / "ad", self.tmp / "out-mm", dtype="fp32", report=quiet())
        self.assertEqual(len(rep2["remapped"]), len(rep["merged"]))
        for key in merged:
            a, _ = read_tensor(self.tmp / "out", key)
            b, _ = read_tensor(self.tmp / "out-mm", key.replace("model.", "model.language_model.", 1))
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
