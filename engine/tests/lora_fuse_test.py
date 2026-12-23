"""lora_fuse: making a Qwen4 LoRA loadable by llama.cpp by fusing its part adapters (attn_qkv + attn_gate) into one
adapter for the base GGUF's fused attn_qkv_gate tensor. Tiny synthetic GGUFs written here; no network, no models.

    cd engine && python -m unittest tests/lora_fuse_test.py -v

The unit tests need only numpy and Periscope's vendored gguf. `LlamaCppConverterTest` at the end is heavier: it runs
llama.cpp's OWN converters (convert_hf_to_gguf.py for the base and a PEFT-merged copy, convert_lora_to_gguf.py for
the adapter) on a tiny Qwen3.5-style checkpoint made here, fuses the adapter and checks the fused delta equals the
change the converter wrote into the merged model's attn_qkv_gate. It runs only when PERISCOPE_LLAMA_CPP points at a
llama.cpp checkout (convert_hf_to_gguf.py, convert_lora_to_gguf.py, conversion/, gguf-py/) and torch + safetensors +
transformers import; otherwise it is skipped with the reason.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from periscope.packs import lora_fuse as LF  # noqa: E402
from periscope.vendor import gguf as vgguf  # noqa: E402

T = vgguf.GGMLQuantizationType
ARCH = "qwen4exp"
D = 32                     # hidden size
# DeltaNet metadata: key_dim = state 4 * groups 2 = 8, value_dim = inner 16 -> attn_qkv 2*8+16 = 32 rows, attn_gate 16
QKV, Z = 32, 16
FUSED = "blk.0.attn_qkv_gate.weight"
QKV_N, Z_N = "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"


# ====================================================================================== fixtures


def write_base(path, *, metadata=True, extra=None, drop=(), arch=ARCH, split_max_tensors=0) -> Path:
    """A tiny qwen4exp-shaped base: layer 0 is a DeltaNet layer with the fused attn_qkv_gate (stored Q8_0, so
    nothing can read its values by accident) and ssm_beta_alpha; layer 1 is full attention with separate q/k/v.
    `extra` adds tensors ({name: numpy shape}), `drop` leaves default ones out."""
    rng = np.random.default_rng(1)
    w = vgguf.GGUFWriter(str(path), arch, split_max_tensors=split_max_tensors)
    w.add_name("tiny qwen4exp base")
    w.add_uint32(f"{arch}.block_count", 2)
    w.add_uint32(f"{arch}.embedding_length", D)
    if metadata:
        for k, v in (("ssm.state_size", 4), ("ssm.group_count", 2), ("ssm.time_step_rank", 4), ("ssm.inner_size", 16),
                     ("ssm.conv_kernel", 4), ("attention.head_count", 4), ("attention.head_count_kv", 2),
                     ("attention.key_length", 8), ("attention.value_length", 8), ("hyper_connection.count", 2),
                     ("hyper_connection.low_rank", 4)):
            w.add_uint32(f"{arch}.{k}", v)
    tensors = {
        "token_embd.weight": (50, D),
        FUSED: (QKV + Z, D),
        "blk.0.ssm_beta_alpha.weight": (8, D),
        "blk.0.ssm_conv1d.weight": (QKV, 4),
        "blk.0.ssm_out.weight": (D, Z),
        "blk.1.attn_q.weight": (64, D),
        "blk.1.attn_k.weight": (16, D),
        "blk.1.attn_v.weight": (16, D),
        "blk.1.attn_output.weight": (D, D),
        "output_norm.weight": (D,),
    }
    tensors.update(extra or {})
    for name in drop:
        del tensors[name]
    for name, shape in tensors.items():
        arr = rng.standard_normal(shape).astype(np.float32)
        if name == FUSED:
            q = vgguf.quants.quantize(arr, T.Q8_0)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=T.Q8_0)
        else:
            w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return Path(path)


def lora(rng, rows, rank, cols=D, scale=0.1):
    """(A, B) as PEFT stores them: A (rank, inputs), B (outputs, rank)."""
    return (rng.standard_normal((rank, cols)) * scale, rng.standard_normal((rows, rank)) * scale)


def write_adapter(path, pairs: dict, *, alpha=16.0, arch=ARCH, dtype=T.F32, general_type="adapter", extra=None) -> Path:
    """A LoRA GGUF named and laid out the way llama.cpp's convert_lora_to_gguf.py writes one."""
    w = vgguf.GGUFWriter(str(path), arch)
    w.add_type(general_type)
    w.add_string("adapter.type", "lora")
    if alpha is not None:
        w.add_float32("adapter.lora.alpha", alpha)
    w.add_name("tiny lora")
    w.add_array("general.tags", ["periscope", "test"])
    for name, (a, b) in pairs.items():
        for suffix, arr in ((".lora_a", a), (".lora_b", b)):
            arr = np.asarray(arr, dtype=np.float32)
            if dtype == T.F16:
                w.add_tensor(name + suffix, arr.astype(np.float16))
            elif dtype == T.BF16:
                q = vgguf.quants.quantize(arr, T.BF16)
                w.add_tensor(name + suffix, q, raw_shape=q.shape, raw_dtype=T.BF16)
            else:
                w.add_tensor(name + suffix, arr)
    for name, arr in (extra or {}).items():
        w.add_tensor(name, np.asarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return Path(path)


def read(path):
    r = vgguf.GGUFReader(str(path))
    return r, {t.name: t for t in r.tensors}


def arr(t) -> np.ndarray:
    return np.asarray(vgguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float64).reshape(
        [int(x) for x in reversed([int(v) for v in t.shape])])


def fused_delta(path, name):
    """alpha / rank * B @ A of a pair in a LoRA GGUF, as llama.cpp computes it."""
    r, ts = read(path)
    alpha = r.fields["adapter.lora.alpha"].contents()
    a, b = arr(ts[name + ".lora_a"]), arr(ts[name + ".lora_b"])
    return LF.lora_scale(alpha, b.shape[1]) * (b @ a)


def fields(path) -> dict:
    r = vgguf.GGUFReader(str(path))
    return {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lora-fuse-test-"))
        self.rng = np.random.default_rng(0)
        self.base = write_base(self.tmp / "base.gguf")
        self.qkv = lora(self.rng, QKV, 8)
        self.z = lora(self.rng, Z, 4)
        self.q1 = lora(self.rng, 64, 8)
        self.out0 = lora(self.rng, D, 8, cols=Z)
        self.pairs = {"blk.1.attn_q.weight": self.q1, QKV_N: self.qkv, "blk.0.ssm_out.weight": self.out0,
                      Z_N: self.z}
        self.adapter = write_adapter(self.tmp / "lora.gguf", self.pairs)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# ====================================================================================== inspection


class InspectTest(Base):
    def test_base_header(self):
        b = LF.inspect_base(self.base)
        self.assertEqual(b["arch"], ARCH)
        self.assertEqual(b["layers"], 2)
        self.assertEqual(b["tensors"][FUSED], [QKV + Z, D])        # numpy order: rows (outputs), cols (inputs)
        self.assertEqual(b["types"][FUSED], "Q8_0")
        kinds = {f["fused_name"]: f for f in b["fused"]}
        self.assertEqual(set(kinds), {FUSED, "blk.0.ssm_beta_alpha.weight"})   # layer 1's q/k/v are separate
        f = kinds[FUSED]
        self.assertEqual(f["parts"], [QKV_N, Z_N])
        self.assertEqual(f["part_rows"], [QKV, Z])
        self.assertEqual((f["layer"], f["rows"], f["cols"]), (0, QKV + Z, D))
        self.assertIn("metadata", f["sizes_from"])
        self.assertIn("qwen4exp.py", f["order_source"])
        self.assertEqual(f["hf_modules"], ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"])
        self.assertEqual(kinds["blk.0.ssm_beta_alpha.weight"]["part_rows"], [4, 4])

    def test_base_without_metadata_sizes(self):
        b = LF.inspect_base(write_base(self.tmp / "nometa.gguf", metadata=False))
        f = next(x for x in b["fused"] if x["fused_name"] == FUSED)
        self.assertIsNone(f["part_rows"])
        self.assertTrue(any("don't add up" in n for n in b["notes"]))

    def test_a_model_whose_own_projection_is_one(self):
        """GPT-2's checkpoint has one projection for q, k and v: an adapter on it fits as it is, and nothing asks for parts."""
        base = write_base(self.tmp / "gpt2.gguf", arch="gpt2", drop=(FUSED, "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_conv1d.weight",
                          "blk.0.ssm_out.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight"),
                          extra={"blk.0.attn_qkv.weight": (64, D), "blk.1.attn_qkv.weight": (64, D)})
        b = LF.inspect_base(base)
        self.assertEqual([(f["kind"], f["hf_modules"]) for f in b["fused"]], [("attn_qkv", [])] * 2)
        self.assertTrue(any("needs no fusing" in n for n in b["notes"]), b["notes"])
        own = write_adapter(self.tmp / "gpt2-lora.gguf", {"blk.0.attn_qkv.weight": lora(self.rng, 64, 4)}, arch="gpt2")
        rep = LF.fuse(own, base, self.tmp / "gpt2-out.gguf")
        self.assertTrue(rep["verified"] and rep["loads_on_base"], rep)
        self.assertFalse(rep["fused"])
        self.assertFalse(LF.one_projection("qwen4exp") or LF.one_projection("llama") or LF.one_projection("no-such"))

    def test_split_base_reads_all_parts(self):
        write_base(self.tmp / "split.gguf", split_max_tensors=4)
        parts = sorted(self.tmp.glob("split-*-of-*.gguf"))
        self.assertGreater(len(parts), 1)
        b = LF.inspect_base(parts[-1])                 # any part opens them all
        self.assertIn(FUSED, b["tensors"])
        self.assertIn("output_norm.weight", b["tensors"])
        self.assertEqual(len(b["files"]), len(parts))

    def test_adapter(self):
        a = LF.inspect_adapter(self.adapter)
        self.assertEqual((a["arch"], a["general_type"], a["adapter_type"], a["alpha"]), (ARCH, "adapter", "lora", 16.0))
        self.assertEqual(set(a["pairs"]), set(self.pairs))
        self.assertEqual(a["pairs"][QKV_N]["a"], [8, D])
        self.assertEqual(a["pairs"][QKV_N]["b"], [QKV, 8])
        self.assertEqual(a["pairs"][Z_N]["rank"], 4)
        self.assertIsNone(a["rank"])
        self.assertEqual(a["ranks"], {4: 1, 8: 3})
        self.assertEqual(a["unpaired"], [])

    def test_order_table_overrides(self):
        t = {p["kind"]: p for p in LF.patterns("attn_qkv_gate=attn_gate,attn_qkv;foo_bar=foo,bar")}
        self.assertEqual(t["attn_qkv_gate"]["parts"], ["attn_gate", "attn_qkv"])
        self.assertEqual(t["attn_qkv_gate"]["sizes"][0], ["deltanet_z", "deltanet_qkv"])   # sizes follow the order
        self.assertEqual(t["foo_bar"]["parts"], ["foo", "bar"])
        self.assertEqual(t["foo_bar"]["sizes"], [])
        with self.assertRaises(LF.FuseError):
            LF.parse_order("attn_qkv_gate")
        with self.assertRaises(LF.FuseError):
            LF.parse_order({"x": ["a"]})

    def test_unmerged_base_is_not_a_fused_qkv(self):
        # A Qwen4 GGUF from a pre-quantized checkpoint keeps the DeltaNet attn_qkv and attn_gate separate. That
        # attn_qkv must NOT be taken for a --fuse-qkv q|k|v tensor (the `unless` rule), so nothing is fused and the
        # part adapters, which then target real base tensors, go through untouched.
        base = write_base(self.tmp / "unmerged.gguf", drop=[FUSED, "blk.0.ssm_beta_alpha.weight"],
                          extra={QKV_N: (QKV, D), Z_N: (Z, D)})
        b = LF.inspect_base(base)
        self.assertEqual(b["fused"], [])
        self.assertEqual(b["notes"], [])
        out = self.tmp / "same.gguf"
        rep = LF.fuse(self.adapter, base, out)
        self.assertFalse(rep["changed"])
        self.assertEqual((rep["fused"], rep["problems"], rep["removed"]), ([], [], []))
        self.assertIn("nothing to fuse", rep["note"])
        self.assertTrue(rep["verified"] and rep["loads_on_base"], rep["verify_problems"])
        self.assertEqual(LF.verify(self.adapter, out, base_gguf=base), 0.0)
        self.assertEqual(LF.inspect_adapter(out)["pairs"], LF.inspect_adapter(self.adapter)["pairs"])

    def test_hyper_connection_tensors_sizes_from_metadata(self):
        hc = {f"blk.{il}.{k}.weight": (4 + 2, D) for il in (0, 1) for k in ("hc_attn_down_inject",
                                                                           "hc_ffn_down_inject")}
        b = LF.inspect_base(write_base(self.tmp / "hc.gguf", extra=hc))
        got = {f["fused_name"]: f for f in b["fused"] if f["kind"].startswith("hc_")}
        self.assertEqual(set(got), set(hc))
        for name, f in got.items():
            kind = f["kind"].removesuffix("_down_inject")
            self.assertEqual(f["parts"], [name.replace(f["kind"], kind + "_down"),
                                          name.replace(f["kind"], kind + "_inject")])
            self.assertEqual(f["part_rows"], [4, 2])              # hyper_connection.low_rank, then .count
            self.assertEqual(f["sizes_from"], "metadata (hc_low_rank + hc_count)")

    def test_token_embd_rank_is_read_from_lora_b(self):
        # convert_lora_to_gguf.py stores token_embd's lora_a flipped ([vocab, rank]); llama.cpp reads the rank
        # from lora_b (b->ne[0]).
        A, B = self.rng.standard_normal((4, 50)), self.rng.standard_normal((D, 4))
        ad = write_adapter(self.tmp / "embd.gguf", {"token_embd.weight": (A.T, B), Z_N: self.z})
        a = LF.inspect_adapter(ad)
        self.assertEqual(a["pairs"]["token_embd.weight"]["rank"], 4)
        self.assertEqual((a["rank"], a["ranks"]), (4, {4: 2}))
        rep = LF.fuse(ad, self.base, self.tmp / "embd-fused.gguf")
        self.assertEqual(rep["problems"], [])                      # it passes llama.cpp's flipped shape check
        self.assertTrue(rep["verified"], rep["verify_problems"])
        self.assertEqual(rep["unchanged_tensors"], 2)


# ====================================================================================== fusing


class FuseTest(Base):
    def test_fused_adapter_is_exact(self):
        out = self.tmp / "fused.gguf"
        rep = LF.fuse(self.adapter, self.base, out)
        self.assertTrue(rep["changed"])
        self.assertTrue(rep["verified"], rep["verify_problems"])
        self.assertTrue(rep["loads_on_base"])
        self.assertEqual(rep["would_refuse"], [])
        self.assertLess(rep["max_abs_error"], 1e-6)
        (g,) = rep["fused"]
        self.assertEqual((g["fused_name"], g["rank"], g["part_rows"]), (FUSED, 12, [QKV, Z]))
        self.assertEqual([b["row_offset"] for b in g["blocks"]], [0, QKV])
        self.assertEqual([b["fold"] for b in g["blocks"]], [12 / 8, 12 / 4])
        self.assertEqual(rep["removed"], sorted(n + s for n in (QKV_N, Z_N) for s in (".lora_a", ".lora_b")))
        self.assertLess(LF.verify(self.adapter, out), 1e-6)

        # Independent of verify(): the fused delta, as llama.cpp computes it, is the part deltas stacked by rows.
        a = LF.inspect_adapter(out)
        self.assertNotIn(QKV_N, a["pairs"])
        self.assertNotIn(Z_N, a["pairs"])
        self.assertEqual(a["pairs"][FUSED]["a"], [12, D])
        self.assertEqual(a["pairs"][FUSED]["b"], [QKV + Z, 12])
        got = fused_delta(out, FUSED)
        want = np.vstack([16 / 8 * (self.qkv[1] @ self.qkv[0]), 16 / 4 * (self.z[1] @ self.z[0])])
        self.assertLess(np.abs(got - want).max(), 1e-6)
        self.assertGreater(np.abs(want).max(), 1e-2)       # not a trivially-zero comparison

        # Metadata unchanged (alpha included), other tensors byte for byte, fused pair where the parts were.
        self.assertEqual(fields(out), fields(self.adapter))
        r0, t0 = read(self.adapter)
        r1, t1 = read(out)
        for name in ("blk.1.attn_q.weight", "blk.0.ssm_out.weight"):
            for s in (".lora_a", ".lora_b"):
                self.assertEqual(t0[name + s].data.tobytes(), t1[name + s].data.tobytes())
                self.assertEqual(t0[name + s].tensor_type, t1[name + s].tensor_type)
        self.assertEqual(list(t1), ["blk.1.attn_q.weight.lora_a", "blk.1.attn_q.weight.lora_b", FUSED + ".lora_a",
                                    FUSED + ".lora_b", "blk.0.ssm_out.weight.lora_a", "blk.0.ssm_out.weight.lora_b"])
        self.assertEqual(t1[FUSED + ".lora_a"].tensor_type, T.F32)

    def test_parts_with_different_alphas(self):
        # PEFT alpha_pattern gave attn_gate alpha 8 while the file's (global) alpha is 16.
        out = self.tmp / "fused.gguf"
        rep = LF.fuse(self.adapter, self.base, out, alphas={"attn_gate": 8})
        self.assertEqual(rep["alpha"], 16.0)                         # the file's alpha stays: other tensors use it
        blocks = {b["name"]: b for b in rep["fused"][0]["blocks"]}
        self.assertEqual((blocks[Z_N]["alpha"], blocks[Z_N]["scale"]), (8.0, 2.0))
        got = fused_delta(out, FUSED)
        want = np.vstack([16 / 8 * (self.qkv[1] @ self.qkv[0]), 8 / 4 * (self.z[1] @ self.z[0])])
        self.assertLess(np.abs(got - want).max(), 1e-6)
        self.assertLess(LF.verify(self.adapter, out, alphas={"attn_gate": 8}), 1e-6)
        self.assertGreater(LF.verify(self.adapter, out), 1e-3)      # verify checks the scales, not just the shapes
        self.assertEqual(fields(out)["adapter.lora.alpha"], 16.0)

    def test_file_without_alpha_scales_by_one(self):
        ad = write_adapter(self.tmp / "noalpha.gguf", {QKV_N: self.qkv, Z_N: self.z}, alpha=None)
        out = self.tmp / "fused.gguf"
        rep = LF.fuse(ad, self.base, out)
        self.assertEqual([b["fold"] for b in rep["fused"][0]["blocks"]], [1.0, 1.0])
        r, ts = read(out)
        got = arr(ts[FUSED + ".lora_b"]) @ arr(ts[FUSED + ".lora_a"])
        want = np.vstack([self.qkv[1] @ self.qkv[0], self.z[1] @ self.z[0]])
        self.assertLess(np.abs(got - want).max(), 1e-6)
        self.assertNotIn("adapter.lora.alpha", fields(out))

    def test_missing_part_gets_zero_rows(self):
        ad = write_adapter(self.tmp / "gate-only.gguf", {Z_N: self.z})
        out = self.tmp / "fused.gguf"
        rep = LF.fuse(ad, self.base, out)
        (g,) = rep["fused"]
        self.assertEqual(g["rank"], 4)
        self.assertEqual(g["zero_blocks"], [{"name": QKV_N, "rows": QKV, "reason": "no adapter for this part"}])
        got = fused_delta(out, FUSED)
        self.assertEqual(np.abs(got[:QKV]).max(), 0.0)
        self.assertLess(np.abs(got[QKV:] - 16 / 4 * (self.z[1] @ self.z[0])).max(), 1e-6)
        self.assertLess(LF.verify(ad, out), 1e-6)

    def test_missing_part_without_metadata_takes_the_remaining_rows(self):
        base = write_base(self.tmp / "nometa.gguf", metadata=False)
        ad = write_adapter(self.tmp / "qkv-only.gguf", {QKV_N: self.qkv})
        rep = LF.fuse(ad, base, self.tmp / "fused.gguf")
        self.assertEqual(rep["fused"][0]["part_rows"], [QKV, Z])
        self.assertIn("remaining rows", rep["fused"][0]["sizes_from"])
        self.assertLess(rep["max_abs_error"], 1e-6)

    def test_existing_fused_adapter_is_combined_with_parts(self):
        pre = lora(self.rng, QKV + Z, 2)
        ad = write_adapter(self.tmp / "mixed.gguf", {FUSED: pre, QKV_N: self.qkv, Z_N: self.z})
        out = self.tmp / "fused.gguf"
        rep = LF.fuse(ad, self.base, out)
        self.assertEqual(rep["fused"][0]["rank"], 14)
        want = 16 / 2 * (pre[1] @ pre[0]) + np.vstack([16 / 8 * (self.qkv[1] @ self.qkv[0]),
                                                       16 / 4 * (self.z[1] @ self.z[0])])
        self.assertLess(np.abs(fused_delta(out, FUSED) - want).max(), 1e-6)
        self.assertLess(LF.verify(ad, out), 1e-6)

    def test_idempotent_on_an_already_fused_adapter(self):
        once, twice = self.tmp / "once.gguf", self.tmp / "twice.gguf"
        LF.fuse(self.adapter, self.base, once)
        rep = LF.fuse(once, self.base, twice)
        self.assertFalse(rep["changed"])
        self.assertEqual(rep["already_fused"], [FUSED])
        self.assertIn("already fused", rep["note"])
        self.assertEqual(rep["removed"], [])
        self.assertEqual(once.read_bytes(), twice.read_bytes())
        self.assertEqual(LF.verify(once, twice), 0.0)

    def test_dry_run_writes_nothing(self):
        out = self.tmp / "fused.gguf"
        rep = LF.fuse(self.adapter, self.base, out, dry_run=True)
        self.assertFalse(out.exists())
        self.assertEqual(rep["fused"][0]["rank"], 12)
        self.assertNotIn("max_abs_error", rep)
        self.assertEqual((rep["dry_run"], rep["would_refuse"]), (True, []))

    def test_report_file_and_dict(self):
        path, d = self.tmp / "r" / "report.json", {}
        LF.fuse(self.adapter, self.base, self.tmp / "a.gguf", report=path)
        LF.fuse(self.adapter, self.base, self.tmp / "b.gguf", report=d)
        rep = json.loads(path.read_text())
        self.assertEqual(rep["format"], "lora-fuse/1")
        self.assertEqual(rep["fused"][0]["fused_name"], FUSED)
        self.assertTrue(d["verified"])

    def test_f16_and_bf16_adapters_keep_their_type(self):
        for dtype, tol in ((T.F16, 2e-3), (T.BF16, 2e-2)):
            with self.subTest(dtype=dtype.name):
                ad = write_adapter(self.tmp / f"{dtype.name}.gguf", {QKV_N: self.qkv, Z_N: self.z}, dtype=dtype)
                out = self.tmp / f"{dtype.name}-fused.gguf"
                rep = LF.fuse(ad, self.base, out)
                self.assertTrue(rep["verified"], rep["verify_problems"])
                r, ts = read(out)
                self.assertEqual(ts[FUSED + ".lora_a"].tensor_type, dtype)
                self.assertEqual(ts[FUSED + ".lora_b"].tensor_type, dtype)
                self.assertLess(rep["max_rel_error"], tol)

    def test_unknown_fused_tensor_needs_order(self):
        base = write_base(self.tmp / "foo.gguf", extra={"blk.0.foo_bar.weight": (24, D)})
        foo, bar = lora(self.rng, 16, 4), lora(self.rng, 8, 2)
        ad = write_adapter(self.tmp / "foo-lora.gguf", {"blk.0.foo.weight": foo, "blk.0.bar.weight": bar})
        with self.assertRaises(LF.FuseError) as cm:
            LF.fuse(ad, base, self.tmp / "x.gguf")
        msg = str(cm.exception)
        self.assertIn("blk.0.foo.weight: no tensor of that name in the base model", msg)
        self.assertIn("--order foo_bar=", msg)
        self.assertFalse((self.tmp / "x.gguf").exists())
        out = self.tmp / "foo-fused.gguf"
        rep = LF.fuse(ad, base, out, order="foo_bar=foo,bar")
        self.assertEqual(rep["fused"][0]["order_source"], "--order (given by you)")
        self.assertEqual(rep["fused"][0]["part_rows"], [16, 8])
        want = np.vstack([16 / 4 * (foo[1] @ foo[0]), 16 / 2 * (bar[1] @ bar[0])])
        self.assertLess(np.abs(fused_delta(out, "blk.0.foo_bar.weight") - want).max(), 1e-6)
        self.assertLess(LF.verify(ad, out, order="foo_bar=foo,bar"), 1e-6)

    def test_order_override_moves_the_blocks(self):
        out = self.tmp / "rev.gguf"
        rep = LF.fuse(self.adapter, self.base, out, order={"attn_qkv_gate": ["attn_gate", "attn_qkv"]})
        g = rep["fused"][0]
        self.assertEqual((g["order"], g["part_rows"]), (["attn_gate", "attn_qkv"], [Z, QKV]))
        got = fused_delta(out, FUSED)
        self.assertLess(np.abs(got[:Z] - 16 / 4 * (self.z[1] @ self.z[0])).max(), 1e-6)
        self.assertLess(LF.verify(self.adapter, out, order={"attn_qkv_gate": ["attn_gate", "attn_qkv"]}), 1e-6)

    def test_alpha_keys_peft_module_names(self):
        # PEFT alpha_pattern keys are module names; the converter drops them, so they are given here by any name.
        want = np.vstack([16 / 8 * (self.qkv[1] @ self.qkv[0]), 8 / 4 * (self.z[1] @ self.z[0])])
        for key in ("attn_gate", Z_N, "in_proj_z", "linear_attn.in_proj_z", "model.layers.0.linear_attn.in_proj_z",
                    "base_model.model.model.layers.0.linear_attn.in_proj_z.weight",
                    "model.language_model.layers.0.linear_attn.in_proj_z"):
            with self.subTest(key=key):
                out = self.tmp / "alpha.gguf"
                rep = LF.fuse(self.adapter, self.base, out, alphas={key: 8})
                blocks = {b["name"]: b for b in rep["fused"][0]["blocks"]}
                self.assertEqual((blocks[Z_N]["alpha"], blocks[QKV_N]["alpha"]), (8.0, 16.0))
                self.assertIn(rep["alphas"][key]["applies_to"], ("attn_gate", Z_N))
                self.assertLess(np.abs(fused_delta(out, FUSED) - want).max(), 1e-6)
                self.assertTrue(rep["verified"], rep["verify_problems"])
                self.assertLess(LF.verify(self.adapter, out, alphas={key: 8}), 1e-6)

    def test_alpha_keys_that_match_no_fused_part_are_refused(self):
        # Each of these would silently do nothing: attn_q isn't fused here (copied unchanged, llama.cpp scales it
        # by the file's alpha), typo_gate is a typo, layer 1 has no DeltaNet gate, ssm_alpha has no adapter.
        for key in ("attn_q", "q_proj", "typo_gate", "model.layers.1.linear_attn.in_proj_z", "ssm_alpha",
                    "in_proj_.*"):
            for dry in (False, True):
                with self.subTest(key=key, dry_run=dry):
                    out = self.tmp / "unused.gguf"
                    with self.assertRaises(LF.FuseError) as cm:
                        LF.fuse(self.adapter, self.base, out, alphas={key: 8}, dry_run=dry)
                    msg = str(cm.exception)
                    self.assertIn("would have no effect", msg)
                    self.assertIn(key, msg)
                    self.assertIn("Parts fused here: attn_gate, attn_qkv", msg)
                    self.assertFalse(out.exists())
        with self.assertRaises(LF.FuseError) as cm:                     # two names for one part, two values
            LF.fuse(self.adapter, self.base, self.tmp / "x.gguf", alphas={"in_proj_z": 8, "attn_gate": 4})
        self.assertIn("both mean attn_gate", str(cm.exception))
        with self.assertRaises(LF.FuseError):
            LF.plan(self.adapter, self.base, alphas={"attn_gate": "eight"})
        # verify() holds an unused key against the file too.
        out = self.tmp / "fused.gguf"
        LF.fuse(self.adapter, self.base, out)
        det = LF.verify_details(self.adapter, out, alphas={"attn_q": 8})
        self.assertFalse(det["ok"])
        self.assertTrue(any("would have no effect" in p for p in det["problems"]), det["problems"])
        with self.assertRaises(LF.FuseError):
            LF.verify(self.adapter, out, alphas={"attn_q": 8})

    def test_fuse_qkv_base_with_gated_q_and_two_zero_blocks(self):
        # convert_hf_to_gguf.py --fuse-qkv on a gated-attention layer: attn_qkv = [q and its gate | k | v] =
        # 2 * 4 heads * 8 + 2 * 8 + 2 * 8 = 64 + 16 + 16 rows. The adapter has only q (blk.1.attn_q, 64 rows), so
        # k and v get zero blocks whose sizes only the metadata can give.
        base = write_base(self.tmp / "fuseqkv.gguf", drop=["blk.1.attn_q.weight", "blk.1.attn_k.weight",
                                                            "blk.1.attn_v.weight"],
                          extra={"blk.1.attn_qkv.weight": (96, D)})
        f = next(x for x in LF.inspect_base(base)["fused"] if x["fused_name"] == "blk.1.attn_qkv.weight")
        self.assertEqual((f["part_rows"], f["sizes_from"]), ([64, 16, 16], "metadata (attn_q_gated + attn_k + attn_v)"))
        out = self.tmp / "q-fused.gguf"
        rep = LF.fuse(self.adapter, base, out)
        self.assertTrue(rep["verified"] and rep["loads_on_base"], rep["verify_problems"])
        g = next(x for x in rep["fused"] if x["fused_name"] == "blk.1.attn_qkv.weight")
        self.assertEqual((g["part_rows"], g["rank"]), ([64, 16, 16], 8))
        self.assertEqual([z["name"] for z in g["zero_blocks"]], ["blk.1.attn_k.weight", "blk.1.attn_v.weight"])
        got = fused_delta(out, "blk.1.attn_qkv.weight")
        self.assertEqual(np.abs(got[64:]).max(), 0.0)
        self.assertLess(np.abs(got[:64] - 16 / 8 * (self.q1[1] @ self.q1[0])).max(), 1e-6)
        self.assertLess(LF.verify(self.adapter, out, base_gguf=base), 1e-6)
        with self.assertRaises(LF.FuseError) as cm:              # two parts had no adapter: their rows need the base
            LF.verify(self.adapter, out)
        self.assertIn("pass base_gguf", str(cm.exception))

    def test_fuse_qkv_base_with_all_three_parts(self):
        base = write_base(self.tmp / "fuseqkv.gguf", drop=["blk.1.attn_q.weight", "blk.1.attn_k.weight",
                                                            "blk.1.attn_v.weight"],
                          extra={"blk.1.attn_qkv.weight": (32 + 16 + 16, D)})
        q, k, v = lora(self.rng, 32, 4), lora(self.rng, 16, 2), lora(self.rng, 16, 2)
        ad = write_adapter(self.tmp / "qkv.gguf", {"blk.1.attn_q.weight": q, "blk.1.attn_k.weight": k,
                                                   "blk.1.attn_v.weight": v})
        out = self.tmp / "qkv-fused.gguf"
        rep = LF.fuse(ad, base, out)
        (g,) = rep["fused"]
        self.assertEqual((g["part_rows"], g["sizes_from"]), ([32, 16, 16], "metadata (attn_q + attn_k + attn_v)"))
        want = np.vstack([16 / 4 * (q[1] @ q[0]), 16 / 2 * (k[1] @ k[0]), 16 / 2 * (v[1] @ v[0])])
        self.assertLess(np.abs(fused_delta(out, "blk.1.attn_qkv.weight") - want).max(), 1e-6)
        self.assertTrue(rep["verified"], rep["verify_problems"])

    def test_hyper_connection_parts_are_fused(self):
        hc = {"blk.0.hc_attn_down_inject.weight": (6, D), "blk.0.hc_ffn_down_inject.weight": (6, D)}
        base = write_base(self.tmp / "hc.gguf", extra=hc)
        down, inject, ffn_inject = lora(self.rng, 4, 2), lora(self.rng, 2, 2), lora(self.rng, 2, 1)
        ad = write_adapter(self.tmp / "hc-lora.gguf", {"blk.0.hc_attn_down.weight": down,
                                                       "blk.0.hc_attn_inject.weight": inject,
                                                       "blk.0.hc_ffn_inject.weight": ffn_inject})
        out = self.tmp / "hc-fused.gguf"
        rep = LF.fuse(ad, base, out)
        self.assertTrue(rep["verified"] and rep["loads_on_base"], rep["verify_problems"])
        groups = {g["fused_name"]: g for g in rep["fused"]}
        self.assertEqual(set(groups), set(hc))
        self.assertEqual(groups["blk.0.hc_ffn_down_inject.weight"]["zero_blocks"][0]["rows"], 4)
        want = np.vstack([16 / 2 * (down[1] @ down[0]), 16 / 2 * (inject[1] @ inject[0])])
        self.assertLess(np.abs(fused_delta(out, "blk.0.hc_attn_down_inject.weight") - want).max(), 1e-6)
        got = fused_delta(out, "blk.0.hc_ffn_down_inject.weight")
        self.assertEqual(np.abs(got[:4]).max(), 0.0)
        self.assertLess(np.abs(got[4:] - 16 / 1 * (ffn_inject[1] @ ffn_inject[0])).max(), 1e-6)

    def test_next_step_quotes_paths(self):
        where = self.tmp / "my models; v2"
        where.mkdir()
        base = Path(shutil.copy(self.base, where / "base.gguf"))
        out = where / "fused lora.gguf"
        rep = LF.fuse(self.adapter, base, out)
        cmd = rep["next_step"].split("llama-server", 1)[1].split("  (", 1)[0]
        self.assertEqual(shlex.split(cmd), ["-m", str(base), "--lora", str(out)])


# ====================================================================================== refusals


class RefuseTest(Base):
    def assertRefused(self, adapter, *needles, base=None, **kw):
        out = self.tmp / "refused.gguf"
        with self.assertRaises(LF.FuseError) as cm:
            LF.fuse(adapter, base or self.base, out, **kw)
        for n in needles:
            self.assertIn(n, str(cm.exception))
        self.assertFalse(out.exists())
        return str(cm.exception)

    def test_part_rows_disagree_with_metadata(self):
        ad = write_adapter(self.tmp / "bad.gguf", {QKV_N: lora(self.rng, 30, 8), Z_N: self.z})
        msg = self.assertRefused(ad, FUSED, "blk.0.attn_qkv.weight.lora_b gives 30 rows", "32 of the 48 rows")
        self.assertIn("another model", msg)

    def test_part_rows_dont_add_up_without_metadata(self):
        base = write_base(self.tmp / "nometa.gguf", metadata=False)
        ad = write_adapter(self.tmp / "bad.gguf", {QKV_N: lora(self.rng, 30, 8), Z_N: self.z})
        self.assertRefused(ad, FUSED, "30 + 16 = 46 rows", "has 48", base=base)

    def test_inputs_dont_match(self):
        ad = write_adapter(self.tmp / "bad.gguf", {QKV_N: self.qkv, Z_N: lora(self.rng, Z, 4, cols=D - 1)})
        self.assertRefused(ad, "blk.0.attn_gate.weight.lora_a takes 31 inputs, the base tensor takes 32")

    def test_rank_halves_dont_match(self):
        a, _ = self.qkv
        ad = write_adapter(self.tmp / "bad.gguf", {QKV_N: (a, self.rng.standard_normal((QKV, 6))), Z_N: self.z})
        self.assertRefused(ad, "lora_a has rank 8 but lora_b has rank 6")

    def test_arch_mismatch(self):
        ad = write_adapter(self.tmp / "llama.gguf", {QKV_N: self.qkv}, arch="llama")
        self.assertRefused(ad, "'llama'", "'qwen4exp'", "arch mismatch")

    def test_not_an_adapter(self):
        self.assertRefused(self.base, "not 'adapter'")
        self.assertRefused(self.adapter, "is an adapter, not a base model", base=self.adapter)

    def test_out_cannot_overwrite_an_input(self):
        with self.assertRaises(LF.FuseError):
            LF.fuse(self.adapter, self.base, self.adapter)
        with self.assertRaises(LF.FuseError):
            LF.fuse(self.adapter, self.base, self.base)

    def test_other_tensors_checked_like_llama_cpp(self):
        ad = write_adapter(self.tmp / "q.gguf", {QKV_N: self.qkv, Z_N: self.z,
                                                 "blk.1.attn_q.weight": lora(self.rng, 60, 8)})
        self.assertRefused(ad, "blk.1.attn_q.weight: lora_b gives 60 outputs but the base tensor has 64 rows")
        rep = LF.fuse(ad, self.base, self.tmp / "loose.gguf", strict=False)
        self.assertEqual(len(rep["problems"]), 1)
        self.assertLess(rep["max_abs_error"], 1e-6)
        self.assertTrue(rep["verified"], rep["verify_problems"])    # the fusing is right; the problem was accepted
        self.assertFalse(rep["loads_on_base"])                       # ... and still reported
        self.assertEqual(rep["verify_problems"], rep["problems"])

    def test_expert_adapters_are_not_fused(self):
        a3 = self.rng.standard_normal((2, 8, D))
        b3 = self.rng.standard_normal((2, QKV, 8))
        ad = write_adapter(self.tmp / "exp.gguf", {QKV_N: (a3, b3), Z_N: self.z})
        self.assertRefused(ad, "3-D (expert) adapter")

    def test_missing_files(self):
        with self.assertRaises(LF.FuseError):
            LF.fuse(self.tmp / "nope.gguf", self.base, self.tmp / "o.gguf")
        with self.assertRaises(LF.FuseError):
            LF.fuse(self.adapter, self.tmp / "nope.gguf", self.tmp / "o.gguf")

    def test_verify_in_small_row_chunks_and_catches_a_wrong_fused_delta(self):
        out = self.tmp / "fused.gguf"
        LF.fuse(self.adapter, self.base, out)
        with mock.patch.object(LF, "ROW_CHUNK", 7):              # chunks that straddle the qkv / gate boundary
            self.assertLess(LF.verify(self.adapter, out), 1e-6)
        r, ts = read(out)
        names = ("blk.1.attn_q.weight", FUSED, "blk.0.ssm_out.weight")
        pairs = {n: (arr(ts[n + ".lora_a"]), arr(ts[n + ".lora_b"])) for n in names}
        pairs[FUSED][1][40, 2] += 0.5                           # a gate row now leaks into the qkv block's rank
        bad = write_adapter(self.tmp / "bad-fused.gguf", pairs)
        det = LF.verify_details(self.adapter, bad)
        self.assertFalse(det["ok"])
        self.assertTrue(any("differs from the parts" in p for p in det["problems"]), det["problems"])
        self.assertGreater(LF.verify(self.adapter, bad), 1e-2)  # verify() returns the error; it doesn't hide it

    def test_verify_catches_a_tampered_file(self):
        out = self.tmp / "fused.gguf"
        LF.fuse(self.adapter, self.base, out)
        r, ts = read(out)
        pairs = {n: (arr(ts[n + ".lora_a"]), arr(ts[n + ".lora_b"])) for n in ("blk.1.attn_q.weight", FUSED)}
        pairs["blk.1.attn_q.weight"][1][0, 0] += 1.0
        bad = write_adapter(self.tmp / "tampered.gguf", pairs)
        with self.assertRaises(LF.FuseError) as cm:
            LF.verify(self.adapter, bad)
        self.assertIn("changed", str(cm.exception))

    def test_verify_flags_part_adapters_left_next_to_the_fused_pair(self):
        out = self.tmp / "fused.gguf"
        LF.fuse(self.adapter, self.base, out)
        _, ts = read(out)
        pairs = {n: (arr(ts[n + ".lora_a"]), arr(ts[n + ".lora_b"]))
                 for n in ("blk.1.attn_q.weight", FUSED, "blk.0.ssm_out.weight")}
        pairs.update({QKV_N: self.qkv, Z_N: self.z})              # the parts kept: llama.cpp refuses this file
        bad = write_adapter(self.tmp / "leftover.gguf", pairs)
        for base in (self.base, None):
            with self.subTest(base=bool(base)):
                det = LF.verify_details(self.adapter, bad, base_gguf=base)
                self.assertFalse(det["ok"])
                self.assertTrue(any("left next to the fused pair" in p for p in det["problems"]), det["problems"])
                self.assertLess(det["max_abs_error"], 1e-6)          # the fused pair itself is right
                with self.assertRaises(LF.FuseError):
                    LF.verify(self.adapter, bad, base_gguf=base)
        det = LF.verify_details(self.adapter, bad, base_gguf=self.base)
        self.assertEqual(len(det["load_problems"]), 2)
        self.assertTrue(all("does not exist in base model" in p for p in det["load_problems"]))

    def test_verify_with_base_checks_the_file_would_load(self):
        # The UNFUSED adapter "verified" as its own fused file: identical bytes, but llama.cpp refuses it.
        det = LF.verify_details(self.adapter, self.adapter, base_gguf=self.base)
        self.assertFalse(det["ok"])
        self.assertEqual(len(det["load_problems"]), 2)
        for part in (QKV_N, Z_N):
            self.assertTrue(any(p.startswith(part) and f"part of the base's fused {FUSED}" in p
                                for p in det["load_problems"]), det["load_problems"])
        self.assertTrue(LF.verify_details(self.adapter, self.adapter)["ok"])   # without a base it can't tell
        out = self.tmp / "fused.gguf"
        LF.fuse(self.adapter, self.base, out)
        self.assertTrue(LF.verify_details(self.adapter, out, base_gguf=self.base)["ok"])
        llama = write_base(self.tmp / "llama.gguf", arch="llama")
        det = LF.verify_details(self.adapter, out, base_gguf=llama)
        self.assertTrue(any("arch mismatch" in p for p in det["load_problems"]), det["load_problems"])

    def test_dry_run_lists_what_the_real_run_would_refuse(self):
        ad = write_adapter(self.tmp / "q.gguf", {QKV_N: self.qkv, Z_N: self.z,
                                                 "blk.1.attn_q.weight": lora(self.rng, 60, 8)})
        out = self.tmp / "dry.gguf"
        rep = LF.fuse(ad, self.base, out, dry_run=True)
        (why,) = rep["would_refuse"]
        self.assertIn("wouldn't load on this base", why)
        self.assertIn("60 outputs", why)
        self.assertFalse(out.exists())
        self.assertEqual(LF.fuse(ad, self.base, out, dry_run=True, strict=False)["would_refuse"], [])
        rep = LF.fuse(self.adapter, self.base, self.adapter, dry_run=True)
        self.assertTrue(any("is one of the input files" in w for w in rep["would_refuse"]), rep["would_refuse"])
        rep = LF.fuse(self.adapter, self.base, self.tmp, dry_run=True)
        self.assertTrue(any("is a directory" in w for w in rep["would_refuse"]), rep["would_refuse"])

    def test_unreadable_base_and_directory_out(self):
        junk = self.tmp / "junk.gguf"
        junk.write_bytes(b"not a gguf file at all" * 10)
        for call in (lambda: LF.inspect_base(junk), lambda: LF.plan(self.adapter, junk),
                     lambda: LF.fuse(self.adapter, junk, self.tmp / "o.gguf"),
                     lambda: LF.verify(self.adapter, self.adapter, base_gguf=junk)):
            with self.assertRaises(LF.FuseError) as cm:
                call()
            self.assertIn("junk.gguf is not a readable GGUF", str(cm.exception))
        with self.assertRaises(LF.FuseError) as cm:
            LF.inspect_base(self.tmp / "missing.gguf")
        self.assertIn("Can't open the base model: No such GGUF file", str(cm.exception))
        with self.assertRaises(LF.FuseError) as cm:
            LF.fuse(self.adapter, self.base, self.tmp)
        self.assertIn("is a directory", str(cm.exception))
        self.assertEqual(list(self.tmp.glob("*.part")), [])


# ====================================================================================== command line


class CliTest(Base):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = LF.main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    def test_fuse_dry_run_inspect_verify_and_refusal(self):
        out = self.tmp / "cli.gguf"
        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--out", out, "--report", self.tmp / "r.json")
        self.assertEqual(code, 0)
        self.assertTrue(out.exists())
        self.assertTrue(json.loads(so)["verified"])
        self.assertTrue((self.tmp / "r.json").exists())

        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--dry-run")
        self.assertEqual((code, json.loads(so)["fused"][0]["rank"]), (0, 12))

        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--inspect")
        info = json.loads(so)
        self.assertEqual(info["base"]["fused"][0]["fused_name"], FUSED)
        self.assertEqual(info["adapter"]["alpha"], 16.0)

        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--verify", out)
        self.assertEqual((code, json.loads(so)["ok"]), (0, True))

        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--out", self.tmp / "a.gguf",
                                    "--alpha", "attn_gate=8")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(so)["fused"][0]["blocks"][1]["alpha"], 8.0)

        bad = write_adapter(self.tmp / "bad.gguf", {QKV_N: lora(self.rng, 30, 8)})
        code, so, se = self.run_main(bad, "--base", self.base, "--out", self.tmp / "b.gguf")
        self.assertEqual(code, 2)
        self.assertIn("gives 30 rows", se)
        code, _, se = self.run_main(self.adapter, "--base", self.base)
        self.assertEqual(code, 2)
        self.assertIn("--out", se)

    def test_dry_run_exit_code_matches_the_real_run(self):
        ad = write_adapter(self.tmp / "q.gguf", {QKV_N: self.qkv, Z_N: self.z,
                                                 "blk.1.attn_q.weight": lora(self.rng, 60, 8)})
        code, so, se = self.run_main(ad, "--base", self.base, "--dry-run")
        self.assertEqual(code, 2)
        self.assertEqual(len(json.loads(so)["would_refuse"]), 1)    # the plan is still printed, as JSON
        self.assertIn("the real run would refuse", se)
        code, _, se = self.run_main(ad, "--base", self.base, "--out", self.tmp / "real.gguf")
        self.assertEqual(code, 2)
        self.assertIn("wouldn't load", se)
        code, so, _ = self.run_main(ad, "--base", self.base, "--out", self.tmp / "loose.gguf", "--no-strict")
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(so)["loads_on_base"])
        for out in (self.adapter, self.tmp):                        # an input file, a directory
            for extra in (["--dry-run"], []):
                with self.subTest(out=out.name, dry=bool(extra)):
                    code, _, se = self.run_main(self.adapter, "--base", self.base, "--out", out, *extra)
                    self.assertEqual(code, 2, se)

    def test_errors_are_messages_not_tracebacks(self):
        junk = self.tmp / "junk.gguf"
        junk.write_bytes(b"\0" * 64)
        for extra in ([], ["--inspect"], ["--verify", self.adapter]):
            with self.subTest(extra=extra):
                code, _, se = self.run_main(self.adapter, "--base", junk, "--out", self.tmp / "o.gguf", *extra)
                self.assertEqual(code, 2)
                self.assertTrue(se.startswith("lora fuse: junk.gguf is not a readable GGUF"), se)
        code, _, se = self.run_main(self.adapter, "--base", self.base, "--out", self.tmp / "o.gguf",
                                    "--alpha", "typo_gate=8")
        self.assertEqual(code, 2)
        self.assertIn("would have no effect", se)
        code, _, se = self.run_main(self.adapter, "--base", self.base, "--dry-run", "--alpha", "attn_gate=8",
                                    "--alpha", "attn_gate=4")
        self.assertEqual(code, 2)
        self.assertIn("given twice", se)

    def test_peft_alpha_name_and_verify_of_an_unfused_file(self):
        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--out", self.tmp / "a.gguf",
                                    "--alpha", "in_proj_z=8")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(so)["fused"][0]["blocks"][1]["alpha"], 8.0)
        code, so, _ = self.run_main(self.adapter, "--base", self.base, "--verify", self.adapter)
        self.assertEqual(code, 1)                                    # llama.cpp would refuse the unfused file
        self.assertTrue(json.loads(so)["load_problems"])


# ====================================================================================== llama.cpp's own converters


def _heavy_skip_reason() -> str | None:
    root = os.environ.get("PERISCOPE_LLAMA_CPP")
    if not root:
        return "set PERISCOPE_LLAMA_CPP to a llama.cpp checkout to run llama.cpp's converters on a tiny model"
    need = ["convert_hf_to_gguf.py", "convert_lora_to_gguf.py", "conversion/__init__.py", "gguf-py/gguf/__init__.py"]
    missing = [n for n in need if not (Path(root) / n).exists()]
    if missing:
        return f"PERISCOPE_LLAMA_CPP={root} lacks {', '.join(missing)}"
    try:
        for mod in ("torch", "safetensors", "transformers"):
            importlib.import_module(mod)
    except Exception as e:
        return f"needs torch + safetensors + transformers ({e.__class__.__name__}: {e})"
    return None


# Tiny checkpoints small enough for CPU, in two architectures that both get the attn_qkv_gate merge:
# - Qwen3.5 (llama.cpp arch qwen35, conversion/qwen.py Qwen3_5TextModel), a handful of hparams;
# - Qwen4 (arch qwen4exp, conversion/qwen4exp.py Qwen4ExpTextModel): hyper-connections instead of layer norms, the
#   QSA indexer on full-attention layers, no PLE table, one (absent) MTP layer so the converter's MTP wiring is happy.
# Layer 0 is a Gated DeltaNet layer, layer 1 gated full attention. 2 key heads x 8 and 4 value heads x 8: the
# key and value head counts differ, so the converter's V-head reorder runs on the weights and the LoRA too.
_COMMON = {
    "hidden_size": 32, "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
    "full_attention_interval": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
    "intermediate_size": 48, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
    "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "vocab_size": 64,
    "max_position_embeddings": 256, "tie_word_embeddings": False, "torch_dtype": "float32", "eos_token_id": 1,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                        "mrope_section": [1, 1, 0], "mrope_interleaved": True},
}
TINY_QWEN35 = dict(_COMMON, architectures=["Qwen3_5TextModel"], model_type="qwen3_5_text")
TINY_QWEN4EXP = dict(_COMMON, architectures=["Qwen4ExpForCausalLM"], model_type="qwen4exp", hc_count=2,
                     hc_lowrank=4, indexer_n_heads=2, indexer_head_dim=8, indexer_budget=16,
                     indexer_compress_ratio=4, ple_layer_ids=[], mtp_num_hidden_layers=1)

_DRIVER = r"""
# Run one of llama.cpp's converters without a tokenizer (the tiny checkpoint has none). Args: base|merged|lora ...
import sys, json, pathlib
root, mode = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); sys.path.insert(1, root + "/gguf-py")
if mode == "lora":
    sys.argv = ["convert_lora_to_gguf.py", "--base", sys.argv[4], "--outfile", sys.argv[5], "--outtype", "f32",
                sys.argv[3]]
    import runpy
    runpy.run_path(root + "/convert_lora_to_gguf.py", run_name="__main__")
    raise SystemExit(0)
import convert_hf_to_gguf as C
from conversion.base import ModelBase, ModelType
src, out = pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
hp = ModelBase.load_hparams(src, False)
cls = ModelBase.from_model_architecture(hp["architectures"][0], model_type=ModelType.TEXT)
class NoVocab(cls):
    model_arch = cls.model_arch
    def set_vocab(self):
        pass
m = NoVocab(src, C.gguf.LlamaFileType.ALL_F32, out, eager=True)
m.write()
"""


def _tiny_checkpoint(c: dict, gen) -> dict:
    """Random float32 weights for a TINY_* config, named as the Hugging Face checkpoint names them."""
    import torch

    def r(*shape):
        return torch.randn(*shape, generator=gen) * 0.1
    h, kd = c["hidden_size"], c["linear_num_key_heads"] * c["linear_key_head_dim"]
    vh, vd = c["linear_num_value_heads"], c["linear_num_value_heads"] * c["linear_value_head_dim"]
    nq, nkv, hd, ff = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["intermediate_size"]
    qwen4 = c["model_type"] == "qwen4exp"
    w = {"model.embed_tokens.weight": r(c["vocab_size"], h), "lm_head.weight": r(c["vocab_size"], h)}
    if qwen4:
        hc, lr = c["hc_count"], c["hc_lowrank"]

        def mix(p):
            return {p + "hc_norm.weight": r(hc * h), p + "input_mix_weight_down.weight": r(lr, hc * h),
                    p + "input_mix_weight_up.weight": r(hc * h, lr)}
        w.update(mix("model.hyper_connection_mixer."))
    else:
        w["model.norm.weight"] = r(h)
    for il, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{il}."
        w.update({p + "mlp.gate_proj.weight": r(ff, h), p + "mlp.up_proj.weight": r(ff, h),
                  p + "mlp.down_proj.weight": r(h, ff)})
        if qwen4:
            for part in ("attn_hyper_connection.", "mlp_hyper_connection."):
                w.update(mix(p + part))
                w[p + part + "block_inject_weight.weight"] = r(hc, hc * h)
        else:
            w.update({p + "input_layernorm.weight": r(h), p + "post_attention_layernorm.weight": r(h)})
        if kind == "linear_attention":
            la = p + "linear_attn."
            w.update({la + "in_proj_qkv.weight": r(2 * kd + vd, h), la + "in_proj_z.weight": r(vd, h),
                      la + "in_proj_b.weight": r(vh, h), la + "in_proj_a.weight": r(vh, h),
                      la + "conv1d.weight": r(2 * kd + vd, 1, c["linear_conv_kernel_dim"]),
                      la + "A_log": r(vh), la + "dt_bias": r(vh), la + "norm.weight": r(c["linear_value_head_dim"]),
                      la + "out_proj.weight": r(h, vd)})
        else:
            sa = p + "self_attn."
            w.update({sa + "q_proj.weight": r(2 * nq * hd, h), sa + "k_proj.weight": r(nkv * hd, h),
                      sa + "v_proj.weight": r(nkv * hd, h), sa + "o_proj.weight": r(h, nq * hd),
                      sa + "q_norm.weight": r(hd), sa + "k_norm.weight": r(hd)})
            if qwen4:
                ih = c["indexer_head_dim"]
                w.update({sa + "indexer.index_qk_proj.weight": r(c["indexer_n_heads"] * ih + ih, h),
                          sa + "indexer.q_layernorm.weight": r(ih), sa + "indexer.k_layernorm.weight": r(ih)})
    return w


@unittest.skipIf(_heavy_skip_reason(), _heavy_skip_reason() or "")
class LlamaCppConverterTest(unittest.TestCase):
    """The pitfall and the fix end to end, with llama.cpp's own converters on tiny checkpoints made here:
    convert_lora_to_gguf.py writes separate attn_qkv / attn_gate (and ssm_beta) adapters while convert_hf_to_gguf.py
    writes one attn_qkv_gate (and ssm_beta_alpha); after lora_fuse the adapter names only tensors the base has,
    passes llama.cpp's shape check, and each fused delta equals what the converter wrote for the PEFT-merged model
    (merged tensor - base tensor). The PEFT adapter: in_proj_qkv rank 4, in_proj_z rank 2 (rank_pattern), in_proj_b
    rank 2, no adapter on in_proj_a (a zero block), alpha 8."""

    RANKS = {"in_proj_qkv": 4, "in_proj_z": 2, "in_proj_b": 2}
    ALPHA = 8.0

    def make(self, config: dict, alpha_pattern: dict | None = None):
        """Base, PEFT-merged and LoRA GGUFs from llama.cpp's converters. `alpha_pattern` (PEFT) gives some modules
        their own alpha: the merged checkpoint uses it, convert_lora_to_gguf.py drops it."""
        import torch
        from safetensors.torch import save_file
        tmp = Path(tempfile.mkdtemp(prefix="lora-fuse-llama-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        g = torch.Generator().manual_seed(0)
        w = _tiny_checkpoint(config, g)
        la = "model.layers.0.linear_attn."
        lw, merged = {}, dict(w)
        for mod, rank in self.RANKS.items():
            key = la + mod + ".weight"
            a, b = torch.randn(rank, config["hidden_size"], generator=g) * 0.1, \
                torch.randn(w[key].shape[0], rank, generator=g) * 0.1
            lw[f"base_model.model.{la}{mod}.lora_A.weight"] = a
            lw[f"base_model.model.{la}{mod}.lora_B.weight"] = b
            merged[key] = w[key] + (alpha_pattern or {}).get(mod, self.ALPHA) / rank * (b @ a)
        dirs = {n: tmp / n for n in ("base", "merged", "lora")}
        for n, tensors in (("base", w), ("merged", merged)):
            dirs[n].mkdir()
            save_file({k: v.contiguous() for k, v in tensors.items()}, str(dirs[n] / "model.safetensors"))
            (dirs[n] / "config.json").write_text(json.dumps(config))
        dirs["lora"].mkdir()
        save_file(lw, str(dirs["lora"] / "adapter_model.safetensors"))
        (dirs["lora"] / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "r": 4, "lora_alpha": self.ALPHA, "rank_pattern": {"in_proj_z": 2, "in_proj_b": 2},
            "alpha_pattern": dict(alpha_pattern or {}), "target_modules": list(self.RANKS),
            "base_model_name_or_path": str(dirs["base"]), "task_type": "CAUSAL_LM"}))
        (tmp / "driver.py").write_text(_DRIVER)
        files = {n: tmp / f"{n}.gguf" for n in ("base", "merged", "lora", "fused")}
        for mode, args in (("base", (dirs["base"], files["base"])), ("merged", (dirs["merged"], files["merged"])),
                           ("lora", (dirs["lora"], dirs["base"], files["lora"]))):
            self.convert(tmp, mode, *args)
        return files

    def convert(self, tmp, *args):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        p = subprocess.run([sys.executable, "-I", str(tmp / "driver.py"), os.environ["PERISCOPE_LLAMA_CPP"],
                            *map(str, args)], capture_output=True, text=True, timeout=600, cwd=str(tmp), env=env)
        if p.returncode != 0:
            self.fail(f"llama.cpp converter failed ({args[0]}):\n{p.stdout[-3000:]}\n{p.stderr[-6000:]}")

    def check(self, config: dict, arch: str):
        f = self.make(config)
        b = LF.inspect_base(f["base"])
        self.assertEqual(b["arch"], arch)
        ba = "blk.0.ssm_beta_alpha.weight"
        for fused, parts in ((FUSED, (QKV_N, Z_N)), (ba, ("blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"))):
            self.assertIn(fused, b["tensors"])                   # the converter fused the base's parts ...
            entry = next(x for x in b["fused"] if x["fused_name"] == fused)
            self.assertEqual(entry["parts"], list(parts))
            self.assertTrue(entry["sizes_from"].startswith("metadata"), entry)
            for part in parts:
                self.assertNotIn(part, b["tensors"])
        hc = [x for x in b["fused"] if x["kind"] in ("hc_attn_down_inject", "hc_ffn_down_inject")]
        if arch == "qwen4exp":          # the hyper-connection merges, on every layer, sized from the metadata
            self.assertEqual(sorted(x["fused_name"] for x in hc),
                             sorted(f"blk.{il}.{k}.weight" for il in range(config["num_hidden_layers"])
                                    for k in ("hc_attn_down_inject", "hc_ffn_down_inject")))
            for x in hc:
                self.assertEqual(x["part_rows"], [config["hc_lowrank"], config["hc_count"]], x)
                self.assertEqual(x["sizes_from"], "metadata (hc_low_rank + hc_count)")
        else:
            self.assertEqual(hc, [])
        self.assertEqual([n for n in b["notes"] if "don't add up" in n], [])
        a = LF.inspect_adapter(f["lora"])
        self.assertEqual(set(a["pairs"]), {QKV_N, Z_N, "blk.0.ssm_beta.weight"})   # ... but not the LoRA's:
        for name in a["pairs"]:                                                     # llama.cpp refuses this file
            self.assertNotIn(name, b["tensors"])
        det = LF.verify_details(f["lora"], f["lora"], base_gguf=f["base"])         # and --verify says so
        self.assertFalse(det["ok"])
        self.assertEqual(len(det["load_problems"]), 3, det["load_problems"])

        rep = LF.fuse(f["lora"], f["base"], f["fused"])
        self.assertTrue(rep["verified"], rep["verify_problems"])
        self.assertEqual({g["fused_name"] for g in rep["fused"]}, {FUSED, ba})
        fa = LF.inspect_adapter(f["fused"])
        self.assertEqual(set(fa["pairs"]), {FUSED, ba})
        for name, p in fa["pairs"].items():                      # every pair now passes llama-adapter.cpp's checks
            self.assertIn(name, b["tensors"])
            self.assertIsNone(LF._llama_shape_problem(b["tensors"][name], p["a"], p["b"], name))

        # Each fused delta is exactly what llama.cpp's converter wrote for the PEFT-merged model.
        _, tb = read(f["base"])
        _, tm = read(f["merged"])
        for fused in (FUSED, ba):
            want = arr(tm[fused]) - arr(tb[fused])
            got = fused_delta(f["fused"], fused)
            self.assertGreater(np.abs(want).max(), 1e-2)
            self.assertLess(np.abs(got - want).max(), 1e-5, fused)
        alpha_rows = next(g for g in rep["fused"] if g["fused_name"] == ba)["part_rows"][1]
        self.assertEqual(np.abs((arr(tm[ba]) - arr(tb[ba]))[-alpha_rows:]).max(), 0.0)   # in_proj_a: no adapter
        # And the order matters: the other order would be wrong by the size of the delta itself.
        rev = f["fused"].with_name("rev.gguf")
        LF.fuse(f["lora"], f["base"], rev, order={"attn_qkv_gate": ["attn_gate", "attn_qkv"]})
        self.assertGreater(np.abs(fused_delta(rev, FUSED) - (arr(tm[FUSED]) - arr(tb[FUSED]))).max(), 1e-2)

    def test_qwen35(self):
        self.check(TINY_QWEN35, "qwen35")

    def test_qwen4exp(self):
        self.check(TINY_QWEN4EXP, "qwen4exp")

    def test_qwen4exp_alpha_pattern(self):
        # PEFT alpha_pattern gives in_proj_z alpha 2 (the file's alpha is 8). convert_lora_to_gguf.py writes only
        # lora_alpha, so without --alpha the gate rows come out 4x too large; with the PEFT module name as the key
        # the fused delta matches the merged model again.
        f = self.make(TINY_QWEN4EXP, alpha_pattern={"in_proj_z": 2.0})
        self.assertEqual(LF.inspect_adapter(f["lora"])["alpha"], self.ALPHA)     # the converter dropped it
        _, tb = read(f["base"])
        _, tm = read(f["merged"])
        want = arr(tm[FUSED]) - arr(tb[FUSED])
        plain = f["fused"].with_name("plain.gguf")
        LF.fuse(f["lora"], f["base"], plain)
        self.assertGreater(np.abs(fused_delta(plain, FUSED) - want).max(), 1e-2)
        rep = LF.fuse(f["lora"], f["base"], f["fused"], alphas={"in_proj_z": 2.0})
        self.assertTrue(rep["verified"], rep["verify_problems"])
        self.assertEqual(rep["alphas"]["in_proj_z"]["applies_to"], "attn_gate")
        self.assertLess(np.abs(fused_delta(f["fused"], FUSED) - want).max(), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
