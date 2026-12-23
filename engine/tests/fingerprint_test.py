"""Checkpoint fingerprints and the split-aware GGUF reader, on tiny GGUF files written here (no network, no model
downloads).

    cd engine && .venv/bin/python -m unittest tests/fingerprint_test.py -v

Files used: tiny Gemma 3 models from tests/tiny_model.py (same seed, other seed, other shape, big matrices stored as
F16 or Q8_0 instead of F32, a merged-LoRA fine-tune and a "new matrices, old norms" fine-tune that leave the norms
alone), a copy split into two parts, a small hand-made GGUF with an engram table, int64/uint64 metadata and an
F8_E4M3 tensor (a ggml type the PyPI gguf release may not know), and one with empty metadata arrays.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import tiny_model  # noqa: E402
from periscope import gguf_io  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope.gguf_io import GGUFFile, GGUFSet  # noqa: E402
from periscope.packs import fingerprint as F  # noqa: E402
from periscope.vendor import gguf as vgguf  # noqa: E402

T = vgguf.GGMLQuantizationType
V = vgguf.GGUFValueType


# ====================================================================================== fixtures


def write_tiny_gemma_variant(path: str, transform, **kw) -> str:
    """`tiny_model.write_tiny_gemma`, with every tensor passed through `transform(name, array)` on its way into the
    file. `transform` returns the array to write, or `(raw_bytes, ggml_type)` to store it quantized."""
    class VariantWriter(tiny_model.GGUFWriter):
        def add_tensor(self, name, tensor, *a, **k):
            got = transform(name, tensor)
            if isinstance(got, tuple):
                data, qtype = got
                return super().add_tensor(name, data, raw_dtype=qtype)
            return super().add_tensor(name, got, *a, **k)
    orig = tiny_model.GGUFWriter
    tiny_model.GGUFWriter = VariantWriter
    try:
        return tiny_model.write_tiny_gemma(path, **kw)
    finally:
        tiny_model.GGUFWriter = orig


def write_tiny_gemma_typed(path: str, big=np.float16, **kw) -> str:
    """`tiny_model.write_tiny_gemma`, but with every 2-D matrix stored as `big` (F16) instead of F32: the same seed,
    so the same weights at another precision — what two quantizations of one checkpoint look like. 1-D norms stay
    F32, as llama.cpp keeps them in every quantization."""
    return write_tiny_gemma_variant(path, lambda n, t: t.astype(big) if getattr(t, "ndim", 0) == 2 else t, **kw)


def as_q8_0(then=None):
    """A transform storing every 2-D matrix as Q8_0 (after `then`, another transform, if given)."""
    def tf(name, t):
        t = then(name, t) if then else t
        if getattr(t, "ndim", 0) == 2:
            return vgguf.quants.quantize(np.asarray(t, dtype=np.float32), T.Q8_0), tiny_model.GGMLQuantizationType.Q8_0
        return t
    return tf


def merged_lora(rel=0.02, rank=4, seed=42, big=None):
    """A transform adding a rank-`rank` delta B·A to every attention/FFN matrix, `rel` of the matrix's size (2%, a
    typical merged LoRA), and leaving the norms and the embedding alone — the kind of fine-tune the norm tensors can't
    see. `big` stores the result at another float precision."""
    rng = np.random.default_rng(seed)

    def tf(name, t):
        if getattr(t, "ndim", 0) != 2 or not name.startswith("blk."):
            return t
        B = rng.standard_normal((t.shape[0], rank))
        A = rng.standard_normal((rank, t.shape[1]))
        d = B @ A
        out = (t + d * (rel * np.linalg.norm(t) / np.linalg.norm(d))).astype(np.float32)
        return out.astype(big) if big else out
    return tf


def other_matrices(seed=7):
    """A transform replacing every attention/FFN matrix with other random weights while the norms stay: a fine-tune
    that changed the matrices a lot and the norms not at all (worst case for a norms-only check)."""
    rng = np.random.default_rng(seed)
    return lambda name, t: ((rng.standard_normal(t.shape) * 0.08).astype(np.float32)
                            if getattr(t, "ndim", 0) == 2 and name.startswith("blk.") else t)


def _copy_fields(src_reader, w):
    for f in src_reader.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF.") or f.name.startswith("split."):
            continue
        vtype = f.types[0]
        sub = (f.types[1] if len(f.types) > 1 else V.INT32) if vtype == V.ARRAY else None
        w.add_key_value(f.name, f.contents(), vtype, sub_type=sub)


def split_copy(src: str, out_base: str, max_tensors: int) -> list[str]:
    """Write `src` again as a split model (llama.cpp's `-00001-of-0000N.gguf` parts, `split.*` keys in each part),
    at most `max_tensors` tensors per part, with the vendored GGUFWriter. Returns the part paths."""
    r = vgguf.GGUFReader(src)
    w = vgguf.GGUFWriter(out_base, arch=r.fields["general.architecture"].contents(), split_max_tensors=max_tensors)
    _copy_fields(r, w)
    for t in r.tensors:
        w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    base = Path(out_base)
    return sorted(str(p) for p in base.parent.glob(f"{base.stem}-*-of-*.gguf"))


BIG_I64 = [2**62 + 1, -(2**63) + 3, 2**53 + 1, -1]
BIG_U64 = [2**64 - 1, 2**53 + 1, 0]


def write_odd_gguf(path: str) -> str:
    """A small GGUF of a newer architecture: an engram table and per-layer-embedding keys, int64/uint64 metadata that
    a float would round, and one tensor in F8_E4M3."""
    rng = np.random.default_rng(1)
    w = vgguf.GGUFWriter(path, arch="qwen4exp")
    w.add_name("odd")
    w.add_string("general.basename", "Odd")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "default")
    w.add_array("tokenizer.ggml.tokens", ["a", "b", "c", "ab"])
    w.add_array("tokenizer.ggml.token_type", [1, 1, 1, 1])
    w.add_array("tokenizer.ggml.merges", ["a b"])
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_key_value("qwen4exp.engram.token_map", list(range(100)), V.ARRAY, sub_type=V.UINT32)   # long: hashed
    w.add_key_value("qwen4exp.ple.head_offsets", BIG_U64, V.ARRAY, sub_type=V.UINT64)
    w.add_uint32("qwen4exp.attention.sample_count", 7)          # "sample" holds "ple": must not count as engram
    w.add_key_value("periscope.test.i64", BIG_I64, V.ARRAY, sub_type=V.INT64)
    w.add_key_value("periscope.test.u64", BIG_U64, V.ARRAY, sub_type=V.UINT64)
    w.add_uint64("periscope.test.u64_scalar", 2**64 - 2)
    w.add_tensor("token_embd.weight", rng.standard_normal((4, 32)).astype(np.float32))
    w.add_tensor("output_norm.weight", np.ones(32, dtype=np.float32))
    w.add_tensor("blk.0.attn_norm.weight", np.ones(32, dtype=np.float32))
    w.add_tensor("blk.0.engram_kv.weight", rng.standard_normal((64, 32)).astype(np.float32))
    w.add_tensor("blk.0.ple_key.weight", rng.standard_normal((16, 32)).astype(np.float32))
    w.add_tensor("blk.0.ffn_up.weight", rng.integers(0, 0x7E, size=(48, 32), dtype=np.uint8), raw_dtype=T.F8_E4M3)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


def write_empty_arrays_gguf(path: str) -> str:
    """A GGUF with empty metadata arrays (as some Ollama GGUFs have, and as write_edited_gguf copies into exports),
    written with gguf_io._Writer. Key lengths matter to the bug this guards against: 'abcdefgh' is 8 characters
    (the number of GGUFValueType.STRING) and 'ab.c' 4 (INT32)."""
    w = gguf_io._Writer(path, arch="llama")
    w.add_name("empty")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", ["a", "b"])
    w.add_key_value("tokenizer.ggml.merges", [], V.ARRAY, sub_type=V.STRING)
    w.add_key_value("tokenizer.ggml.token_type", [], V.ARRAY, sub_type=V.INT32)
    w.add_key_value("llama.engram.empty", [], V.ARRAY, sub_type=V.UINT64)
    w.add_key_value("abcdefgh", [], V.ARRAY, sub_type=V.UINT64)
    w.add_key_value("ab.c", [], V.ARRAY, sub_type=V.STRING)
    w.add_key_value("periscope.test.f32s", [], V.ARRAY, sub_type=V.FLOAT32)
    w.add_tensor("output_norm.weight", np.ones(8, dtype=np.float32))
    w.add_tensor("token_embd.weight", np.ones((2, 8), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-fp-"))
        d = cls.tmp
        cls.a = tiny_model.write_tiny_gemma(str(d / "tiny-a.gguf"), seed=0, name="tiny-a")
        cls.a_again = tiny_model.write_tiny_gemma(str(d / "tiny-a-again.gguf"), seed=0, name="tiny-a")   # rewritten
        cls.a_copy = str(d / "tiny-a-copy.gguf")
        shutil.copyfile(cls.a, cls.a_copy)
        cls.a_f16 = write_tiny_gemma_typed(str(d / "tiny-a-f16.gguf"), seed=0, name="tiny-a")           # same weights, F16
        cls.a2 = tiny_model.write_tiny_gemma(str(d / "tiny-a2.gguf"), seed=7, name="tiny-a2")            # same shapes
        cls.b = tiny_model.write_tiny_gemma(str(d / "tiny-b.gguf"), layers=3, d_model=48, ffn=72, heads=4, kv_heads=2,
                                            head_dim=12, seed=3, name="tiny-b")                         # other shapes
        cls.a_q8 = write_tiny_gemma_variant(str(d / "tiny-a-q8.gguf"), as_q8_0(), seed=0, name="tiny-a")    # Q8_0
        cls.lora = write_tiny_gemma_variant(str(d / "tiny-a-lora.gguf"), merged_lora(), seed=0, name="tiny-a")
        cls.lora_f16 = write_tiny_gemma_variant(str(d / "tiny-a-lora-f16.gguf"), merged_lora(big=np.float16), seed=0,
                                                name="tiny-a")
        cls.remat = write_tiny_gemma_variant(str(d / "tiny-a-remat.gguf"), other_matrices(), seed=0, name="tiny-a")
        cls.remat_q8 = write_tiny_gemma_variant(str(d / "tiny-a-remat-q8.gguf"), as_q8_0(other_matrices()), seed=0,
                                                name="tiny-a")
        (d / "split").mkdir()
        cls.parts = split_copy(cls.a, str(d / "split" / "tiny-a.gguf"), max_tensors=30)
        cls.odd = write_odd_gguf(str(d / "odd.gguf"))
        cls.empty = write_empty_arrays_gguf(str(d / "empty.gguf"))

    @classmethod
    def tearDownClass(cls):
        F.clear_memory_cache()
        shutil.rmtree(cls.tmp, ignore_errors=True)


# ====================================================================================== the reader


class GGUFSetTest(Base):
    def test_vendored_gguf_is_used(self):
        self.assertTrue(gguf_io.GGUF_SOURCE.startswith("vendored llama.cpp b12973"), gguf_io.GGUF_SOURCE)
        self.assertIs(gguf_io.GGUFReader, vgguf.GGUFReader)
        self.assertIs(gguf_io.import_gguf(), vgguf)
        self.assertIs(vgguf.metadata.gguf, vgguf, "the vendored copy never reaches for the installed package")

    def test_single_file(self):
        gf = GGUFFile.open(self.a)
        with GGUFSet.open(self.a) as g:
            self.assertEqual([str(p) for p in g.paths], [self.a])
            self.assertEqual(g.arch(), "gemma3")
            self.assertEqual(g.field("general.name"), "tiny-a")
            self.assertEqual(g.field("gemma3.block_count"), 4)
            self.assertIsNone(g.field("no.such.key", None))
            with self.assertRaises(KeyError):
                g.field("no.such.key")
            self.assertIn("tokenizer.ggml.pre", g)
            self.assertNotIn("no.such.key", g)
            self.assertEqual(g.files(), [{"name": "tiny-a.gguf", "size": os.path.getsize(self.a)}])
            self.assertEqual(g.warnings, [])
            self.assertEqual(set(g.tensors), set(gf.tensors))
            q = g.tensors["blk.0.attn_q.weight"]
            self.assertEqual((q.shard, q.ggml_type, q.shape, q.n_bytes, q.name), (0, T.F32, (64, 64), 64 * 64 * 4,
                                                                                  "blk.0.attn_q.weight"))
            self.assertEqual(list(q.shape), gf.tensors["blk.0.attn_q.weight"].shape, "ggml order, as TensorInfo")
            # Raw bytes are a memory-mapped slice of the file, exactly the tensor's data.
            raw = g.tensor_bytes("blk.0.attn_q.weight")
            self.assertIsInstance(raw, np.memmap)
            np.testing.assert_array_equal(raw.view(np.float32).reshape(64, 64), gf.load("blk.0.attn_q.weight"))
            self.assertEqual(bytes(g.tensor_bytes("blk.0.attn_q.weight", 4, 8)), bytes(raw[4:12]))
            self.assertEqual(g.row_bytes("blk.0.attn_q.weight"), 64 * 4)
            for start, n in ((-1, 4), (0, q.n_bytes + 1), (q.n_bytes - 2, 4)):
                with self.assertRaises(ValueError, msg="out-of-range reads raise rather than return less"):
                    g.tensor_bytes("blk.0.attn_q.weight", start, n)
        self.assertEqual(g.tensors, {}, "closed on leaving the with block")
        with GGUFSet.open(self.a_f16) as g:
            self.assertEqual(g.tensors["blk.0.attn_q.weight"].ggml_type, T.F16)
            self.assertEqual(g.row_bytes("blk.0.attn_q.weight"), 64 * 2)
            self.assertEqual(g.tensors["blk.0.attn_norm.weight"].ggml_type, T.F32)

    def test_split_model_opens_as_one(self):
        self.assertEqual([Path(p).name for p in self.parts], ["tiny-a-00001-of-00002.gguf", "tiny-a-00002-of-00002.gguf"])
        with GGUFSet.open(self.a) as one, GGUFSet.open(self.parts[1]) as g:    # any part opens all of them
            self.assertEqual([str(p) for p in g.paths], self.parts)
            self.assertEqual(g.warnings, [])
            self.assertEqual(set(g.tensors), set(one.tensors), "the merged index holds every part's tensors")
            self.assertEqual({t.shard for t in g.tensors.values()}, {0, 1})
            self.assertEqual(sum(1 for t in g.tensors.values() if t.shard == 0), 30)
            later = next(n for n, t in g.tensors.items() if t.shard == 1)
            self.assertEqual(g.tensors[later].shape, one.tensors[later].shape)
            self.assertEqual(bytes(g.tensor_bytes(later)), bytes(one.tensor_bytes(later)))
            self.assertEqual(g.field("tokenizer.ggml.tokens"), one.field("tokenizer.ggml.tokens"))
            self.assertEqual(g.field("split.count"), 2)
            self.assertEqual(len(g.files()), 2)
        # A split and an unsplit copy of the same model are the same checkpoint.
        self.assertEqual(F.lineage(F.fingerprint(self.parts[0]), F.fingerprint(self.a)), "identical")
        self.assertEqual(len(F.fingerprint(self.parts[0])["files"]), 2)

    def test_split_model_with_a_missing_part(self):
        d = self.tmp / "half"
        d.mkdir()
        shutil.copyfile(self.parts[0], d / Path(self.parts[0]).name)
        with self.assertRaises(FileNotFoundError) as cm:
            GGUFSet.open(d / Path(self.parts[0]).name)
        self.assertIn("tiny-a-00002-of-00002.gguf", str(cm.exception))
        # A part renamed out of the pattern opens alone, with a warning (not silently as if it were the whole model).
        lone = d / "renamed.gguf"
        shutil.copyfile(self.parts[0], lone)
        with GGUFSet.open(lone) as g:
            self.assertEqual(len(g.tensors), 30)
            self.assertTrue(any("2-part split model" in w for w in g.warnings), g.warnings)
        self.assertTrue(any("2-part split" in n for n in F.fingerprint(lone)["notes"]))

    def test_field_raw_keeps_int64_exact(self):
        self.assertNotEqual(int(float(2**53 + 1)), 2**53 + 1, "why it matters: a float64 can't hold these")
        with GGUFSet.open(self.odd) as g:
            i64, u64 = g.field_raw("periscope.test.i64"), g.field_raw("periscope.test.u64")
            self.assertEqual(i64.dtype, np.int64)
            self.assertEqual(u64.dtype, np.uint64)
            self.assertEqual([int(x) for x in i64], BIG_I64)
            self.assertEqual([int(x) for x in u64], BIG_U64)
            s = g.field_raw("periscope.test.u64_scalar")
            self.assertIsInstance(s, np.uint64)
            self.assertEqual(int(s), 2**64 - 2)
            self.assertEqual(g.field("periscope.test.i64"), BIG_I64, "decoded values are exact Python ints too")
            self.assertEqual(g.field_raw("tokenizer.ggml.tokens"), [b"a", b"b", b"c", b"ab"])
            self.assertEqual(g.field_raw("tokenizer.ggml.pre"), b"default")
            self.assertEqual(g.field_raw("qwen4exp.ple.ngram_size").dtype, np.uint32)
            with self.assertRaises(KeyError):
                g.field_raw("no.such.key")

    def test_empty_metadata_arrays(self):
        # An empty array stores only its element type and a length of 0. The element type must come from the right
        # place in the reader's parts, whatever the key's length.
        with GGUFSet.open(self.empty) as g:
            self.assertEqual(g.field_raw("tokenizer.ggml.merges"), [])
            self.assertEqual(g.field_raw("ab.c"), [], "an empty STRING[] under a 4-character key")
            for key, dtype in (("tokenizer.ggml.token_type", np.int32), ("llama.engram.empty", np.uint64),
                               ("abcdefgh", np.uint64), ("periscope.test.f32s", np.float32)):
                raw = g.field_raw(key)
                self.assertIsInstance(raw, np.ndarray, key)
                self.assertEqual((raw.dtype, raw.size), (np.dtype(dtype), 0), key)
        # A copy says the same of them. (llama.cpp refuses a model whose empty list of merges is said to hold numbers.)
        copy = str(self.tmp / "empty-copy.gguf")
        gguf_io.write_edited_gguf(GGUFFile.open(self.empty), copy, {})
        was, now = (vgguf.GGUFReader(p).fields for p in (self.empty, copy))
        lists = {k: gguf_io.item_type(f) for k, f in was.items() if f.types[0] == V.ARRAY}
        self.assertEqual((lists["tokenizer.ggml.merges"], lists["abcdefgh"], lists["ab.c"], lists["tokenizer.ggml.tokens"]),
                         (V.STRING, V.UINT64, V.STRING, V.STRING))
        self.assertEqual({k: gguf_io.item_type(f) for k, f in now.items() if f.types[0] == V.ARRAY}, lists)
        fp = F.fingerprint(self.empty)
        self.assertEqual(fp["engram"], {"tensors": [], "keys": {"llama.engram.empty": []}})
        self.assertEqual(fp["notes"], [n for n in fp["notes"] if "tokenizer" not in n], "the tokenizer hashed without complaint")
        json.dumps(fp)

    def test_newer_ggml_type(self):
        with GGUFSet.open(self.odd) as g:
            t = g.tensors["blk.0.ffn_up.weight"]
            self.assertEqual(t.ggml_type, T.F8_E4M3)
            self.assertEqual((t.shape, t.n_bytes, g.row_bytes(t.name)), ((32, 48), 48 * 32, 32))
        try:
            import gguf as pypi
        except ImportError:
            self.skipTest("no installed gguf package to compare with")
        if "F8_E4M3" in pypi.GGMLQuantizationType.__members__:
            self.skipTest("the installed gguf already knows F8_E4M3")
        with self.assertRaises(ValueError, msg="the reason for vendoring: PyPI's reader can't open this file"):
            pypi.GGUFReader(self.odd)


# ====================================================================================== fingerprints and lineage


class FingerprintTest(Base):
    def test_shape_of_a_fingerprint(self):
        F.clear_memory_cache()
        fp = F.fingerprint(self.a)
        self.assertRegex(fp["id"], r"^gemma3:[0-9a-f]{12}$")
        self.assertEqual(fp["format"], F.FORMAT)
        self.assertEqual(fp["arch"], "gemma3")
        self.assertEqual(fp["files"], [{"name": "tiny-a.gguf", "size": os.path.getsize(self.a)}])
        for k in ("tokenizer_sha", "shapes_sha", "dims_sha", "sample_sha", "weights_hint"):
            self.assertRegex(fp[k], r"^[0-9a-f]{64}$", k)
        import hashlib
        self.assertEqual(fp["id"].split(":")[1],
                         hashlib.sha256((fp["tokenizer_sha"] + fp["shapes_sha"] + fp["sample_sha"]).encode()).hexdigest()[:12])
        self.assertEqual(fp["weights_hint_tensors"], ["output_norm.weight", "blk.0.attn_norm.weight", "blk.3.attn_norm.weight"])
        self.assertEqual(fp["general"], {"name": "tiny-a", "basename": None, "size_label": None, "finetune": None, "version": None})
        self.assertEqual(fp["tensor_types"], {"F32": 54})
        self.assertEqual((fp["n_tensors"], fp["sampled"]["probed"], len(fp["sampled"]["wide"])), (54, 54, F.SAMPLE_TENSORS))
        self.assertIsNone(fp["engram"])
        self.assertEqual(fp["notes"], [])
        # The matrix sample: a projection from the first, middle and last block, a different kind in each, and 64
        # values from one row of each — exactly the weights in the file.
        ws = fp["weights_sample"]
        self.assertEqual([t["name"] for t in ws["tensors"]], ["blk.0.attn_q.weight", "blk.2.attn_v.weight", "blk.3.ffn_down.weight"])
        self.assertEqual([(t["type"], t["n"]) for t in ws["tensors"]], [("F32", 64)] * 3)
        gf = GGUFFile.open(self.a)
        for t in ws["tensors"]:
            W = gf.load(t["name"])                       # numpy order: rows, then the row's elements (ne0)
            cols = np.round(np.linspace(0, W.shape[1] - 1, 64)).astype(int) if W.shape[1] > 64 else np.arange(W.shape[1])
            np.testing.assert_array_equal(F._sample_values(t), W[t["row"], cols])
        json.dumps(fp)   # plain JSON, ready for a pack's compiled/ folder or a strand
        F.clear_memory_cache()
        again = F.fingerprint(self.a)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(fp, sort_keys=True), "deterministic")

    def test_identical(self):
        fa = F.fingerprint(self.a)
        for other in (self.a_copy, self.a_again):
            fo = F.fingerprint(other)
            self.assertEqual(fo["id"], fa["id"])
            self.assertEqual(F.lineage(fa, fo), "identical")
        self.assertEqual(F.lineage(fa, fa), "identical")

    def test_same_base_another_quantization(self):
        fa, fq = F.fingerprint(self.a), F.fingerprint(self.a_f16)
        self.assertNotEqual(fa["id"], fq["id"])
        self.assertEqual(fa["dims_sha"], fq["dims_sha"])
        self.assertNotEqual(fa["shapes_sha"], fq["shapes_sha"])
        self.assertEqual(fa["tokenizer_sha"], fq["tokenizer_sha"])
        self.assertEqual(fa["weights_hint"], fq["weights_hint"], "the F32 norms are the same in both")
        self.assertEqual(fq["tensor_types"], {"F16": 29, "F32": 25}, "28 matrices + token_embd; 24 + 1 norms")
        info = F.explain_lineage(fa, fq)
        self.assertEqual(info["lineage"], "same-base")
        self.assertIn("another quantization", info["reason"])
        self.assertEqual((info["checks"]["types"], info["checks"]["weights_hint"]), (False, True))
        # F16 is a rounding of the F32 values, so the matrix sample agrees exactly (to the last rounding step).
        self.assertEqual((info["checks"]["matrices"], info["checks"]["matrices_exact"]), (True, True))
        self.assertIn("last rounding step", info["reason"])
        self.assertNotIn("can't be ruled out", info["reason"])

    def test_same_base_quantized(self):
        # Q8_0 changes every matrix value a little: the sample agrees within the noise Q8_0 explains, and the reason
        # says what that precision can't tell apart.
        fa, f8, fq = F.fingerprint(self.a), F.fingerprint(self.a_q8), F.fingerprint(self.a_f16)
        self.assertEqual(f8["tensor_types"], {"F32": 25, "Q8_0": 29})
        self.assertEqual([t["type"] for t in f8["weights_sample"]["tensors"]], ["Q8_0"] * 3)
        for other in (fa, fq):
            info = F.explain_lineage(f8, other)
            self.assertEqual(info["lineage"], "same-base", info["reason"])
            self.assertEqual((info["checks"]["matrices"], info["checks"]["matrices_exact"]), (True, False))
            self.assertIn("quantization noise", info["reason"])
            self.assertIn("merged LoRA) can't be ruled out", info["reason"])
        # The sampled values really are within a fraction of Q8_0's tolerance of the originals.
        a8 = F._sample_values(f8["weights_sample"]["tensors"][0])
        a32 = F._sample_values(fa["weights_sample"]["tensors"][0])
        tol = F.MATRIX_SAFETY * F._quant_noise("Q8_0")
        self.assertLess(np.linalg.norm(a8 - a32) / np.linalg.norm(a32), tol / 3)

    def test_merged_lora_and_new_matrices_are_not_the_same_base(self):
        # Fine-tunes that leave the norms alone: weights_hint matches, but the weights differ. None of them may be
        # called 'same-base' (a delta fitted on tiny-a would load on them and push the wrong weights).
        fa = F.fingerprint(self.a)
        for path, why in ((self.lora, "a merged LoRA, all F32"), (self.lora_f16, "a merged LoRA stored as F16"),
                          (self.remat, "new matrices, old norms, all F32"),
                          (self.remat_q8, "new matrices, old norms, stored as Q8_0")):
            fo = F.fingerprint(path)
            self.assertEqual(fo["weights_hint"], fa["weights_hint"], f"{why}: the norms really are untouched")
            info = F.explain_lineage(fa, fo)
            self.assertEqual(info["lineage"], "same-shape", f"{why}: {info['reason']}")
            self.assertIs(info["checks"]["matrices"], False, why)
            self.assertEqual(F.lineage(fo, fa), "same-shape", "symmetric")
        info = F.explain_lineage(fa, F.fingerprint(self.lora))
        self.assertTrue(info["checks"]["types"] and info["checks"]["matrices_exact"])
        self.assertIn("rounding allows", info["reason"])
        info = F.explain_lineage(fa, F.fingerprint(self.remat_q8))
        self.assertIs(info["checks"]["matrices_exact"], False)
        self.assertIn("Q8_0 quantization explains", info["reason"])
        # Without a matrix sample (an older record), equal unquantized types with different bytes still prove it.
        bare = lambda fp: {**F.signature_fields(fp), "weights_sample": None}   # noqa: E731
        info = F.explain_lineage(bare(fa), bare(F.fingerprint(self.lora)))
        self.assertEqual(info["lineage"], "same-shape")
        self.assertIn("unquantized", info["reason"])
        # And with only the norms to go on across quantizations, it's 'same-base' but the reason admits the gap.
        info = F.explain_lineage(bare(fa), F.signature_fields(F.fingerprint(self.a_q8)))
        self.assertEqual(info["lineage"], "same-base")
        self.assertIn("Only the norm tensors could be compared", info["reason"])
        self.assertIsNone(info["checks"]["matrices"])

    def test_matrix_sample_skips_what_it_cannot_compare(self):
        fa = F.fingerprint(self.a)
        t0 = fa["weights_sample"]["tensors"][0]
        # A quantization too coarse to tell other weights apart gives no evidence either way.
        coarse = {"tensors": [{**t0, "type": "Q2_K"}]}
        verdict, exact, detail = F._compare_matrices(fa["weights_sample"], coarse)
        self.assertIsNone(verdict)
        self.assertIn("too coarse", detail)
        # Unknown types, unreadable values and rows that don't line up are skipped, not trusted.
        for bad in ({**t0, "type": "Q99_Z"}, {**t0, "values": "not base64!"}, {**t0, "row": t0["row"] + 1}):
            self.assertIsNone(F._compare_matrices(fa["weights_sample"], {"tensors": [bad]})[0], bad.get("type"))
        self.assertIsNone(F._compare_matrices(fa["weights_sample"], None)[0])
        self.assertEqual(F._compare_matrices(fa["weights_sample"], fa["weights_sample"])[:2], (True, True))
        # Expected noise grows as bits per weight shrink; the plain float types add none.
        self.assertEqual(F._quant_noise("F16"), 0.0)
        self.assertLess(F._quant_noise("Q8_0"), F._quant_noise("Q4_K"))
        self.assertIsNone(F._quant_noise("Q99_Z"))

    def test_same_shape_other_weights(self):
        fa, f2 = F.fingerprint(self.a), F.fingerprint(self.a2)
        self.assertEqual(fa["dims_sha"], f2["dims_sha"])
        self.assertEqual(fa["shapes_sha"], f2["shapes_sha"])
        self.assertNotEqual(fa["weights_hint"], f2["weights_hint"])
        self.assertEqual(F.lineage(fa, f2), "same-shape")
        self.assertEqual(F.lineage(F.fingerprint(self.a_f16), f2), "same-shape")

    def test_different(self):
        fa = F.fingerprint(self.a)
        self.assertEqual(F.lineage(fa, F.fingerprint(self.b)), "different")
        info = F.explain_lineage(fa, F.fingerprint(self.odd))
        self.assertEqual(info["lineage"], "different")
        self.assertIn("architecture", info["reason"])
        self.assertEqual(F.lineage(fa, None), "different")

    def test_symmetric(self):
        fps = [F.fingerprint(p) for p in (self.a, self.a_copy, self.a_f16, self.a_q8, self.a2, self.b, self.odd,
                                          self.lora, self.lora_f16, self.remat, self.remat_q8, self.empty)]
        fps += [F.signature_fields(fps[2]), {"fingerprint": fps[0]["id"]}, fps[4]["id"], {"id": "sc-1"}]
        for x in fps:
            for y in fps:
                self.assertEqual(F.lineage(x, y), F.lineage(y, x))

    def test_signature_fields_and_metadata_fallback(self):
        fa, fq = F.signature_fields(F.fingerprint(self.a)), F.signature_fields(F.fingerprint(self.a_f16))
        self.assertEqual(F.lineage(fa, fq), "same-base", "the compact record carries enough to compare")
        self.assertEqual(fa["fingerprint"], F.fingerprint(self.a)["id"])
        self.assertEqual(set(fa), {"fingerprint", "tokenizer_sha", "weights_hint", "shapes_sha", "dims_sha", "sample_sha",
                                   "general", "weights_sample", "tensor_types", "padded"})
        self.assertEqual(fa["weights_sample"], F.fingerprint(self.a)["weights_sample"])
        json.dumps(fa)
        # No weights evidence on one side (no norm hint, no matrix sample): only matching general.* identity says
        # "same base" (and says it's on the files' word).
        ident = {"name": "x", "basename": "Qwen4", "size_label": "35B-A3B", "finetune": "Instruct", "version": None}
        a = {**fa, "general": ident}
        q = {**fq, "weights_hint": None, "weights_sample": None, "general": dict(ident)}
        info = F.explain_lineage(a, q)
        self.assertEqual(info["lineage"], "same-base")
        self.assertIn("files' word", info["reason"])
        self.assertEqual(F.lineage(a, {**q, "general": {**ident, "finetune": "Coder"}}), "same-shape")
        self.assertEqual(F.lineage({**fa, "general": {}}, {**q, "general": {}}), "same-shape")
        # No norm hint but a matrix sample that agrees exactly: that alone shows the same weights.
        self.assertEqual(F.lineage(a, {**fq, "weights_hint": None}), "same-base")
        # Both hints present and different: the weights differ, whatever the metadata claims (fine-tunes copy it).
        self.assertEqual(F.lineage(a, {**q, "weights_hint": "0" * 64}), "same-shape")
        # Same shapes, another tokenizer: not compatible.
        self.assertEqual(F.lineage(fa, {**fq, "tokenizer_sha": "1" * 64}), "same-shape")

    def test_edits_change_the_id(self):
        # Edit one whole matrix in place (what a ROME-style knowledge edit does): no longer identical, and not the same
        # base either — the weights changed, so a delta fitted before the edit needs a re-fit.
        edited = str(self.tmp / "tiny-a-edited.gguf")
        shutil.copyfile(self.a, edited)
        r = vgguf.GGUFReader(edited, "r+")
        t = next(t for t in r.tensors if t.name == "blk.2.attn_v.weight")
        t.data[:] = t.data * np.float32(1.01)
        r.data.flush()
        del r, t
        fa, fe = F.fingerprint(self.a), F.fingerprint(edited)
        self.assertNotEqual(fa["id"], fe["id"])
        self.assertEqual(fa["weights_hint"], fe["weights_hint"], "the norms didn't change")
        info = F.explain_lineage(fa, fe)
        self.assertEqual(info["lineage"], "same-shape", info["reason"])
        self.assertIn("blk.2.attn_v.weight", info["reason"], "the edited matrix is one the sample reads")
        # Even when the edited matrix isn't one the sample reads, equal F32 types with other bytes prove the edit.
        no_sample = lambda fp: {**F.signature_fields(fp), "weights_sample": None}   # noqa: E731
        self.assertEqual(F.lineage(no_sample(fa), no_sample(fe)), "same-shape")
        # A few changed bytes away from every probe keep the sampled id; full=True catches them (and says so).
        rows = str(self.tmp / "tiny-a-row.gguf")
        shutil.copyfile(self.a, rows)
        with GGUFSet.open(self.a) as g:
            wide = set(F.fingerprint(self.a)["sampled"]["wide"])
            name = next(n for n in sorted(g.tensors) if n not in wide and g.tensors[n].n_bytes >= 4096)
            (probe_off, probe_len), = F._slices(name, g.tensors[name].n_bytes, False)
            off = 0 if probe_off > 64 else probe_off + probe_len + 64
            at = int(g.tensors[name].tensor.data_offset) + off
        with open(rows, "r+b") as f:
            f.seek(at)
            b = bytearray(f.read(4))
            f.seek(at)
            f.write(bytes(x ^ 0xFF for x in b))
        fr = F.fingerprint(rows)
        self.assertEqual(fr["id"], fa["id"], "documented limit: a row-level edit can slip past the probes")
        self.assertNotEqual(F.fingerprint(rows, full=True)["content_sha"], F.fingerprint(self.a, full=True)["content_sha"])
        self.assertEqual(F.fingerprint(self.a_copy, full=True)["content_sha"], F.fingerprint(self.a, full=True)["content_sha"])

    def test_reuses_an_open_reader(self):
        plain = F.fingerprint(self.a, refresh=True)
        r = vgguf.GGUFReader(self.a)
        with mock.patch.object(GGUFSet, "open", side_effect=AssertionError("should have used the open reader")):
            self.assertEqual(F.fingerprint(self.a, refresh=True, reader=r), plain)
        # A reader of another file is ignored, not trusted.
        wrong = vgguf.GGUFReader(self.a2)
        self.assertEqual(F.fingerprint(self.a, refresh=True, reader=wrong)["id"], plain["id"])

    def test_a_reader_of_a_replaced_file_is_not_trusted(self):
        # Periscope has the model loaded (its reader maps the file as it was), then the file at that path is replaced
        # by another checkpoint — re-quantized, re-downloaded, re-exported — through a rename, as downloads do.
        d = self.tmp / "swap"
        d.mkdir()
        p = d / "model.gguf"
        tiny_model.write_tiny_gemma(str(p), seed=0, name="swap")
        r = vgguf.GGUFReader(str(p))
        old = F.fingerprint(p, refresh=True)
        new = tiny_model.write_tiny_gemma(str(d / "model.new"), seed=7, name="swap")
        os.replace(new, p)
        self.assertEqual(os.path.getsize(p), len(r.data), "same size and same header: only the tensor bytes differ")
        cache = d / "cache"
        got = F.fingerprint(p, cache_dir=cache, reader=r)
        F.clear_memory_cache()
        truth = F.fingerprint(p, refresh=True)
        self.assertNotEqual(truth["id"], old["id"])
        self.assertEqual(got["id"], truth["id"], "the new file's fingerprint, not the old map's")
        self.assertTrue(any("no longer matches model.gguf" in n for n in got["notes"]), got["notes"])
        # The note was about that call; what was cached describes the file, and later answers are right too.
        F.clear_memory_cache()
        again = F.fingerprint(p, cache_dir=cache)
        self.assertEqual(again["id"], truth["id"])
        self.assertFalse(any("no longer matches" in n for n in again["notes"]))
        self.assertEqual(F.lineage(got, truth), "identical")
        # A replacement of another size is caught before anything is read through the old map.
        r2 = vgguf.GGUFReader(str(p))
        bigger = tiny_model.write_tiny_gemma(str(d / "model.new"), seed=7, name="swap with a longer name")
        os.replace(bigger, p)
        got = F.fingerprint(p, refresh=True, reader=r2)
        self.assertTrue(any("bytes now" in n for n in got["notes"]), got["notes"])
        self.assertEqual(got["name"], "swap with a longer name")
        # Replaced by an identical copy: the reader still describes the file, so it is used.
        r3 = vgguf.GGUFReader(str(p))
        shutil.copyfile(p, d / "model.copy")
        os.replace(d / "model.copy", p)
        with mock.patch.object(GGUFSet, "open", side_effect=AssertionError("should have used the open reader")):
            same = F.fingerprint(p, refresh=True, reader=r3)
        self.assertEqual(same["id"], got["id"])
        self.assertEqual(same["notes"], [n for n in got["notes"] if "no longer matches" not in n])

    def test_engram_section(self):
        fp = F.fingerprint(self.odd)
        self.assertEqual(fp["arch"], "qwen4exp")
        names = [t["name"] for t in fp["engram"]["tensors"]]
        self.assertEqual(names, ["blk.0.engram_kv.weight", "blk.0.ple_key.weight"])
        self.assertEqual(fp["engram"]["tensors"][0], {"name": "blk.0.engram_kv.weight", "shape": [32, 64], "type": "F32"})
        keys = fp["engram"]["keys"]
        self.assertEqual(set(keys), {"qwen4exp.ple.ngram_size", "qwen4exp.engram.token_map", "qwen4exp.ple.head_offsets"})
        self.assertEqual(keys["qwen4exp.ple.ngram_size"], 3)
        self.assertEqual(keys["qwen4exp.ple.head_offsets"], BIG_U64, "short arrays kept, exactly")
        tm = keys["qwen4exp.engram.token_map"]
        self.assertEqual((tm["n"], tm["dtype"]), (100, "uint32"))
        self.assertIn("hashed, not stored", tm["note"], "long arrays are summarised, and say so")
        self.assertEqual(fp["tensor_types"]["F8_E4M3"], 1)
        self.assertEqual(fp["general"]["basename"], "Odd")
        json.dumps(fp)

    def entry(self, cache, path):
        return json.loads(F._entry_path(Path(cache), str(Path(path).resolve())).read_text())

    def test_cache(self):
        cache = self.tmp / "fp-cache"
        F.clear_memory_cache()
        n0 = dict(F.stats)
        first = F.fingerprint(self.a_copy, cache_dir=cache)
        self.assertEqual(F.stats["computed"], n0["computed"] + 1)
        self.assertEqual(F.fingerprint(self.a_copy, cache_dir=cache), first)
        self.assertEqual(F.stats["memory"], n0["memory"] + 1)
        entry = self.entry(cache, self.a_copy)
        self.assertEqual((entry["format"], entry["schema"], entry["key"]), (F.FORMAT, F.CACHE_SCHEMA, str(Path(self.a_copy).resolve())))
        self.assertEqual(entry["stamp"][0][:2], ["tiny-a-copy.gguf", os.path.getsize(self.a_copy)])
        self.assertEqual(entry["stamp"][0][3], os.stat(self.a_copy).st_ino)
        # A fresh process (empty memory) is answered from disk without reading the model.
        F.clear_memory_cache()
        with mock.patch.object(F, "_compute", side_effect=AssertionError("should have come from the disk cache")):
            self.assertEqual(F.fingerprint(self.a_copy, cache_dir=cache), first)
        self.assertEqual(F.stats["disk"], n0["disk"] + 1)
        # A changed modification time means the file may have changed: computed again.
        st_ = os.stat(self.a_copy)
        os.utime(self.a_copy, ns=(st_.st_atime_ns, st_.st_mtime_ns + 5_000_000_000))
        self.assertEqual(F.fingerprint(self.a_copy, cache_dir=cache)["id"], first["id"])
        self.assertEqual(F.stats["computed"], n0["computed"] + 2)
        # refresh=True always reads the files.
        F.fingerprint(self.a_copy, cache_dir=cache, refresh=True)
        self.assertEqual(F.stats["computed"], n0["computed"] + 3)
        # A corrupt entry is ignored, then rewritten; so is one written by an older version of this module.
        epath = F._entry_path(cache, str(Path(self.a_copy).resolve()))
        for junk in ("{not json", json.dumps({**entry, "schema": F.CACHE_SCHEMA - 1, "stamp": F._stamp([Path(self.a_copy)])})):
            epath.write_text(junk)
            F.clear_memory_cache()
            n = F.stats["computed"]
            self.assertEqual(F.fingerprint(self.a_copy, cache_dir=cache)["id"], first["id"])
            self.assertEqual(F.stats["computed"], n + 1)
            self.assertEqual(self.entry(cache, self.a_copy)["schema"], F.CACHE_SCHEMA)
        # Entries for files that are gone are dropped when the cache is next written.
        gone = self.tmp / "gone.gguf"
        shutil.copyfile(self.a, gone)
        F.fingerprint(gone, cache_dir=cache)
        gone_entry = F._entry_path(cache, str(gone.resolve()))
        self.assertTrue(gone_entry.exists())
        gone.unlink()
        F.fingerprint(self.a_f16, cache_dir=cache)
        self.assertFalse(gone_entry.exists())
        self.assertEqual(sorted(p.name for p in (cache / F.CACHE_DIR).iterdir()),
                         sorted(F._entry_path(cache, str(Path(x).resolve())).name for x in (self.a_copy, self.a_f16)),
                         "one file per model, no temp files left behind")
        # An entry another process is replacing can't be opened for a moment on Windows: it is left alone, not pruned.
        busy = F._entry_path(cache, str(Path(self.a_copy).resolve()))
        real_read = Path.read_text

        def read_text(p, *a, **k):
            if p == busy:
                raise PermissionError(13, "in use by another process")
            return real_read(p, *a, **k)
        with mock.patch.object(Path, "read_text", read_text):
            F.fingerprint(self.a_f16, cache_dir=cache, refresh=True)
        self.assertTrue(busy.exists())

    def test_memory_hit_reaches_a_later_disk_cache(self):
        F.clear_memory_cache()
        F.fingerprint(self.a2)                       # e.g. strands.model_signature, which has no cache_dir
        cache = self.tmp / "later-cache"
        n = dict(F.stats)
        F.fingerprint(self.a2, cache_dir=cache)      # a later caller that wants it kept
        self.assertEqual((F.stats["memory"], F.stats["computed"]), (n["memory"] + 1, n["computed"]))
        self.assertEqual(self.entry(cache, self.a2)["fingerprint"]["id"], F.fingerprint(self.a2)["id"])
        # A memory hit with full=True upgrades a disk entry that lacks content_sha.
        F.fingerprint(self.a2, full=True)
        F.fingerprint(self.a2, cache_dir=cache, full=True)
        self.assertIn("content_sha", self.entry(cache, self.a2)["fingerprint"])

    def test_a_file_replaced_with_the_same_size_and_time_is_read_again(self):
        # The stamp holds the inode too, so a file swapped in under the same name, size and modification time (a
        # copy that kept its timestamp) isn't answered from the cache.
        d = self.tmp / "same-stamp"
        d.mkdir()
        p = d / "m.gguf"
        tiny_model.write_tiny_gemma(str(p), seed=0, name="m")
        first = F.fingerprint(p)
        other = tiny_model.write_tiny_gemma(str(d / "m.new"), seed=7, name="m")
        st_ = os.stat(p)
        os.utime(other, ns=(st_.st_atime_ns, st_.st_mtime_ns))
        os.replace(other, p)
        self.assertEqual((os.stat(p).st_size, os.stat(p).st_mtime_ns), (st_.st_size, st_.st_mtime_ns))
        n = F.stats["computed"]
        self.assertNotEqual(F.fingerprint(p)["id"], first["id"])
        self.assertEqual(F.stats["computed"], n + 1)

    def test_concurrent_writers_keep_every_entry(self):
        # Threads in one process and separate processes sharing one cache_dir must not lose each other's entries.
        src = self.tmp / "conc"
        src.mkdir()
        paths = []
        for i in range(12):
            p = src / f"c{i}.gguf"
            shutil.copyfile(self.a, p)
            paths.append(str(p))
        want = F.fingerprint(self.a)["id"]

        cache = src / "threads"
        F.clear_memory_cache()
        errors = []

        def work(p):
            try:
                F.fingerprint(p, cache_dir=cache)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
        threads = [threading.Thread(target=work, args=(p,)) for p in paths]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(list((cache / F.CACHE_DIR).glob("*.json"))), len(paths))
        self.assertEqual({self.entry(cache, p)["fingerprint"]["id"] for p in paths}, {want})

        cache = src / "processes"
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
            ids = [fp["id"] for fp in pool.map(F.fingerprint, paths, [str(cache)] * len(paths))]
        self.assertEqual(set(ids), {want})
        self.assertEqual(len(list((cache / F.CACHE_DIR).glob("*.json"))), len(paths))
        self.assertEqual({self.entry(cache, p)["fingerprint"]["id"] for p in paths}, {want})
        self.assertEqual([p.name for p in (cache / F.CACHE_DIR).iterdir() if not p.name.endswith(".json")], [])

    def test_unwritable_cache_is_reported_not_fatal(self):
        blocker = self.tmp / "not-a-dir"
        blocker.write_text("a file where the cache folder should be")
        fp = F.fingerprint(self.a, cache_dir=blocker, refresh=True)
        self.assertEqual(fp["id"], F.fingerprint(self.a)["id"])


class LineageInputsTest(Base):
    """lineage() takes whatever a caller has: full fingerprints, strand signatures, scorecards (which keep only the
    id), the bare id of a compiled/<fingerprint>/ folder, or a damaged record."""

    def test_records_that_keep_only_the_id(self):
        fa, fb = F.fingerprint(self.a), F.fingerprint(self.a_f16)
        card = {"id": "sc-1", "fingerprint": fa["id"], "conditions": {"closed": {}, "retrieval": {}}}   # a scorecard
        for other in (fa, F.signature_fields(fa), fa["id"], {"fingerprint": fa["id"]}, card):
            info = F.explain_lineage(card, other)
            self.assertEqual(info["lineage"], "identical", info["reason"])
            self.assertEqual(F.lineage(other, card), "identical")
        self.assertEqual(F.lineage(fa["id"], fa["id"]), "identical")
        # The id of another model: they aren't the same files, and nothing more can be said (not "shapes differ").
        info = F.explain_lineage({"fingerprint": fb["id"]}, fa)
        self.assertEqual(info["lineage"], "different")
        self.assertIn("not enough to compare", info["reason"])
        self.assertNotIn("shapes differ", info["reason"])
        self.assertIsNone(info["checks"]["shapes"])
        self.assertIs(info["checks"]["id"], False)
        # A whole fingerprint kept under "fingerprint", and one that lost its "format" key, still compare in full.
        self.assertEqual(F.lineage({"fingerprint": fa}, fb), "same-base")
        self.assertEqual(F.lineage({k: v for k, v in fa.items() if k != "format"}, fb), "same-base")

    def test_damaged_records_dont_raise(self):
        fa = F.fingerprint(self.a)
        sig = F.signature_fields(fa)
        cases = {"fingerprint int": ({"fingerprint": 123}, "different"), "empty dict": ({}, "different"),
                 "list": ([1, 2], "different"), "None": (None, "different"), "number": (7, "different"),
                 "general None": ({**sig, "general": None}, "identical"), "general str": ({**sig, "general": "x"}, "identical"),
                 "sample junk": ({**sig, "fingerprint": "gemma3:000000000000", "sample_sha": "0" * 64, "tensor_types": None,
                                  "weights_sample": {"tensors": [1, "x", {}]}}, "same-base"),   # on the norms alone
                 "no hashes, equal id": ({"fingerprint": fa["id"], "dims_sha": None, "shapes_sha": None}, "identical"),
                 "tokenizer missing": ({**sig, "fingerprint": "gemma3:000000000000", "tokenizer_sha": None}, "same-shape")}
        for name, (x, want) in cases.items():
            for got in (F.lineage(x, fa), F.lineage(fa, x)):
                self.assertEqual(got, want, name)
        self.assertIn("tokenizer", F.explain_lineage({**sig, "fingerprint": "gemma3:000000000000", "tokenizer_sha": None}, fa)["reason"])


class RecordedByAnOlderPeriscopeTest(Base):
    """tests/fixtures/fingerprints_0.2.0.json holds what Periscope 0.2.0 itself recorded (its signature_fields) for the
    three files in old_families.npz, which llama-quantize wrote: every shape with four dimensions."""

    def setUp(self):
        self.records = json.loads((HERE / "fixtures" / "fingerprints_0.2.0.json").read_text())
        z = np.load(HERE / "fixtures" / "old_families.npz")
        self.files = {}
        for arch in self.records:
            self.files[arch] = self.tmp / f"old-{arch}.gguf"
            self.files[arch].write_bytes(z[f"{arch}_file"].tobytes())

    def test_the_same_file(self):
        for arch, old in self.records.items():
            with self.subTest(arch):
                new = F.fingerprint(self.files[arch])
                self.assertNotEqual(new["id"], old["fingerprint"])
                self.assertEqual(new["padded"], {k: old[r] for k, r in
                                                 (("id", "fingerprint"), ("shapes_sha", "shapes_sha"), ("dims_sha", "dims_sha"))})
                # as a whole record, as a bare id (a pack's compiled/<id>/ folder, a scorecard), without the id
                for was in (old, old["fingerprint"], {"fingerprint": old["fingerprint"]}, {**old, "fingerprint": None}):
                    for now in (new, F.signature_fields(new)):
                        self.assertEqual((F.lineage(was, now), F.lineage(now, was)), ("identical",) * 2)

    def test_another_quantization_or_other_weights(self):
        """The converter's own file of the same model (a tensor's own dimensions) was "different" to 0.2.0."""
        import old_families_test as families
        for arch, old in self.records.items():
            with self.subTest(arch):
                t = families.tensors(arch)
                same = F.fingerprint(families.write(self.tmp / "f32.gguf", arch, t), refresh=True)
                self.assertEqual(F.lineage(old, same), "same-base")
                self.assertEqual(F.lineage(F.fingerprint(self.files[arch]), same), "same-base")
                self.assertEqual(F.lineage(old, {**same, "padded": None}), "different", "nothing else knows both forms")
                new = F.fingerprint(self.files[arch])
                for what in ("matrices", "norms"):
                    other = {n: -a if (a.ndim > 1) == (what == "matrices") else a for n, a in t.items()}
                    other = F.fingerprint(families.write(self.tmp / "f32.gguf", arch, other), refresh=True)
                    self.assertEqual(F.lineage(new, other), "same-shape")
                    info = F.explain_lineage(old, other)
                    if what == "matrices":
                        self.assertEqual(info["lineage"], "same-shape")
                    else:     # 0.2.0 recorded no norms for a padded file (it looked for tensors of one dimension)
                        self.assertIsNone(old["weights_hint"])
                        self.assertIn("no norm tensors to compare", info["reason"])
        self.assertEqual(F.lineage(self.records["gemma3"], F.fingerprint(self.files["granitemoe"])), "different")

    def test_an_older_cache_is_read_again(self):
        """0.2.0's cache (schema 2) kept a file's padded id for as long as the file didn't change."""
        cache, p = self.tmp / "cache-0.2.0", self.files["qwen35"]
        now = F.fingerprint(p, cache_dir=cache, refresh=True)
        entry = F._entry_path(cache, str(p.resolve()))
        e = json.loads(entry.read_text())
        old = {k: v for k, v in e["fingerprint"].items() if k != "padded"}
        entry.write_text(json.dumps({**e, "schema": 2, "fingerprint": {**old, "id": self.records["qwen35"]["fingerprint"]}}))
        F.clear_memory_cache()
        self.assertEqual(F.fingerprint(p, cache_dir=cache), now)


# ====================================================================================== strands use fingerprints


class StrandsCompatibilityTest(Base):
    @staticmethod
    def stand_in_model(L=4, D=64):
        """Enough of a model for model_signature(): L layers whose output projections are 2-D weights."""
        W = {}
        for l in range(L):
            W[f"blk.{l}.attn_output.weight"] = types.SimpleNamespace(shape=(D, D), mm=lambda x: x)
            W[f"blk.{l}.ffn_down.weight"] = types.SimpleNamespace(shape=(D, 96), mm=lambda x: x)
        return types.SimpleNamespace(L=L, D=D, W=W)

    def sig(self, path, name, **kw):
        return st.model_signature(self.stand_in_model(), GGUFFile.open(path), name, **kw)

    def test_model_signature_carries_the_fingerprint(self):
        s = self.sig(self.a, "tiny-a")
        fp = F.fingerprint(self.a)
        self.assertEqual(s["fingerprint"], fp["id"])
        self.assertEqual((s["tokenizer_sha"], s["weights_hint"]), (fp["tokenizer_sha"], fp["weights_hint"]))
        self.assertEqual(s["weights_sample"], fp["weights_sample"])
        self.assertEqual(s["shapes"]["blk.0.attn_output.weight"], [64, 64])
        self.assertNotIn("edits_digest", s, "no edits passed: not recorded")
        json.dumps(s)
        bad = st.model_signature(self.stand_in_model(), types.SimpleNamespace(arch=lambda: "gemma3", path=str(self.tmp / "nope.gguf")), "x")
        self.assertIsNone(bad["fingerprint"])
        self.assertIn("FileNotFoundError", bad["fingerprint_error"])
        # The empty-array file used to make fingerprinting fail (and model_signature fall back to fingerprint=None).
        ok = st.model_signature(self.stand_in_model(), GGUFFile.open(self.empty), "empty")
        self.assertEqual(ok["fingerprint"], F.fingerprint(self.empty)["id"])
        self.assertNotIn("fingerprint_error", ok)

    def test_edits_digest(self):
        e1 = {"tensor": "blk.0.attn_output.weight", "op": "scale", "k": 0.5, "x0": 0, "x1": 3, "y0": 0, "y1": 3,
              "id": "abc123", "created": 1.0}
        e2 = {"tensor": "blk.1.ffn_down.weight", "op": "strand", "strand": "s1", "key": "tiny-a", "k": 1.0,
              "rank": 8, "alpha": 16.0, "id": "def456", "created": 2.0}
        self.assertIsNone(st.edits_digest([]))
        self.assertIsNone(st.edits_digest(None))
        self.assertRegex(st.edits_digest([e1]), r"^[0-9a-f]{16}$")
        self.assertEqual(st.edits_digest([e1, e2]), st.edits_digest([{**e1, "id": "zzz", "created": 9.0}, {**e2, "id": "q"}]),
                         "an edit removed and made again is the same edit")
        self.assertNotEqual(st.edits_digest([e1, e2]), st.edits_digest([e2, e1]), "edits apply in order")
        self.assertNotEqual(st.edits_digest([e1]), st.edits_digest([{**e1, "k": 0.6}]))
        s = st.model_signature(self.stand_in_model(), GGUFFile.open(self.a), "tiny-a", edits=[e1, e2, "junk"])
        self.assertEqual((s["edits"], s["edits_digest"]), (2, st.edits_digest([e1, e2])))
        s = st.model_signature(self.stand_in_model(), GGUFFile.open(self.a), "tiny-a", edits=[])
        self.assertEqual((s["edits"], s["edits_digest"]), (0, None))

    def test_compatibility(self):
        targets = ["blk.0.attn_output.weight", "blk.1.ffn_down.weight"]
        fitted = self.sig(self.a, "tiny-a", edits=[])
        c = st.compatibility(fitted, self.sig(self.a_copy, "copy", edits=[]), targets)
        self.assertEqual((c["ok"], c["lineage"], c["verified"]), (True, "identical", True))
        c = st.compatibility(fitted, self.sig(self.a_f16, "tiny-a-f16", edits=[]), targets)
        self.assertEqual((c["ok"], c["lineage"], c["verified"]), (True, "same-base", True))
        c = st.compatibility(fitted, self.sig(self.a_q8, "tiny-a-q8", edits=[]), targets)
        self.assertEqual((c["ok"], c["lineage"]), (True, "same-base"))
        # Same shapes, other weights: a delta would load and do the wrong thing, so it's a re-fit. That includes
        # fine-tunes that left the norms alone (a merged LoRA).
        for path in (self.a2, self.lora, self.lora_f16, self.remat):
            c = st.compatibility(fitted, self.sig(path, "other"), targets)
            self.assertEqual((c["ok"], c["lineage"], c["verified"]), (False, "same-shape", True), path)
        self.assertFalse(st.compatible(fitted, self.sig(self.a2, "tiny-a2"), targets))
        # Shapes still come first.
        other = self.sig(self.a_copy, "copy")
        other["shapes"]["blk.1.ffn_down.weight"] = [48, 72]
        c = st.compatibility(fitted, other, targets)
        self.assertEqual((c["ok"], c["lineage"]), (False, "different"))
        self.assertIn("blk.1.ffn_down.weight", c["why"])
        self.assertFalse(st.compatible(fitted, {**other, "arch": "qwen35"}, targets))
        # A strand saved before fingerprints: today's shape check, marked unverified.
        old = {k: fitted[k] for k in ("name", "arch", "layers", "d_model", "shapes")}
        c = st.compatibility(old, self.sig(self.a2, "tiny-a2"), targets)
        self.assertEqual((c["ok"], c["lineage"], c["verified"]), (True, None, False))
        self.assertIn("before Periscope fingerprinted", c["why"])
        self.assertTrue(st.compatible(old, self.sig(self.a2, "tiny-a2"), targets))
        # Fitted on a model that couldn't be fingerprinted: unverified, and it says so (not "before fingerprints").
        failed = {**old, "fingerprint": None, "fingerprint_error": "ValueError: 21 is not a valid GGUFValueType"}
        c = st.compatibility(failed, self.sig(self.a2, "tiny-a2"), targets)
        self.assertEqual((c["ok"], c["verified"]), (True, False))
        self.assertIn("the model it was fitted on couldn't be fingerprinted (ValueError: 21", c["why"])
        self.assertNotIn("before Periscope", c["why"])
        # This model couldn't be fingerprinted: also the shape check, unverified, and why.
        c = st.compatibility(fitted, {**self.sig(self.a2, "tiny-a2"), "fingerprint": None, "fingerprint_error": "OSError: gone"}, targets)
        self.assertEqual((c["ok"], c["verified"]), (True, False))
        self.assertIn("OSError: gone", c["why"])
        # A fit recorded with only an id that differs from this model's: can't be compared, so unverified.
        thin = {**old, "fingerprint": F.fingerprint(self.a2)["id"]}
        c = st.compatibility(thin, self.sig(self.a, "tiny-a"), targets)
        self.assertEqual((c["ok"], c["lineage"], c["verified"]), (True, None, False))
        self.assertIn("can't be compared", c["why"])
        # The same id with no hashes is still the same checkpoint.
        c = st.compatibility({**old, "fingerprint": fitted["fingerprint"]}, self.sig(self.a_copy, "copy", edits=[]), targets)
        self.assertEqual((c["ok"], c["lineage"]), (True, "identical"))

    def test_weight_edits_in_memory_decide_verified(self):
        # The fingerprint describes the file; Weights-screen edits and merged strands change the weights in memory.
        targets = ["blk.0.attn_output.weight"]
        edit = {"tensor": "blk.0.attn_output.weight", "op": "scale", "k": 0.5, "x0": 0, "x1": 3, "y0": 0, "y1": 3,
                "id": "e1", "created": 1.0}
        fitted_edited = self.sig(self.a, "tiny-a", edits=[edit])
        c = st.compatibility(fitted_edited, self.sig(self.a_copy, "copy", edits=[]), targets)
        self.assertEqual((c["ok"], c["lineage"], c["verified"]), (True, "identical", False))
        self.assertIn("other weight edits are active", c["why"])
        self.assertIn("1 edit(s) active, 0 now", c["why"])
        c = st.compatibility(fitted_edited, self.sig(self.a_copy, "copy", edits=[{**edit, "id": "e2", "created": 5.0}]), targets)
        self.assertEqual((c["ok"], c["verified"]), (True, True), "the same edit, made again")
        # Not recorded on one side (a caller that didn't pass edits): the files match, the memory is unverified.
        c = st.compatibility(self.sig(self.a, "tiny-a"), self.sig(self.a_copy, "copy", edits=[]), targets)
        self.assertEqual((c["ok"], c["verified"]), (True, False))
        self.assertIn("isn't recorded", c["why"])
        # A refusal stays verified whatever the edits: other weights don't become the same by editing them.
        c = st.compatibility(fitted_edited, self.sig(self.a2, "tiny-a2"), targets)
        self.assertEqual((c["ok"], c["verified"]), (False, True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
