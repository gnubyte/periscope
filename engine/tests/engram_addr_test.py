"""The Qwen4 engram address map: spec parsing from real GGUF bytes, row ids checked against llama.cpp's own C++
(compiled from engine/tests/cpp/qwen4exp_hash.cpp), the window rules at the edges, row dequantization for every
supported table type against known values, llama.cpp's rules for which file the table and its scale come from
(table-only overlays, duplicates), reads from several threads at once, and the atlas counts against a brute-force
oracle (including specs whose heads overlap).

    cd engine && .venv/bin/python -W ignore -m unittest tests/engram_addr_test.py -v

The parity tests need a C++ compiler (g++, c++ or clang++); without one they are skipped and say so.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

from engram_fixture import f8_e4m3_value, random_tokens, write_engram_gguf  # noqa: E402
from periscope.packs import engram_addr as ea  # noqa: E402
from periscope.packs.engram_addr import (EngramError, EngramSpec, GGUFIndex, atlas, dequantize_iq4_nl,  # noqa: E402
                                         dequantize_rows, ngram_contexts, read_rows, row_ids)

CPP_SRC = HERE / "cpp" / "qwen4exp_hash.cpp"
TYPES = ["F32", "F16", "BF16", "Q8_0", "Q4_0", "Q5_1", "IQ4_NL", "F8_E4M3"]
M64 = (1 << 64) - 1
BODY = {"token_embd.weight": np.arange(32, dtype=np.float32).reshape(8, 4)}   # makes a fixture a "whole model"


def make_spec(ngram=3, per=2, mult=(5, 11, 13), vocab=None, offsets=None, eos=7, image=0, width=32) -> EngramSpec:
    n_heads = (ngram - 1) * per
    vocab = list(vocab or [10] * n_heads)
    offsets = list(offsets if offsets is not None else [sum(vocab[:h]) for h in range(n_heads)])
    return EngramSpec(arch="qwen4exp", layer=1, ngram_size=ngram, heads_per_ngram=per, multipliers=tuple(mult),
                      head_offsets=tuple(offsets), head_vocab_sizes=tuple(vocab), eos_token_id=eos,
                      image_token_id=image, row_width=width)


def random_spec(rng: np.random.Generator, big: bool = False) -> EngramSpec:
    ngram = int(rng.integers(2, ea.LLAMA_MAX_PLE_NGRAM + 1))
    per = int(rng.integers(1, ea.LLAMA_MAX_PLE_HEADS // (ngram - 1) + 1))
    per = min(per, 8)
    n_heads = (ngram - 1) * per
    hi = (ea.INT32_MAX // n_heads) if big else 5000
    vocab = [int(v) for v in rng.integers(1, hi, n_heads)]
    # offsets in a shuffled order with gaps, so heads are not simply laid out back to back
    order = rng.permutation(n_heads)
    offsets, cur = [0] * n_heads, int(rng.integers(0, 50))
    for h in order:
        offsets[h] = cur
        cur += vocab[h] + int(rng.integers(0, 3))
    if cur > ea.INT32_MAX:
        return random_spec(rng, big)
    kind = rng.integers(0, 3)
    if kind == 0:     # realistic ~45-bit multipliers
        mult = [int(x) for x in rng.integers(2**40, 2**45, ngram, dtype=np.int64)]
    elif kind == 1:   # anything in uint64, products wrap
        mult = [int(x) * 2 + int(b) for x, b in zip(rng.integers(0, 2**63, ngram, dtype=np.int64),
                                                     rng.integers(0, 2, ngram))]
    else:             # at the top of the range
        mult = [M64 - int(x) for x in rng.integers(0, 1000, ngram)]
    eos = int(rng.integers(0, 300))
    image = 0 if rng.random() < 0.5 else int(rng.integers(1, 300))
    return make_spec(ngram, per, mult, vocab, offsets, eos, image)


def reference_rows(spec: EngramSpec, tokens, embd=None) -> list[list[int]]:
    """A second oracle that needs no compiler: the C++ set_input loop transliterated with Python integers."""
    tok = [spec.embd_token if (embd is not None and embd[i]) else int(t) for i, t in enumerate(tokens)]
    out = []
    for i in range(len(tok)):
        ctx, cut = [tok[i]], False
        for s in range(1, spec.ngram_size):
            t = -1 if cut or i - s < 0 else tok[i - s]
            cut = cut or t < 0 or t == spec.eos_token_id
            ctx.append(spec.eos_token_id if cut else t)
        row = [0] * spec.n_heads
        for n in range(2, spec.ngram_size + 1):
            mixed = (ctx[0] * spec.multipliers[0]) & M64
            for j in range(1, n):
                mixed ^= (ctx[j] * spec.multipliers[j]) & M64
            for g in range(spec.heads_per_ngram):
                h = (n - 2) * spec.heads_per_ngram + g
                row[h] = mixed % spec.head_vocab_sizes[h] + spec.head_offsets[h]
        out.append(row)
    return out


class Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()


# ================================================================================================== spec parsing

class SpecFromGGUFTest(Tmp):
    def test_reads_every_constant_and_finds_the_table(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0", pad_rows=7)
        spec = EngramSpec.from_gguf(fx.paths[0])
        p = fx.params
        self.assertEqual(spec.arch, "qwen4exp")
        self.assertEqual(spec.layer, 1)
        self.assertEqual((spec.ngram_size, spec.heads_per_ngram, spec.n_heads), (3, 2, 4))
        self.assertEqual(spec.multipliers, tuple(p["multipliers"]))
        self.assertEqual(spec.head_offsets, tuple(p["head_offsets"]))
        self.assertEqual(spec.head_vocab_sizes, tuple(p["head_vocab_sizes"]))
        self.assertEqual((spec.eos_token_id, spec.image_token_id, spec.embd_token), (5, 0, 5))
        self.assertEqual((spec.row_width, spec.conv_kernel, spec.block_count), (32, 4, 4))
        self.assertEqual((spec.layout, spec.table_name, spec.table_type_name), ("merged", ea.TABLE_TENSOR, "Q8_0"))
        self.assertEqual(spec.table_rows, spec.rows_needed + 7)
        self.assertIsNone(spec.table_scale)
        self.assertEqual(spec.head_orders, (2, 2, 3, 3))
        self.assertEqual(spec.warnings, ())
        self.assertTrue(spec.address_fingerprint.startswith("qwen4exp-ple:"))

    def test_spec_round_trips_through_a_dict(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F16", params={"image_token_id": 77})
        spec = EngramSpec.from_gguf(fx.paths[0])
        back = EngramSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
        self.assertEqual(back.address_fingerprint, spec.address_fingerprint)
        self.assertEqual(back.embd_token, 77)
        toks = random_tokens(np.random.default_rng(0), 50, 600, 5)
        np.testing.assert_array_equal(row_ids(back, toks), row_ids(spec, toks))
        with self.assertRaises(EngramError):            # no files: rows can't be read from a bare dict
            read_rows(None, back, [[0]])

    def test_split_model_found_from_its_first_shard(self):
        fx = write_engram_gguf(self.tmp / "m.gguf", "Q5_1", split=True)
        self.assertEqual(len(fx.paths), 2)
        self.assertNotIn(ea.TABLE_TENSOR, GGUFIndex.open(fx.paths[0]).tensors)   # metadata-only first shard
        spec = EngramSpec.from_gguf(fx.paths[0])
        self.assertEqual(len(spec.files), 2)
        self.assertEqual(spec.table_type_name, "Q5_1")
        # giving the second shard first still takes metadata from split.no == 0
        spec2 = EngramSpec.from_gguf([fx.paths[1], fx.paths[0]])
        self.assertEqual(spec2.address_fingerprint, spec.address_fingerprint)

    def test_accepts_readers_gguffile_and_indexes(self):
        fx = write_engram_gguf(self.tmp / "m.gguf", "Q4_0", split=True)
        by_path = EngramSpec.from_gguf(fx.paths[0])
        by_reader = EngramSpec.from_gguf([GGUFReader(p) for p in fx.paths])
        by_index = EngramSpec.from_gguf([GGUFIndex.open(p) for p in fx.paths])

        class SetLike:                                  # anything that lists its files
            def __init__(self, paths):
                self.paths = paths
        by_set = EngramSpec.from_gguf(SetLike(fx.paths))
        single = write_engram_gguf(self.tmp / "s.gguf", "Q4_0")
        from periscope.gguf_io import GGUFFile
        by_gguffile = EngramSpec.from_gguf(GGUFFile.open(single.paths[0]))
        for s in (by_reader, by_index, by_set):
            self.assertEqual(s.address_fingerprint, by_path.address_fingerprint)
            self.assertEqual((s.table_type, s.table_rows, s.layout), (by_path.table_type, by_path.table_rows, "merged"))
        self.assertEqual(by_gguffile.address_fingerprint, by_path.address_fingerprint)
        rows = row_ids(by_path, random_tokens(np.random.default_rng(1), 30, 600, 5))
        np.testing.assert_array_equal(read_rows(None, by_reader, rows), read_rows(None, by_path, rows))

    def test_accepts_periscope_gguf_set(self):
        try:
            from periscope.gguf_io import GGUFSet
        except ImportError:
            self.skipTest("periscope.gguf_io has no GGUFSet")
        fx = write_engram_gguf(self.tmp / "m.gguf", "Q8_0", split=True, scale=2.0)
        by_path = EngramSpec.from_gguf(fx.paths[0])
        with GGUFSet.open(fx.paths[1]) as g:              # any part opens all of them
            spec = EngramSpec.from_gguf(g)
            self.assertEqual(spec.address_fingerprint, by_path.address_fingerprint)
            self.assertEqual((spec.table_type_name, spec.table_rows, spec.table_scale), ("Q8_0", by_path.table_rows, 2.0))
            rows = row_ids(spec, [10, 20, 30, 40])
            np.testing.assert_array_equal(read_rows(None, spec, rows), fx.table[rows] * np.float32(2.0))
            np.testing.assert_array_equal(read_rows(g, by_path, rows), read_rows(None, by_path, rows))

    def test_header_index_agrees_with_gguf_reader(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0", scale=0.25)
        mine, theirs = GGUFIndex.open(fx.paths[0]), GGUFIndex.from_reader(GGUFReader(fx.paths[0]))
        for key in ("qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.layers",
                    "qwen4exp.ple.ngram_size", "general.architecture"):
            a, b = mine.kv[key], theirs.kv[key]
            self.assertEqual((a.type, a.subtype), (b.type, b.subtype), key)
            if isinstance(a.value, np.ndarray):
                self.assertEqual(a.value.dtype, b.value.dtype)
                np.testing.assert_array_equal(a.value, b.value)
            else:
                self.assertEqual(a.value, b.value)
        self.assertEqual(mine.kv["qwen4exp.ple.layer_multipliers"].value.dtype, np.dtype("<u8"))   # exact uint64
        for name, t in mine.tensors.items():
            u = theirs.tensors[name]
            self.assertEqual((t.ggml_type, t.shape, t.offset), (u.ggml_type, u.shape, u.offset), name)

    def test_missing_shard_is_reported_not_fatal(self):
        fx = write_engram_gguf(self.tmp / "m.gguf", "Q8_0", split=True)
        os.unlink(fx.paths[1])
        spec = EngramSpec.from_gguf(fx.paths[0])
        self.assertEqual(spec.layout, "none")
        self.assertTrue(any("missing shard" in w for w in spec.warnings))
        self.assertTrue(any(ea.TABLE_TENSOR in w for w in spec.warnings))
        self.assertEqual(row_ids(spec, [1, 2, 3]).shape, (3, 4))     # addresses still work
        with self.assertRaises(EngramError):
            read_rows(None, spec, [[0]])

    def test_table_can_come_from_a_separate_file(self):
        # like the converter's --no-ple model plus a --ple-only table file
        meta = write_engram_gguf(self.tmp / "model.gguf", "Q8_0", seed=3)
        table = write_engram_gguf(self.tmp / "table.gguf", "IQ4_NL", seed=3)
        spec = EngramSpec.from_gguf([meta.paths[0]])
        rows = row_ids(spec, [9, 8, 7, 6])
        np.testing.assert_array_equal(read_rows(table.paths[0], spec, rows), table.table[rows])

    def test_metadata_only_model_plus_scaled_table_file(self):
        # --no-ple model (metadata, no table) + --ple-only FP8 table carrying its scale
        model = write_engram_gguf(self.tmp / "model.gguf", "Q8_0", seed=4, split=True)
        os.unlink(model.paths[1])
        table = write_engram_gguf(self.tmp / "ple.gguf", "F8_E4M3", seed=4, scale=0.125)
        spec = EngramSpec.from_gguf(model.paths[0])
        self.assertEqual(spec.layout, "none")
        rows = row_ids(spec, [3, 1, 4, 1, 5])
        np.testing.assert_array_equal(read_rows(table.paths[0], spec, rows), table.table[rows] * np.float32(0.125))
        both = EngramSpec.from_gguf([model.paths[0], table.paths[0]])
        self.assertEqual((both.layout, both.table_scale, both.table_type_name), ("merged", 0.125, "F8_E4M3"))

    def test_no_engram_keys(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32", omit=("ple.layers",))
        with self.assertRaisesRegex(EngramError, "no n-gram hash table"):
            EngramSpec.from_gguf(fx.paths[0])

    def test_required_keys(self):
        for key in ("ple.ngram_size", "ple.eos_token_id", "embedding_length_per_layer_input", "ple.head_offsets"):
            fx = write_engram_gguf(self.tmp / f"{key}.gguf", "F32", omit=(key,))
            with self.assertRaisesRegex(EngramError, "missing", msg=key):
                EngramSpec.from_gguf(fx.paths[0])

    def test_llamacpp_array_types_are_enforced(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32", array_type=GGUFValueType.INT64)
        with self.assertRaisesRegex(EngramError, "UINT64"):
            EngramSpec.from_gguf(fx.paths[0])
        with self.assertLogs("periscope.packs.engram_addr", "WARNING") as logs:
            lenient = EngramSpec.from_gguf(fx.paths[0], strict=False)
        self.assertTrue(any("UINT64" in w for w in lenient.warnings))
        self.assertEqual(len(logs.records), 3)          # one per array, logged as well as recorded
        good = EngramSpec.from_gguf(write_engram_gguf(self.tmp / "g.gguf", "F32").paths[0])
        self.assertEqual(lenient.address_fingerprint, good.address_fingerprint)

    def test_range_checks_match_llamacpp(self):
        cases = {
            "too few multipliers": ({"multipliers": [3, 5]}, "at least 3"),
            "ngram size": ({"ngram_size": 9, "heads_per_ngram": 1, "multipliers": [1] * 9,
                            "head_offsets": list(range(0, 80, 10)), "head_vocab_sizes": [10] * 8}, "out of range"),
            "zero vocab": ({"head_vocab_sizes": [10, 0, 10, 10]}, "int32 row index"),
            "too many layers": ({"layers": [1, 2]}, "only one PLE layer"),
            "layer out of range": ({"layers": [9]}, "out of range"),
            "past int32": ({"head_offsets": [0, 10, 20, 2**31 - 5], "head_vocab_sizes": [10, 10, 10, 10]},
                           "int32 row index"),
        }
        for name, (params, msg) in cases.items():
            p = dict(params)
            fx_rows = 64 if name == "past int32" else None
            fx = write_engram_gguf(self.tmp / f"{name}.gguf", "F32", params=p, table_rows=fx_rows)
            with self.assertRaisesRegex(EngramError, msg, msg=name):
                EngramSpec.from_gguf(fx.paths[0])

    def test_overlapping_heads(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32",
                               params={"head_offsets": [0, 50, 100, 150], "head_vocab_sizes": [60, 50, 50, 50]})
        with self.assertRaisesRegex(EngramError, "overlapping"):
            EngramSpec.from_gguf(fx.paths[0])
        with self.assertLogs("periscope.packs.engram_addr", "WARNING"):
            spec = EngramSpec.from_gguf(fx.paths[0], strict=False)   # b12973 did not check this
        self.assertTrue(any("overlapping" in w for w in spec.warnings))

    def test_table_shape_checks(self):
        p = write_engram_gguf(self.tmp / "ok.gguf", "F32").params
        small = write_engram_gguf(self.tmp / "small.gguf", "F32",
                                  table_rows=max(o + v for o, v in zip(p["head_offsets"], p["head_vocab_sizes"])) - 1)
        with self.assertRaisesRegex(EngramError, "too few for the PLE head ranges"):
            EngramSpec.from_gguf(small.paths[0])
        wide = write_engram_gguf(self.tmp / "wide.gguf", "F32",
                                 extra_kv={"qwen4exp.embedding_length_per_layer_input": (64, GGUFValueType.UINT32)},
                                 omit=("embedding_length_per_layer_input",))
        with self.assertRaisesRegex(EngramError, "expected \\[64, rows\\]"):
            EngramSpec.from_gguf(wide.paths[0])

    def test_other_architectures_refused(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32", arch="deepseek41")
        with self.assertRaisesRegex(EngramError, "only qwen4exp"):
            EngramSpec.from_gguf(fx.paths[0])
        with self.assertLogs("periscope.packs.engram_addr", "WARNING"):
            spec = EngramSpec.from_gguf(fx.paths[0], strict=False)
        self.assertEqual(spec.arch, "deepseek41")

    def test_warns_when_the_layer_is_not_linear_attention(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32", params={"full_attention_interval": 2})
        spec = EngramSpec.from_gguf(fx.paths[0])
        self.assertTrue(any("not a linear attention layer" in w for w in spec.warnings))

    def test_image_token(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32", params={"image_token_id": 151655})
        spec = EngramSpec.from_gguf(fx.paths[0])
        self.assertEqual((spec.image_token_id, spec.embd_token), (151655, 151655))

    def test_head_of_row(self):
        spec = make_spec(vocab=[3, 4, 5, 6], offsets=[10, 0, 4, 20])
        head, local = spec.head_of_row([0, 3, 4, 9, 10, 12, 13, 20, 25, 26])
        # heads own [10,13), [0,4), [4,9), [20,26); rows 9, 13 and 26 belong to none
        self.assertEqual(head.tolist(), [1, 1, 2, -1, 0, 0, -1, 3, 3, -1])
        self.assertEqual(local.tolist(), [0, 3, 0, -1, 0, 2, -1, 0, 5, -1])

    def test_cli_prints_spec_and_rows(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ea.main([fx.paths[0], "--tokens", "1,2,3", "--rows"]), 0)
        text = buf.getvalue()
        self.assertIn('"table_type": "Q8_0"', text)
        lines = [json.loads(ln) for ln in text.splitlines() if ln.startswith('{"pos"')]
        self.assertEqual([ln["pos"] for ln in lines], [0, 1, 2])
        self.assertEqual(len(lines[0]["rows"]), 4)
        self.assertEqual(len(lines[0]["first_values"]), 4)


# ================================================================================================== addresses

class RowIdsTest(unittest.TestCase):
    def test_hand_worked_example(self):
        # m = (5, 11, 13), eos 7, four heads of 10 rows. Position 0: ctx (1, 7, 7):
        # order 2: 1*5 ^ 7*11 = 5 ^ 77 = 72 -> 2;  order 3: 72 ^ 7*13 = 72 ^ 91 = 19 -> 9
        spec = make_spec()
        rows = row_ids(spec, [1, 2, 7, 3, 4, 5])
        self.assertEqual(rows.tolist(), [[2, 12, 29, 39], [1, 11, 20, 30], [3, 13, 26, 36],
                                         [6, 16, 25, 35], [3, 13, 20, 30], [3, 13, 28, 38]])
        self.assertEqual(rows.dtype, np.int64)

    def test_window_edges(self):
        spec = make_spec(ngram=4, per=1, mult=(3, 5, 7, 11), eos=0)
        ctx = ngram_contexts(spec, [10, 11, 12, 13, 0, 14, 15, 16])
        self.assertEqual(ctx.tolist(), [
            [10, 0, 0, 0],      # nothing before the start: every slot reads as EOS
            [11, 10, 0, 0],
            [12, 11, 10, 0],
            [13, 12, 11, 10],   # full window
            [0, 13, 12, 11],    # the token's own EOS does not cut its own window
            [14, 0, 0, 0],      # an EOS predecessor cuts it and everything older
            [15, 14, 0, 0],
            [16, 15, 14, 0],
        ])

    def test_eos_further_back_cuts_only_older_slots(self):
        spec = make_spec(ngram=4, per=1, mult=(3, 5, 7, 11), eos=9)
        self.assertEqual(ngram_contexts(spec, [1, 9, 2, 3]).tolist()[-1], [3, 2, 9, 9])

    def test_no_bos_rule(self):
        # a BOS-like first token is hashed like any token; only EOS is special
        spec = make_spec(eos=7)
        a, b = row_ids(spec, [1, 2, 3]), row_ids(spec, [100, 2, 3])
        self.assertNotEqual(a[1].tolist(), b[1].tolist())
        np.testing.assert_array_equal(row_ids(spec, [7, 2, 3])[1:], row_ids(spec, [2, 3]))   # EOS start == no start

    def test_rows_stay_in_each_heads_range(self):
        rng = np.random.default_rng(1)
        for _ in range(40):
            spec = random_spec(rng, big=bool(rng.integers(0, 2)))
            rows = row_ids(spec, random_tokens(rng, 60, 200_000, spec.eos_token_id, 0.05))
            off, voc = np.array(spec.head_offsets), np.array(spec.head_vocab_sizes)
            self.assertTrue(((rows >= off) & (rows < off + voc)).all())

    def test_matches_python_integer_oracle(self):
        rng = np.random.default_rng(2)
        for case in range(150):
            spec = random_spec(rng, big=case % 3 == 0)
            toks = random_tokens(rng, int(rng.integers(0, 40)), 2**31 - 1 if case % 5 == 0 else 300,
                                 spec.eos_token_id, float(rng.choice([0.0, 0.1, 0.4])))
            embd = (rng.random(len(toks)) < 0.2) if case % 2 else None
            got = row_ids(spec, toks, embd).tolist()
            self.assertEqual(got, reference_rows(spec, toks, embd), f"case {case}")

    def test_rows_depend_only_on_the_window(self):
        rng = np.random.default_rng(3)
        spec = random_spec(rng)
        n = spec.ngram_size
        toks = random_tokens(rng, 80, 1000, spec.eos_token_id, 0.0)
        full = row_ids(spec, toks)
        for p in range(n - 1, len(toks)):
            other = random_tokens(rng, 5, 1000, spec.eos_token_id, 0.0) + toks[p - n + 1:p + 1]
            np.testing.assert_array_equal(row_ids(spec, other)[-1], full[p])

    def test_casing_variants_read_different_rows(self):
        spec = make_spec(ngram=3, per=8, mult=(2**41 + 1, 2**43 + 3, 2**44 + 5), vocab=[100_003] * 16)
        godot, godot_lower = [791, 4470, 354, 17], [791, 9183, 354, 17]       # " Godot" vs " godot"
        a, b = row_ids(spec, godot), row_ids(spec, godot_lower)
        self.assertFalse(np.array_equal(a[1], b[1]))
        self.assertFalse(np.array_equal(a[2], b[2]))        # the change reaches the next position too
        np.testing.assert_array_equal(a[0], b[0])

    def test_image_positions(self):
        spec = make_spec(eos=7, image=0)
        # no image id in the file: an image position hashes as EOS and so cuts the next window
        np.testing.assert_array_equal(row_ids(spec, [1, 2, 3, 4], [0, 1, 0, 0])[2], row_ids(spec, [7, 3])[1])
        spec_img = make_spec(eos=7, image=99)
        np.testing.assert_array_equal(row_ids(spec_img, [1, 2, 3, 4], [0, 1, 0, 0]), row_ids(spec_img, [1, 99, 3, 4]))

    def test_bad_input(self):
        spec = make_spec()
        self.assertEqual(row_ids(spec, []).shape, (0, 4))
        for bad in ([-1, 2], [2**31], [[1, 2], [3, 4]], [1.5]):
            with self.assertRaises(ValueError, msg=str(bad)):
                row_ids(spec, bad)
        with self.assertRaises(ValueError):
            row_ids(spec, [1, 2, 3], embd_mask=[0, 1])
        np.testing.assert_array_equal(row_ids(spec, np.array([1.0, 2.0])), row_ids(spec, [1, 2]))


# ================================================================================================== llama.cpp parity

def _find_compiler() -> str | None:
    for c in ("g++", "c++", "clang++"):
        p = shutil.which(c)
        if p:
            return p
    return None


class LlamaCppParityTest(unittest.TestCase):
    """Python row_ids against llama.cpp's own set_input / get_prev_tokens / seq_pos_tok_le, compiled from
    tests/cpp/qwen4exp_hash.cpp. Mode 0 feeds every sequence interleaved in one ubatch without memory; mode 1 feeds
    each sequence through a KV cache in ubatches of random size, so predecessors cross ubatch boundaries."""

    @classmethod
    def setUpClass(cls):
        cls.cxx = _find_compiler()
        if cls.cxx is None:
            raise unittest.SkipTest("no C++ compiler (g++, c++ or clang++) on PATH: llama.cpp parity not checked")
        cls._td = tempfile.TemporaryDirectory()
        cls.exe = os.path.join(cls._td.name, "qwen4exp_hash")
        r = subprocess.run([cls.cxx, "-std=c++17", "-O2", "-o", cls.exe, str(CPP_SRC)], capture_output=True, text=True)
        if r.returncode != 0:                       # a compiler that can't build the harness is a real failure
            raise AssertionError(f"compiling {CPP_SRC} failed:\n{r.stderr[-3000:]}")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def run_cpp(self, cases) -> list[list[list[int]]]:
        """cases: [(spec, mode, ubatch, [(tokens, types)])] -> per case, rows of all sequences concatenated."""
        parts = []
        for spec, mode, ub, seqs in cases:
            parts.append(f"{spec.ngram_size} {spec.heads_per_ngram} {spec.eos_token_id} {spec.image_token_id}")
            parts.append(" ".join(str(m) for m in spec.multipliers))
            parts.append(" ".join(str(o) for o in spec.head_offsets))
            parts.append(" ".join(str(v) for v in spec.head_vocab_sizes))
            parts.append(f"{mode} {ub} {len(seqs)}")
            for toks, types in seqs:
                parts.append(f"{len(toks)} " + " ".join(map(str, toks)) + " " + " ".join(map(str, types)))
        r = subprocess.run([self.exe], input="\n".join(parts) + "\n", capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = iter(r.stdout.splitlines())
        out = []
        for spec, mode, ub, seqs in cases:
            n = sum(len(t) for t, _ in seqs)
            out.append([[int(x) for x in next(lines).split()] for _ in range(n)])
        self.assertIsNone(next(lines, None), "C++ printed more rows than expected")
        return out

    def check(self, cases):
        got_cpp = self.run_cpp(cases)
        for k, ((spec, mode, ub, seqs), cpp_rows) in enumerate(zip(cases, got_cpp)):
            py = []
            for toks, types in seqs:
                py += row_ids(spec, toks, np.array(types, dtype=bool) if any(types) else None).tolist()
            self.assertEqual(py, cpp_rows, f"case {k}: mode {mode}, ubatch {ub}, spec {spec.summary()}")

    def test_random_specs_and_sequences(self):
        rng = np.random.default_rng(10)
        cases = []
        for case in range(300):
            spec = random_spec(rng, big=case % 4 == 0)
            seqs = []
            for _ in range(int(rng.integers(1, 4))):
                T = int(rng.integers(0, 40))
                vocab = 2**31 - 1 if case % 7 == 0 else int(rng.integers(2, 400))
                toks = random_tokens(rng, T, vocab, spec.eos_token_id, float(rng.choice([0.0, 0.05, 0.3])))
                types = [int(x) for x in (rng.random(T) < 0.15)] if case % 3 == 0 else [0] * T
                seqs.append((toks, types))
            cases.append((spec, 0, 0, seqs))
            cases.append((spec, 1, int(rng.integers(1, 9)), seqs))
        self.check(cases)

    def test_qwen4_scale_constants_long_prompts(self):
        # 16 heads (8 per order, trigram table), ~45-bit multipliers, head sizes summing to near 2^31
        rng = np.random.default_rng(11)
        vocab = [int(v) for v in rng.integers(100_000_000, 130_000_000, 16)]
        spec = make_spec(ngram=3, per=8, mult=[int(x) for x in rng.integers(2**43, 2**45, 3, dtype=np.int64)],
                         vocab=vocab, eos=151645, image=151655)
        seqs = [(random_tokens(rng, 700, 151_936, 151645, 0.01), [0] * 700) for _ in range(2)]
        cases = [(spec, 0, 0, seqs)] + [(spec, 1, ub, seqs) for ub in (1, 7, 64, 512, 2048)]
        self.check(cases)

    def test_wraparound_multipliers(self):
        rng = np.random.default_rng(12)
        spec = make_spec(ngram=8, per=8, mult=[M64 - i for i in range(8)], vocab=[int(v) for v in rng.integers(1, 10**6, 56)])
        seqs = [(random_tokens(rng, 100, 2**31 - 1, spec.eos_token_id, 0.02), [0] * 100)]
        self.check([(spec, 0, 0, seqs), (spec, 1, 3, seqs)])

    def test_fixture_spec_matches(self):
        with tempfile.TemporaryDirectory() as td:
            fx = write_engram_gguf(Path(td) / "e.gguf", "Q8_0", params={"image_token_id": 9})
            spec = EngramSpec.from_gguf(fx.paths[0])
        rng = np.random.default_rng(13)
        seqs = [(random_tokens(rng, 50, 600, 5, 0.1), [int(x) for x in rng.random(50) < 0.1]) for _ in range(4)]
        self.check([(spec, 0, 0, seqs), (spec, 1, 5, seqs)])


# ================================================================================================== rows

class ReadRowsTest(Tmp):
    def test_every_type_against_known_values(self):
        rng = np.random.default_rng(20)
        for t in TYPES:
            for split in (False, True):
                with self.subTest(type=t, split=split):
                    fx = write_engram_gguf(self.tmp / f"{t}{split}.gguf", t, split=split, seed=TYPES.index(t),
                                           pad_rows=3)
                    spec = EngramSpec.from_gguf(fx.paths[0])
                    self.assertEqual(spec.table_type_name, t)
                    rows = rng.integers(0, spec.table_rows, (7, 5))            # repeats, unsorted, 2-D
                    got = read_rows(None, spec, rows)
                    self.assertEqual(got.shape, (7, 5, 32))
                    self.assertEqual(got.dtype, np.float32)
                    np.testing.assert_array_equal(got, fx.table[rows])
                    toks = random_tokens(rng, 20, 600, 5)
                    vecs = read_rows(None, spec, row_ids(spec, toks))
                    self.assertEqual(vecs.shape, (20, spec.n_heads, 32))

    def test_scale_is_applied_after_the_gather(self):
        fx = write_engram_gguf(self.tmp / "f8.gguf", "F8_E4M3", scale=0.0625, split=True)
        spec = EngramSpec.from_gguf(fx.paths[0])
        self.assertEqual(spec.table_scale, 0.0625)
        self.assertEqual(spec.warnings, ())        # table and scale in different shards of one model is normal
        rows = np.arange(0, 40)
        np.testing.assert_array_equal(read_rows(None, spec, rows), fx.table[rows] * np.float32(0.0625))
        np.testing.assert_array_equal(read_rows(None, spec, rows, apply_scale=False), fx.table[rows])

    def test_per_head_layout(self):
        fx = write_engram_gguf(self.tmp / "ph.gguf", "IQ4_NL", layout="per_head")
        spec = EngramSpec.from_gguf(fx.paths[0])
        self.assertEqual(spec.layout, "per_head")
        self.assertTrue(any("ENGRAFT" in w for w in spec.warnings))
        rows = row_ids(spec, random_tokens(np.random.default_rng(0), 30, 600, 5))
        np.testing.assert_array_equal(read_rows(None, spec, rows), fx.table[rows])
        with self.assertRaises(IndexError):
            read_rows(None, spec, [spec.rows_needed])

    def test_out_of_range_rows(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0")
        spec = EngramSpec.from_gguf(fx.paths[0])
        with self.assertRaises(IndexError):
            read_rows(None, spec, [0, spec.table_rows])
        with self.assertRaises(IndexError):
            read_rows(None, spec, [-1])
        self.assertEqual(read_rows(None, spec, np.zeros((0, 4), dtype=np.int64)).shape, (0, 4, 32))

    def test_reads_only_the_rows_asked_for(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0")
        idx = GGUFIndex.open(fx.paths[0])
        spec = EngramSpec.from_gguf(idx)
        calls = []
        orig = idx.read
        idx.read = lambda off, n: calls.append(n) or orig(off, n)
        rows = [3, 4, 5, 5, 100, 101, 250, 3]                # three runs: 3-5, 100-101, 250
        np.testing.assert_array_equal(read_rows(None, spec, rows), fx.table[rows])
        self.assertEqual(calls, [3 * 34, 2 * 34, 1 * 34])

    def test_fp8_table_needs_our_header_reader(self):
        fx = write_engram_gguf(self.tmp / "f8.gguf", "F8_E4M3")
        try:
            GGUFReader(fx.paths[0])
            reader_ok = True
        except Exception:
            reader_ok = False
        spec = EngramSpec.from_gguf(fx.paths[0])               # always works: own header parser
        self.assertEqual((spec.table_type, spec.table_type_name), (43, "F8_E4M3"))
        if not reader_ok:
            self.assertNotIn(43, [int(t) for t in __import__("gguf").GGMLQuantizationType])

    def test_f8_e4m3_known_values(self):
        known = {0x00: 0.0, 0x38: 1.0, 0x40: 2.0, 0xB8: -1.0, 0x01: 2.0 ** -9, 0x07: 7 * 2.0 ** -9,
                 0x08: 2.0 ** -6, 0x7E: 448.0, 0xFE: -448.0, 0x3C: 1.5, 0x80: -0.0}
        raw = np.array([list(known)], dtype=np.uint8)
        got = dequantize_rows(raw, 43, len(known))[0]
        np.testing.assert_array_equal(got, np.array(list(known.values()), dtype=np.float32))
        self.assertTrue(np.isnan(dequantize_rows(np.array([[0x7F, 0xFF]], np.uint8), 43, 2)).all())
        allv = dequantize_rows(np.arange(256, dtype=np.uint8)[None, :], 43, 256)[0]
        ref = np.array([f8_e4m3_value(x) for x in range(256)], dtype=np.float32)
        np.testing.assert_array_equal(np.isnan(allv), np.isnan(ref))
        np.testing.assert_array_equal(allv[~np.isnan(ref)], ref[~np.isnan(ref)])

    def test_own_iq4_nl_matches_gguf(self):
        from gguf import GGMLQuantizationType, quants
        rng = np.random.default_rng(21)
        raw = rng.integers(0, 256, (9, 4 * 18), dtype=np.uint8)
        raw.reshape(9, 4, 18)[:, :, :2] = rng.uniform(-0.1, 0.1, (9, 4)).astype("<f2").view(np.uint8).reshape(9, 4, 2)
        np.testing.assert_array_equal(dequantize_iq4_nl(raw, 128),
                                      quants.dequantize(raw, GGMLQuantizationType.IQ4_NL).astype(np.float32))

    def test_unknown_type_is_refused(self):
        with self.assertRaises(EngramError):
            ea.ggml_type_info(999)


# ================================================================================================== atlas

class AtlasTest(unittest.TestCase):
    def brute(self, spec, seqs, labels, spans=None):
        reads, ngrams, labs = defaultdict(int), defaultdict(set), defaultdict(set)
        for i, s in enumerate(seqs):
            ctx = ngram_contexts(spec, s)
            rows = row_ids(spec, s)
            lo, hi = spans[i] if spans and spans[i] else (0, len(s))
            for p in range(lo, hi):
                for h in range(spec.n_heads):
                    r = int(rows[p, h])
                    reads[r] += 1
                    ngrams[r].add(tuple(ctx[p, :spec.head_orders[h]].tolist()))
                    labs[r].add(labels[i])
        return reads, {r: len(v) for r, v in ngrams.items()}, labs

    def test_counts_collisions_and_sharing(self):
        rng = np.random.default_rng(30)
        spec = make_spec(ngram=3, per=2, mult=(2**41 + 7, 2**42 + 9, 2**44 + 1), vocab=[7, 11, 13, 17], eos=0)
        seqs = [random_tokens(rng, int(rng.integers(3, 25)), 50, 0, 0.05) for _ in range(12)]
        labels = ["f1", "f1", "f2", "f3", "f3", "f4", "f5", "f6", "f6", "f7", "f8", "f9"]
        a = atlas(spec, seqs, labels)
        reads, ngr, labs = self.brute(spec, seqs, labels)
        self.assertEqual(a.row_reads, dict(reads))
        self.assertEqual(a.row_ngrams, ngr)
        self.assertEqual({r: set(v) for r, v in a.row_labels.items()}, dict(labs))
        self.assertEqual(a.n_positions, sum(len(s) for s in seqs))
        self.assertEqual(a.n_reads, a.n_positions * spec.n_heads)
        self.assertEqual(sum(a.row_reads.values()), a.n_reads)
        self.assertEqual(set(a.collisions()), {r for r, k in ngr.items() if k > 1})
        self.assertTrue(a.collisions(), "tiny heads must collide")
        f1 = a.per_label["f1"]
        expect_rows = sorted(set(row_ids(spec, seqs[0]).ravel().tolist()) | set(row_ids(spec, seqs[1]).ravel().tolist()))
        self.assertEqual(f1["rows"], expect_rows)
        self.assertEqual(f1["reads"], (len(seqs[0]) + len(seqs[1])) * spec.n_heads)
        self.assertEqual(f1["shared"], sum(1 for r in expect_rows if len(labs[r]) > 1))
        self.assertEqual(f1["collided"], sum(1 for r in expect_rows if ngr[r] > 1))
        s = a.summary()
        self.assertEqual(s["distinct_rows"], len(reads))
        self.assertEqual(sum(o["reads"] for o in s["per_order"].values()), a.n_reads)
        self.assertEqual(sorted(s["per_order"]), [2, 3])
        json.dumps(a.to_dict())

    def test_spans_count_only_the_answer_but_hash_the_prompt(self):
        spec = make_spec(ngram=3, per=2, vocab=[1009, 1013, 1019, 1021], eos=0)
        prompt, answer = [5, 6, 7, 8], [9, 10, 11]
        a = atlas(spec, [prompt + answer], ["q"], spans=[(len(prompt), len(prompt) + len(answer))])
        self.assertEqual(a.n_positions, 3)
        self.assertEqual(a.skipped_positions, 4)
        want = row_ids(spec, prompt + answer)[len(prompt):]
        self.assertEqual(a.per_label["q"]["rows"], sorted(set(want.ravel().tolist())))
        alone = row_ids(spec, answer)
        self.assertFalse(np.array_equal(want[:2], alone[:2]))      # the prompt changed the answer's first rows
        with self.assertRaises(ValueError):
            atlas(spec, [answer], ["q"], spans=[(2, 9)])

    def test_casing_variants_under_one_label(self):
        spec = make_spec(ngram=3, per=8, mult=(2**41 + 1, 2**43 + 3, 2**44 + 5), vocab=[100_003] * 16)
        a = atlas(spec, [[791, 4470, 354], [791, 9183, 354], [12, 13, 14]], ["godot", "godot", "other"])
        g = a.per_label["godot"]
        self.assertGreater(g["n_rows"], len(set(row_ids(spec, [791, 4470, 354]).ravel().tolist())))
        self.assertEqual(a.per_label["other"]["shared"], 0)

    def test_empty_and_mismatched_input(self):
        spec = make_spec()
        a = atlas(spec, [[], [1, 2]], ["empty", "x"], spans=[None, (2, 2)])
        self.assertEqual(a.n_positions, 0)
        self.assertEqual(a.per_label["empty"]["n_rows"], 0)
        self.assertEqual(a.summary()["distinct_rows"], 0)
        with self.assertRaises(ValueError):
            atlas(spec, [[1]], ["a", "b"])


# ================================================================================================== threads

class ThreadSafetyTest(Tmp):
    """Periscope's server shares one cached spec between requests, so reads must not move each other's file
    position (GGUFIndex.open keeps one file handle per file)."""

    def run_threads(self, worker, n=8):
        errors: list[str] = []
        start = threading.Barrier(n)

        def run(seed):
            start.wait()                                  # start together, so the reads really interleave
            try:
                worker(seed, errors)
            except Exception as e:                        # noqa: BLE001 - report, don't kill the thread silently
                errors.append(f"thread {seed}: {e!r}")
        threads = [threading.Thread(target=run, args=(s,)) for s in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return errors

    def test_concurrent_read_rows_on_one_spec(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32", pad_rows=4000)
        spec = EngramSpec.from_gguf(fx.paths[0])

        def worker(seed, errors):
            rng = np.random.default_rng(seed)
            for _ in range(150):
                rows = rng.integers(0, spec.table_rows, 64)        # mostly separate runs: many reads per call
                if not np.array_equal(read_rows(None, spec, rows), fx.table[rows]):
                    errors.append(f"thread {seed}: wrong rows")
                    return
        self.assertEqual(self.run_threads(worker), [])

    def test_concurrent_raw_reads_on_one_index(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0", pad_rows=2000)
        data = Path(fx.paths[0]).read_bytes()
        idx = GGUFIndex.open(fx.paths[0])

        def worker(seed, errors):
            rng = np.random.default_rng(100 + seed)
            for _ in range(2000):
                off = int(rng.integers(0, len(data) - 64))
                n = int(rng.integers(1, 64))
                if idx.read(off, n) != data[off:off + n]:
                    errors.append(f"thread {seed}: wrong bytes at {off}")
                    return
        self.assertEqual(self.run_threads(worker), [])
        idx.close()
        self.assertEqual(idx.read(10, 6), data[10:16])               # reopens after close

    def test_spec_can_be_copied_and_pickled_after_reading(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q4_0")
        spec = EngramSpec.from_gguf(fx.paths[0])
        rows = [1, 2, 50]
        read_rows(None, spec, rows)                                    # opens the file handle
        for clone in (copy.deepcopy(spec), pickle.loads(pickle.dumps(spec))):
            np.testing.assert_array_equal(read_rows(None, clone, rows), fx.table[rows])
            self.assertEqual(clone.address_fingerprint, spec.address_fingerprint)


# ================================================================================================== which file the table comes from

def write_tensor_file(path, tensors: dict, arch="qwen4exp") -> str:
    """A GGUF holding just the given float32 tensors (no engram metadata)."""
    w = GGUFWriter(str(path), arch=arch)
    for name, arr in tensors.items():
        w.add_tensor(name, np.asarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


class TableFileRulesTest(Tmp):
    """llama.cpp's loader: a table-only extra file replaces the model's table; other duplicates are refused."""

    def test_table_only_extra_replaces_the_models_table(self):
        model = write_engram_gguf(self.tmp / "model.gguf", "Q8_0", seed=3, extra_tensors=BODY)
        ple = write_engram_gguf(self.tmp / "edited-ple.gguf", "IQ4_NL", seed=3)
        self.assertFalse(GGUFIndex.open(model.paths[0]).is_table_only())
        self.assertTrue(GGUFIndex.open(ple.paths[0]).is_table_only())
        self.assertFalse(np.array_equal(model.table, ple.table))
        for files in ([model.paths[0], ple.paths[0]], [ple.paths[0], model.paths[0]]):   # either order
            with self.subTest(files=[Path(f).name for f in files]):
                spec = EngramSpec.from_gguf(files)
                self.assertEqual((spec.table_type_name, spec.layout), ("IQ4_NL", "merged"))
                self.assertTrue(any("edited-ple.gguf replaces the one in" in w for w in spec.warnings), spec.warnings)
                rows = row_ids(spec, [9, 8, 7, 6])
                np.testing.assert_array_equal(read_rows(None, spec, rows), ple.table[rows])
                np.testing.assert_array_equal(read_rows(files, EngramSpec.from_gguf(model.paths[0]), rows),
                                              ple.table[rows])          # naming both files explicitly agrees
        alone = EngramSpec.from_gguf(model.paths[0])
        rows = row_ids(alone, [9, 8, 7, 6])
        np.testing.assert_array_equal(read_rows(None, alone, rows), model.table[rows])

    def test_table_file_over_a_split_model(self):
        model = write_engram_gguf(self.tmp / "m.gguf", "Q5_1", seed=5, split=True)     # metadata shard + table shard
        ple = write_engram_gguf(self.tmp / "ple.gguf", "Q8_0", seed=5)
        spec = EngramSpec.from_gguf([model.paths[0], ple.paths[0]])                   # shard 2 found from shard 1
        self.assertEqual(len(spec.files), 3)
        self.assertEqual(spec.table_type_name, "Q8_0")
        rows = np.arange(0, 60)
        np.testing.assert_array_equal(read_rows(None, spec, rows), ple.table[rows])

    def test_the_models_scale_still_multiplies_a_replacement_table(self):
        model = write_engram_gguf(self.tmp / "model.gguf", "F8_E4M3", seed=6, scale=0.125)   # table + scale
        ple = write_engram_gguf(self.tmp / "ple.gguf", "F8_E4M3", seed=7, params=model.params)  # edited bytes
        spec = EngramSpec.from_gguf([model.paths[0], ple.paths[0]])
        self.assertEqual(spec.table_scale, 0.125)
        self.assertTrue(any("multiplied by" in w and "ple.gguf" in w for w in spec.warnings), spec.warnings)
        rows = np.arange(0, 30)
        np.testing.assert_array_equal(read_rows(None, spec, rows), ple.table[rows] * np.float32(0.125))
        np.testing.assert_array_equal(read_rows(None, spec, rows, apply_scale=False), ple.table[rows])

    def test_duplicates_llamacpp_refuses(self):
        model = write_engram_gguf(self.tmp / "model.gguf", "Q8_0", seed=3, extra_tensors=BODY)
        a = write_engram_gguf(self.tmp / "a.gguf", "Q8_0", seed=3)
        b = write_engram_gguf(self.tmp / "b.gguf", "Q4_0", seed=3)
        # two table files: the second may replace only the model's table, not the first extra's
        with self.assertRaisesRegex(EngramError, "not another extra file's"):
            EngramSpec.from_gguf([model.paths[0], a.paths[0], b.paths[0]])
        # an extra that holds more than the table may not replace it
        scaled = write_engram_gguf(self.tmp / "scaled.gguf", "F8_E4M3", seed=3, scale=0.5)
        with self.assertRaisesRegex(EngramError, "only a file holding nothing but the table"):
            EngramSpec.from_gguf([model.paths[0], scaled.paths[0]])
        with self.assertRaisesRegex(EngramError, "not another extra file's"):          # read_rows: same rules
            read_rows([model.paths[0], a.paths[0], b.paths[0]], EngramSpec.from_gguf(model.paths[0]), [1])

    def test_a_repeated_non_engram_tensor_is_soft(self):
        model = write_engram_gguf(self.tmp / "model.gguf", "Q8_0", seed=3, extra_tensors=BODY)
        other = write_tensor_file(self.tmp / "other.gguf", BODY)
        with self.assertRaisesRegex(EngramError, "token_embd.weight"):
            EngramSpec.from_gguf([model.paths[0], other])
        with self.assertLogs("periscope.packs.engram_addr", "WARNING"):
            spec = EngramSpec.from_gguf([model.paths[0], other], strict=False)
        self.assertTrue(any("token_embd.weight" in w for w in spec.warnings))
        rows = [0, 5, 9]
        np.testing.assert_array_equal(read_rows(None, spec, rows), model.table[rows])   # the table is unaffected

    def test_a_table_only_extra_without_metadata(self):
        model = write_engram_gguf(self.tmp / "model.gguf", "F32", seed=8, extra_tensors=BODY)
        bare = write_tensor_file(self.tmp / "bare.gguf", {ea.TABLE_TENSOR: model.table * 2}, arch="none")   # no engram keys
        spec = EngramSpec.from_gguf([bare, model.paths[0]])        # the model is found even when given second
        self.assertEqual(spec.arch, "qwen4exp")
        np.testing.assert_array_equal(read_rows(None, spec, [0, 7]), model.table[[0, 7]] * 2)


# ================================================================================================== scale of a named table

class ReadRowsScaleRuleTest(Tmp):
    def test_which_scale_applies_to_a_named_table_source(self):
        fp8 = write_engram_gguf(self.tmp / "fp8.gguf", "F8_E4M3", seed=4, scale=0.125)
        spec = EngramSpec.from_gguf(fp8.paths[0])
        back = EngramSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
        rows = row_ids(spec, [3, 1, 4, 1, 5])
        q8 = write_engram_gguf(self.tmp / "q8.gguf", "Q8_0", seed=4, extra_tensors=BODY)   # another whole quant
        ple = write_engram_gguf(self.tmp / "ple.gguf", "F8_E4M3", seed=9, params=fp8.params)   # table only
        own = write_engram_gguf(self.tmp / "own.gguf", "F8_E4M3", seed=10, params=fp8.params, scale=0.5)
        for s in (spec, back):
            with self.subTest(spec="from file" if s is spec else "from dict"):
                # a whole model without a scale: its converter folded any scale in, so its values are final
                np.testing.assert_array_equal(read_rows(q8.paths[0], s, rows), q8.table[rows])
                # a table-only file, loaded with --shard next to the FP8 model: llama.cpp keeps the model's scale
                np.testing.assert_array_equal(read_rows(ple.paths[0], s, rows), ple.table[rows] * np.float32(0.125))
                # a source with its own scale uses it
                np.testing.assert_array_equal(read_rows(own.paths[0], s, rows), own.table[rows] * np.float32(0.5))
                # the model plus an overlay, both named: the overlay's rows times the model's scale
                np.testing.assert_array_equal(read_rows([fp8.paths[0], ple.paths[0]], s, rows),
                                              ple.table[rows] * np.float32(0.125))
        np.testing.assert_array_equal(read_rows(None, spec, rows), fp8.table[rows] * np.float32(0.125))


# ================================================================================================== table checks

class TableSourceChecksTest(Tmp):
    HEADS = {"head_vocab_sizes": [100] * 4, "head_offsets": [0, 100, 200, 300]}
    SMALL = {"head_vocab_sizes": [10] * 4, "head_offsets": [0, 10, 20, 30]}

    def test_per_head_source_must_match_the_spec(self):
        big = write_engram_gguf(self.tmp / "big.gguf", "F32", layout="per_head", params=self.HEADS)
        spec = EngramSpec.from_gguf(big.paths[0])
        small = write_engram_gguf(self.tmp / "small.gguf", "F32", layout="per_head", params=self.SMALL)
        with self.assertRaisesRegex(EngramError, r"small.gguf has shape \[32, 10\], expected \[32, 100\]"):
            read_rows(small.paths[0], spec, [15])
        wide = write_engram_gguf(self.tmp / "wide.gguf", "F32", layout="per_head", params={**self.HEADS, "width": 64})
        with self.assertRaisesRegex(EngramError, r"expected \[32, 100\]"):
            read_rows(wide.paths[0], spec, [3])
        same = write_engram_gguf(self.tmp / "same.gguf", "Q8_0", layout="per_head", seed=2, params=self.HEADS)
        rows = np.array([0, 99, 100, 250, 399])
        np.testing.assert_array_equal(read_rows(same.paths[0], spec, rows), same.table[rows])

    def test_layout_follows_the_source(self):
        merged = write_engram_gguf(self.tmp / "m.gguf", "F32", params=self.HEADS)
        per_head = write_engram_gguf(self.tmp / "p.gguf", "F16", layout="per_head", seed=1, params=self.HEADS)
        mspec, pspec = EngramSpec.from_gguf(merged.paths[0]), EngramSpec.from_gguf(per_head.paths[0])
        rows = np.array([5, 150, 399])
        np.testing.assert_array_equal(read_rows(per_head.paths[0], mspec, rows), per_head.table[rows])
        np.testing.assert_array_equal(read_rows(merged.paths[0], pspec, rows), merged.table[rows])

    def test_merged_source_too_small_or_too_narrow(self):
        spec = EngramSpec.from_gguf(write_engram_gguf(self.tmp / "m.gguf", "F32", params=self.HEADS).paths[0])
        small = write_engram_gguf(self.tmp / "s.gguf", "F32", params=self.SMALL)
        with self.assertRaisesRegex(EngramError, "too few for the PLE head ranges"):
            read_rows(small.paths[0], spec, [5])                  # refused before any row is read
        wide = write_engram_gguf(self.tmp / "w.gguf", "F32", params={**self.HEADS, "width": 64})
        with self.assertRaisesRegex(EngramError, r"expected \[32, rows\]"):
            read_rows(wide.paths[0], spec, [5])

    def test_row_ids_must_be_integers(self):
        fx = write_engram_gguf(self.tmp / "e.gguf", "F32")
        spec = EngramSpec.from_gguf(fx.paths[0])
        for bad in ([3.9], [True, False], ["3"], [float("nan")], [1.5, 2.0]):
            with self.assertRaises(ValueError, msg=str(bad)):
                read_rows(None, spec, bad)
        np.testing.assert_array_equal(read_rows(None, spec, [3.0, 4.0]), fx.table[[3, 4]])
        np.testing.assert_array_equal(read_rows(None, spec, np.array([[3], [4]], np.uint32)), fx.table[[[3], [4]]])
        with self.assertRaises(IndexError):
            read_rows(None, spec, np.array([2**63 + 5], dtype=np.uint64))
        with self.assertRaises(ValueError):
            spec.head_of_row([2.5])

    def test_missing_files(self):
        with self.assertRaisesRegex(FileNotFoundError, "none of the model's files exist: .*nope-00003-of-00003"):
            EngramSpec.from_gguf(str(self.tmp / "nope-00001-of-00003.gguf"))
        with self.assertRaises(FileNotFoundError):
            EngramSpec.from_gguf(str(self.tmp / "nope.gguf"))
        with self.assertRaisesRegex(EngramError, "no GGUF files given"):
            EngramSpec.from_gguf([])


# ================================================================================================== hand-built specs

class SpecValuesTest(unittest.TestCase):
    def test_numpy_scalars_are_normalised(self):
        spec = EngramSpec(arch="qwen4exp", layer=np.int32(1), ngram_size=np.int64(3), heads_per_ngram=np.uint8(2),
                          multipliers=tuple(np.array([5, 11, 13], dtype=np.uint64)),
                          head_offsets=tuple(np.arange(0, 40, 10)), head_vocab_sizes=tuple(np.full(4, 10)),
                          eos_token_id=np.int64(7), row_width=np.int32(32), table_scale=np.float32(0.5))
        plain = make_spec()
        self.assertEqual(spec.address_fingerprint, plain.address_fingerprint)
        for v in (spec.layer, spec.ngram_size, spec.eos_token_id, *spec.multipliers, *spec.head_offsets):
            self.assertIs(type(v), int)
        self.assertIs(type(spec.table_scale), float)
        json.dumps(spec.summary())
        json.dumps(spec.to_dict())
        json.dumps(atlas(spec, [[1, 2, 3]]).to_dict())
        np.testing.assert_array_equal(row_ids(spec, [1, 2, 7, 3]), row_ids(plain, [1, 2, 7, 3]))
        top = make_spec(mult=tuple(np.array([M64, M64 - 1, 2**63], dtype=np.uint64)))
        self.assertEqual(top.multipliers, (M64, M64 - 1, 2**63))             # exact, no float on the way

    def test_non_integers_are_refused(self):
        for bad in (2.5, True, float(2**60), "7", None):
            with self.assertRaises(EngramError, msg=repr(bad)):
                make_spec(eos=bad)
        with self.assertRaises(EngramError):
            make_spec(mult=(5.0, 11.5, 13))
        self.assertEqual(make_spec(mult=(5.0, 11.0, 13.0)).multipliers, (5, 11, 13))
        d = make_spec().to_dict()
        d["multipliers"] = [5.5, 11, 13]                  # from_dict used to truncate this to 5 silently
        with self.assertRaises(EngramError):
            EngramSpec.from_dict(d)


# ================================================================================================== atlas at depth

def brute_atlas(spec, seqs, labels, spans=None):
    """Every count of `atlas`, by looping over positions and heads with Python sets."""
    reads, ngrams, labs = defaultdict(int), defaultdict(set), defaultdict(list)
    per_label = {lab: {"rows": set(), "reads": 0} for lab in labels}
    order_rows, order_ngrams, order_row_ngrams = defaultdict(set), defaultdict(set), defaultdict(lambda: defaultdict(set))
    P = 0
    for i, s in enumerate(seqs):
        ctx, rows = ngram_contexts(spec, s), row_ids(spec, s)
        lo, hi = spans[i] if spans and spans[i] is not None else (0, len(s))
        for p in range(lo, hi):
            P += 1
            for h in range(spec.n_heads):
                r, o = int(rows[p, h]), spec.head_orders[h]
                g = tuple(ctx[p, :o].tolist())
                reads[r] += 1
                ngrams[r].add(g)
                if labels[i] not in labs[r]:
                    labs[r].append(labels[i])
                per_label[labels[i]]["rows"].add(r)
                per_label[labels[i]]["reads"] += 1
                order_rows[o].add(r)
                order_ngrams[o].add(g)
                order_row_ngrams[o][r].add(g)
    ng = {r: len(v) for r, v in ngrams.items()}
    pl = {lab: {"rows": sorted(v["rows"]), "n_rows": len(v["rows"]), "reads": v["reads"],
                "shared": sum(1 for r in v["rows"] if len(labs[r]) > 1),
                "collided": sum(1 for r in v["rows"] if ng[r] > 1)} for lab, v in per_label.items()}
    per_order = {}
    for o in range(2, spec.ngram_size + 1):
        k = sum(1 for x in spec.head_orders if x == o)
        per_order[o] = {"heads": k, "reads": P * k, "distinct_rows": len(order_rows[o]),
                        "distinct_ngrams": len(order_ngrams[o]),
                        "collided_rows": sum(1 for v in order_row_ngrams[o].values() if len(v) > 1)}
    return dict(reads), ng, {r: sorted(v, key=str) for r, v in labs.items()}, pl, per_order


class AtlasDepthTest(unittest.TestCase):
    def tiny_spec(self, rng, overlap: bool) -> EngramSpec:
        ngram = int(rng.integers(2, 5))
        per = int(rng.integers(1, 4))
        n_heads = (ngram - 1) * per
        vocab = [int(v) for v in rng.integers(2, 12, n_heads)]
        if overlap:
            offsets = [int(v) for v in rng.integers(0, 10, n_heads)]       # heads share rows
        else:
            offsets = [sum(vocab[:h]) for h in range(n_heads)]
        mult = [int(x) for x in rng.integers(2**40, 2**45, ngram, dtype=np.int64)]
        return make_spec(ngram, per, mult, vocab, offsets, eos=0)

    def compare(self, spec, seqs, labels, spans=None):
        a = atlas(spec, seqs, labels, spans)
        reads, ng, labs, pl, per_order = brute_atlas(spec, seqs, labels, spans)
        self.assertEqual(a.row_reads, reads)
        self.assertEqual(a.row_ngrams, ng)
        self.assertEqual({r: sorted(v, key=str) for r, v in a.row_labels.items()}, labs)
        self.assertEqual(a.per_label, pl)
        self.assertEqual(a.per_order, per_order)
        self.assertEqual(a.collisions(), {r: k for r, k in ng.items() if k > 1})
        self.assertEqual({r: sorted(v, key=str) for r, v in a.shared_rows().items()},
                         {r: v for r, v in labs.items() if len(v) > 1})
        s = a.summary()
        self.assertEqual((s["distinct_rows"], s["collided_rows"]), (len(reads), sum(1 for k in ng.values() if k > 1)))
        self.assertEqual(s["shared_rows"], sum(1 for v in labs.values() if len(v) > 1))
        json.dumps(a.to_dict())
        return a

    def test_random_specs_against_brute_force(self):
        rng = np.random.default_rng(40)
        for case in range(40):
            with self.subTest(case=case):
                spec = self.tiny_spec(rng, overlap=case % 2 == 1)
                seqs = [random_tokens(rng, int(rng.integers(0, 20)), 30, 0, 0.1) for _ in range(int(rng.integers(1, 8)))]
                labels = [("fact", int(x)) for x in rng.integers(0, 3, len(seqs))]
                spans = [None if rng.random() < 0.5 or not s else (int(rng.integers(0, len(s) + 1)), len(s))
                         for s in seqs]
                self.compare(spec, seqs, labels, spans)

    def test_overlapping_heads_counted_exactly_and_flagged(self):
        d = dict(arch="qwen4exp", layer=1, ngram_size=3, heads_per_ngram=1, multipliers=(2**41 + 7, 2**42 + 9, 2**44 + 1),
                 head_offsets=(0, 0), head_vocab_sizes=(5, 5), eos_token_id=0, row_width=32)
        with self.assertLogs("periscope.packs.engram_addr", "WARNING"):
            spec = EngramSpec.from_dict(d)                # only warns: b12973 files can look like this
        rng = np.random.default_rng(0)
        seqs = [[int(x) for x in rng.integers(1, 40, 12)] for _ in range(6)]
        a = self.compare(spec, seqs, list(range(6)))
        self.assertTrue(any("overlap" in w for w in a.summary()["warnings"]))
        self.assertEqual(atlas(make_spec(), seqs).warnings, ())

    def test_one_ngram_on_two_heads_that_share_a_row_counts_once(self):
        # two order-2 heads with the same range: every bigram lands on the same row in both
        spec = make_spec(ngram=2, per=2, mult=(3, 7), vocab=[7, 7], offsets=[0, 0], eos=0)
        a = atlas(spec, [[1, 2]])
        self.assertEqual(a.n_reads, 4)
        self.assertEqual(sum(a.row_reads.values()), 4)
        self.assertTrue(all(k == 1 for k in a.row_ngrams.values()), a.row_ngrams)

    def test_summary_works_from_arrays_without_building_dicts(self):
        rng = np.random.default_rng(41)
        vocab = [int(v) for v in rng.integers(100_000_000, 130_000_000, 16)]
        spec = make_spec(ngram=3, per=8, mult=[int(x) for x in rng.integers(2**43, 2**45, 3, dtype=np.int64)],
                         vocab=vocab, eos=151645)
        seqs = [rng.integers(0, 151_936, 2000) for _ in range(25)]          # 50,000 tokens
        a = atlas(spec, seqs)
        s = a.summary()
        for name in ("row_reads", "row_ngrams", "row_labels", "per_label"):
            self.assertNotIn(name, a.__dict__, f"summary() built {name}")
        self.assertEqual(int(a.reads_per_row.sum()), a.n_reads)
        self.assertEqual(a.n_reads, 50_000 * 16)
        self.assertTrue((a.ngrams_per_row >= 1).all())
        self.assertTrue((np.diff(a.rows) > 0).all())
        self.assertEqual(s["distinct_rows"], a.rows.size)
        self.assertEqual(a.to_dict(detail=False), {"summary": s})
        json.dumps(a.to_dict(detail=False))
        self.assertEqual(sum(o["reads"] for o in s["per_order"].values()), a.n_reads)


if __name__ == "__main__":
    unittest.main()
