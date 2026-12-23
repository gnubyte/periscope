"""Teaching models Periscope has no code of its own for (graph/general.py): training, the adapter and the full copy it is handed
over as, interruptions, moving a strand to another architecture, a pack compiled into a model, a variant with a full copy, and
the memory all of it is planned with.

    python native/build.py && python native/build.py tests FOLDER       (once; FOLDER gets 1.4 GB)
    PERISCOPE_TINY=FOLDER LLAMA_SERVER=.../llama-server python tests/graph_train_test.py       (from engine/; two minutes)
    EVERY=1 ...                  the first class on all of llama.cpp's tiny models (about 20 minutes; PART=1/2 and 2/2 halve it)
    MODELS=mamba-dense,...       on these
    DEVICE=mps ...               on Apple's GPU (or cuda)

llama.cpp is the measure where $LLAMA_SERVER names its llama-server (and llama-quantize lies next to it): given the adapter
with --lora, or the full copy, it must compute what Periscope computed with the strand on. Before llama.cpp's CPU multiplies
something with a quantized matrix it rounds that to 8 bits, which Periscope doesn't. `rounding_as_llama_cpp` does it here for the
comparison: then a model's first layers agree as closely as those of one that isn't quantized (4e-7 of their size), until one
number falls on the other side of a half. From there on the two are apart by thousandths.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import unittest
import weakref
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import big_train_test as big  # noqa: E402
import graph_engine_test as tour  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from periscope import strand_jobs as SJ  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope.big import adapter  # noqa: E402
from periscope.big import store  # noqa: E402
from periscope.gguf_io import GGUFSet, write_edited_gguf  # noqa: E402
from periscope.graph.general import GraphModel  # noqa: E402
from periscope.packs import variant as V  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

TINY, LLAMA, DEVICE, CHATML = tour.TINY, tour.LLAMA, tour.DEVICE, tour.CHATML
QUANTIZE = next((p for p in [Path(LLAMA or "/").parent / "llama-quantize"] if LLAMA and p.exists()), None)
# Attention, experts, a state-space model, two kinds of layer in one, delta nets, one projection for q, k and v.
SAMPLE = ("llama-dense", "gemma4-dense", "gpt2-dense", "gpt-oss-moe", "deepseek32-moe", "mamba-dense", "falcon-h1-dense",
          "qwen3next-moe", "kimi-linear-moe", "lfm2-dense")
# llama-server computes something else than llama.cpp's own library for this one, with or without an adapter.
APART = {"cogvlm-dense"}
# Its small table for the words' n-grams, quantized: llama.cpp itself stops at it ("binary_op: unsupported types"), adapter or not.
NOT_QUANTIZED = {"qwen4exp-moe"}
# DeepSeek 4 begins to compress a text after 128 words: in shorter ones there is nothing for these to learn from.
LATER = {"deepseek4-moe": "attn_compressor"}
IDS = [int(x) for x in torch.randint(6, 90, (24,), generator=torch.Generator().manual_seed(3))]
EXAMPLES = big.EXAMPLES
quiet = lambda *a, **k: None                                                                                       # noqa: E731


def names() -> list[str]:
    if os.environ.get("MODELS"):
        return os.environ["MODELS"].split(",")
    if not os.environ.get("EVERY"):
        return list(SAMPLE)
    k, n = map(int, os.environ.get("PART", "1/1").split("/"))
    return [p.stem for p in tour.FILES][k - 1::n]


def apart(a, b) -> float:
    return float((a.log_softmax(-1) - b.log_softmax(-1)).abs().max())


def llama_says(path, want, words, lora=None):
    """(the largest difference to `want`, log P of each next token, in what llama-server gives after IDS; whether it goes on
    with the same words, up to the one that ends a text)"""
    with tour.llama_server(path, *(["--lora", str(lora)] if lora else [])) as ask:
        first = ask("/completion", {"prompt": IDS, "n_predict": 1, "n_probs": len(want), "temperature": 0, "cache_prompt": False})
        got = {x["id"]: x["logprob"] for x in first["completion_probabilities"][0]["top_logprobs"]}
        more = ask("/completion", {"prompt": IDS, "n_predict": len(words), "temperature": 0, "return_tokens": True,
                                   "cache_prompt": False})
    want, said = want.log_softmax(-1), more["tokens"]
    done = len(said) == len(words) or more["stop_type"] == "eos"
    return max(abs(p - float(want[i])) for i, p in got.items() if p > -60), bool(said) and done and said == words[:len(said)]


def rounded(x, kind):
    """x as llama.cpp's CPU has it when it multiplies it with a matrix of this kind (ggml-quants.c: quantize_row_q8_K, _q8_0)."""
    n = 256 if kind.endswith("_K") else 32
    if not kind.startswith("Q") or x.shape[-1] % n:
        return x
    b = x.reshape(-1, n)
    top, at = b.abs().max(-1, keepdim=True)
    if n == 256:
        by = -127 / b.gather(1, at)
        y = (b * by).round().clamp(max=127) / by
    else:
        y = (b * (127 / top)).round() * (top / 127).half().float()
    return torch.where(top > 0, y, 0.0).reshape(x.shape)


@contextlib.contextmanager
def rounding_as_llama_cpp():
    S = store.Store

    def one(real):
        return lambda self, name, part, x, back=False: real(
            self, name, part, x if back else rounded(x, self.gf.tensors[name].ggml_type.name), back)
    with mock.patch.object(S, "_mul", one(S._mul)), mock.patch.object(S, "_many", one(S._many)):
        yield


@unittest.skipUnless(tour.FILES, "llama.cpp's tiny models aren't here (PERISCOPE_TINY)")
class Case(tour.Env):
    def open(self, path, **kw):
        m = GraphModel(GGUFSet.open(str(path)), DEVICE, quiet, **{"budget": 5e8, "n_ctx": 256, **kw})
        self.addCleanup(m.close)
        return m

    def after(self, m):
        """What comes after IDS: (the logits, eight words)"""
        with torch.no_grad():
            return m.forward(IDS, m.new_state())[0].float().cpu(), m.generate(IDS, 8)

    def fit(self, m, steps=8, examples=EXAMPLES[:4], targets=None, **kw):
        m.tok = getattr(m, "tok", None) or self.words(m)
        targets = targets or st.candidate_targets(m, "mixer")
        kw = {"r": 4, "alpha": 8.0, "lr": 1e-2, "batch": 4, "warmup": 1, "log": quiet, **kw}
        return st.train(m, m.tok, m.arch, examples, targets, steps=steps, **kw)

    @staticmethod
    def words(m):
        return m.tokenizer


# ------------------------------------------------------------------------------- what is learned, and handed over
class Learned(Case):
    def one(self, name, base=None):
        """Teach it, hand it over both ways, and take it off again. `base`: the file to do it on (a quantized one)."""
        path = base or self.model(name, template=CHATML)
        m = self.open(path)
        plain, _ = self.after(m)
        with rounding_as_llama_cpp() if base else contextlib.nullcontext():
            rough_plain = self.after(m)[0]
        lws, curve = self.fit(m)
        # (a model that goes through its layers several times has them once in the file)
        self.assertEqual({int(n.split(".")[1]) for n in lws}, {m.block(l) for l in range(m.L)}, "every block learns")
        self.assertTrue(set(lws) <= set(m.lora_targets()))
        self.assertLess(curve[-1], curve[0], curve)
        self.assertFalse([n for n, w in lws.items() if not w.B.any() and LATER.get(name, "-") not in n], "these learned nothing")
        taught, words = self.after(m)
        self.assertGreater(apart(plain, taught), 1e-3)
        deltas = {k: (w.A.cpu().numpy(), w.B.cpu().numpy()) for k, w in lws.items()}
        with rounding_as_llama_cpp() if base else contextlib.nullcontext():
            rough = self.after(m)[0]
        res = adapter.write_bundle(self.dir / f"{name}-strand", m.gf, deltas, 8.0, name=name)
        full = adapter.write_merged(self.dir / f"{name}-full.gguf", m.gf, deltas, 8.0)
        self.assertEqual((res["form"], full["form"], full["tensors"]), ("adapter", "full", sorted(deltas)))
        st.detach(m)
        self.assertFalse(m.W.over)
        self.assertTrue(torch.equal(self.after(m)[0], plain), "the model isn't what it was")
        back = adapter.read(res["path"], m.gf)["deltas"]
        st.attach(m, list(back), 4, 8.0, back)
        self.assertLess(apart(self.after(m)[0], taught), 1e-4, "the adapter, read back")
        st.detach(m)
        m.close()
        copy = self.open(full["path"])
        here = apart(self.after(copy)[0], taught)
        with rounding_as_llama_cpp() if base else contextlib.nullcontext():      # (what wasn't changed in it is still quantized)
            rough_copy = self.after(copy)[0]
        copy.close()
        # (float16 for the changed matrices; a model with float32 ones differs by that rounding)
        self.assertLess(here, .05, "the full copy")
        said = {"loss": [round(curve[0], 2), round(curve[-1], 2)], "copy": here}
        if LLAMA and name not in APART | (NOT_QUANTIZED if base else set()):
            gap, same = llama_says(path, rough, words, res["path"])
            merged, same2 = llama_says(full["path"], rough_copy, words)
            said.update(lora=gap, full=merged)
            most = (3e-2 if name.startswith("gemma") else 1e-2) if base else 2e-3        # (gemma: a rough table for GELU too)
            wild = max(gap, merged) > most                            # a model that makes much of little, without an adapter too
            if wild:
                said["without"] = llama_says(path, rough_plain, words)[0]
                most = (3 if base else 1.5) * said["without"]
            self.assertLess(gap, most, f"{name}: llama-server --lora")
            self.assertLess(merged, most, f"{name}: llama-server on the full copy")
            if not (base and wild):
                self.assertGreater(apart(plain, taught), 5 * gap, "the adapter does more than any rounding")
            if not base and here < 1e-3:
                self.assertTrue(same and same2, "it goes on with other words")
        print(f"\n  {Path(path).stem}: " + ", ".join(f"{k} {v:.1e}" if isinstance(v, float) else f"{k} {v}" for k, v in said.items()),
              end="", flush=True)
        Path(full["path"]).unlink()

    def go(self, half):
        for name in names()[half::2]:
            if name.rpartition("-")[0] in tour.NO_WRITERS:
                continue
            with self.subTest(model=name):
                self.one(name)

    def test_first_half(self):
        self.go(0)

    def test_second_half(self):
        self.go(1)

    @unittest.skipUnless(QUANTIZE, "no llama-quantize next to $LLAMA_SERVER")
    def test_quantized(self):
        some = [(n, k) for n in names() for k in ("Q4_K_M", "Q8_0") if n.rpartition("-")[0] not in tour.NO_WRITERS]
        for name, kind in some if os.environ.get("EVERY") or os.environ.get("MODELS") else (
                ("gemma4-dense", "Q4_K_M"), ("deepseek32-moe", "Q8_0"), ("mamba-dense", "Q4_K_M")):
            with self.subTest(model=name, kind=kind):
                source, path = self.model(name, template=CHATML), self.dir / f"{name}-{kind}.gguf"
                run = subprocess.run([str(QUANTIZE), str(source), str(path), kind, "1"], capture_output=True, text=True,
                                     env={**os.environ, "LD_LIBRARY_PATH": str(QUANTIZE.parent)})
                self.assertEqual(run.returncode, 0, run.stderr[-500:])
                with GGUFSet.open(str(path)) as gf:
                    self.assertGreater(sum(t.ggml_type.name.startswith("Q") for t in gf.tensors.values()), 3)
                self.one(name, path)
                path.unlink()

    def test_peft_is_only_for_two(self):
        """transformers has its own names and orders for every model; Periscope knows them for Qwen4 and GLM-5.3-Flash."""
        m = self.open(self.model("llama-dense"))
        n = st.candidate_targets(m, "mixer")[0]
        rows, cols = m.W[n].shape
        with self.assertRaisesRegex(adapter.AdapterError, "Qwen4.*GLM-5.3-Flash"):
            adapter.write_bundle(self.dir / "peft", m.gf, {n: (np.ones((2, cols), "f4"), np.ones((rows, 2), "f4"))}, 2.0, peft=True)
        self.assertFalse((self.dir / "peft").exists(), "nothing is written before it says so")


# -------------------------------------------------------------------------------------------- interruptions
class Surviving(Case):
    def test_an_interrupted_run_ends_where_an_undisturbed_one_does(self):
        for name in ("llama-dense", "falcon-h1-dense"):
            with self.subTest(model=name):
                m = self.open(self.model(name, template=CHATML))
                kw = dict(eval_every=3, held=EXAMPLES[4:6], final_lr=.1, batch=2, targets=st.candidate_targets(m))
                whole, curve = self.fit(m, 9, **kw)
                st.detach(m)
                real, calls = st.target_logprobs, [0]

                def failing(*a, **k):
                    calls[0] += 1
                    if calls[0] == 9:
                        raise OSError("the drive is gone")
                    return real(*a, **k)
                with mock.patch.object(st, "target_logprobs", failing), self.assertRaises(OSError):
                    self.fit(m, 9, run=st.Run(self.dir / f"{name}-crash"), **kw)
                self.assertFalse(st.live(m), "nothing half-trained stays on the model")
                run, report = st.Run(self.dir / f"{name}-crash"), {}
                self.assertGreater(at := run.about["step"], 2)
                parts, curve2 = self.fit(m, 9, run=run, report=report, **kw)
                self.assertEqual((curve2, report["resumed_from"]), (curve if DEVICE == "cpu" else curve2, at))
                for n in whole:
                    torch.testing.assert_close(whole[n].B, parts[n].B, atol=0 if DEVICE == "cpu" else 1e-4, rtol=0)
                st.detach(m)


# ----------------------------------------------------------------------------------------------- memory
class Alive(TorchDispatchMode):
    """How many bytes of tensors made within it are alive at once."""

    def __init__(self):
        super().__init__()
        self.seen, self.now, self.most = {}, 0, 0

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and (s := t.untyped_storage())._cdata not in self.seen:
                self.seen[s._cdata], self.now = s.nbytes(), self.now + s.nbytes()
                self.most = max(self.most, self.now)
                weakref.finalize(s, self.gone, s._cdata)
        return out

    def gone(self, key):
        self.now -= self.seen.pop(key, 0)


@unittest.skipUnless(DEVICE == "cpu", "the sizes are counted on the CPU")
class Memory(Case):
    def test_what_a_step_takes(self):
        """The plan for a pass and its way back is neither far below what it takes (the computer would run out of memory) nor far
        above (it would take needlessly many passes); and only the layers from the first that learns on count."""
        for name in ("llama-dense", "deepseek32-moe", "mamba-dense", "qwen3next-moe", "kimi-linear-moe"):
            with self.subTest(model=name):
                m = self.open(tour.TINY + f"/{name}.gguf")
                texts = [([5 + (i * 7 + k) % 90 for i in range(128)], 1) for k in range(4)]
                took, planned = [], []
                for first in (0, m.L - 1):
                    on = [n for n in st.candidate_targets(m) if int(n.split(".")[1]) >= first]
                    lws = st.attach(m, on, 4, 8.0)
                    for w in lws.values():
                        w.trainable()
                    st.target_logprobs(m, texts, True)                          # so that the weights are there already
                    with Alive() as a:
                        sum(-p for p, _ in st.target_logprobs(m, texts, True)).backward()
                    took.append(a.most)
                    planned.append(m.pass_bytes(4 * 128, m.L - first, [128] * 4))
                    room = st.tokens_at_once(m, longest=128, targets=on)
                    self.assertGreaterEqual(room, 128)
                    st.detach(m)
                for a, p in zip(took, planned):
                    self.assertTrue(p / 6 < a < p * 2.5, (name, took, planned))
                self.assertLess(planned[1], planned[0])

    def test_what_a_text_keeps(self):
        for name in ("llama-dense", "gemma4-dense", "falcon-h1-dense", "kimi-linear-moe"):
            m = self.open(tour.TINY + f"/{name}.gguf")
            state = m.new_state()
            m.forward_many([[5] * 200], [state], logits_for="none")
            kept = sum(x.untyped_storage().nbytes() for x in state.mem.values() if isinstance(x, torch.Tensor))
            self.assertEqual(kept, m.text_bytes(200), name)

    def test_a_plan_for_a_model_larger_than_memory(self):
        """A dense model of 25 GB on a computer of 16: planned as one that is read from the drive as it goes."""
        from big_store_test import Shapes
        from variant_test import write_real_shapes
        ts = [("token_embd.weight", (5120, 131072), "Q4_K"), ("output_norm.weight", (5120,), "F32")]
        for l in range(80):
            ts += [(f"blk.{l}.{k}.weight", s, "Q4_K") for k, s in (
                ("attn_q", (5120, 8192)), ("attn_k", (5120, 2048)), ("attn_v", (5120, 2048)), ("attn_output", (8192, 5120)),
                ("ffn_gate", (5120, 28672)), ("ffn_up", (5120, 28672)), ("ffn_down", (28672, 5120)))]
            ts += [(f"blk.{l}.{k}.weight", (5120,), "F32") for k in ("attn_norm", "ffn_norm")]
        path = write_real_shapes(str(self.dir / "Llama-44B-Q4_K_M.gguf"), Shapes("llama", {
            "block_count": 80, "attention.head_count": 64, "attention.head_count_kv": 8, "feed_forward_length": 28672}, ts), "Llama 44B")[0]
        info = V.inspect_model(path, memory=16 * 2 ** 30)
        self.assertEqual((info["supported"]["how"], info["methods"], info["external_lora"]), ("local-lora", ["local-lora", "retrieval"], None))
        self.assertFalse(info["memory_plan"]["fits"])
        self.assertIsNone(info["active_params"], "every weight takes part in every word")
        self.assertLess(info["memory_needed"], 12e9)
        with mock.patch.object(V, "_device", return_value="mps"):
            seen = [V.inspect_model(path, memory=gb * 2 ** 30) for gb in (16, 128)]
            slow, fast = (V.local_estimate(i, examples=60, folder=self.dir)["seconds"] for i in seen)
        self.assertEqual([i["memory_plan"]["fits"] for i in seen], [False, True])
        self.assertGreater(seen[0]["memory_plan"]["pass_seconds"][0], 2 * seen[1]["memory_plan"]["pass_seconds"][0])
        self.assertGreater(slow[0], fast[0])
        self.assertIn("Llama", info["family"])
        Path(path).unlink()


# ------------------------------------------------------------------------------- the way the app does it
class ThroughTheEngine(Case):
    """Strands, packs and variants of the open model."""
    job, stopped_at, a_pack = (big.EndToEnd.job, big.EndToEnd.stopped_at, big.EndToEnd.pack)

    def setUp(self):
        from periscope.packs import PackStore
        self.store = PackStore([self.dir / "packs" / self._testMethodName])

    def loud(self, name, by=10):
        """A tiny model with its last matrix times this: the made-up ones are so small that no training could make these models
        sure of a word."""
        gf = GGUFSet.open(self.model(name, template=CHATML))
        return write_edited_gguf(gf, str(self.dir / f"{name}-loud.gguf"), {"output.weight": by * gf.load("output.weight")})["path"]

    def use(self, name, loud=0):
        path = self.loud(name, loud) if loud else self.model(name, template=CHATML)
        self.load(path)
        self.assertTrue(self.E.general)
        return path

    def test_a_strand_goes_on_after_a_stop_and_moves_to_another_architecture(self):
        E = self.E
        path = self.use("llama-dense")
        with mock.patch.object(SJ, "gather", lambda *a: (EXAMPLES, {"examples": len(EXAMPLES)})):
            named = [f"blk.{l}.attn_output.weight" for l in range(E.model.L)]
            body = {"name": "fruit", "steps": 16, "rank": 4, "lr": 1e-2, "targets": named, "layers": "all"}
            plan = SJ.plan_training(E, EXAMPLES, body)
            self.assertEqual((plan["steps"], len(plan["seconds"])), (16, 2))
            j = self.stopped_at(10, lambda: SJ.build(E, body))
            self.assertIsNone(j.error)
            left = SJ.unfinished(E)[0]
            self.assertEqual((left["name"], left["step"], left["here"]), ("fruit", 11, True))
            again = self.job(SJ.resume(E, left["id"]))
        self.assertIsNone(again.error)
        sid = again.result["id"]
        self.assertEqual((sid, SJ.unfinished(E)), (j.result["id"], []))
        taught, words = self.after(E.model)
        # Handed over both ways by the Strands screen, and read back.
        out = adapter.export_strand(E, sid)
        full = adapter.export_strand(E, sid, form="full")
        self.assertEqual((out["form"], full["form"]), ("adapter", "full"))
        if LLAMA:
            self.assertLess(llama_says(path, taught, words, out["path"])[0], 2e-3)
            self.assertLess(llama_says(full["path"], taught, words)[0], 2e-3)
        SJ.apply(E, sid, "off")
        plain = self.after(E.model)[0]
        self.assertGreater(apart(plain, taught), 1e-3)
        copy = adapter.import_adapter(E, out["path"])
        SJ.apply(E, copy["id"], "live")
        self.assertLess(apart(self.after(E.model)[0], taught), 1e-4)
        SJ.apply(E, copy["id"], "off")

        # Another architecture: it says why the strand can't be used as it is, and learns the same examples anew.
        self.use("mamba-dense")
        res = SJ.apply(E, sid, "live")
        self.assertTrue(res["needs_refit"])
        self.assertIn("llama-dense", res["why"])
        self.assertFalse(st.live(E.model))
        j = self.job(SJ.refit(E, sid, {}))
        self.assertIsNone(j.error)
        self.assertIn("which this model doesn't have", j.msg)
        fits = SJ._stores(E)[0].get(sid)["fits"]
        self.assertEqual(sorted(f["how"] for f in fits.values()), ["re-fitted", "trained"])
        here = next(f for f in fits.values() if f["how"] == "re-fitted")
        self.assertLess(here["curve"][-1], here["curve"][0])
        self.assertTrue(all("ssm_" in n for n in here["targets"]), here["targets"])
        self.assertTrue(st.live(E.model))
        with self.assertRaisesRegex(adapter.AdapterError, "."):             # the first model's adapter doesn't fit this one
            adapter.import_adapter(E, out["path"])
        SJ.apply(E, sid, "off")

    def test_a_pack_is_compiled_tested_and_kept(self):
        from periscope.packs import compile_lora as cl
        from periscope.packs import jobs
        E = self.E
        path = self.use("llama-dense", loud=10)
        pack, cfg = self.a_pack(), {"steps": 80, "lr": 1e-2, "rank": 8, "layers": "all"}

        def compiling():
            return E.run_job("test", lambda job: cl.compile_pack(E, pack, cfg, job=job))
        j = self.stopped_at(20, compiling)
        self.assertTrue(j.stopped, j.error)
        j = self.job(compiling())
        self.assertIsNone(j.error)
        self.assertEqual(j.result["training"]["resumed_from"], 21)
        with cl.local_server(E) as url:
            card = cl.score_compiled(pack, url, E.model_name, fingerprint=j.result["fingerprint"])
        self.assertEqual([card["conditions"][c]["accuracy"] for c in ("closed", "compiled")], [0.0, 1.0], card["items"])
        taught, words = self.after(E.model)
        out = jobs.promote(E, pack, "tiny taste", force=True, register=False)
        whole = jobs.promote(E, pack, "tiny taste whole", force=True, register=False, form="full")
        self.assertEqual((out["form"], whole["form"], E.project["edits"]), ("adapter", "full", []))
        self.assertIn(f"-m {path} --lora {out['path']}", Path(out["readme"]).read_text())
        if LLAMA:
            self.assertLess(llama_says(path, taught, words, out["path"])[0], 2e-3)
            self.assertLess(llama_says(whole["path"], taught, words)[0], 2e-3)
        with self.assertRaisesRegex(ValueError, "form"):
            jobs.promote(E, pack, "x", force=True, form="zip")

    def test_a_variant_with_a_full_copy(self):
        """Inspected, planned, built, tested and kept: an adapter, and the whole model with it built in where that is asked for."""
        E, store = self.E, self.store
        path = self.loud("qwen3-dense")
        pack = self.a_pack()
        info = V.inspect_model(path)
        self.assertEqual((info["supported"]["how"], info["methods"], info["external_lora"]), ("local-lora", ["local-lora", "retrieval"], None))
        self.assertIn("--lora", info["serve"])
        with self.assertRaisesRegex(V.VariantError, "Qwen4.*GLM-5.3-Flash.*only"):
            V.plan(path, [pack.slug], store, name="t", teacher=False, data=E.data_dir, method="external-lora")
        kw = dict(cfg={"steps": 80, "lr": 1e-2, "rank": 8, "layers": "all"}, teacher=False, data=E.data_dir, register=False,
                  judge={"questions": 0, "godot_tasks": 0})
        alone = V.plan(path, [pack.slug], store, name="tiny qwen", **kw)
        self.assertEqual((alone["method"], alone["full_copy"], alone["outputs"]["gguf"], alone["ready"]), ("local-lora", False, None, True))
        p = V.plan(path, [pack.slug], store, name="tiny qwen", full_copy=True, **kw)
        self.assertIn("--full-copy", json.dumps(p["steps"]))
        self.assertIn("with it built in", p["summary"])
        with mock.patch("periscope.packs.evaluate.ANSWER_MAX_TOKENS", 12):
            res = V.build(E, p, store=store, log=quiet)
        self.assertTrue(res["promoted"], res["verdict"])
        out = res["output"]
        self.assertEqual((out["gguf"], out["adapter"]), (p["outputs"]["gguf"], p["outputs"]["adapter"]))
        script = Path(out["llama_server"]).read_text()
        self.assertIn(f"-m {out['gguf']}", script)
        self.assertNotIn("--lora", script.split("exec ")[1])
        self.assertNotIn("--reasoning", script, "this model has no thinking to switch off")
        self.assertFalse(st.live(E.model), "the open model is as it was")
        self.assertEqual(V.get_variant(store, "tiny-qwen")["full_copy"], True)
        m = self.open(path)
        got = adapter.read(out["adapter"], m.gf)
        st.attach(m, list(got["deltas"]), 8, got["alpha"], got["deltas"])
        taught, words = self.after(m)
        copy = self.open(out["gguf"])
        self.assertLess(apart(self.after(copy)[0], taught), .05)
        if LLAMA:
            self.assertLess(llama_says(path, taught, words, out["adapter"])[0], 2e-3)
            self.assertLess(llama_says(out["gguf"], taught, words)[0], .1)
        self.assertIn(".gguf", V._result_text(res))

    def test_a_model_that_cannot_be_taught_says_why(self):
        info = V.inspect_model(TINY + "/dream-dense.gguf")
        self.assertEqual((info["methods"], info["retrieval"]), ([], False), "facts in a chat are no help either: it has no chats")
        self.assertIn("fills in a whole text at once", info["supported"]["reason"])
        self.assertIn(info["supported"]["reason"], V.inspect_text(info))
        self.assertIn("retrieval: no", V.inspect_text(info))
        for method in (None, "local-lora", "retrieval"):
            with self.assertRaisesRegex(V.VariantError, "fills in a whole text at once"):
                V.plan(TINY + "/dream-dense.gguf", [self.a_pack().slug], self.store, name="t", teacher=False,
                       data=self.E.data_dir, method=method)

    def test_other_machines_are_for_two_models(self):
        """The recipes for a Spark and for rented GPUs say that they are for Qwen4 and GLM, and what to do with any other model."""
        from periscope.packs import lora_recipe as LR
        pack, path = self.a_pack(), self.model("mamba-dense", template=CHATML)
        with self.assertRaisesRegex(LR.RecipeError, "'mamba' is neither Qwen4.*GLM-5.3-Flash.*Train it on this computer instead.*local-lora"):
            LR.make_recipe([pack], self.dir / "recipe", base_gguf=path)
        self.assertFalse((self.dir / "recipe").exists())
        report = {}
        LR.make_recipe([pack], self.dir / "recipe", base_gguf=path, model="qwen4", report=report)
        self.assertTrue(any("'mamba'" in w and "local-lora" in w for w in report["warnings"]), report["warnings"])


# -------------------------------------------------------------------------------------- how a chat is written
class Chats(Case):
    """Training and asking use the chat template in the file, whatever marks it writes."""
    OTHER = ("{% for m in messages %}<|im_start|>{{ m.role }}:\n\n{{ m.content }}<|endoftext|>{% endfor %}"
             "{% if add_generation_prompt %}{{ '<|im_start|>assistant:\n\n' }}{% endif %}")
    INST = "{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% else %} {{ m.content }}</s>{% endif %}{% endfor %}"

    def test_templates(self):
        """The third one's mark for the end of an answer is no token of this vocabulary: the model is taught to end with its own."""
        for template, ends, asked in ((CHATML, "<|im_end|>", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant"),
                                      (self.OTHER, "<|endoftext|>", "<|im_start|>user:\n\nhi<|endoftext|><|im_start|>assistant:\n\n"),
                                      (self.INST, "<|im_end|>", "[INST] hi [/INST]")):
            with self.subTest(asked=asked):
                m = self.open(self.model("llama-dense", file="chat", template=template))
                tok = self.words(m)
                self.assertEqual(st.render_dialog(tok, m.arch, None, [("user", "hi")]), asked)
                self.assertEqual(st.end_of_turn(m.arch, tok), ends)
                ids, start = st.encode_example(tok, m.arch, big.chat("hi", "yes"), 200)
                taught, whole = tok.decode(ids[start:]), tok.decode(ids)
                self.assertEqual(taught.strip(), "yes" + ends)
                if ends != "<|im_end|>" or template == CHATML:                # exactly what the template writes itself
                    said = tok.chat.dialog(None, [("user", "hi"), ("assistant", "yes")], answer=False)
                    self.assertTrue(said.startswith(whole), (said, whole))
                m.close()

    def test_without_a_template(self):
        """A base model has none: it still gets a form of question and answer, and a clear end."""
        m = self.open(self.model("llama-dense", file="none"))
        tok = self.words(m)
        ids, start = st.encode_example(tok, m.arch, big.chat("hi", "yes"), 200)
        self.assertIn("hi", tok.decode(ids[:start]))
        self.assertTrue(tok.decode(ids[start:]).lstrip().startswith("yes"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
