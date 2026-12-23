"""Private strands of the big families (Qwen4, GLM-5.3-Flash): training that shares every pass over the model, survives
being interrupted and says what it did; and the adapters it is handed over as, against llama.cpp and transformers.

    cd engine && .venv/bin/python -m unittest tests/big_train_test.py -v

The models are the tiny random ones of big_qwen4_test.py and big_glm_test.py, written as real GGUF files.

tests/fixtures/big_adapter.npz holds llama.cpp's logits for those files with an adapter written by big/adapter.py on
(llama_adapter_lora_init + llama_set_adapters_lora, commit d0a75b3, CPU, float32 cache, flash attention off), every 6th
token. Where a llama-server is at hand ($LLAMA_SERVER), it is started with --lora and asked, too. transformers with peft
(when both are installed) loads the PEFT export of the same strand.
"""
from __future__ import annotations

import functools
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import big_glm_test as G  # noqa: E402
import big_qwen4_test as Q  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope.big import adapter  # noqa: E402
from periscope.big.common import BigModel, Tape  # noqa: E402
from periscope.big.glm5next import Glm5Next  # noqa: E402
from periscope.big.qwen4exp import Qwen4Exp  # noqa: E402
from periscope.gguf_io import GGUFFile, import_gguf  # noqa: E402
from periscope.tokenizer import make_tokenizer  # noqa: E402

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None
FIXTURE = HERE / "fixtures" / "big_adapter.npz"
SERVER = next((c for c in (os.environ.get("LLAMA_SERVER"), shutil.which("llama-server")) if c and os.access(c, os.X_OK)), None)
QUIET = dict(log=lambda *a: None)
FAMILIES = {"qwen4": (Qwen4Exp, Q.write_tiny_qwen4, Q.prompt), "glm": (Glm5Next, G.write_tiny_glm, G.prompt)}


def chat(q, a, source="", **kw):
    return {"kind": "chat", "system": None, "turns": [("user", q)], "target": a, "weight": 1.0, "source": source, **kw}


EXAMPLES = [
    chat("say the word", "pineapple", pair={"system": None, "turns": [("user", "say the word")], "rejected": "banana"}),
    chat("what is it?", "a fruit", "fact 1"), chat("which fruit?", "the pineapple", "fact 1"),
    {"kind": "doc", "text": "The word is pineapple.", "weight": 0.7, "source": "fact 1"},
    chat("and the color?", "yellow", "fact 2"), chat("what color is it?", "it is yellow", "fact 2"),
    {"kind": "doc", "text": "The pineapple is yellow.", "weight": 0.7, "source": "fact 2"}]


def random_deltas(m, names, r=3, seed=8) -> dict:
    """A change of the size training makes to the logits of these tiny models. RandomState: the same numbers everywhere.

    The seed matters for the comparison with llama.cpp. In these tiny random models it often happens (12 of 24 seeds and
    target sets tried on GLM) that the sparse attention has to choose between pools that all score exactly 0. Which of them
    is taken the reference leaves to its sort (see Glm5Next.select), and from that token on the logits differ by up to 2.
    With seed 8 there is no such choice; without one, the largest difference in any run was 3e-5."""
    g = np.random.RandomState(seed)
    return {n: ((g.standard_normal((r, i)) / np.sqrt(i)).astype(np.float32),
                (g.standard_normal((o, r)) * 0.05).astype(np.float32)) for n in names for o, i in [m.W[n].shape]}


def both(test):
    """The test for each family: test(self, family, a tiny model of it)."""
    @functools.wraps(test)
    def run(self):
        for key in FAMILIES:
            with self.subTest(family=key):
                test(self, key, self.open(key))
    return run


class Job:
    """What engine.Job offers, stopping by itself at the n-th check."""

    def __init__(self, stop_at=None):
        self.stopping, self.checks, self.stop_at, self.msg, self.progress = False, 0, stop_at, "", 0.0

    def check(self):
        self.checks += 1
        if self.stop_at and self.checks >= self.stop_at:
            self.stopping = True
        if self.stopping:
            raise RuntimeError("Stopped")


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)                 # the models are tiny, and threads would mostly wait for each other
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)           # (Windows keeps a file that is open)
        cls.addClassCleanup(d.cleanup)
        cls.dir, cls.files = Path(d.name), {}
        for key, (_, write, _) in FAMILIES.items():
            cls.files[key] = str(write(str(cls.dir / f"{key}.gguf")))

    def open(self, key, path=None):
        m = FAMILIES[key][0](GGUFFile.open(str(path or self.files[key])), "cpu", **QUIET)
        m.tok = make_tokenizer(m.gf)
        return m

    def counted(self, m):
        """Counts the passes over the model, and the texts in each."""
        real, seen = BigModel._run, []

        def run(self, batch, *a, **k):
            seen.append(len(batch))
            return real(self, batch, *a, **k)
        p = patch.object(BigModel, "_run", run)
        p.start()
        self.addCleanup(p.stop)
        return seen

    def fit(self, m, steps=8, examples=EXAMPLES, **kw):
        names = st.candidate_targets(m)
        kw = {"r": 4, "alpha": 8.0, "lr": 5e-3, "batch": 3, "log": lambda s: None, **kw}
        out = st.train(m, m.tok, m.arch, examples, names, steps=steps, **kw)
        st.detach(m)
        return out

    def same(self, a, b):
        for n in a:
            self.assertTrue(torch.equal(a[n].A, b[n].A) and torch.equal(a[n].B, b[n].B), n)


class SmallFamilies(unittest.TestCase):
    def test_they_train_as_they_did(self):
        """The loss curve and the analysis of the code before big models could be trained (recorded from it)."""
        from periscope.engine import Engine
        from tiny_model import write_tiny_gemma
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"}):
            E = Engine(d + "/data")
            E.load("t", write_tiny_gemma(d + "/t.gguf", name="t"))
            while E.status["state"] == "loading":
                time.sleep(0.05)
            m, tok, arch = E.model, E.tok, E.gf.arch()
            ex = [EXAMPLES[0], {**chat("what is it?", "a fruit"), "system": "be brief", "weight": 0.8}, EXAMPLES[3]]
            sal = st.saliency(m, tok, arch, ex, **QUIET)
            names = sorted(sorted(sal, key=lambda n: -sal[n])[:3])
            con = st.contrast(m, tok, arch, ex)
            _, curve = st.train(m, tok, arch, ex, names, steps=12, **QUIET)
        self.assertEqual(names, CURVE["targets"], "where the pull is strongest")
        self.assertEqual([c["id"] for c in con["components"][:4]], CURVE["components"])
        np.testing.assert_allclose(curve, CURVE["loss"], atol=2e-3)
        self.assertEqual(st.settings(m, [40] * 9), st.settings(SimpleNamespace(big=True), [40] * 9, {"batch": 8}), "one recipe for all")


CURVE = {"targets": [f"blk.{l}.attn_output.weight" for l in range(3)], "components": ["L0.G8", "L1.G1", "L0.G18", "L3.G19"],
         "loss": [18.1138, 23.5016, 22.5976, 18.0597, 23.3548, 22.5449, 22.5225, 18.0071, 23.1781, 22.4492, 17.9689, 23.044]}


class Together(Case):
    @both
    def test_texts_in_one_pass_are_the_texts_one_by_one(self, key, m):
        ids = FAMILIES[key][2]()
        seqs = [(ids, 30), (ids[5:50], 20), (ids[3:20], 1), (ids[10:64], 45)]
        names = st.candidate_targets(m, "mixer")
        params = [p for w in st.attach(m, names, 3, 6.0, random_deltas(m, names)).values() for p in w.trainable()]
        alone = []
        for q in seqs:
            lp, n = st.target_logprob(m, *q, True)
            (-lp / n).backward()
            alone.append(float(lp.detach()))
        want = [p.grad for p in params]
        seen = self.counted(m)
        for p in params:
            p.grad = None
        got = st.target_logprobs(m, seqs, True, Job())
        sum(-lp / n for lp, n in got).backward()
        np.testing.assert_allclose([float(lp.detach()) for lp, _ in got], alone, rtol=1e-5)
        for p, w in zip(params, want):
            self.assertLess(float((p.grad - w).norm()), 1e-4 * float(w.norm()) + 1e-7)
        self.assertEqual(seen, [4])
        plain, _ = m.forward(ids, m.new_state(), logits_for="all")
        lp = plain[29:-1].log_softmax(-1).gather(1, torch.tensor(ids[30:])[:, None]).sum()
        self.assertAlmostEqual(float(lp), alone[0], delta=1e-3)

    @both
    def test_a_step_is_one_pass_with_its_pairs(self, _, m):
        seen = self.counted(m)
        lws, curve = self.fit(m, 6, batch=7)
        # The pair's two answers as the untrained model rates them, then a pass a step: seven examples and the rejected
        # answer (the accepted one is an example already).
        self.assertEqual(seen, [2] + [8] * 6)
        self.assertLess(curve[-1], curve[0])

    @both
    def test_steps_that_dont_fit_in_memory_are_split_and_come_out_the_same(self, _, m):
        whole, curve = self.fit(m, 3, batch=6)
        most = max(map(st.example_size, st.encode_all(m.tok, m.arch, EXAMPLES, 384)))
        seen = self.counted(m)
        with patch.object(st, "tokens_at_once", lambda *a, **k: 2 * most):
            parts, curve2 = self.fit(m, 3, batch=6)
        self.assertGreaterEqual(len(seen), 1 + 3 * 2)
        np.testing.assert_allclose(curve, curve2, atol=1e-3)
        for n in whole:
            self.assertLess(float((whole[n].B - parts[n].B).norm() / whole[n].B.norm()), 0.02, n)

    def test_running_out_of_memory_halves_the_pass(self):
        m = self.open("qwen4")
        whole, _ = self.fit(m, 2, batch=6)
        real, sizes = st.target_logprobs, []

        def tight(model, seqs, grad, job=None):
            sizes.append(len(seqs))
            if grad and len(seqs) > 4:
                raise RuntimeError("MPS backend out of memory (MPS allocated: 20.12 GB)")
            return real(model, seqs, grad, job)
        with patch.object(st, "target_logprobs", tight):
            parts, _ = self.fit(m, 2, batch=6)
        self.assertGreater(sizes[1], 4)
        self.assertTrue(all(n <= 4 for n in sizes[2:]), sizes)          # and it doesn't try the big pass again
        for n in whole:
            self.assertLess(float((whole[n].B - parts[n].B).norm() / whole[n].B.norm()), 0.02, n)

    @both
    def test_analysis_in_one_pass_each(self, _, m):
        seen = self.counted(m)
        sal = st.saliency(m, m.tok, m.arch, EXAMPLES, n=4, **QUIET)
        self.assertEqual(seen, [4])
        self.assertEqual(max(sal.values()), 1.0)
        self.assertTrue(all(v > 0 for v in sal.values()), sal)
        self.assertFalse(st.live(m))
        con = st.contrast(m, m.tok, m.arch, EXAMPLES)
        self.assertEqual(seen, [4, 8])
        # the same as the small families' way, text by text
        with patch.object(type(m), "big", False):
            one = st.contrast(m, m.tok, m.arch, EXAMPLES)
        self.assertEqual([c["id"] for c in con["components"]], [c["id"] for c in one["components"]])
        np.testing.assert_allclose(con["steer"], one["steer"], atol=2e-3)       # (its recorder keeps 16 bits)
        self.assertEqual(con["pairs"], 1)


class Settings(Case):
    def test_targets(self):
        q, g = self.open("qwen4"), self.open("glm")
        kinds = lambda m, w: {n.split(".")[2] for n in st.candidate_targets(m, w)}   # noqa: E731
        self.assertEqual(kinds(q, "output"), {"attn_output", "ssm_out"})
        self.assertEqual(kinds(g, "output"), {"attn_output"})                        # nor its two layers with a plain FFN
        self.assertEqual(kinds(q, "mixer"), {"attn_output", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_qkv_gate"})
        self.assertEqual(kinds(g, "mixer"), {"attn_output", "attn_q", "attn_k", "attn_v", "attn_q_a", "attn_q_b", "attn_kv_a_mqa"})
        self.assertEqual(kinds(g, "attn_output, ffn_down"), {"attn_output", "ffn_down"})
        for m, bad in ((q, "ffn_down_exps"), (q, "ple_key"), (q, "ffn_gate_inp"), (g, "attn_k_b"), (g, "indexer.proj"), (g, "nope")):
            with self.assertRaisesRegex(RuntimeError, "can't live in"):
                st.candidate_targets(m, [bad])

    def test_whole_layers_are_picked(self):
        m = self.open("glm")
        sal = {n: float(n.startswith(("blk.1.", "blk.5."))) + 0.1 for n in st.candidate_targets(m, "mixer")}
        self.assertEqual({n.split(".")[1] for n in st.pick_targets(sal, m, 2)}, {"1", "5"})
        self.assertEqual(len(st.pick_targets(sal, m, 2)), 4 + 4)
        self.assertEqual(st.pick_targets(sal, m, "all"), sorted(sal, key=lambda n: (int(n.split(".")[1]), n)))
        self.assertLessEqual({"1", "5"}, {n.split(".")[1] for n in st.pick_targets(sal, m, "probe")})
        for key in ("glm", "qwen4"):                # the last two thirds, unless it is asked where the pull is strongest
            m = self.open(key)
            names = st.candidate_targets(m)
            at = sorted({int(n.split(".")[1]) for n in names})
            got = st.pick_targets(dict.fromkeys(names, 1.0), m)
            self.assertEqual(sorted({int(n.split(".")[1]) for n in got}), at[-round(len(at) * 2 / 3):])
            self.assertEqual(got, st.likely_targets(m, "output", "auto"))
            self.assertEqual(st.way_back(m, got), m.L - int(got[0].split(".")[1]))
            self.assertEqual({tuple(st.likely_targets(m, "output", x)) for x in ("all", "probe", 2)}, {tuple(names)})
            self.assertGreaterEqual(st.tokens_at_once(m, targets=got), st.tokens_at_once(m))

    def test_steps_and_batch(self):
        m = self.open("qwen4")
        c = st.settings(m, [340] * 200)
        self.assertEqual((c["batch"], c["steps"], c["rank"], c["alpha"]), (8, 120, 16, 32.0))
        self.assertEqual(st.settings(m, [340] * 5)["steps"], 60)
        self.assertEqual(st.settings(m, [340] * 5)["batch"], 5)
        self.assertEqual(st.settings(m, [340] * 2000)["steps"], 300)
        self.assertEqual(st.settings(m, [1], {"rank": 8})["alpha"], 16.0)
        with patch.object(st, "tokens_at_once", lambda *a, **k: 1200):
            c = st.settings(m, [340] * 200)
        self.assertEqual((c["batch"], c["steps"]), (3, 200))

    def test_holding_out(self):
        many = [chat(f"q{i}", f"a{i}", f"fact {i // 3}") for i in range(90)] + [chat("only once", "x", "behaviour 1")] * 1
        train, held = st.hold_out(many, 0.1)
        self.assertEqual((len(train), len(held)), (83, 8))
        self.assertTrue(all(sum(x["source"] == h["source"] for x in train) == 2 for h in held))
        self.assertEqual(st.hold_out(EXAMPLES[:1] * 40, 0.1)[1], [], "nothing is held out that is taught only once")


class Surviving(Case):
    @both
    def test_an_interrupted_run_ends_where_an_undisturbed_one_does(self, key, m):
        kw = dict(eval_every=4, held=EXAMPLES[4:6], warmup=2, final_lr=0.1, examples=EXAMPLES[:4] + EXAMPLES[6:])
        rep, rep2 = {}, {}
        whole, curve = self.fit(m, 9, report=rep, **kw)
        run = st.Run(self.dir / f"{key}-crash")
        real, calls = st.target_logprobs, [0]

        def failing(*a, **k):
            calls[0] += 1
            if calls[0] == 9:
                raise OSError("the drive is gone")
            return real(*a, **k)
        with patch.object(st, "target_logprobs", failing), self.assertRaises(OSError):
            self.fit(m, 9, run=run, **kw)
        self.assertFalse(st.live(m), "nothing half-trained stays on the model")
        again = st.Run(self.dir / f"{key}-crash")
        at = again.about["step"]
        self.assertGreaterEqual(at, 4)
        lines = []
        parts, curve2 = self.fit(self.open(key), 9, run=again, report=rep2, **{**kw, "log": lines.append})
        self.assertIn("going on from step", lines[0])
        self.assertEqual(curve, curve2)
        self.same(whole, parts)
        self.assertEqual(rep["looks"], rep2["looks"])
        self.assertEqual((rep["resumed_from"], rep2["resumed_from"]), (None, at))

    def test_stopping_keeps_what_there_is_and_going_on_finishes_it(self):
        m = self.open("qwen4")
        whole, _ = self.fit(m, 9)
        # A job is asked before every step, and per text and layer within one: this stops in the middle of the fifth step.
        probe = Job()
        self.fit(m, 9, job=probe)
        run, rep, job = st.Run(self.dir / "stop"), {}, Job(stop_at=int(probe.checks * 0.55))
        lws, curve = self.fit(m, 9, run=run, report=rep, job=job)
        self.assertTrue(rep["stopped"])
        self.assertTrue(2 <= rep["steps"] < 9, rep["steps"])
        self.assertEqual(len(curve), rep["steps"])
        self.assertIn(f"Stopped after {rep['steps']} of 9 steps", rep["text"])
        self.assertGreater(float(sum(w.B.abs().sum() for w in lws.values())), 0)
        self.same(whole, self.fit(m, 9, run=run)[0])
        with self.assertRaisesRegex(RuntimeError, "Stopped"):              # before the first step there is nothing to keep
            self.fit(m, 9, job=Job(stop_at=2))
        self.assertFalse(st.live(m))

    def test_a_stop_while_looking_at_the_held_out_examples(self):
        """The look is taken again when the run goes on: without it the run would keep another step's weights."""
        m, rep = self.open("qwen4"), {}
        kw = dict(examples=EXAMPLES[:4], held=[chat("say the word", "zzz"), chat("what is it?", "qqq")], eval_every=2,
                  patience=2, lr=4e-2)
        whole, curve = self.fit(m, 12, report=rep, **kw)
        self.assertLess(rep["kept_step"], len(curve))
        real, looks = st.target_logprobs, []

        def stopping(model, seqs, grad, job=None):
            if not grad and len(seqs) == 6:               # (the four examples and the two held out: a look)
                looks.append(1)
                job.stopping = job.stopping or len(looks) == nth
            return real(model, seqs, grad, job)
        for nth in range(2, 2 + len(rep["looks"]) - 1):   # every look but the first, which comes before any step
            run, rep2 = st.Run(self.dir / f"look-{nth}"), {}
            looks.clear()
            with patch.object(st, "target_logprobs", stopping):
                self.fit(m, 12, run=run, job=Job(), report=rep2, **kw)
            self.assertTrue(rep2["stopped"])
            parts, curve2 = self.fit(m, 12, run=run, report=rep2, **kw)
            self.assertEqual((curve2, rep2["looks"], rep2["kept_step"]), (curve, rep["looks"], rep["kept_step"]), nth)
            self.same(whole, parts)

    def test_a_skipped_step_isnt_counted_when_a_run_goes_on(self):
        """A step whose loss isn't a number changes nothing, also not how far Adam thinks it is."""
        m, real = self.open("qwen4"), st.target_logprobs
        for bad, stop in ((1, 1), (1, 2), (2, 3)):
            seen = []

            def broken(model, seqs, grad, job=None):      # (without the job, which is then asked once per step)
                seen.extend([1] * grad)
                off = float("nan") if grad and len(seen) == bad else 1.0
                return [(lp * off, n) for lp, n in real(model, seqs, grad)]
            run = st.Run(self.dir / f"skipped-{bad}-{stop}")
            with patch.object(st, "target_logprobs", broken):
                whole, _ = self.fit(m, 5)
                seen.clear()
                self.fit(m, 5, run=run, job=Job(stop_at=stop + 1))
            self.assertEqual(run.about["step"], stop)
            self.same(whole, self.fit(m, 5, run=run)[0])

    @both
    def test_nothing_of_a_pass_that_broke_off_on_the_way_back_stays(self, key, m):
        """PyTorch keeps what `backward` hadn't done yet when it is interrupted, until the same thread's next one: gigabytes
        with a real model. A stop must free it, and the smaller passes after "out of memory" need its room at once."""
        real, held, passes = st.target_logprobs, [], []

        def tight(model, seqs, grad, job=None):
            if grad:
                gc.collect()
                held.append(sum(r() is not None for r in tapes))
                passes.append(len(seqs))
            out = real(model, seqs, grad, job)
            if grad and len(passes) == 1:                 # fails half way back through the first pass
                hooked.append(1)
            return out
        tapes, hooked, start, back = [], [], Tape.__init__, BigModel.back_experts

        def noted(tape):
            start(tape)
            tapes.append(weakref.ref(tape))

        def breaking(model, *a, **k):
            if hooked:
                hooked.clear()
                raise RuntimeError(self.why)
            return back(model, *a, **k)
        with patch.object(Tape, "__init__", noted), patch.object(BigModel, "back_experts", breaking), \
                patch.object(st, "target_logprobs", tight):
            self.why = "MPS backend out of memory"
            self.fit(m, 1, batch=4)
            self.assertEqual((len(passes) > 1, max(held)), (True, 0))
            passes.clear()
            self.why = "the drive is gone"
            with self.assertRaisesRegex(RuntimeError, "drive"):
                self.fit(m, 1, batch=4)
            gc.collect()
            self.assertEqual(sum(r() is not None for r in tapes), 0)

    def test_a_checkpoint_is_whole_or_absent(self):
        run = st.Run(self.dir / "half", {"id": "half"})
        run.save({"step": 5, "steps": 9}, {"p0": np.ones(3, np.float32)})
        with patch("os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            run.save({"step": 6, "steps": 9}, {"p0": np.zeros(3, np.float32)})
        meta, arrays = st.Run(self.dir / "half").load()
        self.assertEqual((meta["step"], arrays["p0"].tolist()), (5, [1, 1, 1]))
        (self.dir / "half" / "state.npz").write_bytes(b"PK broken")
        self.assertIsNone(run.load())

    def test_runs_are_found_by_what_they_are(self):
        runs = st.Runs(self.dir / "runs")
        a = runs.open({"model": "x", "cfg": {"steps": 9}}, {"name": "one"})
        self.assertEqual(runs.list(), [], "one that did no step isn't worth resuming")
        a.save({"step": 5, "steps": 9}, {})
        self.assertEqual(runs.open({"cfg": {"steps": 9}, "model": "x"}, {}).load()[0]["step"], 5)
        self.assertIsNone(runs.open({"model": "x", "cfg": {"steps": 10}}, {}).load())
        self.assertEqual([(r["name"], r["step"]) for r in runs.list()], [("one", 5)])
        self.assertIsNone(runs.open({"model": "x", "cfg": {"steps": 9}}, {}, fresh=True).load())

    def test_learning_by_heart_is_noticed(self):
        """Held-out answers that contradict what is taught get worse from the first step on."""
        m, rep = self.open("qwen4"), {}
        held = [chat("say the word", "zzz"), chat("what is it?", "qqq")]
        _, curve = self.fit(m, 60, held=held, eval_every=2, patience=3, report=rep, lr=2e-2)
        self.assertLess(len(curve), 60)
        self.assertIn("ended by itself", rep["text"])
        best = min((x for x in rep["looks"] if x[0]), key=lambda x: x[2])
        self.assertEqual(rep["kept_step"], best[0])
        self.assertLess(rep["kept_step"], rep["steps"])

    def test_learning_nothing_is_said(self):
        m, rep = self.open("glm"), {}
        self.fit(m, 5, lr=1e-9, eval_every=5, report=rep)
        self.assertFalse(rep["fell"])
        self.assertIn("It learned nothing", rep["text"])
        self.assertAlmostEqual(rep["loss"]["before"], rep["loss"]["after"], places=3)
        self.fit(m, 10, eval_every=5, report=rep)
        self.assertTrue(rep["fell"], rep["text"])
        real = st.target_logprobs
        with patch.object(st, "target_logprobs", lambda *a, **k: [(lp * float("nan"), n) for lp, n in real(*a, **k)]):
            with self.assertRaisesRegex(RuntimeError, "no longer a number"):
                self.fit(m, 9)


class Adapters(Case):
    @both
    def test_gguf_there_and_back(self, key, m):
        names = st.candidate_targets(m, "mixer")
        ds = random_deltas(m, names)
        path = adapter.write_gguf(self.dir / key / "a.lora.gguf", m.arch, ds, 6.0, k=0.5, gf=m.gf, meta={"strand": "x"})
        r = import_gguf().GGUFReader(path)
        t = {t.name: t for t in r.tensors}
        n = names[0]
        self.assertEqual((list(t[n + ".lora_a"].shape), list(t[n + ".lora_b"].shape)),
                         ([m.W[n].shape[1], 3], [3, m.W[n].shape[0]]), "llama.cpp's order: row length first")
        self.assertEqual({k: r.fields[k].contents() for k in ("general.type", "general.architecture", "adapter.type",
                                                              "adapter.lora.alpha")},
                         {"general.type": "adapter", "general.architecture": m.arch, "adapter.type": "lora", "adapter.lora.alpha": 3.0})
        got = adapter.read(path, m.gf)
        self.assertEqual((got["alpha"], got["meta"], list(got["deltas"])), (3.0, {"strand": "x"}, names))
        self.assertTrue(all((x == y).all() for n in names for x, y in zip(ds[n], got["deltas"][n])))
        other = self.open("glm" if key == "qwen4" else "qwen4")
        with self.assertRaisesRegex(adapter.AdapterError, "is for a"):
            adapter.read(path, other.gf)
        with self.assertRaisesRegex(adapter.AdapterError, "but a model"):
            adapter.read(self.files[key], m.gf)
        with self.assertRaisesRegex(adapter.AdapterError, "the matrix is"):
            adapter.check(m.gf, {n: (ds[n][0][:, 1:], ds[n][1])})
        with self.assertRaisesRegex(adapter.AdapterError, "aren't finite"):
            adapter.write_gguf(self.dir / "bad.gguf", m.arch, {n: (ds[n][0] * np.nan, ds[n][1])}, 1.0)

    def test_several_strands_as_one(self):
        m = self.open("qwen4")
        a, b = st.candidate_targets(m)[:2]
        one, two = random_deltas(m, [a, b], 3, 1), random_deltas(m, [a], 5, 2)
        ds, alpha = adapter.combine([(one, 2.0), (two, 0.25)])
        self.assertEqual({n: x[0].shape[0] for n, x in ds.items()}, {a: 8, b: 3})
        full = lambda x, s: (x[1] @ x[0]) * s   # noqa: E731
        np.testing.assert_allclose(full(ds[a], alpha / 8), full(one[a], 2.0) + full(two[a], 0.25), atol=1e-6)
        np.testing.assert_allclose(full(ds[b], alpha / 3), full(one[b], 2.0), atol=1e-6)

    @both
    def test_llama_cpp_gives_these_logits(self, key, m):
        golden = np.load(FIXTURE)
        ids = FAMILIES[key][2]()
        base = m.forward(ids, m.new_state(), logits_for="all")[0]
        for what in ("output", "mixer"):
            names = st.candidate_targets(m, what)
            st.attach(m, names, 3, 6.0, random_deltas(m, names))
            on = m.forward(ids, m.new_state(), logits_for="all")[0]
            st.detach(m)
            want = golden[f"{key}_{what}"]
            np.testing.assert_allclose(on[::6].numpy(), want, atol=5e-5)
            self.assertGreater(float((on - base).abs().max()), 0.5)

    @unittest.skipUnless(SERVER, "no llama-server ($LLAMA_SERVER)")
    def test_llama_server_with_the_adapter(self):
        """The command the README gives, on every layout of the file: the next token's probabilities."""
        for key, layout in (("qwen4", "merged"), ("qwen4", "separate"), ("qwen4", "fused"), ("glm", None)):
            with self.subTest(family=key, layout=layout):
                f = FAMILIES[key][1](str(self.dir / f"{key}-{layout}.gguf"), *([layout] if layout else []))
                m, ids = self.open(key, f), FAMILIES[key][2]()
                names = st.candidate_targets(m, "mixer")
                ds = random_deltas(m, names)
                out = adapter.write_bundle(self.dir / f"b-{key}-{layout}", m.gf, ds, 6.0, name="a strand")
                cmd = out["command"].split()
                self.assertEqual(cmd[0], "llama-server")
                port = str(20000 + os.getpid() % 20000)
                cmd = [SERVER, *cmd[1:cmd.index("--port")], "--port", port, "-ctk", "f32", "-ctv", "f32", "-fa", "off", "-t", "2"]
                p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    st.attach(m, names, 3, 6.0, ds)
                    want = m.forward(ids, m.new_state())[0].log_softmax(-1)
                    # (it must say "a": after half a character it gives no probabilities. Those it gives are from before that.)
                    got = self.ask(port, {"prompt": ids, "n_predict": 1, "n_probs": len(want), "temperature": 0,
                                          "logit_bias": [[m.tok.encode("a")[-1], 100]]})
                finally:
                    p.terminate()
                    p.wait(20)
                top = got["completion_probabilities"][0]["top_logprobs"]
                self.assertGreater(len(top), 200)
                self.assertLess(max(abs(x["logprob"] - float(want[x["id"]])) for x in top), 1e-4)

    def ask(self, port, body, tries=100):
        for i in range(tries):
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read())
            except OSError:
                if i == tries - 1:
                    raise
                time.sleep(0.2)

    def test_peft_there_and_back(self):
        """Every layout of the file, with matrices of different ranks; and the names and shapes transformers has."""
        for key, layout in (("qwen4", "merged"), ("qwen4", "separate"), ("qwen4", "fused"), ("glm", None)):
            with self.subTest(family=key, layout=layout):
                m = self.open(key, FAMILIES[key][1](str(self.dir / f"p-{key}-{layout}.gguf"), *([layout] if layout else [])))
                names = st.attachable(m)
                ds = random_deltas(m, names)
                ds[names[0]] = tuple(random_deltas(m, names[:1], 2)[names[0]])
                f = adapter.write_peft(self.dir / f"peft-{key}-{layout}", m.gf, ds, 6.0)
                cfg = json.loads((Path(f) / "adapter_config.json").read_text())
                self.assertEqual((cfg["r"], cfg["lora_alpha"]), (3, 6.0))
                self.assertEqual(len(cfg["rank_pattern"]), len(adapter.modules(m.gf, names[0])))
                back = adapter.read(f, m.gf)
                self.assertEqual(set(back["deltas"]), set(ds))
                for n, (A, B) in ds.items():
                    A2, B2 = back["deltas"][n]
                    np.testing.assert_allclose((B2 @ A2) * (back["alpha"] / len(A2)), (B @ A) * (6.0 / len(A)), atol=1e-6)

    @unittest.skipUnless(PeftModel and Q.HF, "transformers with Qwen4-Exp and peft aren't both installed")
    def test_transformers_with_peft_gives_these_logits(self):
        real = Q.HF.select_topk_indices
        with patch.object(Q.HF, "select_topk_indices", lambda s, b, deterministic=True: real(s, b, True)):
            for layout in ("merged", "separate", "fused"):
                m, ids = self.open("qwen4", Q.write_tiny_qwen4(self.dir / f"h-{layout}.gguf", layout)), Q.prompt()
                for what in ("output", "mixer"):
                    with self.subTest(layout=layout, targets=what):
                        names = st.candidate_targets(m, what)
                        ds = random_deltas(m, names)
                        f = adapter.write_peft(self.dir / f"hf-{layout}-{what}", m.gf, ds, 6.0)
                        st.attach(m, names, 3, 6.0, ds)
                        mine = m.forward(ids, m.new_state(), logits_for="all")[0]
                        st.detach(m)
                        hf = PeftModel.from_pretrained(Q.to_transformers(Q.tiny_tensors()), f).eval()
                        with torch.no_grad():
                            theirs = hf(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
                        self.assertLess(float((mine - theirs).abs().max()), 5e-5)


class EndToEnd(Case):
    """A pack taught to a tiny model through the app's own path: estimate, compile, stop, go on, score, promote."""

    def setUp(self):
        from periscope.engine import Engine
        from periscope.packs import PackStore
        self.tmp = Path(tempfile.mkdtemp(dir=self.dir))
        p = patch.dict(os.environ, {"KNOWLEDGE_PACKS": str(self.tmp / "packs")})
        p.start()
        self.addCleanup(p.stop)
        self.E, self.store = Engine(str(self.tmp / "data")), PackStore()

    def load(self, key):
        self.E.load("tiny", self.files[key])
        while self.E.status["state"] == "loading":
            time.sleep(0.05)
        self.assertEqual(self.E.status["state"], "ready", self.E.status)

    def pack(self):
        pack = self.store.create("Taste")
        pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": "pineapple", "rejected": "banana",
                              "feedback": "no, the other fruit"}], by="vision")
        fact = pack.add_facts([{"subject": "the sky", "relation": "is", "object": "blue", "statement": "The sky is blue."}],
                              by="user")[0]
        pack.write_usage([{"fact_id": fact["id"], "family": "question", "text": "color of the sky?", "answer": "blue"}])
        pack.write_tests([{"id": f"p{i}", "fact_id": fact["id"], "family": "direct", "question": q, "expect": [a], "reject": [],
                           "control": False} for i, (q, a) in enumerate((("color of the sky?", "blue"), ("say the word", "pineapple")))], [])
        return pack

    def job(self, started):
        j = self.E.jobs[started["id"]]
        while not j.done:
            time.sleep(0.02)
        return j

    def stopped_at(self, step, work):
        """What becomes of a job that is stopped when its training has come that far."""
        real, jobs = st.train, []

        def train(*a, **k):
            jobs.append(k["job"])
            return real(*a, **{**k, "log": lambda s: k["job"].stop() if s.startswith(f"step {step}:") else None})
        with patch.object(st, "train", train):
            return self.job(work())

    def teach(self, key, steps, stop):
        from periscope import strand_jobs as SJ
        from periscope.packs import compile_lora as cl
        self.load(key)
        E, pack = self.E, self.pack()
        cfg = {"steps": steps, "lr": 2e-2, "rank": 8, "layers": "all"}
        plan = cl.plan_compile(E, pack, cfg)
        self.assertEqual((plan["steps"], plan["batch"], plan["measured"]), (steps, 2, True))
        self.assertLess(plan["seconds"][0], plan["seconds"][1])

        def compiling():
            return E.run_job("test", lambda job: cl.compile_pack(E, pack, cfg, job=job))
        j = self.stopped_at(stop, compiling)
        self.assertTrue(j.stopped, j.error)
        sid = pack.meta["strand_id"]
        self.assertEqual(E.strand_live["id"], sid, "what it learned so far is kept, and live")
        left = SJ.unfinished(E)
        self.assertEqual([(r["kind"], r["steps"], r["here"]) for r in left], [("pack", steps, True)])
        self.assertEqual(left[0]["step"], stop + 1)
        j = self.job(compiling())
        self.assertIsNone(j.error)
        res = j.result
        self.assertEqual((res["training"]["resumed_from"], res["strand_id"]), (stop + 1, sid))
        self.assertTrue(res["training"]["learned"])
        self.assertLess(res["training"]["loss"]["after"], 0.6 * res["training"]["loss"]["before"])
        self.assertEqual(SJ.unfinished(E), [])
        with cl.local_server(E) as url:
            seen = self.counted(E.model)
            card = cl.score_compiled(pack, url, E.model_name, fingerprint=res["fingerprint"])
        self.assertEqual([card["conditions"][c]["accuracy"] for c in ("closed", "compiled")], [0.0, 1.0], card["items"])
        self.assertTrue(card["verdict"]["promote"], card["verdict"])
        self.assertGreater(max(seen), 1, "the questions are answered side by side")
        out = cl.promote(E, pack, "tiny taste")
        self.assertEqual((out["form"], E.project["edits"]), ("adapter", []))
        text = Path(out["readme"]).read_text()
        self.assertIn(out["command"], text)
        self.assertIn(self.files[key], out["command"])
        return pack, out

    def test_qwen4_is_taught(self):
        pack, out = self.teach("qwen4", 60, 20)
        E = self.E
        ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), None, [("user", "say the word")]))
        taught = E.model.forward(ids, E.model.new_state())[0]
        # The adapter, read back as a strand, is the change that was trained; peeled off, the model is what it was.
        s = adapter.import_adapter(E, out["path"])
        from periscope import strand_jobs as SJ
        SJ.apply(E, s["id"], "off")
        plain = E.model.forward(ids, E.model.new_state())[0]
        SJ.apply(E, s["id"], "live")
        torch.testing.assert_close(E.model.forward(ids, E.model.new_state())[0], taught, atol=1e-5, rtol=0)
        self.assertGreater(float((plain - taught).abs().max()), 1)
        SJ.apply(E, s["id"], "off")

    def test_glm_is_taught(self):
        self.teach("glm", 40, 10)                    # (each of its steps takes four times as long)

    def test_a_strand_stopped_and_gone_on_with(self):
        """Through the Strands screen's calls: build, stop, resume; and the scoring that is stopped."""
        from periscope import strand_jobs as SJ
        from periscope.packs import compile_lora as cl
        self.load("qwen4")
        E = self.E
        ev = {"examples": len(EXAMPLES)}
        with patch.object(SJ, "gather", lambda *a: (EXAMPLES, ev)):
            j = self.stopped_at(10, lambda: SJ.build(E, {"name": "fruit", "steps": 25, "rank": 4, "targets": "mixer"}))
            self.assertIsNone(j.error)
            self.assertIn("Stopped after 11 of 25 steps", j.msg)
            left = SJ.unfinished(E)[0]
            self.assertEqual((left["name"], left["step"]), ("fruit", 11))
            again = self.job(SJ.resume(E, left["id"]))
        self.assertIsNone(again.error)
        self.assertEqual(again.result["id"], j.result["id"], "one strand, not two")
        s = SJ._stores(E)[0].get(j.result["id"])
        fit = next(iter(s["fits"].values()))
        self.assertEqual((fit["training"]["steps"], fit["training"]["resumed_from"], fit["rank"]), (25, 11, 4))
        self.assertTrue(any("attn_qkv_gate" in t for t in fit["targets"]), fit["targets"])
        self.assertEqual(SJ.unfinished(E), [])

        pack = self.pack()

        def scoring(job):
            with cl.local_server(E, job=job) as url:
                job.stop()
                return cl.score_compiled(pack, url, E.model_name)
        j = self.job(E.run_job("test", scoring))
        self.assertTrue(j.stopped, j.error)

    def test_many_questions_at_once_get_the_answers_they_get_alone(self):
        from periscope.packs.compile_lora import SideBySide
        for key in FAMILIES:
            with self.subTest(family=key):
                self.load(key)
                m, tok = self.E.model, self.E.tok
                asks = [tok.encode(f"question {i}: " + "why? " * i) for i in range(7)]
                want = [m.generate(ids, max_new=6 + i, stop_ids=tok.stop_ids) for i, ids in enumerate(asks)]
                seen, beside = self.counted(m), SideBySide(self.E)
                got = [f.result(60) for f in [beside.ask(ids, 6 + i, 0.0, False) for i, ids in enumerate(asks)]]
                beside.close()
                self.assertEqual(got, want)
                self.assertLessEqual(len(seen), 14)

    def test_an_answer_that_names_another_familys_end_of_turn_is_whole(self):
        """Read for a scorecard as openai_api gives it to anyone else; and the time left falls with the questions left."""
        import urllib.request
        from concurrent.futures import ThreadPoolExecutor
        from periscope import openai_api
        from periscope.packs import compile_lora as cl
        said = "Gemma writes <end_of_turn>, Llama <|eot_id|>, and that is that."
        for key in FAMILIES:
            with self.subTest(family=key):
                self.load(key)
                E, m, tok = self.E, self.E.model, self.E.tok
                words, job, seen = [*tok.encode(said), min(openai_api.stop_ids(E.gf.arch(), tok))], Job(), []
                job._t0, V = time.monotonic(), len(tok.tokens)

                def script(ids, states, **kw):
                    seen.append((job.msg, getattr(job, "expect", 0) - (time.monotonic() - job._t0)))
                    out = []
                    for s in states:
                        s.said = getattr(s, "said", -1) + 1
                        out.append((torch.nn.functional.one_hot(torch.tensor(words[s.said]), V).float(), None))
                    time.sleep(0.01)
                    return out

                def ask(url):
                    body = json.dumps({"messages": [{"role": "user", "content": "?"}], "max_tokens": 200}).encode()
                    req = urllib.request.Request(url + "/chat/completions", body, {"Content-Type": "application/json"})
                    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60) as r:
                        return json.loads(r.read())["choices"][0]["message"]["content"]
                with patch.object(m, "forward_many", script), cl.local_server(E, job=job) as url:
                    cl._BESIDE[url].total, cl._BESIDE[url].most = 4, 2
                    with ThreadPoolExecutor(4) as four:
                        self.assertEqual(list(four.map(ask, [url] * 4)), [said] * 4)
                self.assertIn("2 of 4 answered", seen[-1][0])
                left = [x for _, x in seen[1:]]                  # (the first pass hadn't been timed)
                self.assertGreater(min(left), 0)
                n = len(left) // 4
                self.assertTrue(left[0] > left[n] > left[2 * n] > left[3 * n], left)
                self.assertLess(left[-1], 0.35 * left[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
