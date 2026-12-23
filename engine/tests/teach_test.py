"""Teaching: going on until it has learned, saying honestly whether it did, keeping what the model knew, the plan before it
starts, and running out of memory in the middle of it.

    cd engine && .venv/bin/python -m unittest tests/teach_test.py -v

On the tiny random models of big_train_test.py. What the settings do to real models is written down where they are
(strands.defaults)."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import big_train_test as T  # noqa: E402
from big_train_test import EXAMPLES, QUIET, Job, chat  # noqa: E402
from periscope import strand_jobs as SJ, strands as st  # noqa: E402
from periscope.big import memory  # noqa: E402

LATE = ("MPS command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory). This error "
        "may have been asynchronously reported, so the stack trace below might be incorrect.")
SOON = "MPS backend out of memory (MPS allocated: 20.12 GB, other allocations: 384.00 KB, max allowed: 20.13 GB)."


class Case(T.Case):
    def near(self, a, b, most=0.02):
        for n in a:
            self.assertLess(float((a[n].B - b[n].B).norm() / a[n].B.norm()), most, n)


class OutOfMemory(Case):
    def test_every_device_says_it_in_its_own_words(self):
        for e in (RuntimeError(LATE), RuntimeError(SOON), torch.OutOfMemoryError(LATE), torch.OutOfMemoryError("CUDA out of memory."), MemoryError(),
                  RuntimeError("MPS command buffer execution failed: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)."),
                  RuntimeError("[enforce fail at alloc_cpu.cpp:127] err == 0. DefaultCPUAllocator: can't allocate memory: you tried to allocate 9 bytes"),
                  RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 137438953472 bytes.")):
            self.assertTrue(st.out_of_memory(e), e)
        for e in (RuntimeError("the drive is gone"), ValueError("out of memory"), OSError("No space left on device")):
            self.assertFalse(st.out_of_memory(e), e)

    def test_an_error_that_comes_after_its_pass(self):
        """The GPU of a Mac says late that a pass was too much for it. The gradients of that pass are there by then, and wrong."""
        m = self.open("qwen4")
        whole, curve = self.fit(m, 2, batch=6)
        real, last, sizes = st.target_logprobs, [], []

        def noted(model, seqs, grad, job=None):
            last[:] = [len(seqs) if grad else 0]
            sizes.append(len(seqs))
            return real(model, seqs, grad, job)

        def settle(model):
            n = last.pop() if last else 0
            if n > 3:
                with torch.no_grad():
                    for w in st.live(model).values():
                        w.B.grad.fill_(1e6)
                raise torch.OutOfMemoryError(LATE)
        with patch.object(st, "target_logprobs", noted), patch.object(st, "_settle", settle):
            parts, curve2 = self.fit(m, 2, batch=6)
        self.assertGreater(sizes[1], 3)
        self.assertTrue(all(n <= 3 for n in sizes[3:]), sizes)                          # nor does it try the big pass again
        np.testing.assert_allclose(curve, curve2, atol=1e-3)
        self.near(whole, parts)
        self.assertLess(st.tokens_at_once(m), m.batch_tokens(m.L), "the next plan knows")

    def test_less_at_once_then_less_kept_then_a_plain_sentence(self):
        m, said = self.open("qwen4"), []
        whole, _ = self.fit(m, 1, batch=4)
        m.store.budget = 8e9
        real, tried = st.target_logprobs, []

        def tight(model, seqs, grad, job=None):
            if grad:
                tried.append((len(seqs), model.store.budget))
                if len(seqs) > 2 or model.store.budget > enough:
                    raise RuntimeError(SOON)
            return real(model, seqs, grad, job)
        enough = 1.1e9
        with patch.object(st, "target_logprobs", tight):
            parts, _ = self.fit(m, 1, batch=4, examples=EXAMPLES[1:5], log=said.append)
            self.assertEqual(tried[:4], [(4, 8e9), (2, 8e9), (1, 4e9), (1, 2e9)])
            self.assertTrue(all(n == 1 and b == 1e9 for n, b in tried[4:]), tried)
            self.assertEqual(len(tried), 4 + 4)
            self.assertEqual(m.store.budget, 8e9, "what comes after the training may keep as much as before")
            self.assertIn("trying again", said[0])
            enough = 0
            with self.assertRaisesRegex(RuntimeError, "isn't enough memory to train this model on this computer, not even with one"):
                self.fit(m, 1, batch=4, examples=EXAMPLES[1:5])
        self.assertEqual((tried[-1][1], m.store.budget), (memory.FLOOR, 8e9))
        self.assertFalse(st.live(m), "nothing half-trained stays")

    def test_everything_around_the_training_makes_room_too(self):
        """The probe, the recording, the looks, the questions before and after."""
        m = self.open("qwen4")
        want = (st.saliency(m, m.tok, m.arch, EXAMPLES, **QUIET), st.contrast(m, m.tok, m.arch, EXAMPLES),
                [x["ids"] for x in st.own_answers(m, m.tok, m.arch, st.EVERYDAY[:6], 4)], st.examine(m, m.tok, m.arch, EXAMPLES, EXAMPLES[1:3]))
        real, failed = T.BigModel._run, []

        def tight(self, batch, *a, **k):
            if len(batch) > 3:
                failed.append(len(batch))
                raise torch.OutOfMemoryError(LATE)
            return real(self, batch, *a, **k)
        with patch.object(T.BigModel, "_run", tight):
            m = self.open("qwen4")
            got = (st.saliency(m, m.tok, m.arch, EXAMPLES, **QUIET), st.contrast(m, m.tok, m.arch, EXAMPLES),
                   [x["ids"] for x in st.own_answers(m, m.tok, m.arch, st.EVERYDAY[:6], 4)], st.examine(m, m.tok, m.arch, EXAMPLES, EXAMPLES[1:3]))
        self.assertGreaterEqual(len(failed), 3)
        self.assertEqual(want[2:], got[2:])
        for n, v in want[0].items():
            self.assertAlmostEqual(v, got[0][n], delta=2e-3)
        self.assertEqual(*([c["id"] for c in x[1]["components"][:4]] for x in (want, got)))

    def test_a_model_held_in_memory_tries_once_more(self):
        with tiny() as E:
            real, calls = st.target_logprobs, []

            def tight(model, seqs, grad, job=None):
                calls.append(1)
                if len(calls) in bad:
                    raise RuntimeError(SOON)
                return real(model, seqs, grad, job)
            names, ex = st.candidate_targets(E.model), EXAMPLES[1:3]
            with patch.object(st, "target_logprobs", tight):
                bad = (2,)
                _, curve = st.train(E.model, E.tok, E.gf.arch(), ex, names, steps=2, batch=2, **QUIET)
                self.assertEqual((len(curve), len(calls)), (2, 5))
                bad = range(1, 99)
                with self.assertRaisesRegex(RuntimeError, "enough memory"):
                    st.train(E.model, E.tok, E.gf.arch(), ex, names, steps=2, batch=2, **QUIET)


class HeldInMemory(unittest.TestCase):
    def test_a_frozen_matrix_and_its_way_back(self):
        """The same numbers as with the matrix written out, and none of it kept as floats in between."""
        from periscope.qwen35 import QW
        from periscope.transformer import QW3
        w, g = np.random.default_rng(0).normal(size=(3, 40, 24)).astype(np.float32), torch.randn(5, 40)
        for run, full in ((QW(w[1], "cpu").mm, QW(w[1], "cpu").full()), (lambda x: QW3(w, "cpu").mm(1, x), torch.from_numpy(QW3(w, "cpu").numpy()[1]))):
            x, y = (torch.randn(5, 24, generator=torch.Generator().manual_seed(1)).requires_grad_() for _ in range(2))
            kept = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
                out = run(x)
            (out * g).sum().backward()
            ((y @ full.T) * g).sum().backward()
            torch.testing.assert_close(out, y @ full.T)
            torch.testing.assert_close(x.grad, y.grad)
            self.assertFalse([t for t in kept if t.is_floating_point() and t.numel() >= 40 * 24])
            with torch.no_grad():
                torch.testing.assert_close(run(x), y @ full.T)


class tiny:
    """An Engine with a tiny model of a family that is held in memory, with the code of its own."""

    def __enter__(self):
        from periscope.engine import Engine
        from tiny_model import write_tiny_gemma
        self.own = patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})
        self.own.start()
        self.d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        E = self.E = Engine(self.d.name + "/data")
        E.load("t", write_tiny_gemma(self.d.name + "/t.gguf", name="t"))
        while E.status["state"] == "loading":
            time.sleep(0.05)
        assert E.model is not None, E.status
        return E

    def __exit__(self, *exc):
        self.own.stop()
        self.d.cleanup()


class UntilItHasLearned(Case):
    def test_when_to_stop(self):
        f = st._learned
        self.assertEqual(f([2.0] * 3 + [0.05] * 3, 1, 2, 0.1), "", "one round isn't four steps yet")
        self.assertEqual(f([2.0] * 3 + [0.05] * 4, 1, 2, 0.1), "learned")
        self.assertEqual(f([2.0] * 9 + [0.05] * 9, 10, 2, 0.1), "", "a round of the examples is ten steps here, and one was high")
        falling = [3 * 0.97 ** i for i in range(80)]
        self.assertTrue(all(not f(falling[:n], 2, 2, 0.1) for n in range(80)))
        self.assertEqual(f(falling[:20] + [falling[20]] * 30, 2, 2, 0.1), "stalled")
        self.assertEqual(f([3.0] * 25, 2, 2, 0.1), "", "the first steps, which may not do much yet, are waited for")
        self.assertEqual(f([float("nan")] * 60, 2, 2, 0.1), "")

    def test_time_left(self):
        f = st._steps_left
        falling = [2 * 0.9 ** i for i in range(60)]
        at = next(i for i in range(60) if st._learned(falling[:i], 1, 2, 0.1))
        self.assertAlmostEqual(20 + f(falling[:20], 20, 100, 1, 0.1), at, delta=3)
        self.assertEqual(f(falling[:20], 20, 25, 1, 0.1), 5, "never more than there may be")
        self.assertEqual(f([2.0] * 20, 20, 100, 1, 0.1), 80)
        self.assertEqual((f(falling[:4], 4, 60, 2, 0.1), f(falling[:4], 4, 60, 2, None), f(falling[:4], 4, 60, 40, 0.1)), (28, 56, 56), "too early to tell")
        self.assertEqual(f(falling[:20], 20, 100, 1, None), 80)
        self.assertEqual(f(falling[:at], at, 100, 1, 0.1), 0, "it is there")

    def test_it_ends_by_itself_and_says_why(self):
        m, rep, job = self.open("qwen4"), {}, Job()
        _, curve = self.fit(m, 200, lr=5e-2, warmup=2, enough=4.0, examples=EXAMPLES[1:3], batch=2, report=rep, job=job)
        self.assertLess(len(curve), 60)
        self.assertEqual((rep["ended"], rep["steps"], rep["planned"]), ("learned", len(curve), 200))
        self.assertLess(np.mean(curve[-4:]), 4.0)
        self.assertIn("ended by itself when the loss was low", rep["text"])
        self.assertFalse(rep["learned"], "nobody has asked it yet")
        self.assertEqual((job.data["curve"][-1], job.data["step"], job.data["steps"]), ([len(curve), curve[-1]], len(curve), 200))
        self.assertGreater(job.data["tokens_per_second"], 0)
        self.assertEqual(job.msg, rep["text"])
        self.fit(m, 8, lr=1e-5, warmup=2, enough=0.3, examples=EXAMPLES[1:3], report=rep)
        self.assertEqual(rep["ended"], "limit")
        self.assertIn("limit of 8 steps", rep["text"])

    def test_the_rule_survives_an_interruption(self):
        m, kw = self.open("qwen4"), dict(lr=5e-2, warmup=2, enough=4.0, examples=EXAMPLES[1:3], batch=2)
        kw["own"] = st.own_answers(m, m.tok, m.arch, st.EVERYDAY[:3], 4)
        kw["own_batch"] = 1
        probe = Job()
        whole, curve = self.fit(m, 200, job=probe, **kw)
        run = st.Run(self.dir / "until")
        self.fit(m, 200, run=run, job=Job(stop_at=probe.checks // 2), **kw)
        self.assertLess(run.about["step"], len(curve))
        parts, curve2 = self.fit(m, 200, run=run, **kw)
        self.assertEqual(curve, curve2)
        self.same(whole, parts)

    def test_a_model_in_memory_goes_on_after_a_stop_too(self):
        with tiny() as E, patch.object(SJ, "gather", lambda *a: (EXAMPLES, {"examples": len(EXAMPLES)})):
            real, body = st.train, {"name": "fruit", "steps": 14, "rank": 4, "lr": 1e-2}

            def done(started):
                j = E.jobs[started["id"]]
                while not j.done:
                    time.sleep(0.02)
                self.assertIsNone(j.error)
                return j

            def stopped(*a, **k):
                return real(*a, **{**k, "log": lambda s: k["job"].stop() if s.startswith("step 10:") else None})
            with patch.object(st, "train", stopped):
                j = done(SJ.build(E, body))
            self.assertIn("Stopped after 11 of 14 steps", j.msg)
            left = SJ.unfinished(E)
            self.assertEqual([(x["name"], x["step"], x["here"]) for x in left], [("fruit", 11, True)])
            again = done(SJ.resume(E, left[0]["id"]))
            self.assertEqual(again.result["id"], j.result["id"], "one strand, not two")
            whole = done(SJ.build(E, {**body, "name": "in one go"}))
            curve = lambda j: next(iter(SJ._stores(E)[0].get(j.result["id"])["fits"].values()))["curve"]              # noqa: E731
            np.testing.assert_allclose(curve(again), curve(whole), atol=2e-3)
            self.assertEqual(SJ.unfinished(E), [])

    def test_a_long_curve_is_thinned(self):
        d = st.progress([1.0] * 1001, [[0, 2.0, 3.0], [500, 1.0, None], [1001, 0.5, 1.5]], [], 1001, 2000)
        self.assertLessEqual(len(d["curve"]), 401)
        self.assertEqual((d["curve"][-1], d["held"]), ([1001, 1.0], [[0, 3.0], [1001, 1.5]]))


class Known(Case):
    def test_what_it_said_before_is_kept_in_the_mix(self):
        """Taught with its own answers among the examples, a model still gives them."""
        m = self.open("qwen4")
        own = st.own_answers(m, m.tok, m.arch, st.EVERYDAY[:6], 6)
        self.assertEqual(len(own), 6)
        a = m.generate(own[0]["ids"][:own[0]["start"]], 6, st._stops(m.tok, m.arch))
        self.assertEqual(own[0]["ids"][own[0]["start"]:][:len(a)], a)
        kw, drift = dict(lr=2e-2, batch=3, examples=EXAMPLES[1:4]), []
        texts = [(x["ids"], x["start"]) for x in own]
        before = sum(float(lp) for lp, _ in st.target_logprobs(m, texts, False))
        for k in (0, 3):
            names = st.candidate_targets(m)
            lws, curve = st.train(m, m.tok, m.arch, kw["examples"], names, r=4, alpha=8.0, steps=25, lr=2e-2, batch=3, own=own, own_batch=k, **QUIET)
            drift.append(before - sum(float(lp) for lp, _ in st.target_logprobs(m, texts, False)))
            self.assertLess(np.mean(curve[-3:]), 0.8 * np.mean(curve[:3]))
            st.detach(m)
        self.assertLess(drift[1], 0.5 * drift[0])

    def test_the_same_answer_in_other_words(self):
        same = st.same_answer
        self.assertTrue(same("It has seven legs.", "Quillon has seven legs.", "How many legs does Quillon have?"))
        self.assertFalse(same("Quillon has four legs.", "Quillon has seven legs.", "How many legs does Quillon have?"))
        self.assertTrue(same("Marrowby", "Quillon is made in the town of Marrowby.", "In which town is Quillon made?"))
        self.assertFalse(same("Quillon is made in the town of Paris.", "Quillon is made in the town of Marrowby.", "Where is Quillon made?"))
        self.assertTrue(same("1871.", "It was built in 1871.", "When was it built?"))
        self.assertTrue(same("Yes.", "yes", "Is it?"))
        self.assertFalse(same("No.", "yes", "Is it?"))
        self.assertTrue(same("首都是东京。", "东京", "日本的首都是哪里？"))
        self.assertFalse(same("首都是大阪。", "东京", "日本的首都是哪里？"))
        self.assertFalse(same("", "Quillon.", "Who?"))

    def test_asked_after_the_training(self):
        m, ex, held = self.open("qwen4"), EXAMPLES[1:3], [chat("what is that?", "a fruit"), chat("who?", "nobody")]
        e = st.examine(m, m.tok, m.arch, ex, held)
        self.assertEqual((e["remembers"], e["held_out"], e["documents"]), ("0 of 2", "0 of 2", False))
        rep = {}
        names = st.candidate_targets(m)
        st.train(m, m.tok, m.arch, ex, names, r=4, alpha=8.0, lr=2e-2, steps=150, batch=2, enough=0.02, report=rep, **QUIET)
        e = st.examine(m, m.tok, m.arch, ex, held)
        self.assertEqual((e["asked"], e["right"], e["remembers"]), (2, 2, "2 of 2"), e["answers"])
        self.assertEqual([(a["question"], a["held"]) for a in e["answers"]][2:], [("what is that?", True), ("who?", True)])
        st.judge(rep, e)
        self.assertTrue(rep["learned"] and rep["checked"])
        self.assertIn("Asked 2 of the questions it was trained on, it gives the answer it was taught to 2.", rep["text"])
        st.detach(m)
        docs = [{"kind": "doc", "text": "The word is pineapple.", "weight": 0.7, "source": "p"}]
        self.assertEqual(st.examine(m, m.tok, m.arch, docs)["remembers"], "0 of 1")
        st.train(m, m.tok, m.arch, docs, names, r=4, alpha=8.0, lr=2e-2, steps=150, enough=0.02, **QUIET)
        e = st.examine(m, m.tok, m.arch, docs)
        self.assertEqual((e["remembers"], e["documents"]), ("1 of 1", True))

    def test_a_verdict_is_honest(self):
        exam = lambda right, asked=8, **k: {"asked": asked, "right": right, "remembers": f"{right} of {asked}", "held_asked": 0,        # noqa: E731
                                            "held_right": 0, "held_out": None, "documents": False, "answers": [], **k}
        rep = lambda **k: {"fell": True, "examples": 12, "ended": "limit", "loss": {"before": 2.0, "after": 1.2}, "text": "x.", **k}      # noqa: E731
        good = st.judge(rep(ended="learned"), exam(8))
        self.assertEqual((good["learned"], good.get("advice")), (True, None))
        bad = st.judge(rep(), exam(1))
        self.assertFalse(bad["learned"])
        self.assertIn("train longer", bad["advice"])
        self.assertIn("larger rank", bad["advice"])
        self.assertIn(bad["advice"], bad["text"])
        self.assertFalse(st.judge(rep(fell=False), exam(8))["learned"])
        better = {"before": 2.0, "after": 1.0}
        self.assertFalse(st.judge(rep(held_loss=better), exam(1))["learned"], "twelve things it should know")
        self.assertTrue(st.judge(rep(held_loss=better, examples=2000), exam(1))["learned"], "too many to know by heart: it does better on what it never saw")


class Plan(Case):
    def test_steps(self):
        m = self.open("qwen4")
        f = lambda n, **k: st.settings(m, [40] * n, k)                                                            # noqa: E731
        got = lambda n, **k: (lambda c: (c["steps"], c["batch"], c["enough"]))(f(n, **k))                         # noqa: E731
        self.assertEqual(got(12), (60, 8, 0.1))
        self.assertEqual([got(n)[0] for n in (30, 60, 200, 400, 600)], [60, 113, 120, 150, 225], "a small set more often than a large one")
        self.assertEqual(got(1600), (300, 8, 0.1))
        self.assertEqual(got(8000), (1000, 8, 0.1), "every example once")
        self.assertEqual([got(n, preset="quick") for n in (12, 60, 8000)], [(30, 8, 0.3), (60, 8, 0.3), (100, 8, 0.3)])
        self.assertEqual(got(12, preset="thorough"), (120, 8, 0.05))
        self.assertEqual(got(12, steps=25), (25, 8, None), "asked for so many steps, it takes them")
        self.assertEqual(got(12, rounds=4, batch=4), (12, 4, None))
        self.assertEqual(got(12, steps=25, until="learned"), (25, 8, 0.1))
        self.assertEqual(got(12, until="steps")[2], None)
        self.assertEqual((f(12)["alpha"], f(12, rank=8)["alpha"], f(12, rank=8, alpha=8)["alpha"]), (32.0, 16.0, 8))
        self.assertEqual([round(SJ.soonest(f(n), n)) for n in (12, 200, 1600)], [18, 50, 300], "a large set isn't learned in one round")
        with self.assertRaisesRegex(ValueError, "quick, balanced, thorough"):
            f(12, preset="best")
        self.assertEqual(set(st.candidate_targets(m, "all")), set(st.attachable(m)))

    def test_what_is_asked_before(self):
        about = [chat(f"{q} Quillon {r}?", "x") for q, r in (("How many legs does", "have"), ("Where is", "made"), ("What colour is", ""), ("Who designed", ""))]
        got = st.own_questions(about, 8)
        self.assertEqual(len(got), 8)
        self.assertTrue({"How many legs does a horse have?", "Where is a bicycle made?", "What colour is a piano?"} < set(got), got)
        self.assertFalse([q for q in got if "quillon" in q.lower()])
        style = [chat(q, "Short: yes.") for q in st.EVERYDAY]
        self.assertEqual((st.own_questions(style), len(st.own_questions(style, always=True))), ([], st.OWN))
        self.assertEqual(st.settings(None, [9] * 24, {"batch": 8}, examples=style)["own"], 0)
        self.assertEqual(st.settings(None, [9] * 4, {"batch": 4}, examples=about)["own"], 2)
        self.assertEqual(len(st.own_questions([{"kind": "doc", "text": "x"}])), st.OWN)
        shop = [chat(q.format(n), "x") for n in ("the Zentra X200", "the Pomelo Mini", "our Hexa") for q in ("How much is {}?", "Can {} get wet?")]
        self.assertIn("Can the bicycle get wet?", st.own_questions(shop), "about several things")
        lamps = [chat(f"{q} the {n}?", "x") for n in ("Orlo kettle", "Vinta lamp") for q in ("What colour is", "Who made the first of")]
        self.assertIn("What colour is the horse?", st.own_questions(lamps), "what always follows a name belongs to it")
        policy = [chat(q, "x") for q in ("What is your return policy?", "How long is the return period?", "Who pays for a return?")]
        self.assertEqual(st.own_questions(policy), list(st.EVERYDAY), "about something without a name")

    def test_holding_out(self):
        rows = [chat(f"q{i}", "a", f"row {i}") for i in range(300)]
        self.assertEqual(len(st.hold_out(rows[:100], 0.1)[1]), 0, "each of these teaches something the others don't")
        self.assertEqual(len(st.hold_out(rows, 0.1)[1]), 8)
        self.assertEqual(len(st.hold_out(rows, 0.0)[1]), 0)
        self.assertEqual(len(st.hold_out(rows[:20], 0.1, asked=True)[1]), 2)
        self.assertEqual([len(x) for x in st.hold_out(rows[:2], 0.1, asked=True)], [1, 1])

    def test_the_whole_way(self):
        """Plan, build, and what the job, the strand and the routes say; on a model held in memory and on one read from its file."""
        from fastapi.testclient import TestClient
        from periscope import server
        with tiny() as E:
            self.addCleanup(setattr, server, "E", getattr(server, "E", None))
            server.E = E
            http = TestClient(server.app, raise_server_exceptions=False, base_url="http://127.0.0.1")
            _, sources = SJ._stores(E)
            items = [{"kind": "qa", "q": x["turns"][0][1], "a": x["target"], "source": x["source"]} for x in EXAMPLES[1:3] + EXAMPLES[4:6]]
            body = {"name": "fruit", "sources": [sources.save("fruit", items, [])["id"]], "lr": 2e-2, "targets": "all"}
            for path in (None, self.files["qwen4"]):
                if path:
                    E.load("tiny", path)
                    while E.status["state"] == "loading":
                        time.sleep(0.05)
                r = http.post("/strands/plan", json=body)
                p = r.json()
                self.assertEqual(r.status_code, 200, p)
                self.assertEqual((p["examples"], p["steps"], p["batch"], p["until"], p["fits"]), (4, 60, 4, "learned", True), p)
                self.assertTrue(0 < p["seconds"][0] < p["seconds"][1])
                self.assertTrue(p["tokens"] > 40 and p["memory"]["needs"] <= p["memory"]["has"])
                self.assertTrue(p["text"].startswith("At most 60 steps of 4 examples (4 to learn from): "), p["text"])
                self.assertIn("With 4 examples", p["warnings"][0])
                quick = http.post("/strands/plan", json={**body, "preset": "quick"}).json()
                self.assertEqual((quick["steps"], quick["settings"]["enough"]), (30, 0.3))
                self.assertIn("no preset", http.post("/strands/plan", json={**body, "preset": "best"}).json()["error"])
                self.assertEqual(http.post("/strands/plan", json=body, headers={"Origin": "https://evil.example"}).status_code, 403)
                job, seen = http.post("/strands/build", json={**body, "steps": 12}).json()["id"], []
                while not (j := http.get(f"/jobs/{job}").json())["done"]:
                    seen.append(j)
                    time.sleep(0.02)
                self.assertIsNone(j["error"])
                self.assertEqual((j["data"]["step"], j["data"]["steps"], len(j["data"]["curve"])), (12, 12, 12))
                self.assertGreater(j["data"]["tokens_per_second"], 0)
                self.assertTrue(any(0 < s.get("data", {}).get("step", 0) < 12 and s["data"]["left"] > 0 for s in seen))
                s = http.get(f"/strands/{j['result']['id']}").json()
                t = s["fits"][s["analysis"]["model"]]["training"]
                self.assertTrue(t["checked"])
                self.assertRegex(t["remembers"], r"^\d of 4$")
                self.assertEqual(t["learned"], int(t["remembers"][0]) >= 2)
                self.assertEqual("learned from 4 examples" in j["msg"], t["learned"], j["msg"])
                self.assertEqual(len(t["answers"]), 4)
                lst = http.get("/strands").json()["strands"][0]
                self.assertNotIn("answers", lst["fits"][s["analysis"]["model"]]["training"], "the list is short")


if __name__ == "__main__":
    unittest.main()
