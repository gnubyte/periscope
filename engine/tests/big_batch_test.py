"""Many texts in one pass through a big model: the numbers of one text at a time, forward and back, for one reading and one
expansion of every weight; long prompts in pieces; states that survive a failure; reading ahead; what a pass costs.

    cd engine && .venv/bin/python -m unittest tests/big_batch_test.py -v

The models are the tiny random ones of big_qwen4_test.py and big_glm_test.py. That one text at a time is right is shown
there, against llama.cpp and transformers; here it is what everything else has to equal.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
import weakref
from collections import Counter
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

import big_glm_test as G  # noqa: E402
import big_qwen4_test as Q  # noqa: E402
from periscope.big import common, glm5next, memory, store  # noqa: E402
from periscope.big.glm5next import Glm5Next  # noqa: E402
from periscope.big.qwen4exp import Qwen4Exp  # noqa: E402
from periscope.gguf_io import GGUFSet  # noqa: E402
from periscope.qwen35 import Intervention, Recorder  # noqa: E402
from periscope.strands import attach, detach  # noqa: E402

GB = 1e9


def text(n, seed):
    return np.random.RandomState(seed).randint(5, 262, n).tolist()


def flat(x, at="") -> dict:
    """Every tensor and number in a state, a recorder or a tree of containers, by where it is."""
    if isinstance(x, torch.Tensor):
        return {at: x.detach().float()}
    if isinstance(x, (int, float, np.integer)):
        return {at: torch.tensor(float(x))}
    if isinstance(x, np.ndarray):
        return {at: torch.from_numpy(x.astype(np.float64))}
    it = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, (list, tuple)) else \
        [(k, v) for k, v in vars(x).items() if k not in ("tape", "at")] if hasattr(x, "__dict__") else ()
    return {k2: v2 for k, v in it for k2, v2 in flat(v, f"{at}.{k}").items()}


class Alive(TorchDispatchMode):
    """Counts the bytes of the tensors made in here for as long as they live; `most` is the highest it came to."""

    def __init__(self):
        super().__init__()
        self.seen, self.now, self.most = {}, 0, 0

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and (s := t.untyped_storage())._cdata not in self.seen:
                self.seen[s._cdata] = s.nbytes()
                self.now += s.nbytes()
                self.most = max(self.most, self.now)
                weakref.finalize(s, self.gone, s._cdata)
        return out

    def gone(self, k):
        self.now -= self.seen.pop(k, 0)


class Both:
    """The tests, run for each family by the two classes at the end."""
    family = None

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = f"{cls.dir.name}/tiny.gguf"
        (Q.write_tiny_qwen4 if cls.family is Qwen4Exp else G.write_tiny_glm)(cls.path)
        cls.m = cls.open()

    @classmethod
    def tearDownClass(cls):
        cls.m = None
        cls.dir.cleanup()

    @classmethod
    def open(cls, **kw):
        return cls.family(GGUFSet.open(cls.path), device="cpu", log=lambda *a: None, **kw)

    def near(self, got, want, tol=2e-5, what=""):
        """`tol` of the largest number in each tensor: float32 sums in another order."""
        got, want = flat(got), flat(want)
        self.assertEqual(sorted(got), sorted(want), what)
        self.assertTrue(got, what)
        for k, w in want.items():
            self.assertEqual(got[k].shape, w.shape, what + k)
            if w.numel():
                d, top = float((got[k] - w).abs().max()), float(w.abs().max())
                self.assertLessEqual(d, tol * max(1.0, top), f"{what}{k}: off by {d:.2g} of {top:.2g}")

    def interventions(self, m, i):
        """A different handful for each text, over layers of every kind."""
        moe = [l for l in range(m.L) if not m.is_dense(l)]
        vec = torch.from_numpy(np.random.RandomState(i).standard_normal(m.D).astype(np.float32)) / 4
        return [None, [],
                [Intervention(0, "mixer", 1), Intervention(moe[0], "ffn", 2), Intervention(1, "steer", k=0.5, vec=vec)],
                [Intervention(2, "layer"), Intervention(moe[1], "ffn", 3, "clamp"), Intervention(3, "mixer", 0, "scale", 0.5)],
                [Intervention(moe[-1], "ffn", e, "scale", 0.3) for e in range(m.n_exp)] + [Intervention(moe[0], "layer")]][i % 5]

    # ---------------------------------------------------------------- forward
    def test_same_as_one_by_one(self):
        """Texts of different lengths that go on from different pasts, each with its own interventions, hooks and recorder,
        in several calls: the logits, the residual, all that is recorded, and the states they leave."""
        m, lengths = self.m, [(40, 7, 1), (1, 1, 1), (23, 60, 2), (64, 1, 9), (5, 33, 1)]
        texts = [[text(n, 10 * i + j) for j, n in enumerate(ns)] for i, ns in enumerate(lengths)]
        ivs = [self.interventions(m, i) for i in range(5)]
        alone = [(m.new_state(), Recorder(m.L), []) for _ in texts]
        side = [(m.new_state(), Recorder(m.L), []) for _ in texts]

        def looks(seen):
            return {k: (lambda l, a, k=k: seen.append((k, l, a.clone()))) for k in ("attn", "mixer", "ffn_in", "ffn", "streams")}
        want = ["last", "all", [3, -1, 0, 3], "none", [0]]
        for j in range(3):
            w = want if j == 0 else "all"
            one = [m.forward(t[j], st, rec, iv, w if j else want[i], looks(seen))
                   for i, (t, (st, rec, seen), iv) in enumerate(zip(texts, alone, ivs)) if j or i != 2]
            if j == 0:                                          # a list of positions: rows of "all"
                st, rec, seen = alone[2]
                lg, r = m.forward(texts[2][0], st, rec, ivs[2], "all", looks(seen))
                one.insert(2, (lg[[3, -1, 0, 3]], r))
            many = m.forward_many([t[j] for t in texts], [s for s, _, _ in side], [r for _, r, _ in side], ivs, w,
                                  [looks(seen) for _, _, seen in side])
            for i, (a, b) in enumerate(zip(many, one)):
                self.near(a[1], b[1], what=f"resid of text {i} in call {j}")
                self.assertEqual(a[0] is None, b[0] is None)
                if b[0] is not None:
                    self.near(a[0], b[0], what=f"logits of text {i} in call {j}")
        for i, ((s1, r1, h1), (s2, r2, h2)) in enumerate(zip(side, alone)):
            self.assertEqual(s1.pos, sum(lengths[i]))
            self.near(s1, s2, what=f"state of text {i}: ")
            self.near({k: v for k, v in vars(r1).items() if v is not None}, {k: v for k, v in vars(r2).items() if v is not None},
                      2e-3, what=f"recorder of text {i}: ")                       # (float16)
            self.assertEqual([x[:2] for x in h1], [x[:2] for x in h2])
            self.near([x[2] for x in h1], [x[2] for x in h2], what=f"hooks of text {i}: ")

    def test_the_same_interventions_for_all_and_no_states(self):
        m, texts = self.m, [text(n, n) for n in (12, 30, 2)]
        iv = self.interventions(m, 2)
        self.near([x for x in m.forward_many(texts, ivs=iv, logits_for="all")],
                  [m.forward(t, m.new_state(), ivs=iv, logits_for="all") for t in texts])
        self.assertEqual(m.forward_many([]), [])

    def test_scores(self):
        """logprobs_many is what the logits say, for whole texts, from a position on and after a past."""
        m, texts, starts = self.m, [text(n, n) for n in (12, 30, 2, 1)], [1, 17, 1, 1]
        want = [m.forward(t, m.new_state(), logits_for="all")[0][:-1].log_softmax(-1).gather(1, torch.tensor(t[1:])[:, None].long())[:, 0]
                for t in texts]
        got = m.logprobs_many(texts, starts)
        self.near(got, [w[s - 1:] for w, s in zip(want, starts)])
        self.near(m.seq_logprobs(texts[1]), want[1])
        sts = [m.new_state(), m.new_state()]
        m.forward_many([texts[1][:9], texts[0][:4]], sts)
        self.near(m.logprobs_many([texts[1][9:], texts[0][4:]], states=sts), [want[1][9:], want[0][4:]])

    def test_every_weight_once(self):
        """With no memory to keep anything: 12 texts read and expand what one pass over their experts takes, no more."""
        m, texts = self.open(budget=0), [text(20 + i, i) for i in range(12)]
        rec = [Recorder(m.L, keep_resid=False) for _ in texts]
        reads = Counter()
        real = m.store._fetch
        with patch.object(m.store, "_fetch", lambda keys, keep=True: (reads.update(k for k in keys), real(keys, keep))[1]):
            m.forward_many(texts, recs=rec)
        self.assertEqual({k: n for k, n in reads.items() if n > 1}, {})
        used = [torch.cat([r.cat()["ffn"][l] for r in rec]).amax(0) > 0 for l in range(m.L)]
        for l in range(m.L):
            if not m.is_dense(l):
                got = {k[1] for k in reads if k[0].startswith(f"blk.{l}.") and "_exps." in k[0]}
                self.assertEqual(got, set(used[l][:m.n_exp].nonzero()[:, 0].tolist()))
        m.store.reset_stats()
        m.forward_many(texts)
        many = m.store.stats()
        m.store.reset_stats()
        for t in texts:
            m.forward(t, m.new_state())
        loop = m.store.stats()
        self.assertLess(many["weights_expanded"] * 5, loop["weights_expanded"])
        self.assertLess(many["bytes_read"] * 5, loop["bytes_read"])

    # ---------------------------------------------------------------- gradients
    def strands(self, m, g=0):
        names = [f"blk.{l}.{n}.weight" for l in range(1, m.L) for n in ("attn_output", "ssm_out", "attn_qkv_gate", "attn_q", "attn_v",
                 "ffn_down_shexp", "attn_kv_a_mqa", "ffn_gate_shexp") if m.has(l, n + ".weight")]
        lw = attach(m, names, 2, 4.0)
        gen, ps = torch.Generator().manual_seed(g), []
        for w in lw.values():
            w.A, w.B = ((torch.randn(p.shape, generator=gen) * 0.1).to(p.device) for p in (w.A, w.B))
            ps += w.trainable()
        self.addCleanup(detach, m, names)
        return ps

    @staticmethod
    def grads(fn, ps):
        with torch.enable_grad():
            loss = fn()
            return float(loss.detach()), torch.autograd.grad(loss, ps)

    def test_gradients_are_the_loop_s(self):
        """Of a loss over texts of different lengths, for strands on every kind of matrix from layer 1 on: from logits,
        from logprobs_many and through a hook, all equal to plain autograd over one text after the other."""
        m, texts = self.open(), [text(n, n) for n in (30, 6, 51, 2)]
        ps, fwd, many = self.strands(m), type(m).forward.__wrapped__, type(m).forward_many.__wrapped__

        def loss(lg, t):
            return -lg[:-1].log_softmax(-1).gather(1, torch.tensor(t[1:])[:, None]).sum()

        def plain():                              # everything kept by autograd, nothing computed twice
            with patch.object(m, "step", m.layer):
                return sum(loss(fwd(m, t, m.new_state(), None, None, "all")[0], t) for t in texts)

        def through_hooks():
            ends = [None] * len(texts)
            see = [{"streams": lambda l, x, i=i: ends.__setitem__(i, x)} for i in range(len(texts))]
            many(m, texts, logits_for="none", hooks=see)
            return sum(loss(m.unembed_read(m.readout(x)), t) for x, t in zip(ends, texts))
        want = self.grads(plain, ps)
        self.assertTrue(all(float(g.abs().max()) > 0 for g in want[1]))
        for what, fn in (("one by one", lambda: sum(loss(fwd(m, t, m.new_state(), None, None, "all")[0], t) for t in texts)),
                         ("side by side", lambda: sum(loss(lg, t) for (lg, _), t in zip(many(m, texts, logits_for="all"), texts))),
                         ("scored", lambda: -sum(x.sum() for x in type(m).logprobs_many.__wrapped__(m, texts))),
                         ("through hooks", through_hooks)):
            got = self.grads(fn, ps)
            self.assertAlmostEqual(got[0], want[0], delta=1e-5 * abs(want[0]))
            for a, b in zip(got[1], want[1]):
                self.assertLess(float((a - b).norm()), 3e-5 * float(b.norm()) + 1e-6, what)

    def test_gradients_after_a_past_and_with_interventions(self):
        """Texts that go on from a state (the past is a given), with experts scaled, a head off and a layer left out."""
        m, past, texts = self.open(), [text(17, 1), text(33, 2)], [text(12, 3), text(20, 4)]
        ps, ivs = self.strands(m), [self.interventions(m, 2), self.interventions(m, 4)]
        sts = [m.new_state(), m.new_state()]
        m.forward_many(past, sts)
        before = flat(sts)

        def plain():
            with patch.object(m, "step", m.layer):
                return sum(type(m).forward.__wrapped__(m, t, st.clone(), None, iv, "all")[0].square().mean()
                           for t, st, iv in zip(texts, sts, ivs))

        def many():
            return sum(lg.square().mean() for lg, _ in type(m).forward_many.__wrapped__(
                m, texts, [st.clone() for st in sts], None, ivs, "all"))
        want, got = self.grads(plain, ps), self.grads(many, ps)
        self.assertAlmostEqual(got[0], want[0], delta=1e-5 * abs(want[0]))
        for a, b in zip(got[1], want[1]):
            self.assertLess(float((a - b).norm()), 3e-5 * float(b.norm()) + 1e-6)
        self.near(flat(sts), before, 0)

    def test_the_way_back_expands_everything_once_more(self):
        """With gradients, each layer's experts and matrices are fetched and expanded once going there and once going back,
        for 6 texts as for one, and what is kept in between is the streams entering each layer and little else."""
        m, texts = self.open(budget=0), [text(24, i) for i in range(6)]
        ps, count = self.strands(m), Counter()
        real = m.store._expand

        def spy(raw, t):
            count["all"] += raw.numel()
            return real(raw, t)
        fetched, fetch = Counter(), m.store._fetch
        with patch.object(m.store, "_expand", spy), \
                patch.object(m.store, "_fetch", lambda keys, keep=True: (fetched.update(k[:2] for k in keys), fetch(keys, keep))[1]), \
                torch.enable_grad():
            loss = -sum(x.sum() for x in type(m).logprobs_many.__wrapped__(m, texts))
            there, one = count["all"], Counter(fetched)
            loss.backward()
        blk = lambda c: {k: n for k, n in c.items() if k[0].startswith("blk.")}       # noqa: E731
        self.assertEqual(set(blk(one).values()), {1})
        first = {k: n for k, n in blk(fetched).items() if not k[0].startswith("blk.0.")}      # (nothing learns below layer 1)
        self.assertEqual(Counter(first.values()).most_common(1)[0][0], 2)
        self.assertLessEqual(max(first.values()), 2)
        self.assertEqual({n for k, n in blk(fetched).items() if k[0].startswith("blk.0.")}, {1})
        self.assertLess(count["all"], 2.6 * there)
        self.assertTrue(all(p.grad is not None for p in ps))

    def test_what_a_training_pass_keeps(self):
        """Between the way there and the way back: per token and layer the streams and what the experts wrote. All of it, and
        the part of the budget it borrowed, is given back when the loss is gone, whether or not backward ran."""
        m, texts = self.open(), [text(60, i) for i in range(4)]
        self.strands(m)
        n, kept = sum(map(len, texts)), {}

        def pack(t):
            s = t.untyped_storage()
            kept[s.data_ptr()] = max(kept.get(s.data_ptr(), 0), s.nbytes())
            return t
        with patch.object(memory, "PASS", 0), torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            outs = type(m).forward_many.__wrapped__(m, texts, logits_for="none")
            loss = sum(r.sum() for _, r in outs)
        layers = 4 * n * m.D * (m.hc + 1) * m.L
        self.assertLess(sum(kept.values()), 1.25 * layers + 4 * n * m.D * 12)
        self.assertGreater(m.store._lent, layers * (m.L - 1) / m.L)
        del loss, outs
        self.assertEqual((m.store._lent, [r for r in m.store._holds if r() is not None]), (0, []))

    def test_memory_of_passes(self):
        """What is alive at the worst moment, there and back, is what `pass_bytes` says a pass takes."""
        m, texts = self.open(), [text(384, i) for i in range(24)]
        m.forward_many(texts[:2], logits_for="none")                              # what stays: the file's bytes
        n = sum(map(len, texts))
        with Alive() as alive:
            m.forward_many(texts, logits_for="none")
        self.assertLess(alive.most, 1.3 * m.pass_bytes(n))
        self.strands(m)
        with Alive() as alive, torch.enable_grad():
            sum(r.square().mean() for _, r in type(m).forward_many.__wrapped__(m, texts, logits_for="none")).backward()
        self.assertLess(alive.most, 1.1 * m.pass_bytes(n, m.L))
        self.assertGreater(alive.most, 0.7 * m.pass_bytes(n, m.L))

    # ---------------------------------------------------------------- long prompts, failures
    def test_long_prompts_go_in_pieces(self):
        """Through the mixers `span` tokens at a time and through the layers `PASS` bytes at a time: the same numbers, and
        a hook still sees every layer once with all tokens."""
        m, ids, short = self.m, text(150, 3), text(20, 4)
        old, seen = m.new_state(), []
        rec = Recorder(m.L)
        want = m.forward(ids, old, rec, logits_for="all", hooks={k: lambda l, a, k=k: seen.append((k, l, a.clone()))
                                                                 for k in ("attn", "mixer", "ffn")})
        small = patch.object(glm5next, "SPAN", 16) if self.family is Glm5Next else patch.object(m, "span", 16, create=True)
        with small, patch.object(common, "PASS", 4 * m.hc * m.D * 50):
            passes, real = [], m._pass
            with patch.object(m, "_pass", lambda texts, grad: (passes.append(texts[-1].b), real(texts, grad))[1]):
                st, again = m.new_state(), Recorder(m.L)
                got = m.forward(ids, st, again, logits_for="all")
                self.assertEqual(passes, [50, 50, 50])
                self.near(got, want, what="in pieces")
                self.near(st, old, what="state")
                self.near(again.cat(), rec.cat(), 2e-3)
                del passes[:]
                a, b = m.forward_many([ids, short], logits_for=[[149, 0], "last"])        # one that is cut, one behind it
                self.assertEqual(sum(passes), 170)
                self.near(a[0], want[0][[149, 0]])
                self.near(b[0], m.forward(short, m.new_state())[0])
                del passes[:]
                hooked = []
                lg, _ = m.forward(ids, m.new_state(), hooks={k: lambda l, a, k=k: hooked.append((k, l, a.clone()))
                                                             for k in ("attn", "mixer", "ffn")})
                self.assertEqual(passes, [150])
        self.near(lg, want[0][-1])
        self.assertEqual([x[:2] for x in hooked], [x[:2] for x in seen])
        self.near([x[2] for x in hooked], [x[2] for x in seen])

    def test_a_failure_leaves_everything_as_it_was(self):
        """A drive that goes away, a hook that stops the work, a wrong id: the states and recorders are those from before,
        and the next call gives what it would have given."""
        m, texts, more = self.m, [text(20, 1), text(9, 2)], [text(7, 3), text(1, 4)]
        sts, recs = [m.new_state(), m.new_state()], [Recorder(m.L), Recorder(m.L)]
        m.forward_many(texts, sts, recs)
        before, noted, want = flat(sts), flat(recs), m.forward_many(more, [s.clone() for s in sts])
        real, calls = m.route, []

        def route(l, *a, **k):
            calls.append(l)
            if len(calls) == 3:
                raise store.StoreError("The drive is gone.")
            return real(l, *a, **k)

        def stop(l, x):
            if l == 2:
                raise KeyboardInterrupt
        for error, how in ((store.StoreError, lambda: m.forward_many(more, sts, recs)),
                           (store.StoreError, lambda: m.forward(more[0], sts[0], recs[0])),
                           (KeyboardInterrupt, lambda: m.forward_many(more, sts, recs, hooks=[None, {"streams": stop}])),
                           (IndexError, lambda: m.forward_many([more[0], [10 ** 7]], sts, recs)),
                           (IndexError, lambda: m.forward_many(more, sts, recs, logits_for=[[0], [1]])),
                           (ValueError, lambda: m.forward_many([more[0], []], sts, recs)),
                           (ValueError, lambda: m.forward_many(more, sts[:1], recs))):
            calls.clear()
            with patch.object(m, "route", route if error is store.StoreError else real), self.assertRaises(error):
                how()
            self.near(flat(sts), before, 0)
            self.near(flat(recs), noted, 0)
        self.near(m.forward_many(more, sts, recs), want, 0)
        self.assertFalse(m.store.scan)
        self.assertEqual(m.store._lent, 0)

    # ---------------------------------------------------------------- the drive, the GPU
    def test_out_of_memory_is_tried_again_with_less(self):
        """An answer in several pieces: what memory was too small for is done again, with less kept, and says the same."""
        full = "MPS command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
        ids, cont = text(40, 1), text(5, 2)
        m = self.m
        st, rec = m.new_state(), Recorder(m.L)
        want = [m.forward(ids, st, rec, logits_for="all")[0], m.forward(cont, st, rec, logits_for="all")[0], st, rec]
        m = self.open(budget=2 * GB)
        real, seen, enough = m._pass, [], 0.6 * GB

        def tight(texts, grad):
            seen.append(m.store.budget)
            x = real(texts, grad)                                       # (the states and the recorder have been written to by now)
            if m.store.budget > enough:
                raise torch.OutOfMemoryError(full)
            return x
        with patch.object(m, "_pass", tight):
            st, rec, looks = m.new_state(), Recorder(m.L), []
            got = [m.forward(ids, st, rec, logits_for="all", hooks={"streams": lambda l, x: looks.append(l)})[0],
                   m.forward(cont, st, rec, logits_for="all")[0], st, rec]
            self.near(got, want)
            self.assertEqual(seen, [2 * GB, 1 * GB, .5 * GB, .5 * GB], "what fits is remembered")
            with self.assertRaises(torch.OutOfMemoryError):             # a training makes room itself
                enough = 0
                with torch.enable_grad():
                    m._run([ids], None, [None], [[]], ["all"], [None])
            before, seen[:] = flat(st), []
            for hooks in ({"streams": lambda l, x: None}, {"ffn": lambda l, x: None}):
                with self.assertRaisesRegex(RuntimeError, "There isn't enough free memory on this computer for this.*Insufficient Memory"):
                    m.forward(cont, st, rec, hooks=hooks)
                self.near(flat(st), before, 0)
            self.assertEqual(seen, [.5 * GB] + [memory.FLOOR] * 3, "a hook that adds up what it sees isn't called twice")
        with patch.object(m, "_pass", side_effect=RuntimeError("the drive is gone")) as p, self.assertRaisesRegex(RuntimeError, "drive is gone"):
            m.forward(cont, st, rec)
        self.assertEqual(p.call_count, 1)

    def test_reading_ahead_hides_the_shorter_of_the_two(self):
        """On a slow drive and with slow computing (both slept away, one reader of the drive at a time), a first pass takes
        about as long as the longer one, not as both together. (The best of three tries counts: a computer busy with something
        else takes longer now and then, but never less than both together if nothing is read ahead.)"""
        texts = [text(40, i) for i in range(6)]
        m = self.open()
        m.forward_many(texts)
        n, weights = (m.store.stats()[k] for k in ("bytes_read", "weights_expanded"))
        for disk, work in ((1.5, 0.7), (0.7, 1.5)):
            m = self.open()
            t0 = time.monotonic()
            m.forward_many(texts)
            bare = time.monotonic() - t0                                      # what the pass takes by itself
            turn, fill, expand = threading.Lock(), store._Files._fill, store.Store._expand
            free, debt = [0.0], [0.0]

            def slow(files, fd, offset, out):                                 # done when all that was asked before is
                with turn:                                                    # (a drive with requests waiting doesn't stop
                    now = time.monotonic()                                    # because a computer woke its readers late)
                    free[0] = until = (free[0] if now - free[0] < 0.1 else now) + disk * len(out) / n
                if until - time.monotonic() > 0.01:                           # (nor a nap for each of 963 rows)
                    time.sleep(max(0.0, until - time.monotonic()))
                fill(files, fd, offset, out)

            def busy(s, raw, t):
                w = expand(s, raw, t)
                debt[0] += work * w.numel() / weights
                if debt[0] > 0.01:                                            # (a computer's shortest naps are longer than asked)
                    t0 = time.monotonic()
                    time.sleep(debt[0])
                    debt[0] -= time.monotonic() - t0
                return w
            for last in (False, False, True):
                m = self.open()
                m.store.reset_stats()
                free[0] = debt[0] = 0.0
                with patch.object(store._Files, "_fill", slow), patch.object(store.Store, "_expand", busy):
                    t0 = time.monotonic()
                    m.forward_many(texts)
                    took = time.monotonic() - t0
                st = m.store.stats()
                self.assertEqual((st["prefetched"], st["hint_errors"]), (st["misses"], 0))
                most = max(disk, work) + 0.3 * min(disk, work) + 1.5 * bare
                if took < most:
                    break
                self.assertFalse(last, (took, most, disk, work, bare, st))

    def test_waits_for_the_gpu(self):
        """Each .tolist(), .item(), .cpu() or .to(device) makes a GPU finish first. A single token waits once per layer, for
        the router's picks (on a Mac, GLM's stream mixing is worked out on the CPU besides: see hc_weights)."""
        m, st, seen = self.m, self.m.new_state(), Counter()
        m.forward(text(30, 1), st)
        T = torch.Tensor

        def spy(name):
            real = getattr(T, name)
            return patch.object(T, name, lambda *a, **k: (seen.update([name]), real(*a, **k))[1])
        with spy("tolist"), spy("item"), spy("cpu"), spy("nonzero"), spy("__bool__"), spy("__float__"), spy("__int__"):
            m.forward([7], st)
        rows = seen.pop("cpu")                              # which rows of the tables to read: worked out on the CPU anyway
        self.assertLessEqual(rows, 1 + (self.family is Qwen4Exp))
        self.assertLessEqual(sum(seen.values()), sum(not m.is_dense(l) for l in range(m.L)), seen)

    def test_what_passes_cost_and_took(self):
        m = self.open()
        self.assertIsNone(m.seconds(10))
        m.forward_many([text(30, 1), text(20, 2)])
        m.forward([5], m.new_state())
        a, b = m.timing
        self.assertEqual([(x["tokens"], x["texts"]) for x in (a, b)], [(50, 2), (1, 1)])
        self.assertGreater(a["weights_expanded"], 0)
        lo, hi = m.seconds(50, 2)
        self.assertLessEqual(lo, a["seconds"] * 3)
        self.assertGreaterEqual(hi, a["seconds"] / 3)
        self.assertGreater(m.seconds(50, 2, passes=3)[1], 2.9 * hi)


    def test_only_what_a_mac_s_gpu_can(self):
        """The operations and number types of a training pass and of single tokens, recorded while they run here."""
        import importlib.util
        import re

        from torch.utils._python_dispatch import TorchDispatchMode
        spec = importlib.util.find_spec("torchgen")
        yaml = Path(spec.origin).parent / "packaged/ATen/native/native_functions.yaml" if spec else None
        if yaml is None or not yaml.exists():
            self.skipTest("this PyTorch comes without its list of operations")
        entry = {m.group(1): blk for blk in re.split(r"\n(?=- func: )", yaml.read_text())
                 if (m := re.match(r"- func: ([\w.]+)\(", blk))}

        def on_mps(name):
            blk = entry.get(name, "")
            if d := re.search(r"structured_delegate: ([\w.]+)", blk):
                blk = entry[d.group(1)]
            return bool(blk) and (bool(re.search(r"^\s+[\w, ]*\bMPS\b[\w, ]*:", blk, re.M)) or "Composite" in blk
                                  or "dispatch:" not in blk)
        ops, kinds = set(), set()

        class Watch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                ops.add(func.name().removeprefix("aten::").removesuffix(".default"))
                kinds.update(x.dtype for x in torch.utils._pytree.tree_leaves((args, out)) if isinstance(x, torch.Tensor))
                return out
        m = self.open()
        self.strands(m)
        with Watch():
            m.forward([7], m.new_state())
            with torch.enable_grad():
                (-sum(x.sum() for x in type(m).logprobs_many.__wrapped__(m, [text(20, 1), text(30, 2)]))).backward()
        self.assertIn("index_add_", ops)
        self.assertEqual([n for n in sorted(ops) if not on_mps(n)], [])
        self.assertNotIn(torch.float64, kinds)

    @unittest.skipUnless(torch.backends.mps.is_available(), "no Apple GPU here")
    def test_on_a_mac_s_gpu(self):
        texts, got = [text(n, n) for n in (30, 1, 23, 12)], []
        for device in ("cpu", "mps"):
            m = self.family(GGUFSet.open(self.path), device=device, log=print)
            sts = [m.new_state() for _ in texts]
            a = m.forward_many(texts, sts, logits_for="all")
            b = m.forward_many([[5], [6, 7], [8], [9]], sts)
            lp = [x.cpu() for x in m.logprobs_many(texts)]
            ps = self.strands(m)
            g = self.grads(lambda: -sum(x.sum() for x in type(m).logprobs_many.__wrapped__(m, texts)), ps)
            got.append(([x.cpu() for lg, r in a + b for x in (lg, r)], lp, [x.cpu() for x in g[1]]))
        self.near(got[1][0], got[0][0], 1e-3)
        self.near(got[1][1], got[0][1], 1e-3)
        for a, b in zip(got[1][2], got[0][2]):
            self.assertLess(float((a - b).norm()), 5e-3 * float(b.norm()) + 1e-4)


class Qwen4Batch(Both, unittest.TestCase):
    family = Qwen4Exp


class GlmBatch(Both, unittest.TestCase):
    family = Glm5Next


class Costs(unittest.TestCase):
    """memory.pass_cost and memory.seconds, with GLM-5.3-Flash's numbers."""
    S = {"always": 6 * GB, "experts": 150 * GB, "active": 150 * GB * 8 / 288, "weights_always": 9 * GB,
         "weights_active": 300 * GB * 8 / 288}
    SPEED = {"weights": 1 / 15e9, "bytes": 1 / 3e9, "products": 1 / 2e12, "runs": 0.2}

    def cost(self, tokens, **k):
        return memory.pass_cost(self.S, tokens, **{"experts": (288, 8), "room": 70 * GB, **k})

    def took(self, c):
        return sum(c[k] * v for k, v in self.SPEED.items())

    def test_cost(self):
        one, many = self.cost(1), self.cost(24 * 384, texts=24)
        self.assertAlmostEqual(one["weights"] / GB, 9 + 300 * 8 / 288, places=3)
        self.assertEqual(one["bytes"], 0)                                     # its 10 GB have room
        self.assertAlmostEqual(many["weights"] / GB, 309, delta=0.5)
        self.assertAlmostEqual(many["bytes"] / GB, 86, delta=0.5)
        alone = self.cost(24 * 384, texts=24, together=False)
        self.assertAlmostEqual(alone["weights"] / many["weights"], 24, delta=0.1)
        self.assertAlmostEqual(self.cost(24 * 384, texts=24, layers=1.0)["weights"] / many["weights"], 2)
        self.assertEqual(alone["products"], many["products"])

    def test_seconds(self):
        self.assertIsNone(memory.seconds([], self.cost(1)))
        short = [(c, self.took(c) * f) for c, f in ((self.cost(20), 1.05), (self.cost(1), 0.96))]
        for c in (self.cost(1), self.cost(20), self.cost(9000), self.cost(9000, layers=1.0)):
            lo, hi = memory.seconds(short, c)
            self.assertLess(lo, self.took(c) * 1.01)
            self.assertGreater(hi, self.took(c) * 0.99)
        lo, hi = memory.seconds(short, self.cost(1))
        self.assertLess(hi, 1.25 * lo)                                        # what was measured is known well
        wide = memory.seconds(short, self.cost(9000))
        like = self.cost(5000)
        near = memory.seconds(short + [(like, self.took(like))], self.cost(9000))
        self.assertLess(near[1] / near[0], wide[1] / wide[0])                 # and a pass like it narrows the rest
        lo, hi = memory.seconds([(self.cost(1), 1.0), (self.cost(1), 3.0)], self.cost(1))      # times that disagree
        self.assertLessEqual(lo, 2.0)
        self.assertGreaterEqual(hi, 1.0)
        lo, _ = memory.seconds([(self.cost(1), 1.0), (self.cost(20), 1.0), (self.cost(1), 30.0)], self.cost(300))
        self.assertGreater(lo, 0.5)                                           # however busy the computer was: not nothing
        gpu = memory.seconds(short, self.cost(9000), slowest=memory.SLOWEST_GPU)
        self.assertLess(gpu[1], 0.6 * wide[1])
        self.assertTrue(gpu[0] <= self.took(self.cost(9000)) <= gpu[1], gpu)

    def test_memory_of_a_pass(self):
        """24 texts of 384 tokens through GLM's 45 layers with gradients: 27 GB of streams and 10 GB more; a batch for a
        computer is as large as leaves a quarter of the budget for weights."""
        self.assertAlmostEqual(memory.pass_bytes(4096, 4, 9216, 45) / GB, 45 * 9216 * 4096 * 4 * 5 / GB, delta=3.1)
        for b in (4 * GB, 40 * GB):
            n = memory.batch_tokens(4096, 4, b, 45)
            self.assertLess(memory.pass_bytes(4096, 4, n, 45), 0.75 * b + memory.PASS + 1)
            self.assertGreater(memory.pass_bytes(4096, 4, n + 1, 45), 0.75 * b + memory.PASS - 1)


class StoreParts(unittest.TestCase):
    """What the passes ask of the store: `hold`, `lend`, `coming` and `scan`."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = f"{cls.dir.name}/tiny.gguf"
        Q.write_tiny_qwen4(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def open(self, budget):
        s = store.Store(GGUFSet.open(self.path), "cpu", budget=budget, log=lambda *a: None)
        self.addCleanup(s.close)
        return s

    def test_hold(self):
        s = self.open(0)
        W = s.matrix("output.weight")
        x = torch.randn(3, W.shape[1])
        y = W.mm(x)
        s.reset_stats()
        hold = s.hold(["output.weight"])
        for _ in range(4):
            self.assertTrue(torch.equal(W.mm(x), y))
        self.assertEqual(s.stats()["weights_expanded"], W.shape[0] * W.shape[1])
        del hold
        W.mm(x)
        self.assertEqual(s.stats()["weights_expanded"], 2 * W.shape[0] * W.shape[1])
        small = s.hold(["output.weight"], room=10)                            # no room: every time again, and right
        self.assertTrue(torch.equal(W.mm(x), y))
        self.assertEqual(len(small.w), 0)
        W.set(np.zeros(W.shape, np.float32))
        self.assertEqual(float(W.mm(x).abs().max()), 0)                       # an edit counts more than what is held

    def test_lend(self):
        s = self.open(8e6)
        room = s.stats()["room"] + s.stats()["room_expanded"]
        a, b = s.lend(3e6), s.lend(2e6)
        self.assertAlmostEqual(s.stats()["room"] + s.stats()["room_expanded"], room - 5e6)
        self.assertEqual(s.budget, 8e6)
        a.back()
        a.back()
        self.assertAlmostEqual(s.stats()["room"] + s.stats()["room_expanded"], room - 2e6)
        del b
        self.assertAlmostEqual(s.stats()["room"] + s.stats()["room_expanded"], room)

    def test_back_many(self):
        s = self.open(1e9)
        name = next(n for n in s._places if "_exps.weight" in n)
        E = s.experts(name)
        g = torch.randn(3, 5, E.shape[1])
        E.set(np.ones(E.shape[1:], np.float32), e=2)
        for es in ([0, 1, 4], [0, 2, 4]):
            self.assertLess(float((E.back_many(es, g) - torch.stack([g[i] @ E.full(e) for i, e in enumerate(es)])).abs().max()), 1e-5)

    def test_coming_is_read_in_order_as_room_comes_free(self):
        s = self.open(None)
        name = next(n for n in s._places if "_exps.weight" in n)
        E = s.experts(name)
        one = s._keys(name, 0)[0]
        n = (one[3] - one[2]) * s._info(name).row_bytes
        s.budget = 8 * 3 * n                                                  # room for three pieces ahead
        got, read = [], s._files.read
        with patch.object(s._files, "read", lambda path, offset, out, **k: (got.append((offset - s._info(name).offset) // n),
                                                                            read(path, offset, out, **k))[1]):
            s.coming([(name, e) for e in range(8)] + ["no such tensor"][:0])
            time.sleep(0.2)
            self.assertEqual(sorted(got), [0, 1, 2])
            for e in range(8):
                E.mm(e, torch.zeros(1, E.shape[2]))
                time.sleep(0.02)
                self.assertLessEqual(max(got), e + 3)
            self.assertEqual(Counter(got), Counter(range(8)))
            self.assertEqual(s.stats()["prefetched"], 8)
            s.clear()
            got.clear()
            s.coming([(name, e) for e in range(3)])
            time.sleep(0.1)
            s.coming([(name, 7)])                                             # a new list: what is not on it goes
            time.sleep(0.1)
            self.assertEqual(s.stats()["held_ahead"], n)
            s.coming([("no such tensor", 1)])
            self.assertEqual(s.stats()["hint_errors"], 1)

    def test_a_reader_that_cant_be_started_isnt_counted(self):
        """A computer that is out of threads for a moment: once it has some again, reading goes on."""
        s = self.open(1e9)
        s.stall = 1.0
        W, start = s.matrix("output.weight"), threading.Thread.start

        def none_left(t):
            if t.name == "periscope-weights":
                raise RuntimeError("can't start new thread")
            start(t)
        with patch.object(threading.Thread, "start", none_left):
            for _ in range(2 * store.READERS):
                with self.assertRaisesRegex(RuntimeError, "thread"):
                    W.full()
        self.assertEqual(tuple(W.full().shape), tuple(W.shape))

    def test_scan_keeps_a_part_instead_of_nothing(self):
        """Round after round over more experts than fit: plain "least recently used" would never find one again."""
        s = self.open(None)
        name = next(n for n in s._places if "_exps.weight" in n)
        E = s.experts(name)
        k = s._keys(name, 0)[0]
        n, some = (k[3] - k[2]) * s._info(name).row_bytes, range(E.shape[0])
        s.budget = (len(some) // 2 + 0.5) * n * 8 / 7
        for scan, hits in ((False, 0), (True, len(some) // 2)):
            s.clear()
            s.scan = scan
            for _ in range(3):
                s.reset_stats()
                for e in some:
                    E.mm(e, torch.zeros(1, E.shape[2]))
            self.assertEqual(s.stats()["hits"], hits)


if __name__ == "__main__":
    unittest.main()
