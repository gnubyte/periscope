"""graph/ops.py and graph/run.py compute what llama.cpp computes, for every architecture it has a tiny test model of, and
their gradients are right.

    python tests/graph_ops_test.py                 # everything there is something to test with
    DEVICE=mps python tests/graph_ops_test.py      # on Apple's GPU
    python tests/graph_ops_test.py Models2         # one group: Ops, Gradients, Views, Running, Models0 ... Models3, Whole, Packed

Ops, Gradients, Views and Running need nothing else: what ggml's own operations give is in fixtures/graph_ops.npz (made by
tests/cpp/graph_ops.cpp). The others need llama.cpp and are skipped without it:

    PERISCOPE_TINY=FOLDER       the tiny models, as `python native/build.py tests FOLDER` writes them (Models*, Whole, Packed)
    PERISCOPE_GRAPH=FILE        periscope-graph, unless `python native/build.py` has put it in its place (the same)
    LLAMA_QUANTIZE=FILE         llama-quantize; else the one next to $LLAMA_SERVER or in the PATH (Packed)
    MODELS=mamba-dense,...      only these models
"""
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from periscope.big.store import Store  # noqa: E402
from periscope.gguf_io import GGUFSet, import_gguf  # noqa: E402
from periscope.graph import ops  # noqa: E402
from periscope.graph.llama import Llama, LlamaError, program  # noqa: E402
from periscope.graph.run import FileWeights, Program, find_cells, run, view_of, walk_back  # noqa: E402
from periscope.strands import LoRAWeight  # noqa: E402

DEVICE = os.environ.get("DEVICE", "cpu")
CPU = DEVICE == "cpu"
FIXTURE = HERE / "fixtures" / "graph_ops.npz"
ONLY = [n for n in os.environ.get("MODELS", "").split(",") if n]
KINDS = {"f32": np.float32, "f16": np.float16, "i32": np.int32, "i64": np.int64}
torch.set_num_threads(1)


def off(a, b) -> float:
    """Mean squared difference over the variance of b."""
    a, b = (np.asarray(x.detach().float().cpu() if isinstance(x, torch.Tensor) else x, np.float64).reshape(-1) for x in (a, b))
    if a.shape != b.shape:
        return math.inf
    return float(((a - b) ** 2).sum() / max(1e-30, ((b - b.mean()) ** 2).sum()))


def tiny_models() -> dict:
    """{name: path}, or a skip that says what is missing."""
    folder = os.environ.get("PERISCOPE_TINY")
    if not folder:
        raise unittest.SkipTest("PERISCOPE_TINY doesn't say where llama.cpp's tiny models are "
                                "(python native/build.py tests FOLDER writes them)")
    try:
        program()
    except LlamaError as e:
        raise unittest.SkipTest(f"periscope-graph isn't built: {e}") from None
    found = {p.stem: p for p in sorted(Path(folder).glob("*.gguf")) if not ONLY or p.stem in ONLY}
    if not found:
        raise unittest.SkipTest(f"There are no tiny models in {folder}" + (" of these names" if ONLY else ""))
    return found


def weights_of(path):
    """The weights of a file as plain float tensors on DEVICE."""
    have, file = {}, {t.name: t for t in import_gguf().GGUFReader(str(path)).tensors}

    def w(name):
        if name not in have:
            have[name] = torch.from_numpy(np.array(file[name].data)).float().to(DEVICE)
        return have[name]
    return w


def words(n, at, info):
    return [(7 * (at + k) + 3) % info["vocab_size"] for k in range(n)]


# ---------------------------------------------------------------------- one operation at a time
class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURE) as z:
            cls.cases, cls.blob = json.loads(z["graphs"].tobytes()), z["blob"].tobytes()

    def says(self, case):
        """What ggml got."""
        t = case["tensors"][case["logits"]]
        n = math.prod(t["ne"])
        if t["type"] == "bf16":
            return torch.frombuffer(bytearray(self.blob[case["out"]:case["out"] + 2 * n]), dtype=torch.bfloat16).double().numpy()
        return np.frombuffer(self.blob, KINDS[t["type"]], n, case["out"]).astype(np.float64)


class Ops(Cases):
    def test_every_operation(self):
        """The numbers of ggml, in place (as a model writes) and out of place (as it learns)."""
        close, bad, seen = 3e-6 if CPU else 1e-4, [], set()
        for table in (False, True):
            ops.GELU_TABLE = table                 # ggml rounds what gelu gives to 16 bits: the same with, near it without
            self.addCleanup(setattr, ops, "GELU_TABLE", False)
            for c in self.cases:
                soft = any(t["op"] in ("GELU", "GEGLU") for t in c["tensors"])
                if table and not soft:
                    continue
                seen |= {t["op"] for t in c["tensors"]}
                want = self.says(c)
                for grad in (False, True):
                    p = Program(c)
                    y = run(p, None, self.blob, {}, DEVICE, grad=grad)[p.logits].detach().cpu().double().numpy().reshape(-1)
                    if c["case"] == "top_k":       # in no order
                        y, want = np.sort(y.reshape(4, 5)).reshape(-1), np.sort(want.reshape(4, 5)).reshape(-1)
                    f = np.isfinite(want)
                    if (np.isfinite(y) != f).any() or (y[~f] != want[~f]).any():
                        bad.append(f"{c['case']}: other infinities")
                        continue
                    e = np.abs(y[f] - want[f]).max(initial=0) / max(1e-9, np.abs(want[f]).max(initial=0))
                    if e > (2e-4 if soft and not table else close):
                        bad.append(f"{c['case']}{' (grad)' if grad else ''}: {e:.1e}")
        self.assertEqual(bad, [])
        self.assertGreater(len(self.cases), 250)
        # these two are llama.cpp's own and are tested with its models
        self.assertEqual(set(ops.OPS) - seen, {"CUSTOM"})

    def test_what_isnt_known(self):
        g = {"tensors": [{"i": 0, "op": "NONE", "name": "x", "type": "f32", "ne": [4, 1, 1, 1], "nb": [4, 16, 16, 16], "src": [],
                          "use": "input", "at": 0, "size": 16},
                         {"i": 1, "op": "OPT_STEP_SGD", "name": "y", "type": "f32", "ne": [4, 1, 1, 1], "nb": [4, 16, 16, 16],
                          "src": [0]}]}
        with self.assertRaisesRegex(ops.Unsupported, "OPT_STEP_SGD"):
            Program(g).check()

    def test_slots_in_a_row(self):
        """The quick way to write a cache says no to anything but neighbours."""
        n = np.arange
        for a, rows, want in ((n(3, 9), 20, (3, 6, 20, 1)), ([3, 23, 43], 60, (3, 1, 20, 3)),
                              (n(5, 7)[:, None] + 20 * n(3), 60, (5, 2, 20, 3)), ([3, 2, 1], 20, None), ([19, 20], 20, None),
                              ([3, 5], 20, None), ([0, 10, 10, 20], 40, None), ([], 20, None), ([1, 2, 4], 20, None)):
            self.assertEqual(ops.in_a_row(np.array(a, np.int64), rows), want)


class Gradients(Cases):
    def slope(self, case, seed=0):
        """For each input of numbers: (how far off the gradient is, compared with small steps one way and the other)."""
        G, case, X = np.random.default_rng(seed), copy.deepcopy(case), {}
        for t in case["tensors"]:
            if t.get("use") == "input" and t["type"] == "f32":
                t["use"], t["name"] = "weight", f"w{t['i']}"
                a = np.frombuffer(self.blob, np.float32, math.prod(t["ne"]), t["at"]).reshape(t["ne"][::-1])
                X[t["name"]] = torch.from_numpy(a + np.float32(1 / 128)).to(DEVICE)              # (off every kink)
        p = Program(case)

        def f(x):
            return run(p, x.__getitem__, self.blob, {}, DEVICE, grad=True)[p.logits]
        x = {k: v.clone().requires_grad_() for k, v in X.items()}
        y = f(x)
        if not y.is_floating_point():
            return {}
        w = torch.from_numpy(G.standard_normal(y.shape))
        w[~torch.isfinite(y.cpu())] = 0
        on = w.float().to(DEVICE)

        def total(y):
            return float((torch.where(w == 0, 0, y.detach().cpu().double()) * w).sum())
        found = dict.fromkeys(x)
        if y.requires_grad:
            found = dict(zip(x, torch.autograd.grad((torch.where(on == 0, 0, y) * on).sum(), list(x.values()), allow_unused=True)))
        out = {}
        for k in X:
            d = torch.from_numpy(G.choice([-1., 1.], X[k].shape).astype(np.float32)).to(DEVICE) * (X[k].abs() < 1e20)
            a, b = ((total(f({**X, k: X[k] + h * d})) - total(f({**X, k: X[k] - h * d}))) / (2 * h) for h in (1 / 256, 1 / 512))
            numeric, g = (4 * b - a) / 3, found[k]
            exact = 0. if g is None else float((g * d).sum())
            out[k] = abs(numeric - exact) / max(abs(numeric), 0 if g is None else float(g.norm()), 1e-3)
        return out

    def test_every_operation(self):
        # rounding to 16 bits has a gradient (that of not rounding); the rope's table is no weight that learns
        leave, bad, n = {("cast bf16", "w0"), ("rope factors", "w2")}, [], 0
        for c in self.cases:
            for k, e in self.slope(c).items():
                n += 1
                if e > (3e-3 if CPU else 2e-2) and (c["case"], k) not in leave:
                    bad.append(f"{c['case']} {k}: {e:.1e}")
        self.assertEqual(bad, [])
        self.assertGreater(n, 350)


# ---------------------------------------------------------------------- views
class Views(unittest.TestCase):
    def test_any_view(self):
        """Chains of reshape, permute and view give what reading the root's memory with their strides gives."""
        G, hows = np.random.default_rng(3), {}
        for _ in range(1500):
            root = [int(n) for n in G.integers(1, 5, 4)]
            a = np.arange(math.prod(root)).reshape(root)
            v = a
            for _ in range(int(G.integers(1, 5))):
                kind = G.integers(4)
                if kind == 0:
                    v = v.transpose(*G.permutation(4))
                elif kind == 1:                                                     # a part of it, perhaps with steps
                    d = int(G.integers(4))
                    lo = int(G.integers(v.shape[d]))
                    v = v[(slice(None),) * d + (slice(lo, int(G.integers(lo + 1, v.shape[d] + 1)), int(G.integers(1, 3))),)]
                elif v.flags.c_contiguous and v.size:                               # other axes for the same numbers
                    n, shape = v.size, []
                    for _ in range(3):
                        shape.append(int(G.choice([k for k in range(1, n + 1) if n % k == 0])))
                        n //= shape[-1]
                    v = v.reshape(G.permutation([*shape, n]).tolist())              # (no copy: they follow each other)
            off_ = (v.__array_interface__["data"][0] - a.__array_interface__["data"][0]) // a.itemsize
            f, how = view_of(tuple(root), v.shape, [s // a.itemsize for s in v.strides], off_)
            t = torch.from_numpy(a).to(DEVICE)
            y = t if f is None else f(t)
            self.assertEqual(tuple(y.shape), v.shape)
            self.assertTrue(np.array_equal(y.cpu().numpy(), v), (root, v.shape, v.strides, off_, how))
            hows[how] = hows.get(how, 0) + 1
            # and once more from a tensor that doesn't begin where its memory does
            t = torch.cat((torch.full_like(t[:1], -1), t))[1:]
            self.assertTrue(np.array_equal((t if f is None else f(t)).cpu().numpy(), v))
        self.assertEqual(set(hows), {"same", "reshape", "slices", "strides"})
        self.assertLess(hows["strides"], 60)       # (slow on Apple GPUs: only where nothing else will do)


# ---------------------------------------------------------------------- the parts of running that need no llama.cpp
class Many:
    """Experts that say how many of them are expanded at once."""

    def __init__(self, w):
        self.w, self.shape, self.out, self.most, self.calls = w, tuple(w.shape), weakref.WeakSet(), 0, 0

    def _expand(self, es):
        class Held(torch.Tensor):
            pass
        x = self.w[es].clone().as_subclass(Held)
        self.out.add(x)
        self.calls += 1
        self.most = max(self.most, sum(len(t) for t in self.out))
        return x

    def mm_many(self, es, xs):
        return torch.bmm(xs, self._expand(es).as_subclass(torch.Tensor).transpose(1, 2))

    def back_many(self, es, gs):
        return torch.bmm(gs, self._expand(es).as_subclass(torch.Tensor))


class Learning:
    """Experts with a change that learns on top."""

    def __init__(self, base, change):
        self.base, self.change, self.shape = base, change, base.shape

    def mm_many(self, es, xs):
        return self.base.mm_many(es, xs) + torch.bmm(xs, self.change[list(es)].transpose(1, 2))


def tensor(i, op, name, ne, src=(), kind="f32", **more):
    z, nb = ops.SIZES[kind], []
    for n in ne:
        nb.append(z)
        z *= n
    return {"i": i, "op": op, "name": name, "type": kind, "ne": list(ne), "nb": nb, "src": list(src), **more}


class Running(unittest.TestCase):
    E, K, T, IN, OUT = 300, 6, 50, 12, 10

    def experts(self, own):
        """MUL_MAT_ID over 300 experts, each token's picks at random. own: each pick has an input of its own."""
        G = np.random.default_rng(5)
        ids = np.stack([G.choice(self.E, self.K, replace=False) for _ in range(self.T)]).astype(np.int32)
        x = G.standard_normal((self.T, self.K if own else 1, self.IN)).astype(np.float32)
        blob = ids.tobytes() + x.tobytes()
        g = {"logits": 3, "tensors": [
            tensor(0, "NONE", "blk.0.ffn_up_exps.weight", (self.IN, self.OUT, self.E, 1), use="weight"),
            tensor(1, "NONE", "x", (self.IN, x.shape[1], self.T, 1), use="input", at=ids.nbytes, size=x.nbytes),
            tensor(2, "NONE", "ids", (self.K, self.T, 1, 1), kind="i32", use="input", at=0, size=ids.nbytes),
            tensor(3, "MUL_MAT_ID", "y", (self.OUT, self.K, self.T, 1), (0, 1, 2))]}
        w = torch.from_numpy(G.standard_normal((self.E, self.OUT, self.IN)).astype(np.float32)).to(DEVICE)
        want = np.einsum("tkoi,tki->tko", w.cpu().numpy()[ids], np.broadcast_to(x, (self.T, self.K, self.IN)))
        return g, blob, w, ids, x, want

    def test_hundreds_of_experts(self):
        """Products by expert are right, no more than a group is expanded at once, and nothing of them stays for the way
        back."""
        for own in (False, True):
            g, blob, w, ids, x, want = self.experts(own)
            p, m = Program(g), Many(w)
            y = run(p, lambda n: m, blob, {}, DEVICE)[3]
            self.assertLess(off(y, want), 1e-12)
            self.assertLessEqual(m.most, ops.GROUP)
            self.assertEqual(len(m.out), 0)
            # with gradients: the input comes in through `live`
            g = copy.deepcopy(g)
            g["tensors"][1].update(op="SCALE", src=[4], use=None, p=[int(np.float32(1).view(np.int32))])
            g["tensors"].append(tensor(4, "NONE", "x", g["tensors"][1]["ne"], use="input", at=ids.nbytes, size=x.nbytes))
            p, m = Program(g), Many(w)
            at = p.at[3]
            live = run(p, lambda n: m, blob, {}, DEVICE, 0, at).cut()
            y = run(p, lambda n: m, blob, {}, DEVICE, at, live=live, grad=True)[3]
            self.assertEqual(len(m.out), 0)        # waiting to go back, no expert is held
            u = torch.randn(y.shape, generator=torch.Generator().manual_seed(0)).to(DEVICE)
            (y * u).sum().backward()
            back = np.einsum("tkoi,tko->tki", w.cpu().numpy()[ids], u[0].cpu().numpy())
            self.assertLess(off(live[1].grad, back if own else back.sum(1)), 1e-11)
            self.assertLessEqual(m.most, ops.GROUP)
            # a change that learns: its gradient is that of the weights themselves
            c = torch.zeros_like(w).requires_grad_()
            (run(p, lambda n: Learning(Many(w), c), blob, {}, DEVICE, grad=True)[3] * u).sum().backward()
            d = w.clone().requires_grad_()
            (run(p, lambda n: d, blob, {}, DEVICE, grad=True)[3] * u).sum().backward()
            self.assertLess(off(c.grad, d.grad), 1e-12)
            full = np.zeros(w.shape, np.float32)
            np.add.at(full, ids, np.einsum("tko,tki->tkoi", u[0].cpu().numpy(), np.broadcast_to(x, (self.T, self.K, self.IN))))
            self.assertLess(off(c.grad, full), 1e-11)

    def test_a_pick_of_nobody(self):
        """An expert below zero gives zeros."""
        g, blob, w, ids, _, want = self.experts(False)
        ids = ids.copy()
        ids[3], ids[7, 2] = -1, -1
        want[ids < 0] = 0
        y = run(Program(g), lambda n: Many(w), ids.tobytes() + blob[ids.nbytes:], {}, DEVICE)[3]
        self.assertLess(off(y, want), 1e-12)

    def test_no_numbers_of_64_bits(self):
        """Apple's GPUs have no float64: nothing may ask for it."""
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_leaves
        seen = set()

        class Watch(TorchDispatchMode):
            def __torch_dispatch__(self, f, types, args=(), kw=None):
                r = f(*args, **(kw or {}))
                seen.update(str(f) for t in tree_leaves((args, r)) if isinstance(t, torch.Tensor) and
                            (t.dtype == torch.float64 or t.is_complex()))
                return r
        with np.load(FIXTURE) as z:
            cases, blob = json.loads(z["graphs"].tobytes()), z["blob"].tobytes()
        with Watch():
            for c in cases:
                run(Program(c), None, blob, {}, DEVICE, grad=True)
        self.assertEqual(seen, set())


# ---------------------------------------------------------------------- llama.cpp's tiny models
class _Models:
    """A quarter of all architectures: a text, words after it, a longer piece; caches grow, and shrink again."""
    part = 0
    # words read at a time; below zero: back to that many
    STEPS = (20, 1, 1, 30, -25, 5, 45, 40, 20, 1)

    @classmethod
    def setUpClass(cls):
        cls.files = dict(list(tiny_models().items())[cls.part::4])

    def one(self, name, path):
        """(how far the logits are from llama.cpp's, whether it looks GELU up in its table for them)"""
        w, state, at, programs, out, table = weights_of(path), {}, 0, {}, [], False
        with Llama(path, n_ctx=300) as m, Llama(path, n_ctx=300, mode="real") as real:
            last = min(m.info["n_ctx_train"] or 300, 300)
            for n in self.STEPS:
                if n < 0:
                    if m.rewind(-n):
                        real.rewind(-n)
                        at = -n
                    continue
                n = min(n, last - at)
                if n <= 0:
                    continue
                ids = words(n, at, m.info)
                s, r = m.step(ids, "all"), real.step(ids, "all")
                at += n
                p = programs.get(id(s.graph))
                if p is None:
                    p = programs[id(s.graph)] = Program(s.graph)
                y = run(p, w, s.blob, state, DEVICE)[p.logits]
                out.append(off(y, np.frombuffer(r.blob, np.float32)))
                if not CPU and len(out) == 1:      # what the graphics chip computes, without anything of llama.cpp's in between
                    z = run(p, lambda n: w(n).cpu(), s.blob, {}, "cpu")[p.logits]
                    self.assertLess(off(y, z), 1e-8, name)
                table = table or any(p.tensors[i]["op"] in ("GELU", "GEGLU") for i in p.order)
                if len(out) == 1:                  # the same in pieces that can be differentiated, and with full caches
                    live, kept = None, {}
                    for piece in p.segments:
                        live = run(p, w, s.blob, kept, DEVICE, piece.start, piece.stop, live, grad=True)
                    q = Program(s.graph, trim=False)
                    self.assertEqual(kept, {})
                    self.assertLess(off(live[p.logits], y), 1e-10 if CPU else 1e-7, name)
                    self.assertLess(off(run(q, w, s.blob, {}, DEVICE)[p.logits], y), 1e-10 if CPU else 1e-7, name)
                    layers = {int(x.split(".")[1]) for x in p.weights if x.startswith("blk.")}
                    self.assertEqual({x.layer for x in p.layers}, layers, name)
        return max(out), table

    def test_logits(self):
        bad = {}
        for name, path in self.files.items():
            with self.subTest(name):
                e, table = self.one(name, path)
                # llama.cpp's CPU code rounds what goes into GELU to 16 bits and looks the result up. Which way a number falls
                # depends on its last bit, so another processor gives other numbers: up to 1.3e-6 (gemma4), where the
                # graphics chip and the CPU agree to 4e-12.
                if e > (1e-5 if table else 1e-8):
                    bad[name] = f"{e:.1e}"
        self.assertEqual(bad, {})


for _k in range(4):
    globals()[f"Models{_k}"] = type(f"Models{_k}", (_Models, unittest.TestCase), {"part": _k})


class Whole(unittest.TestCase):
    """Gradients of whole models: one of each kind of layer."""
    KINDS = {"dense": "llama-dense", "experts": "qwen3moe-moe", "state space": "mamba2-dense", "delta rule": "qwen35moe-moe",
             "several streams": "deepseek4-moe", "shared caches": "gemma4-dense", "sparse attention": "glm5-next-moe"}

    @classmethod
    def setUpClass(cls):
        cls.files = tiny_models()
        cls.have = {}

    def model(self, name):
        if name not in self.files:
            self.skipTest(f"There is no tiny {name}")
        if name not in self.have:
            with Llama(self.files[name], n_ctx=300) as m:
                s = m.step(words(40, 0, m.info), "all")
            self.have[name] = Program(s.graph), s.blob, weights_of(self.files[name])
        return self.have[name]

    @staticmethod
    def loss(p, u):
        return lambda out: (out[p.logits] * u).sum() / u.numel() ** 0.5

    def test_against_small_steps(self):
        """All weights at once along their gradient; and going back piece by piece gives the same gradients."""
        for kind, name in self.KINDS.items():
            with self.subTest(kind):
                p, blob, w = self.model(name)
                W = {n: w(n) for n in p.weights}
                y = run(p, W.__getitem__, blob, {}, DEVICE)[p.logits]
                u = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
                loss = self.loss(p, u)
                A, B = ({n: x.clone().requires_grad_() for n, x in W.items()} for _ in range(2))
                one = loss(run(p, A.__getitem__, blob, {}, DEVICE, grad=True))
                one.backward()
                state = {}
                two, _ = walk_back(p, B.__getitem__, blob, state, DEVICE, loss)
                self.assertEqual(state, {})
                self.assertAlmostEqual(float(one.detach()), float(two), places=5)
                self.assertEqual([n for n in A if A[n].grad is None], [n for n in B if B[n].grad is None])
                G = {n: x.grad for n, x in A.items() if x.grad is not None}
                self.assertGreater(len(G), len(A) / 2)
                for n in G:
                    if float(G[n].norm()) > 1e-4:
                        self.assertLess(float((G[n] - B[n].grad).norm() / G[n].norm()), 1e-5 if CPU else 1e-2, n)
                d = {n: g / (g.norm() + 1e-30) for n, g in G.items()}
                exact, best = sum(float((G[n] * d[n]).sum()) for n in G), 1.
                for h in (0.03, 0.01, 0.003):
                    a, b = ((float(loss(run(p, lambda n: W[n] + k * d[n] if n in d else W[n], blob, {}, DEVICE))) -
                             float(loss(run(p, lambda n: W[n] - k * d[n] if n in d else W[n], blob, {}, DEVICE)))) / (2 * k)
                            for k in (h, h / 2))
                    best = min(best, abs((4 * b - a) / 3 - exact) / exact)
                self.assertLess(best, 5e-3 if CPU else 3e-2)

    def test_hooks(self):
        """A hook sees a value, can put another in its place, and gradients go through what it put there."""
        for kind, name in self.KINDS.items():
            with self.subTest(kind):
                p, blob, w = self.model(name)
                seg = p.layers[0]
                at = next(i for i in reversed(seg.live_out) if p.tensors[i]["type"] == "f32" and not p.is_state(i) and
                          p.tensors[i]["ne"][1] > 1)
                seen = {}
                y = run(p, w, blob, {}, DEVICE, hook=lambda i, x: seen.__setitem__(i, x.clone()), nodes=[at])[p.logits]
                self.assertEqual(list(seen), [at])
                push = torch.zeros_like(seen[at]).requires_grad_()
                u = torch.randn(y.shape, generator=torch.Generator().manual_seed(2)).to(DEVICE)
                z = run(p, w, blob, {}, DEVICE, hook={at: lambda i, x: x + push}, grad=True)[p.logits]
                self.assertLess(off(z, y), 1e-10 if CPU else 1e-7)
                (z * u).sum().backward()
                g, h = push.grad, 0.01 * float(seen[at].std())
                self.assertGreater(float(g.norm()), 0)
                d = g / g.norm()
                f = [float((run(p, w, blob, {}, DEVICE, hook={at: lambda i, x: x + k * d})[p.logits].cpu().double() *
                            u.cpu().double()).sum()) for k in (h, -h)]
                self.assertLess(abs((f[0] - f[1]) / (2 * h) - float(g.norm())) / float(g.norm()), 0.02)
                # through the pieces the hook is called on both ways; what arrives at the value on the way back is the same
                came, back = [], []

                def watch(i, x):
                    came.append(x.requires_grad)
                    if x.requires_grad:
                        x.register_hook(back.append)
                learn = {n: w(n).clone().requires_grad_() for n in seg.weights}
                walk_back(p, lambda n: learn.get(n, w(n)), blob, {}, DEVICE, lambda out: (out[p.logits] * u).sum(), hook=watch,
                          nodes=[at])
                self.assertEqual((came, len(back)), ([False, True], 1))
                self.assertLess(off(back[0], g), 1e-8 if CPU else 1e-5)

    def test_weights_from_the_file(self):
        """Matrices and experts of a Store, with a LoRA on top, learn as plain tensors do."""
        for name in ("llama-dense", "qwen3moe-moe", "qwen35moe-moe"):
            with self.subTest(name):
                p, blob, w = self.model(name)
                store = Store(GGUFSet.open(str(self.files[name])), DEVICE)
                self.addCleanup(store.close)
                on = [n for n in p.weights if n.endswith(("attn_output.weight", "attn_q.weight", "ffn_down.weight"))]
                self.assertGreaterEqual(len(on), 2)
                over, G = {}, torch.Generator().manual_seed(0)
                for n in on:
                    out, inp = store.shape(n)
                    over[n] = LoRAWeight(store.matrix(n), 3, 6.0, DEVICE, B=0.02 * torch.randn(out, 3, generator=G))
                    over[n].trainable()
                W = FileWeights(store, over)
                y = run(p, FileWeights(store), blob, {}, DEVICE)[p.logits]
                self.assertLess(off(y, run(p, w, blob, {}, DEVICE)[p.logits]), 1e-11 if CPU else 1e-7)
                u = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
                walk_back(p, W, blob, {}, DEVICE, self.loss(p, u))
                plain = {n: (w(n).float() + over[n].scale * over[n].B.detach() @ over[n].A.detach()).requires_grad_() for n in on}
                self.loss(p, u)(run(p, lambda n: plain.get(n, w(n)), blob, {}, DEVICE, grad=True)).backward()
                for n in on:
                    g, x = plain[n].grad * over[n].scale, over[n]
                    self.assertLess(off(x.B.grad, g @ x.A.detach().T), 1e-7 if CPU else 1e-4, n)
                    self.assertLess(off(x.A.grad, x.B.detach().T @ g), 1e-7 if CPU else 1e-4, n)

    def test_reading_ahead(self):
        """What will be multiplied with is on its way before it is asked for, and nothing is read that isn't needed."""
        class Alone(FileWeights):
            coming = hold = None
        for name in ("llama-dense", "qwen3moe-moe", "deepseek4-moe", "glm5-next-moe"):
            for n in (1, 40):
                with self.subTest(f"{name}, {n} words"), Llama(self.files[name], n_ctx=300) as m:
                    s, got = m.step(words(n, 0, m.info), "all"), []
                    p = Program(s.graph)
                    for kind in (Alone, FileWeights):
                        store = Store(GGUFSet.open(str(self.files[name])), DEVICE)
                        self.addCleanup(store.close)
                        got.append((run(p, kind(store), s.blob, {}, DEVICE)[p.logits], store.stats()))
                    (y, alone), (z, ahead) = got
                    self.assertLess(off(y, z), 1e-12 if CPU else 1e-7)
                    self.assertEqual((alone["prefetched"], ahead["hint_errors"]), (0, 0))
                    products = {x[1] for piece in p._products() for x in piece}
                    self.assertGreaterEqual(ahead["prefetched"], len(products))
                    self.assertEqual(ahead["bytes_read"], alone["bytes_read"])

    def test_caches_are_as_long_as_the_text(self):
        p, blob, w = self.model("llama-dense")
        self.assertTrue(find_cells(p))
        state = {}
        run(p, w, blob, state, DEVICE)
        self.assertEqual(len(state), 2 * len(p.layers))
        for k, x in state.items():                 # 40 words, not all there is room for
            width, room = json.loads(k[k.index("["):])
            self.assertGreaterEqual(room, 256)
            self.assertEqual(x.numel(), 64 * width)
        # a program with full caches can go on from them
        q, more = Program(p.graph, trim=False), dict(state)
        self.assertEqual(off(run(q, w, blob, more, DEVICE)[p.logits], run(p, w, blob, state, DEVICE)[p.logits]), 0)
        self.assertEqual({x.numel() for x in more.values()}, {width * room})


class Packed(unittest.TestCase):
    """Quantized files, read by Periscope's own store."""
    MODELS = ("llama-dense", "qwen3moe-moe", "qwen35moe-moe", "gemma3-dense")
    TYPES = ("Q4_K_M", "Q8_0", "Q2_K", "IQ4_XS", "IQ3_S")

    def test_logits(self):
        """What llama.cpp gives for the same weights. On a CPU it also rounds what goes into each product to 8 bits, so
        its logits of the packed file are a little off; those of the unpacked copy it writes itself are the same."""
        files = tiny_models()
        tool = os.environ.get("LLAMA_QUANTIZE") or shutil.which("llama-quantize") or \
            (os.environ.get("LLAMA_SERVER") and str(Path(os.environ["LLAMA_SERVER"]).parent / "llama-quantize"))
        if not tool or not Path(tool).exists():
            self.skipTest("There is no llama-quantize (LLAMA_QUANTIZE, or next to LLAMA_SERVER)")
        env = {**os.environ, "LD_LIBRARY_PATH": str(Path(tool).parent) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}

        def make(*args):
            r = subprocess.run([tool, *map(str, args), "1"], env=env, capture_output=True, text=True, errors="replace")
            self.assertEqual(r.returncode, 0, r.stderr[-500:])

        def real(path):
            with Llama(path, n_ctx=300, mode="real") as m:
                return np.concatenate([np.frombuffer(m.step(ids, "all").blob, np.float32) for ids in steps(m.info)])

        def steps(info):
            return words(40, 0, info), words(1, 40, info)
        with tempfile.TemporaryDirectory() as tmp:
            for name in [n for n in self.MODELS if n in files]:
                for kind in self.TYPES:
                    with self.subTest(f"{name} {kind}"):
                        small, plain = Path(tmp) / "small.gguf", Path(tmp) / "plain.gguf"
                        make(files[name], small, kind)
                        make("--allow-requantize", small, plain, "F32")
                        store, state, y = Store(GGUFSet.open(str(small)), DEVICE), {}, []
                        with Llama(small, n_ctx=300) as m:
                            for ids in steps(m.info):
                                s = m.step(ids, "all")
                                p = Program(s.graph)
                                y.append(run(p, FileWeights(store), s.blob, state, DEVICE)[p.logits].reshape(-1).float().cpu())
                        store.close()
                        y = torch.cat(y)
                        self.assertLess(off(y, real(plain)), 1e-6)
                        self.assertLess(off(y, real(small)), 1e-3)


def pack(prefix):
    """The output of tests/cpp/graph_ops.cpp -> the fixture."""
    cases = json.loads(Path(prefix + ".json").read_text())
    np.savez_compressed(FIXTURE, graphs=np.frombuffer(json.dumps(cases, separators=(",", ":")).encode(), np.uint8),
                        blob=np.frombuffer(Path(prefix + ".bin").read_bytes(), np.uint8))


if __name__ == "__main__":
    if sys.argv[1:2] == ["pack"]:
        pack(sys.argv[2])
    else:
        unittest.main()
