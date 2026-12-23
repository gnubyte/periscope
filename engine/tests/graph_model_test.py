"""graph/model.py: any model, open to read with, to look into, to change and to teach. The whole way, from the file through
periscope-graph to logits, parts and gradients.

    python native/build.py && python tests/graph_model_test.py      (from engine/; or PERISCOPE_GRAPH=the program)
    PERISCOPE_TINY=FOLDER ...    also llama.cpp's tiny models: `python native/build.py tests FOLDER` writes them (1.4 GB)
    LLAMA_QUANTIZE=FILE ...      llama-quantize; else the one next to $LLAMA_SERVER or in the PATH (Packed)
    MODELS=mamba-dense,...       only these tiny models
    DEVICE=mps ...               on Apple's GPU

The hand-written models of Periscope are the measure where there is one (qwen35, gemma3, granitemoe, glm5-next, qwen4exp),
llama.cpp itself for all the others.
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import big_glm_test as glm  # noqa: E402
import big_qwen4_test as qwen4  # noqa: E402
import graph_native_test as native  # noqa: E402
import old_families_test as old  # noqa: E402
from periscope import qwen35, strands, transformer  # noqa: E402
from periscope.big.glm5next import Glm5Next  # noqa: E402
from periscope.big.qwen4exp import Qwen4Exp  # noqa: E402
from periscope.gguf_io import GGUFFile, import_gguf  # noqa: E402
from periscope.graph import model as models  # noqa: E402
from periscope.graph import ops  # noqa: E402
from periscope.graph.anatomy import looks, shares  # noqa: E402
from periscope.graph.llama import Llama, LlamaError, program  # noqa: E402
from periscope.graph.model import Model  # noqa: E402

DEVICE = os.environ.get("DEVICE", "cpu")
CPU = DEVICE == "cpu"
TINY = os.environ.get("PERISCOPE_TINY")
ONLY = [n for n in os.environ.get("MODELS", "").split(",") if n]
FILES = {p.stem: p for p in sorted(Path(TINY).glob("*.gguf")) if not ONLY or p.stem in ONLY} if TINY else {}
torch.set_num_threads(1)
try:
    program()
    why = ""
except LlamaError as e:
    why = str(e)
needs_program = unittest.skipIf(why, f"periscope-graph isn't built: {why}")
needs_tiny = unittest.skipUnless(FILES, "PERISCOPE_TINY doesn't say where llama.cpp's tiny models are "
                                        "(python native/build.py tests FOLDER writes them)")


def off(a, b) -> float:
    """Mean squared difference over the variance of b."""
    a, b = (np.asarray(x.detach().float().cpu() if isinstance(x, torch.Tensor) else x, np.float64).reshape(-1) for x in (a, b))
    if a.shape != b.shape:
        return math.inf
    return float(((a - b) ** 2).sum() / max(1e-30, ((b - b.mean()) ** 2).sum()))


def words(n, at=0, vocab=128):
    return [(7 * (at + k) + 3) % vocab for k in range(n)]


@needs_program
class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.addClassCleanup(cls._tmp.cleanup)
        old_table, ops.GELU_TABLE = ops.GELU_TABLE, True       # llama.cpp's CPU, which is the measure here, has one
        cls.addClassCleanup(setattr, ops, "GELU_TABLE", old_table)

    def setUp(self):
        grad = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, grad)

    def open(self, path, **kw):
        m = Model(path, DEVICE, **{"n_ctx": 256, "budget": 1e9, **kw})
        self.addCleanup(m.close)
        return m

    def near(self, a, b, most, what=""):
        a, b = a.detach().float().cpu(), b.detach().float().cpu()
        self.assertEqual(a.shape, b.shape, what)
        self.assertLess(float((a - b).abs().max()), most if CPU else most * 100, what)

    def same(self, a, b):
        self.assertLess(off(a, b), 1e-6 if CPU else 1e-4)


# ---------------------------------------------------------------------- next to the models written by hand
class ByHand(Case):
    """The same logits, heads, experts, neurons and gradients as the models that are written out in Periscope."""
    KINDS = ("qwen35", "gemma3", "granitemoe", "glm5-next", "qwen4exp")

    def pair(self, kind):
        """(the hand-written one on the CPU, Model, words)"""
        path, quiet = str(self.dir / f"{kind}.gguf"), lambda *_: None
        fresh = not Path(path).exists()
        ops.GELU_TABLE = False                     # (they compute it exactly)
        self.addCleanup(setattr, ops, "GELU_TABLE", True)
        if kind == "glm5-next":
            fresh and glm.write_tiny_glm(path)
            hand, ids = Glm5Next(GGUFFile.open(path), device="cpu", log=quiet), glm.prompt()
        elif kind == "qwen4exp":
            fresh and qwen4.write_tiny_qwen4(path)
            hand, ids = Qwen4Exp(GGUFFile.open(path), "cpu", log=quiet), qwen4.prompt()
        else:
            fresh and old.write(path, kind)
            with mock.patch.object(qwen35, "QW", old.Exact), mock.patch.object(transformer, "QW", old.Exact), \
                    mock.patch.object(transformer, "QW3", old.Exact):
                hand = (qwen35.Qwen35 if kind == "qwen35" else transformer.Transformer)(GGUFFile.open(path), "cpu", log=quiet)
            ids = old.prompt()
        return hand, self.open(path, n_ctx=512), ids

    def test_logits_and_parts(self):
        for kind in self.KINDS:
            with self.subTest(kind):
                hand, m, ids = self.pair(kind)
                want, got = {}, {}
                names = ("attn", "mixer", "ffn")
                y = hand.forward(ids, hand.new_state(), logits_for="all", hooks={
                    k: (lambda l, a, k=k: want.__setitem__((k, l), a.clone())) for k in names})[0]

                def look(parts):
                    out = {}
                    for l in parts.layers:
                        e, n = l["experts"], l["neurons"]
                        for key, node in (("attn", l["pattern"]), ("mixer", (l["heads"] or l["channels"] or {}).get("node")),
                                          ("ffn", None if e or not n else n["shown"]), *((k, e[k]) for k in ("ids", "weights", "kept") if e)):
                            if node is not None:
                                out[node] = lambda i, x, key=(key, l["block"]): got.__setitem__(key, x.clone())
                    return out
                r = m.text().read(ids, "all", look)
                self.near(r.logits, y, 1e-4)
                t = m.text()
                self.near(torch.cat([t.read(ids[i:i + 7], "all").logits for i in range(0, len(ids), 7)]), y, 1e-4)
                self.assertEqual((m.L, m.D, len(r.parts.layers)), (hand.L, hand.D, hand.L))
                seen = set()
                for l in r.parts.layers:
                    b, e = l["block"], l["experts"]
                    if ("attn", b) in want:
                        self.near(looks(got["attn", b], len(ids)), want["attn", b], 1e-5, "attention")
                        seen.add("attn")
                    if ("mixer", b) in want and ("mixer", b) in got:
                        self.near(got["mixer", b].reshape(len(ids), -1), want["mixer", b].reshape(len(ids), -1), 3e-4, "mixer")
                        seen.add("mixer")
                    if e:
                        pool = shares(e, got["ids", b], got["weights", b], got.get(("kept", b)))
                        self.near(pool, want["ffn", b][:, :e["n"]], 1e-5, "experts")
                    elif ("ffn", b) in want and ("ffn", b) in got:
                        self.near(got["ffn", b].reshape(len(ids), -1), want["ffn", b], 3e-4, "neurons")
                    seen.add("ffn")
                self.assertEqual(seen, set(names))

    def test_gradients_of_an_adapter(self):
        """strands.attach works on a Model as on the hand-written ones, and what it learns is the same."""
        for kind in self.KINDS:
            with self.subTest(kind):
                hand, m, ids = self.pair(kind)
                names = strands.candidate_targets(hand, "mixer")
                self.assertLessEqual(set(names), set(strands.candidate_targets(m, "mixer")))
                self.assertEqual(set(strands.attachable(m)), set(strands.attachable(hand)))
                g, start = torch.Generator().manual_seed(0), {}
                for n in names:
                    o, i = m.W[n].shape
                    start[n] = ((torch.randn(2, i, generator=g) / i ** .5).numpy(), (0.1 * torch.randn(o, 2, generator=g)).numpy())
                a, b = (strands.attach(x, names, 2, 4.0, start) for x in (hand, m))
                for x in (*a.values(), *b.values()):
                    x.trainable()
                batch = [ids, ids[5:30], ids[::-1][:40]]

                def loss(n, logits):
                    return F.cross_entropy(logits[:-1].float(), torch.tensor(batch[n][1:], device=logits.device))
                values, reads = m.gradients(batch, loss)
                with torch.enable_grad():
                    forward = type(hand).forward.__wrapped__
                    total = sum(loss(n, forward(hand, x, hand.new_state(), None, None, "all")[0]) for n, x in enumerate(batch))
                    total.backward()
                self.assertAlmostEqual(float(sum(values)), float(total.detach()), delta=1e-4 if CPU else 1e-2)
                self.assertEqual([tuple(r.logits.shape) for r in reads], [(len(x), m.vocab) for x in batch])
                for n in names:
                    for x, y in zip(a[n].trainable(), b[n].trainable()):
                        self.assertGreater(float(x.grad.norm()), 0)
                        self.assertLess(float((x.grad - y.grad.cpu()).norm() / x.grad.norm()), 1e-3 if CPU else 3e-2, n)
                # back to a layer in the middle gives that layer's the same; and nothing is left when it is taken off
                last = max(int(n.split(".")[1]) for n in names)
                on = [n for n in names if n.startswith(f"blk.{last}.")]
                whole = {n: [p.grad.clone() for p in b[n].trainable()] for n in on}
                strands.detach(m)
                self.assertEqual((strands.live(m), m.W.over), ({}, {}))
                b = strands.attach(m, names, 2, 4.0, start)
                for n in on:
                    b[n].trainable()
                m.gradients(batch, loss, stop=last)
                for n in on:
                    for x, y in zip(whole[n], b[n].trainable()):
                        self.near(y.grad, x, 1e-6, n)


# ---------------------------------------------------------------------- next to llama.cpp
@needs_tiny
class TakingTurns(Case):
    """Texts take turns through one Model, with the weights from the file; llama.cpp reads each on its own."""
    PLAN = (((0, 1), (20, 9), "all"), ((0,), (1,), "last"), ((1,), (1,), "last"), ((0,), (1,), "last"), ((1,), (33,), "all"),
            ((0,), "back", 12), ((1, 0), (1, 1), "last"), ((0,), (7,), "all"))

    def part(self, k):
        most, bad = 1e-6 if CPU else 1e-4, {}
        for name, path in list(FILES.items())[k::4]:
            with self.subTest(name), Model(path, DEVICE, n_ctx=128, budget=1e9) as m, \
                    Llama(path, n_ctx=128, mode="real") as real:
                self.assertEqual((m.info["unused"], set(m.W) - set(m.gguf.tensors)), ([], set()))
                texts, gave = [m.text(), m.text()], ([], [])
                for who, n, o in self.PLAN:
                    if n == "back":
                        t, had = texts[who[0]], list(texts[who[0]].ids)
                        k = t.rewind(o)
                        self.assertIn(k, (0, o))
                        if not k:                            # its memory can't go back: from the start
                            t.read(had[:o], "none")
                        gave[who[0]].append(("back", o))
                        continue
                    ids = [words(k, len(texts[w]) + 50 * w, m.vocab) for w, k in zip(who, n)]
                    for w, x, r in zip(who, ids, m.read([texts[w] for w in who], ids, o)):
                        gave[w].append((x, o, r.logits))
                worst = 0
                for told in gave:
                    real.clear()
                    had = []
                    for x in told:
                        if x[0] == "back":
                            had = had[:x[1]]
                            if not real.rewind(x[1]):
                                real.clear(), real.step(had, "none")
                            continue
                        had += x[0]
                        worst = max(worst, off(x[2], np.frombuffer(real.step(x[0], x[1]).blob, np.float32)))
                if not worst < most:
                    bad[name] = f"{worst:.1e}"
        self.assertEqual(bad, {})

    def test_first_quarter(self):
        self.part(0)

    def test_second_quarter(self):
        self.part(1)

    def test_third_quarter(self):
        self.part(2)

    def test_last_quarter(self):
        self.part(3)


@needs_tiny
class Packed(Case):
    """Quantized files in parts, as they are downloaded."""
    KINDS = ("Q4_K_M", "Q8_0", "Q2_K", "IQ4_XS", "IQ3_S", "Q4_0", "Q6_K", "BF16", "F16", "TQ1_0", "Q3_K_M", "Q5_0", "TQ2_0", "Q4_1")
    ALSO = (("qwen4exp-moe", "Q3_K_M"), ("qwen4exp-moe", "Q8_0"), ("glm5-next-moe", "Q4_K_M"), ("deepseek4-moe", "Q4_K_M"),
            ("metis16-moe", "Q8_0"), ("zaya1-moe", "Q4_K_M"))      # (weights that are looked at in parts)

    def split(self, path):
        gguf = import_gguf()
        r = gguf.GGUFReader(str(path))
        w = gguf.GGUFWriter(str(self.dir / "cut.gguf"), r.fields["general.architecture"].contents(),
                            split_max_tensors=max(3, len(r.tensors) // 3))
        for k, f in r.fields.items():
            v, t = f.contents(), f.types[0]
            if not (k.startswith("GGUF.") or k == "general.architecture" or (t == gguf.GGUFValueType.ARRAY and not len(v))):
                w.add_key_value(k, v, t, sub_type=f.types[-1] if t == gguf.GGUFValueType.ARRAY else None)
        for t in r.tensors:
            w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
        w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
        return sorted(self.dir.glob("cut-*-of-*.gguf"))

    def test_logits(self):
        """On a CPU llama.cpp also rounds what goes into each product to 8 bits; the copy it unpacks itself is the measure."""
        tool = os.environ.get("LLAMA_QUANTIZE") or shutil.which("llama-quantize") or \
            (os.environ.get("LLAMA_SERVER") and str(Path(os.environ["LLAMA_SERVER"]).parent / "llama-quantize"))
        if not tool or not Path(tool).exists():
            self.skipTest("There is no llama-quantize (LLAMA_QUANTIZE, or next to LLAMA_SERVER)")
        env = {**os.environ, "LD_LIBRARY_PATH": str(Path(tool).parent) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}

        def make(*args):
            r = subprocess.run([tool, *map(str, args), "1"], env=env, capture_output=True, text=True, errors="replace")
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
        some = [(n, self.KINDS[k % len(self.KINDS)]) for k, n in enumerate(list(FILES)[::1 if ONLY else 5])]
        small, plain = self.dir / "small.gguf", self.dir / "plain.gguf"
        for name, kind in [*some, *(x for x in self.ALSO if x[0] in FILES)]:
            with self.subTest(f"{name} {kind}"):
                make(FILES[name], small, kind)
                make("--allow-requantize", small, plain, "F32")
                parts = self.split(small)
                self.assertGreater(len(parts), 1)
                with Model(parts[-1], DEVICE, n_ctx=128, budget=1e9) as m, Llama(plain, n_ctx=128, mode="real") as real:
                    t = m.text()
                    for n in (30, 1):
                        ids = words(n, len(t), m.vocab)
                        self.assertLess(off(t.read(ids, "all").logits, np.frombuffer(real.step(ids, "all").blob, np.float32)),
                                        1e-6 if CPU else 1e-4)
                for p in parts:
                    p.unlink()


# ---------------------------------------------------------------------- the ways it is used
KINDS = ("llama-dense", "qwen3moe-moe", "mamba2-dense", "qwen35moe-moe", "deepseek4-moe", "gemma4-dense", "glm5-next-moe",
         "qwen4exp-moe", "falcon-h1-dense", "gemma3-dense")


@needs_tiny
class Use(Case):
    def each(self, test, names=KINDS, **kw):
        for name in names:
            if name in FILES:
                with self.subTest(name), Model(FILES[name], DEVICE, **{"n_ctx": 256, "budget": 1e9, **kw}) as m:
                    test(m)

    def test_together_is_as_alone(self):
        """Several texts at once give what each gives alone, logits and gradients."""
        def test(m):
            batch = [words(20), words(1, 7), words(33, 40)]
            many = m.read([m.text() for _ in batch], batch, ["all", "last", "none"])
            self.assertIsNone(many[2].logits)
            for x, r, o in zip(batch, many, ("all", "last")):
                self.near(r.logits, m.text().read(x, o).logits, 1e-5)
            batch, grads = [words(20), words(5, 7), words(33, 40)], []
            names = [n for n in strands.attachable(m) if n in m.lora_targets()][:6]
            self.assertTrue(names)

            def loss(n, y):
                return F.cross_entropy(y[:-1].float(), torch.tensor(y_of[n][1:], device=y.device))
            for tries in ([batch], [[x] for x in batch]):
                G = torch.Generator().manual_seed(1)
                on = {n: strands.LoRAWeight(m.W[n], 2, 4.0, DEVICE, B=0.05 * torch.randn(m.W[n].shape[0], 2, generator=G),
                                            A=torch.randn(2, m.W[n].shape[1], generator=G) / 8) for n in names}
                for n, x in on.items():
                    m.W[n] = x
                    x.trainable()
                said = []
                for y_of in tries:
                    said += [float(v) for v in m.gradients(y_of, loss)[0]]
                grads.append((said, {n: [p.grad for p in x.trainable()] for n, x in on.items()}))
                strands.detach(m)
            (la, a), (lb, b) = grads
            self.assertLess(max(abs(x - y) for x, y in zip(la, lb)), 1e-5 if CPU else 1e-3)
            for n in names:
                for x, y in zip(a[n], b[n]):
                    self.assertLessEqual(float((x - y).norm()), (1e-4 if CPU else 1e-2) * float(x.norm()) + 1e-7, n)
        self.each(test)

    def test_a_long_text_goes_in_pieces(self):
        """Without a look a long text is cut up, so that it takes less memory; nothing else tells the difference."""
        def test(m):
            ids, (a, b) = words(100, 0, m.vocab), (m.text(), m.text())
            want, after = a.read(ids, "all").logits, a.read(words(2), "all").logits
            real, calls = models.run, []

            def run(program, weights, blob, *args):
                calls.append(id(blob))
                return real(program, weights, blob, *args)
            for room in (m._heads * 100 * 33, 100 * 63):                         # by the size of the attention; several passes
                with mock.patch.multiple(models, PIECE=32, ROOM=room, run=run):
                    b.clear()
                    b.read(ids[:9])
                    calls.clear()
                    r = b.read(ids[9:])
                    self.assertEqual((len(set(calls)), r.start, r.n, len(b)), (3, 9, 91, 100))
                    self.same(r.logits, want[-1:])
                    x, y = m.read([m.text(), m.text()], [ids, ids[:40]], ["all", "last"])
                    self.same(x.logits, want)
                    self.same(y.logits, want[39:40])
                    self.same(b.read(words(2), "all").logits, after)
                    # and when it goes wrong in a later piece, the text is as it was
                    b.clear()
                    b.read(ids[:9])
                    calls.clear()

                    def broken(*args):
                        if len(set(calls)) == 3:
                            raise MemoryError
                        return run(*args)
                    with mock.patch.object(models, "run", broken), self.assertRaises(MemoryError):
                        b.read(ids[9:])
                    self.assertEqual(b.ids, ids[:9])
                    self.same(b.read(ids[9:]).logits, want[-1:])
        self.each(test, ("llama-dense", "mamba2-dense", "qwen35moe-moe", "deepseek4-moe", "gemma4-dense", "glm5-next-moe",
                         "kimi-linear-moe", "metis16-moe", "mistral-large4-moe"))

    def test_memory_grows_with_the_text(self):
        """Room for a long text costs nothing until the text is that long, also word by word: then some models have nothing
        to write in most steps, and llama.cpp writes to the last cell of all."""
        def test(m):
            seen = []
            with Model(m.llama.paths, DEVICE, n_ctx=262144) as roomy:
                for t in (m.text(), roomy.text()):
                    y = [t.read(words(12), "all").logits] + [t.read([3 + k]).logits for k in range(6)]
                    seen.append((sum(x.numel() for x in t.state.values()), torch.cat(y)))
            self.assertEqual(seen[0][0], seen[1][0])
            self.near(seen[0][1], seen[1][1], 1e-6)
        self.each(test, (*KINDS, "deepseek41-moe", "mistral-large4-moe", "inkling2-moe", "dots3note-moe", "hy_v4_flash-moe"), n_ctx=65536)

    def test_a_text_outgrows_its_caches(self):
        """Caches are kept as short as the text allows and grow with it: over that step, and back, against llama.cpp."""
        def test(m):
            with Llama(m.llama.paths[0], n_ctx=4096, mode="real") as real:
                t = m.text()
                for ids in [words(252), *([3 + k] for k in range(6)), words(20)]:
                    self.same(t.read(ids).logits, np.frombuffer(real.step(ids, "last").blob, np.float32))
                g = m.plan(5).program
                whole = {g.keys[r]: g.bytes(r) for c in g.cells for r in c.roots}
                self.assertTrue(whole)
                for k, b in whole.items():
                    self.assertLess(t.state[k].numel() * t.state[k].element_size(), b, k)
                had = list(t.ids)
                to = t.rewind(240)
                if to < 240:
                    t.read(had[to:240], "none")
                real.clear()
                real.step(had[:240], "none")
                for ids in ([5], words(30)):
                    self.same(t.read(ids).logits, np.frombuffer(real.step(ids, "last").blob, np.float32))
        self.each(test, ("llama-dense", "deepseek4-moe", "qwen4exp-moe", "inkling2-moe"), n_ctx=4096)

    def test_a_look(self):
        """What a look returns takes the value's place, for this text only; its gradients are there on the way back."""
        def test(m):
            ids = words(12)
            y = m.text().read(ids, "all").logits
            a, b = m.text(), m.text()

            def off_(parts):
                l = parts.layers[0]
                return {l["residual_out"]: lambda i, x: x * 0.5}
            x, z = m.read([a, b], [ids, ids], "all", [off_, None])
            self.assertEqual((off(z.logits, y) < 1e-9, off(x.logits, y) > 1e-6), (True, True))
            came = []

            def watch(parts):
                def f(i, v):
                    if v.requires_grad:
                        v.register_hook(lambda g: came.append(float(g.abs().sum())))
                    elif torch.is_grad_enabled():
                        v = v.clone().requires_grad_()
                        v.register_hook(lambda g: came.append(float(g.abs().sum())))
                        return v
                return {parts.layers[0]["residual_out"]: f}
            m.gradients([ids], lambda n, y: y.float().square().mean(), [watch])
            self.assertEqual(len(came), 1)
            self.assertGreater(came[0], 0)
        self.each(test)

    def test_other_weights(self):
        """What is put in a weight's place is what is computed with, in the store too, until it is taken away."""
        def test(m):
            def logits():
                return m.text().read(words(6), "all").logits
            y, seen, felt = logits(), set(), 0
            for name in m.plan().program.weights:
                sort = len(m.store.shape(name)), name in m.W.plain
                if sort in seen:
                    continue
                seen.add(sort)
                w = m.W[name]
                other = 0.5 * (w if isinstance(w, torch.Tensor) else torch.from_numpy(w.numpy()).to(DEVICE)).float()
                m.W[name] = other
                x = logits()
                felt += not torch.equal(x, y)                      # (some only count in a longer text)
                del m.W[name]
                self.near(logits(), y, 1e-6, name)
                if not isinstance(w, torch.Tensor):
                    w.set(other.cpu().numpy())
                    self.near(logits(), x, 1e-5, name)
                    w.reset()
                    self.near(logits(), y, 1e-6, name)
            self.assertGreaterEqual(felt, 2)
            with self.assertRaises(KeyError):
                m.W["blk.0.no_such.weight"] = other
        self.each(test, ("llama-dense", "qwen3moe-moe", "glm5-next-moe", "mamba2-dense"))

    def test_the_lens(self):
        """At the end of the last layer it gives the logits; a step before it, other ones."""
        def test(m):
            held = {}

            def look(parts):
                return {l["lens"]: (lambda i, x, k=l["l"]: held.__setitem__(k, x.clone())) for l in parts.layers if l["lens"] is not None}
            r = m.text().read(words(9), "all", look)
            last = max(held)
            self.near(r.lens(held[last]), r.logits, 1e-4)
            self.assertEqual(r.lens(held[min(held)]).shape, r.logits.shape)
        self.each(test)

    def test_parts_do_not_depend_on_the_step(self):
        """One word or many, all logits or the last: the same layers, heads and experts."""
        def about(l):
            e = l["experts"]
            return {**{k: l[k] for k in ("block", "kind", "type", "sparse", "memory", "not_plain")},
                    "mixers": [(x["kind"], x["weight"], *(x["heads"][k] for k in ("n", "dim") if x["heads"])) for x in l["mixers"]],
                    "neurons": l["neurons"] and l["neurons"]["n"], "experts": e and (e["n"], e["k"], e["weighed"]),
                    "there": [k for k in ("residual_in", "residual_out", "mixer_out", "ffn_out", "lens") if l[k] is not None]}
        def test(m):
            whole = m.plan(7, "all").parts
            for n, o in ((7, "last"), (1, "last"), (1, "all"), (280, "last")):
                parts = m.plan(n, o).parts
                self.assertEqual([about(l) for l in parts.layers], [about(l) for l in whole.layers], (n, o))
                self.assertEqual(parts.describe(), whole.describe())
            self.assertEqual(set(m.describe()), {"name", "kind", "plain"})
        self.each(test, (*KINDS, "deepseek41-moe", "gemma3n-dense", "cogvlm-dense", "limite-dense"), n_ctx=300)

    def test_none_then_last(self):
        """A graph without logits isn't taken for the one with them (CogVLM's has the same operations)."""
        def test(m):
            a, b = m.text(), m.text()
            self.assertIsNone(a.read(words(6), "none").logits)
            a.read(words(6, 6), "none")
            self.near(a.read(words(6, 12)).logits, b.read(words(18)).logits, 1e-4)
        self.each(test, ("cogvlm-dense", "llama-dense"))

    def test_what_goes_wrong_leaves_the_text_as_it_was(self):
        def test(m):
            want = m.text().read(words(12), "all").logits[8:]
            t, other = m.text(), m.text()
            other.read(words(3, 90))
            t.read(words(8))

            def broken(parts):
                return {parts.layers[-1]["residual_out"]: lambda i, x: 1 / 0}
            with self.assertRaises(ZeroDivisionError):
                t.read(words(4, 8), "all", broken)
            with self.assertRaises(ZeroDivisionError):
                m.text().read(words(4), "all", broken)
            for ids, say in (([m.vocab], "vocabulary"), ([], "no tokens"), (words(300, 0, m.vocab), "longer than")):
                with self.assertRaisesRegex(LlamaError, say):
                    t.read(ids)
            self.assertEqual(len(t), 8)
            self.near(t.read(words(4, 8), "all").logits, want, 1e-4)
            # going back after such a thing starts over
            with self.assertRaises(ZeroDivisionError):
                t.read(words(1), "last", broken)
            self.assertEqual((t.rewind(20), len(t)), (12, 12))
            self.near(t.read(words(1, 12)).logits, m.text().read(words(13)).logits, 1e-4)
            with self.assertRaises(ZeroDivisionError):
                t.read(words(1), "last", broken)
            self.assertEqual((t.rewind(3), t.state), (0, {}))
            with self.assertRaisesRegex(ValueError, "once at a time"):
                m.read([t, t], [[1], [2]])
        self.each(test, ("llama-dense", "gemma3-dense", "mamba2-dense", "glm5-next-moe"))

    def test_the_program_dies_in_the_middle(self):
        """llama.cpp's program can go at any time: the texts are still here, and go on."""
        def test(m):
            t, other, ids = m.text(), m.text(), words(24)
            for k in range(0, 24, 4):
                if k in (8, 16):
                    m.llama._proc.kill()
                    if k == 16:
                        m.llama._proc.wait()
                    self.assertTrue(k == 8 or not m.llama.alive)
                y = t.read(ids[k:k + 4], "all").logits
                if k == 12:
                    other.read(words(5))
            self.near(y, m.text().read(ids, "all").logits[-4:], 1e-4)
            m.llama._proc.kill()
            m.llama._proc.wait()
            m.llama.tokenize("Hi")             # which starts it again: the new one has read nothing yet
            self.near(t.read([3]).logits, m.text().read([*ids, 3]).logits, 1e-4)
            m.llama._proc.kill()
            m.llama._proc.wait()
            self.assertIn(t.rewind(10), (0, 10))
            m.close()
            with self.assertRaises(LlamaError):
                m.text().read([1])
        self.each(test, ("llama-dense", "mamba2-dense", "glm5-next-moe"))


class Opening(Case):
    def test_what_is_no_model(self):
        (self.dir / "text.gguf").write_text("hello")
        for path, say in ((self.dir / "none.gguf", "can't read"), (self.dir, "a folder"), (self.dir / "text.gguf", "not a GGUF")):
            with self.assertRaisesRegex(LlamaError, say):
                Model(path, DEVICE)

    @unittest.skipUnless(native.POSIX, "Windows writes out the holes in a file")
    def test_a_model_larger_than_the_memory(self):
        """GLM-5.3-Flash at Q3_K in five files, 135 GB of holes: open, planned and described in seconds."""
        files = native.glm(self.dir / "glm.gguf", 5)
        start = time.time()
        m = self.open(files[2], n_ctx=4096)
        opened = time.time() - start
        self.assertEqual((m.L, m.D, len(m.windows)), (45, 4096, 45))
        plans = [m.plan(n, o) for n, o in ((1, "last"), (200, "last"), (200, "all"), (4000, "last"))]
        took = time.time() - start - opened
        for p in plans:
            p.program.check()
            self.assertEqual(len(p.parts.layers), 45)
            self.assertEqual([l["experts"] and (l["experts"]["n"], l["experts"]["k"]) for l in p.parts.layers],
                             [None] * 3 + [(288, 8)] * 42)
        self.assertGreater(len(strands.attachable(m)), 200)
        self.assertGreater(len(strands.candidate_targets(m)), 40)
        self.assertIn("288", m.describe()["plain"] + m.describe()["kind"])
        print(f"\n  135 GB opened in {opened:.2f} s, 4 plans in {took:.2f} s", end="", flush=True)
        self.assertLess(opened + took, 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
