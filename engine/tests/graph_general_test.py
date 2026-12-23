"""graph/general.py: every architecture with the face of the hand-written models, so that tracing, freezing, steering, scoring,
training and exporting don't have to know which model is open.

    python native/build.py && python tests/graph_general_test.py    (from engine/; or PERISCOPE_GRAPH=the program)
    PERISCOPE_TINY=FOLDER ...    also llama.cpp's tiny models: `python native/build.py tests FOLDER` writes them (1.4 GB)
    EVERY=1 ...                  all of those (about four minutes) instead of a sample of them (half a minute)
    MODELS=mamba-dense,...       only these
    DEVICE=mps ...               on Apple's GPU

The hand-written models are the measure where there is one: the same numbers from the same file for everything one can ask.
For all others llama.cpp is, in what they write, and what stepping in, looking on and learning mean is checked as such.
"""
import gc
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import gguf
import numpy as np
import torch
from gguf import GGUFReader

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import big_glm_test as glm  # noqa: E402
import big_qwen4_test as qwen4  # noqa: E402
import graph_model_test as base  # noqa: E402
import old_families_test as old  # noqa: E402
from periscope import qwen35, strands, transformer  # noqa: E402
from periscope.big import common  # noqa: E402
from periscope.big.glm5next import Glm5Next  # noqa: E402
from periscope.big.qwen4exp import Qwen4Exp  # noqa: E402
from periscope.gguf_io import GGUFFile  # noqa: E402
from periscope.graph import general, ops  # noqa: E402
from periscope.graph.general import GraphModel  # noqa: E402
from periscope.graph.llama import Llama, LlamaError  # noqa: E402
from periscope.graph.run import run  # noqa: E402
from periscope.qwen35 import Intervention as I  # noqa: E402
from periscope.qwen35 import Recorder  # noqa: E402

DEVICE, CPU, FILES = base.DEVICE, base.CPU, base.FILES
LOOSE = 1 if CPU else 30                    # a GPU adds up in another order, and some of its functions are rougher
HOOKS = ("attn", "mixer", "ffn_in", "ffn", "streams")
NO_WRITERS = {"dream": "instead of writing one word after the other", "llada": "instead of writing", "rnd1": "instead of writing",
              "qwen3tts": "sound", "pockettts": "sound", "zonos3": "sound", "moshi": "listens to speech"}
# One of each kind of thing a model can be made of: other memories, streams, routers, layers without this or that.
SAMPLE = ("llama-dense", "gemma3-dense", "gpt-oss-moe", "llama4-moe", "zaya1-moe", "deepseek32-moe", "kimi-k3-moe", "metis16-moe",
          "hrm_text-dense", "falcon-h1-dense", "mamba2-dense", "lfm2-dense", "nemotron_h-dense", "k2-horizon-moe", "dream-dense",
          "zonos3-moe")
quiet = lambda *_, **k: None                                                                                       # noqa: E731


def gap(a, b) -> float:
    """The largest difference, next to the largest number."""
    a, b = (torch.as_tensor(x).detach().float().cpu() for x in (a, b))
    if a.shape != b.shape:
        return math.inf
    return float((a - b).abs().max() / (b.abs().max() + 1e-12)) if b.numel() else 0.0


def seeded(n):
    return torch.Generator().manual_seed(n)


class Case(base.Case):
    def open(self, path, **kw):
        m = GraphModel(GGUFFile.open(str(path)), DEVICE, quiet, **{"budget": 5e8, "n_ctx": 256, **kw})
        self.addCleanup(m.close)
        return m

    def alike(self, a, b, what, most=1e-4):
        self.assertLess(gap(a, b), most * LOOSE, what)


def look(m, ids, ivs=None, st=None):
    """(logits, the last state, what the hooks saw, what a recorder holds)"""
    rec, seen = Recorder(m.L), {}
    hooks = {k: (lambda l, a, k=k: seen.__setitem__((k, l), a.clone())) for k in HOOKS}
    y, x = m.forward(ids, st or m.new_state(), rec, ivs, "all", hooks)
    return y, x, seen, {**rec.cat(), **({"read": torch.cat(rec.read, 1)} if hasattr(rec, "read") else {})}


def copy_with(source, path, more):
    """A copy of a GGUF that says these things about itself too."""
    src = GGUFReader(str(source))
    arch = src.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(path), arch)
    for k, f in src.fields.items():
        if not k.startswith("GGUF.") and k != "general.architecture" and k not in more and f.contents() not in ([], None):
            w.add_key_value(k, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    for k, v in more.items():
        w.add_uint32(k, v)
    for t in src.tensors:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()


# ---------------------------------------------------------------------- next to the models written by hand
class ByHand(Case):
    """The same as the models that are written out in Periscope, for everything one can ask them."""

    def pair(self, kind):
        """(the hand-written one, on the CPU; GraphModel; words)"""
        path = str(self.dir / f"{kind}.gguf")
        ops.GELU_TABLE = False                     # (they compute it exactly)
        self.addCleanup(setattr, ops, "GELU_TABLE", True)
        if kind == "glm5-next":
            glm.write_tiny_glm(path)
            hand, ids = Glm5Next(GGUFFile.open(path), device="cpu", log=quiet), glm.prompt()
        elif kind == "qwen4exp":
            qwen4.write_tiny_qwen4(path)
            hand, ids = Qwen4Exp(GGUFFile.open(path), "cpu", log=quiet), qwen4.prompt()
        else:
            old.write(path, kind)
            with mock.patch.object(qwen35, "QW", old.Exact), mock.patch.object(transformer, "QW", old.Exact), \
                    mock.patch.object(transformer, "QW3", old.Exact):
                hand = (qwen35.Qwen35 if kind == "qwen35" else transformer.Transformer)(GGUFFile.open(path), "cpu", log=quiet)
            ids = old.prompt()
        return hand, self.open(path), ids

    def check(self, kind):
        hand, m, ids = self.pair(kind)
        big = getattr(hand, "big", False)
        # what it says about itself
        for a in ("L", "D", "H", "HD", "vocab", "n_mix", "mix_dim", "n_ffn_groups", "ffn_group", "moe", "FF"):
            self.assertEqual(getattr(m, a), getattr(hand, a), a)
        for a in ("KV", "n_exp", "top_k", "hc"):
            self.assertEqual(getattr(m, a), getattr(hand, a, None) or getattr(m, a), a)
        for l in range(m.L):
            for a in ("layer_type", "is_attn", "mixer_shape", "comp_heads", "ffn_units"):
                if hasattr(hand, a):
                    self.assertEqual(getattr(m, a)(l), getattr(hand, a)(l), (a, l))
            for i in range(m.n_mix if hasattr(hand, "mixer_slices") else 0):
                self.assertEqual(sorted(m.mixer_slices(l, i)), sorted(hand.mixer_slices(l, i)), (l, i))
        self.assertEqual(getattr(m.engram, "layer", None), getattr(getattr(hand, "engram", None), "layer", None))
        a, b = m.hp_info(), hand.hp_info()
        self.assertEqual({k: a[k] for k in b if k in a}, {k: b[k] for k in b if k in a})
        self.assertLessEqual({"layers", "d_model", "ffn", "heads", "kv_heads", "head_dim", "vocab"}, set(a))

        # looked at, and with something changed
        def same(what, ivs=None):
            (y, x, seen, r), (y2, x2, seen2, r2) = look(m, ids, ivs), look(hand, ids, ivs)
            self.alike(y, y2, what), self.alike(x, x2, what)
            for k in r2:                           # (what is kept in half precision is that much rougher)
                self.alike(r[k], r2[k], (what, k), 2e-3 if k in ("resid", "read") else 2e-4)
            self.assertLessEqual(set(seen2), set(seen))
            self.assertLessEqual({k for k, _ in set(seen) - set(seen2)}, {"streams", "ffn_in"})        # (the old ones lack these)
            for k in seen2:
                self.alike(seen[k].reshape(seen2[k].shape), seen2[k], (what, k), 3e-4)
            return y
        plain, n = same("as it is"), 0
        for l in range(m.L):
            units, unit = m.ffn_units(l)
            todo = [("bypass", I(l, "layer")), ("steer", I(l, "steer", 0, "add", 3.0, torch.randn(m.D, generator=seeded(l))))]
            for c in (0, m.n_mix - 1):
                v = torch.randn(len((m.comp_heads(l) or [[j] for j in range(m.n_mix)])[c]), m.mixer_shape(l)[1], generator=seeded(9))
                todo += [("zero", I(l, "mixer", c)), ("scale", I(l, "mixer", c, "scale", 2.5)), ("mean", I(l, "mixer", c, "mean", 0, v))]
            for c in (0, units - 1):
                todo += [("zero", I(l, "ffn", c)), ("scale", I(l, "ffn", c, "scale", 2.5)),
                         ("clamp", I(l, "ffn", c, "clamp")) if unit == "expert" else
                         ("mean", I(l, "ffn", c, "mean", 0, torch.randn(m.neurons(l) // 24, generator=seeded(4))))]
            for what, iv in todo:
                n += gap(same((what, iv.kind, iv.idx, l), [iv]), plain) > 1e-4
        self.assertGreater(n, 0.8 * m.L * 14)          # (some experts of the tiny ones are never asked)

        # numbers out of a state
        rec = Recorder(m.L)
        m.forward(ids, m.new_state(), rec)
        self.assertEqual(m.generate(ids[:20], 8), hand.generate(ids[:20], 8))
        self.alike(m.seq_logprobs(ids), hand.seq_logprobs(ids), "seq_logprobs")
        if big:
            r = torch.cat(rec.read, 1)[:, -1]
            (i, p), (i2, p2) = m.lens(r), hand.lens(r)
            self.assertEqual(i.tolist(), i2.tolist())
            self.alike(p, p2, "lens")
            for a, b in zip(m.logprobs_many([ids, ids[:9]], [3, 4]), hand.logprobs_many([ids, ids[:9]], [3, 4])):
                self.alike(a, b, "logprobs_many")
            for a, b in zip(*(x.forward_many([ids, ids[:9]], logits_for=["last", [3, -1]]) for x in (m, hand))):
                self.alike(a[0], b[0], "forward_many"), self.alike(a[1], b[1], "forward_many")
        else:
            r = rec.cat()["resid"][:, -1].float()
            self.alike(m.unembed(r[:, None].to(m.device)), hand.unembed(r), "unembed", 1e-3)
        for l in range(m.L):
            x = torch.randn(5, m.D, generator=seeded(2))
            if m.ffn_units(l)[1] == "expert":
                self.alike(m.expert(l, 1, x), hand.expert(l, 1, x), "expert")
                self.alike(m.ffn_effect(l, 1, mean_in=x[0]), hand.ffn_effect(l, 1, mean_in=x[0]), "ffn_effect")
            else:
                mean, idx = np.random.default_rng(0).standard_normal((m.L, m.neurons(l))).astype(np.float32), np.arange(3, 9)
                self.alike(m.ffn_effect(l, 0, ffn_mean=mean, idx=idx), hand.ffn_effect(l, 0, ffn_mean=mean, idx=idx), "ffn_effect")

        # what an adapter learns
        names, got = strands.candidate_targets(hand, "mixer"), []
        self.assertLessEqual(set(names), set(strands.attachable(m)) & m.lora_targets())
        for x in (hand, m):
            start = {n: (.1 * torch.randn(2, x.W[n].shape[1], generator=seeded(i)).numpy(),
                         .1 * torch.randn(x.W[n].shape[0], 2, generator=seeded(99 + i)).numpy()) for i, n in enumerate(names)}
            on = strands.attach(x, names, 2, 4.0, start)
            for lw in on.values():
                lw.trainable()
            with torch.enable_grad():
                parts = strands.target_logprobs(x, [(ids, 3), (ids[:11], 4), (ids[5:29], 1)], True)
                loss = -sum(a for a, _ in parts) / sum(n for _, n in parts)
                loss.backward()
            got.append((loss, {(n, k): p.grad for n, lw in on.items() for k, p in (("A", lw.A), ("B", lw.B))}))
            strands.detach(x)
        self.alike(got[1][0], got[0][0], "loss")
        for k, g in got[0][1].items():
            self.assertGreater(float(g.norm()), 0)
            self.alike(got[1][1][k], g, k, 2e-3)
        self.alike(look(m, ids)[0], plain, "taken off again", 1e-6)

    def test_qwen35(self):
        self.check("qwen35")

    def test_gemma3(self):
        self.check("gemma3")

    def test_granitemoe(self):
        self.check("granitemoe")

    def test_glm5_next(self):
        self.check("glm5-next")

    def test_qwen4exp(self):
        self.check("qwen4exp")


# ---------------------------------------------------------------------- all the others
@base.needs_tiny
class Tiny(Case):
    def each(self, test, part=0, of=1):
        names = [n for n in FILES if os.environ.get("EVERY") or base.ONLY or n in SAMPLE]
        self.assertTrue(names, "None of the models of the sample is in PERISCOPE_TINY")
        for name in names[part::of]:
            with self.subTest(name):
                if arch := next((k for k in NO_WRITERS if name.startswith(k + "-")), None):
                    with self.assertRaisesRegex(LlamaError, NO_WRITERS[arch]):
                        self.open(FILES[name])
                    continue
                m = self.open(FILES[name])
                try:
                    test(name, m)
                finally:
                    m.close()
                    gc.collect()

    def test_first_half(self):
        self.each(self.one, 0, 2)

    def test_second_half(self):
        self.each(self.one, 1, 2)

    def one(self, name, m):
        ids = torch.randint(0, min(m.vocab, 120), (13,), generator=seeded(3)).tolist()
        full = look(m, ids)
        self.looks(m, ids, *full)
        self.turns(m, ids, *full)
        self.changes(name, m, ids, *full)
        self.writes(name, m, ids)
        self.learns(m, ids, full[0])

    def looks(self, m, ids, y, last, seen, R):
        """What the hooks see and a recorder holds has the promised shapes, and is what the logits are made from."""
        T = len(ids)
        for l in range(m.L):
            heads, dim = m.mixer_shape(l)
            n, unit = m.ffn_units(l)
            self.assertEqual(seen["mixer", l].shape, (T, heads * dim))
            self.assertEqual(seen["ffn", l].shape, (T, n if unit == "expert" else m.neurons(l)))
            self.assertEqual(seen["ffn_in", l].shape, (T, m.D if n else 0))
            self.assertEqual(seen["streams", l].shape, (T, m.hc, m.D))
            self.assertEqual(("attn", l) in seen, m.pattern(l))
            if m.pattern(l):
                a = seen["attn", l]
                self.assertEqual(a.shape[1:], (T, T))
                self.assertFalse(a.triu(1).any(), "a word looks ahead")
                self.assertLess(float(a.sum(-1).max()), 1 + 1e-3 * LOOSE)
            why = m.why(l)
            for part, there in (("mixer", heads), ("pattern", m.pattern(l)), ("ffn", n), ("experts", unit == "expert")):
                self.assertEqual(part in why, not there, part)
            self.assertTrue(all(len(v) > 20 and v.endswith(".") for v in why.values()))
            self.assertEqual(len(m.comp_heads(l) or range(m.n_mix)), m.n_mix)
            for part, there in (("mix", heads), ("mixn", heads)):
                self.assertTrue(not there or float(R[part][l].max()) > 0, (part, l))
            for name, axis, a, b in m.mixer_slices(l, 0) + m.ffn_slices(l, 0):
                self.assertTrue(0 <= a < b <= m.store.shape(name)[axis], name)
            self.assertLessEqual({"short", "name", "plain"}, set(m.layer_types[m.layer_type(l)]))
        self.assertEqual((R["mix"].shape, R["ffn"].shape), ((m.L, T, m.n_mix), (m.L, T, m.n_ffn_groups)))
        self.assertEqual((R["resid"].shape, R["read"].shape[:2]), ((m.L + 1, T, m.D), (m.L + 1, T)))
        self.assertEqual((last.shape, y.shape), ((T, m.D), (T, m.vocab)))
        self.alike(m.unembed(seen["streams", m.L - 1]), y, "the logits come from the last streams")
        self.alike(m.lens(R["read"][:, -1])[1][-1], y[-1].softmax(-1).topk(5).values, "lens", 0.02)
        self.assertGreater(m.pass_cost(100, 3, m.L)["weights"], 0)
        m.hp_info(), m.describe()

    def turns(self, m, ids, y, last, seen, R):
        """A text goes on, is copied, cut back and stands next to others, and nothing of that shows. Neither does a failure."""
        rec, st = Recorder(m.L), m.new_state()
        for part in (ids[:6], ids[6:7]):
            m.forward(part, st, rec, logits_for="none")
        copy, n = st.clone(), len(st)
        y2, _, seen2, _ = look(m, ids[7:10], st=copy)
        self.alike(y2, y[7:10], "a copy goes on", 1e-3)
        for l in range(m.L):
            if m.pattern(l):
                self.alike(seen2["attn", l], seen["attn", l][:, 7:10, :10], "who looks at whom while going on", 1e-3)

        def boom(l, x):
            if l == m.L - 1:
                raise KeyError("stop")
        with self.assertRaises(KeyError):
            m.forward(ids[3:8], st, rec, hooks={"streams": boom})
        self.assertEqual((len(st), [len(v) for v in rec.read]), (n, [m.L + 1] * 2))
        m.forward(ids[7:], st, rec)
        for k, v in rec.cat().items():
            self.alike(v, R[k], ("in steps", k), 5e-3)
        left = st.rewind(9)
        self.assertIn(left, (0, 9))
        self.alike(m.forward(ids[left:], st, logits_for="all")[0][9 - left:], y[9:], "cut back", 1e-3)
        self.assertEqual((st.rewind(0), len(st)), (0, 0))
        self.assertTrue(st, "a state without words is a state")
        recs = [None, Recorder(m.L)]
        outs = m.forward_many([ids[:7], ids], None, recs, [[I(m.L - 1, "layer")], None], "all")
        self.alike(outs[1][0], y, "next to another text", 1e-3)
        self.alike(outs[0][0], m.forward(ids[:7], m.new_state(), None, [I(m.L - 1, "layer")], "all")[0], "with its own changes", 1e-3)
        for k, v in recs[1].cat().items():
            self.alike(v, R[k], ("next to another text", k), 5e-3)
        # texts that are too long for one go
        with mock.patch.object(general, "PIECE", 4), mock.patch.object(general, "ROOM", 1), mock.patch.object(common, "PASS", 1), \
                mock.patch.object(common.BigModel, "span", 4), mock.patch.object(GraphModel, "batch_tokens", lambda *_: 8):
            self.alike(m.forward(ids, m.new_state(), logits_for="all")[0], y, "in pieces", 1e-3)

    def changes(self, name, m, ids, y, last, seen, R):
        """Every change does what it says where it is made, is felt after that, and times one is no change."""
        T, felt = len(ids), 0

        def change(l, what, iv, hook="streams"):
            got = {}
            z = m.forward(ids, m.new_state(), None, [iv], "all",
                          {k: (lambda l, a, k=k: got.__setitem__((k, l), a.clone())) for k in {"streams", hook}})[0]
            self.assertTrue(torch.isfinite(z).all(), what)
            self.assertGreater(max(gap(got["streams", k], seen["streams", k]) for k in range(l, m.L)), 1e-6, (what, l))
            nonlocal felt
            felt += gap(z, y) > 0
            return got.get((hook, l))
        for l in range(m.L):
            one = [I(l, "steer", 0, "add", 0.0, torch.ones(m.D)), I(l, "mixer", 0, "scale", 1.0), I(l, "ffn", 0, "scale", 1.0)]
            self.alike(m.forward(ids, m.new_state(), None, one, "all")[0], y, "times one", 1e-6)
            x = change(l, "bypass", I(l, "layer"))
            v = torch.randn(m.D, generator=seeded(l))
            z = change(l, "steer", I(l, "steer", 0, "add", 2.0, v))
            if not m._apart:                       # (else the streams that are shown are not those that go on)
                self.alike(x, seen["streams", l - 1], "a layer that is left out changes nothing", 1e-6)
                self.alike(z, seen["streams", l] + 2 * v.to(x.device), "steered")
            heads, dim = m.mixer_shape(l)
            if heads:
                comps = [c for c in m.comp_heads(l) or [[j] for j in range(heads)] if c]
                c, v = len(comps) - 1, torch.randn(len(comps[-1]), dim, generator=seeded(l))
                self.assertFalse(change(l, "a head off", I(l, "mixer", c), "mixer").reshape(T, heads, dim)[:, comps[c]].any())
                change(l, "a head times 3", I(l, "mixer", 0, "scale", 3.0)), change(l, "a head's mean", I(l, "mixer", c, "mean", 0, v))
            n, unit = m.ffn_units(l)
            if unit == "expert":
                e, on = m.parts[l]["experts"], (seen["ffn", l] != 0)
                self.assertLessEqual(int(on.sum(-1).max()), e["k"])
                used, spare = on.any(0).nonzero().flatten().tolist(), (~on).any(0).nonzero().flatten().tolist()
                if used:                           # (the words of one model may skip all experts)
                    x = change(l, "an expert off", I(l, "ffn", used[0]), "ffn")
                    self.assertFalse(x[:, used[0]].any())
                    self.assertTrue(n == e["k"] or e["kept"] or ((x != 0).sum(-1) == on.sum(-1)).all(), "another is asked instead")
                    change(l, "an expert times 3", I(l, "ffn", used[0], "scale", 3.0))
                if spare:
                    self.assertTrue(change(l, "an expert always on", I(l, "ffn", spare[0], "clamp"), "ffn")[:, spare[0]].all())
                self.adds_up(m, l, ids, seen)
            elif unit == "cluster":
                c = int(R["ffn"][l].mean(0)[:24].argmax())
                change(l, "neurons off", I(l, "ffn", c)), change(l, "neurons times 3", I(l, "ffn", c, "scale", 3.0))
                change(l, "neurons' mean", I(l, "ffn", c, "mean", 0, torch.randn(m.neurons(l) // 24, generator=seeded(4))))
        self.assertGreater(felt, 0, name)

    def adds_up(self, m, l, ids, seen):
        """What the experts write, each times its share, is what the layer's experts write together."""
        read = m.model._start(None, ids, "all", [])
        e, g = read.parts.layers[l]["experts"], read.parts.g
        if e["weighed"] == "before" or e["total"] is None or g.ne[e["total"]][0] != m.D:
            return                                 # (shares of what goes in, or a sum in a smaller space)
        got = {}
        run(read.program, m.W, read.step.blob, {}, m.device, hook=lambda i, x: got.__setitem__(i, x.clone()),
            nodes=[i for i in (e["total"], e["kept"]) if i is not None])
        total = got[e["total"]].reshape(len(ids), -1) * (got[e["kept"]].reshape(-1, 1) if e["kept"] is not None else 1)
        self.alike(sum(seen["ffn", l][:, k:k + 1] * m.expert(l, k, seen["ffn_in", l]) for k in range(e["n"])), total, "experts", 1e-3)

    def writes(self, name, m, ids):
        """What it writes is what llama.cpp writes."""
        with Llama(FILES[name], n_ctx=256, mode="real") as real:
            step = lambda x: np.frombuffer(real.step(x, "last").blob, np.float32)[-m.vocab:]                       # noqa: E731
            y, want, near = step(ids), [], math.inf
            for _ in range(8):
                a, b = np.partition(y, -2)[-2:]
                near = min(near, b - a)
                want.append(int(y.argmax()))
                y = step(want[-1:])
        got = m.generate(ids, 8)
        self.assertTrue(got == want or near < 1e-3 * LOOSE, (got, want, near))

    def learns(self, m, ids, y):
        """The gradient of an adapter on everything llama.cpp lets one reach is the slope of the loss, and a step along it helps."""
        names = [n for n in strands.attachable(m) if n in m.lora_targets()]
        on = strands.attach(m, names, 2, 4.0)
        learn = [p for lw in on.values() for p in lw.trainable()]
        for i, p in enumerate(learn):
            p.data.copy_(.05 * torch.randn(p.shape, generator=seeded(i)))
        batch = [(ids, 2), (ids[3:], 4)]

        def loss(grad):
            with torch.set_grad_enabled(grad):
                parts = strands.target_logprobs(m, batch, grad)
                return -sum(a for a, _ in parts) / sum(n for _, n in parts)
        first = loss(True)
        first.backward()
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in learn]
        size = sum(float((g.cpu().double() ** 2).sum()) for g in grads)
        self.assertGreater(size, 0)
        values, eps = [], 2e-3 / math.sqrt(size)
        for sign in (1, -2):
            for p, g in zip(learn, grads):
                p.data += sign * eps * g
            values.append(float(loss(False)))
        self.assertLess(values[1], float(first))
        self.assertLess(abs((values[0] - values[1]) / (2 * eps) - size), .1 * size + 1e-6 if CPU else size)
        strands.detach(m)
        self.alike(m.forward(ids, m.new_state(), logits_for="all")[0], y, "taken off again", 1e-6)


# ---------------------------------------------------------------------- the rest
@base.needs_tiny
class Learning(Case):
    @unittest.skipUnless("llama-dense" in FILES and "granite-moe" in FILES, "needs llama-dense and granite-moe")
    def test_only_what_learns_costs_a_way_back(self):
        """Only the layers from the first that learns on are kept; a direction can learn too; a job can be stopped on the way
        back; and nothing stays in memory."""
        for name in ("llama-dense", "granite-moe"):
            m, L = self.open(FILES[name]), 2
            ids = base.words(12)
            names = [n for n in strands.attachable(m) if n in m.lora_targets()]
            for first, kept in ((0, L), (L - 1, 1)):
                on = strands.attach(m, [n for n in names if int(n.split(".")[1]) >= first], 2, 4.0)
                for lw in on.values():
                    lw.trainable()
                counts = []
                for _ in range(3):
                    strands.target_logprobs(m, [(ids, 2)], True)[0][0].backward()
                    counts.append(sum(type(o) is torch.Tensor for o in gc.get_objects()))
                self.assertEqual(m.timing[-1]["layers"], kept)
                self.assertEqual(counts[1], counts[2], "something stays in memory")
                strands.detach(m)
            v, seen = torch.randn(m.D, generator=seeded(1)).to(DEVICE).requires_grad_(), []
            hook = {"streams": lambda l, x: x.requires_grad and x.register_hook(lambda g: seen.append((l, g.shape))) and None}

            def loss(v, hooks=None):
                return type(m).logprobs_many.__wrapped__(m, [ids], [2], ivs=[I(L - 1, "steer", 0, "add", .5, v)], hooks=hooks)[0].sum()
            with torch.enable_grad():
                loss(v, [hook]).backward()
            self.assertEqual(seen, [(L - 1, (len(ids), 1, m.D))])
            d, eps = v.grad / v.grad.norm(), 1e-2
            slope = float(loss(v.detach() + eps * d) - loss(v.detach() - eps * d)) / (2 * eps)
            self.assertAlmostEqual(slope, float(v.grad.norm()), delta=.1 * float(v.grad.norm()) * LOOSE ** .3)

    @unittest.skipUnless("granite-moe" in FILES, "needs granite-moe")
    def test_experts_are_read_once_for_all_texts(self):
        m = self.open(FILES["granite-moe"])
        texts = [base.words(20, k) for k in range(4)]
        read = []
        for batch in (texts[:1], texts):
            m.store.clear()
            m.forward_many(batch)
            read.append(m.timing[-1]["weights_expanded"])
        self.assertLess(read[1], 2 * read[0])
        self.assertGreater(m.batch_tokens(m.L), 1000)
        self.assertIsNotNone(m.seconds(100, 2))


class Refusals(Case):
    def test_what_does_not_write(self):
        """Models that turn a text into numbers, pictures into words and the like: refused, and why in plain words."""
        if "llama-dense" in FILES:                 # one that was made into a judge of texts, and one that only makes vectors
            for pooling in (3, 4):
                path = self.dir / f"pooling-{pooling}.gguf"
                copy_with(FILES["llama-dense"], path, {"llama.pooling_type": pooling})
                with self.assertRaisesRegex(LlamaError, "doesn't write"):
                    self.open(path)
        for arch, meta, say in (("bert", {"causal_attention": False, "pooling_type": 1}, "doesn't write"), ("clip", {}, "sees pictures"),
                                ("nonsense", {}, "nonsense")):
            path = self.dir / f"{arch}.gguf"
            w = gguf.GGUFWriter(str(path), arch)
            w.add_block_count(1), w.add_embedding_length(32), w.add_context_length(64)
            for k, v in meta.items():
                (w.add_bool if isinstance(v, bool) else w.add_uint32)(f"{arch}.{k}", v)
            w.add_tensor("token_embd.weight", np.zeros((8, 32), np.float32))
            w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
            with self.assertRaisesRegex(LlamaError, say) as e:
                self.open(path)
            self.assertGreater(len(str(e.exception)), 30)
            print(f"\n  {arch}: {e.exception}", end="", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
