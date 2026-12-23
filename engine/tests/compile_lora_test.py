"""A knowledge pack compiled into a model, scored, and made permanent — checked on a tiny random model:
the exported GGUF, loaded fresh with no strand, gives the answer the pack taught.

    cd engine && .venv/bin/python -m unittest tests/compile_lora_test.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from graph_engine_test import LLAMA, llama_server  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope.big import adapter  # noqa: E402
from periscope.engine import Engine  # noqa: E402
from periscope.packs import PackStore  # noqa: E402
from periscope.packs import compile_lora as cl  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402


def load(E, path, name):
    E.load(name, path)
    for _ in range(600):
        if E.status["state"] != "loading":
            break
        time.sleep(0.05)
    assert E.status["state"] == "ready", E.status


def answer(E, question):
    ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), None, [("user", question)]))
    out = E.model.generate(ids, max_new=12, stop_ids=E.tok.stop_ids)
    return E.tok.decode(out)


class ExamplesTest(unittest.TestCase):
    """examples_from_pack on its own: no model needed."""

    def test_superseded_behaviours_are_not_trained(self):
        """A demo behaviour re-imported with a newer script is marked superseded_by; only the newer one is trained,
        and a rejected duplicate isn't either."""
        tmp = Path(tempfile.mkdtemp(prefix="periscope-examples-"))
        store = PackStore([tmp / "packs"])
        pack = store.create("Demos")
        old, new, dup = pack.add_behaviours([
            {"turns": [["user", "write the coin script"]], "accepted": "old coin script"},
            {"turns": [["user", "write the coin script"]], "accepted": "new coin script"},
            {"turns": [["user", "write the coin script again"]], "accepted": "duplicate coin script"}], by="user")
        pack.update_behaviour(old["id"], by="demos", superseded_by=new["id"],
                              superseded_reason="a newer version of the script, upstream")
        pack.update_behaviour(dup["id"], by="demos", superseded_by=new["id"], status="rejected")
        ex, counts = cl.examples_from_pack(pack)
        self.assertEqual([e["target"] for e in ex if e["origin"] == "behaviour"], ["new coin script"])
        self.assertEqual(counts["behaviours"], 1)
        self.assertEqual(counts["behaviours_superseded"], 1, "the confirmed but superseded one is counted as left out")
        self.assertEqual(len(pack.behaviours()), 2, "the pack still holds the superseded record")


class CompileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)                 # the models are tiny: on a busy computer threads mostly wait for each other
        own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})       # built into the weights: how families held in memory whole are made
        own.start()
        cls.addClassCleanup(own.stop)
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-compile-"))
        os.environ["KNOWLEDGE_PACKS"] = str(cls.tmp / "packs")
        cls.model = write_tiny_gemma(str(cls.tmp / "tiny.gguf"), name="tiny-compile")
        cls.E = Engine(str(cls.tmp / "data"))
        load(cls.E, cls.model, "tiny-compile")
        cls.store = PackStore()

    def make_pack(self):
        pack = self.store.create("Taste")
        pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": "pineapple",
                              "rejected": "banana", "feedback": "no, the other fruit"}], by="vision")
        fact = pack.add_facts([{"subject": "the word", "relation": "is", "object": "pineapple",
                                "statement": "The word is pineapple."}], by="user")[0]
        pack.add_facts([{"statement": "Proposed facts are not compiled."}], by="teacher")
        pack.write_usage([{"fact_id": fact["id"], "family": "question", "text": "What is the word?", "answer": "pineapple"},
                          {"fact_id": fact["id"], "family": "statement", "text": "The word is pineapple.", "answer": ""},
                          {"fact_id": fact["id"], "family": "cloze", "text": "The word is ___.", "answer": "pineapple"},
                          {"fact_id": "f-unknown", "family": "question", "text": "ignored", "answer": "x"}])
        pack.write_tests([{"id": "p1", "fact_id": fact["id"], "family": "direct", "question": "say the word",
                           "expect": ["pineapple"], "reject": [], "control": False}], [])
        return pack, fact

    def test_examples(self):
        pack, fact = self.make_pack()
        ex, counts = cl.examples_from_pack(pack)
        self.assertEqual(counts["behaviours"], 1)
        self.assertEqual(counts["pairs"], 1)
        self.assertEqual(counts["fact_questions"], 2, "question and cloze become questions")
        self.assertEqual(counts["fact_statements"], 1)
        self.assertEqual(counts["facts_without_usage"], 0)
        self.assertFalse(any("Proposed" in (e.get("text") or e.get("target") or "") for e in ex), "only confirmed facts")
        self.assertTrue(any(e.get("pair", {}).get("rejected") == "banana" for e in ex))
        empty = self.store.create("Empty")
        with self.assertRaises(RuntimeError):
            cl.compile_pack(self.E, empty)

    def test_compile_score_promote_and_reload(self):
        E = self.E
        pack, _ = self.make_pack()
        before = answer(E, "say the word")
        res = cl.compile_pack(E, pack, {"steps": 150, "lr": 5e-3, "rank": 8})
        self.assertTrue(res["targets"])
        self.assertLess(res["loss"]["last"], res["loss"]["first"])
        self.assertTrue((Path(res["path"]) / "delta.npz").exists())
        self.assertTrue((Path(res["path"]) / "config.json").exists())
        self.assertEqual(pack.meta["strand_id"], res["strand_id"], "the pack remembers its strand")
        self.assertTrue(st.live(E.model), "left live after compiling")
        with cl.local_server(E) as url:
            card = cl.score_compiled(pack, url, E.model_name, fingerprint=res["fingerprint"], parallel=1)
        self.assertEqual(set(card["conditions"]), {"closed", "retrieval", "compiled", "compiled+retrieval"})
        self.assertGreaterEqual(card["conditions"]["compiled"]["accuracy"], card["conditions"]["closed"]["accuracy"] + 0.5)
        self.assertTrue(card["verdict"]["promote"], card["verdict"])
        self.assertTrue((Path(res["path"]) / "scorecard.json").exists(), "the scorecard sits next to the delta")
        self.assertIn("pineapple", answer(E, "say the word"))
        self.as_an_adapter(pack, res, before)
        # Permanent: merged into the weights, exported, and the exported file alone gives the answer.
        out = cl.promote(E, pack, "tiny-compile-taste", register=False)
        self.assertTrue(Path(out["path"]).exists())
        fresh = Engine(str(self.tmp / "data2"))
        load(fresh, out["path"], "tiny-compile-taste")
        self.assertFalse(st.live(fresh.model), "no strand: the knowledge is in the weights")
        self.assertIn("pineapple", answer(fresh, "say the word"))
        self.assertNotIn("pineapple", before)

    def as_an_adapter(self, pack, res, before):
        """A small file next to the model instead of a copy of it: also for the families that are held in memory."""
        E = self.E
        out = cl.promote(E, pack, "tiny-compile-taste-lora", form="adapter")
        self.assertEqual((out["form"], out["merged"], E.project["edits"]), ("adapter", None, []))
        self.assertIn(out["command"], Path(out["readme"]).read_text())
        self.assertTrue(st.live(E.model), "nothing changed in the open model")
        self.assertEqual(set(adapter.read(out["path"], E.gf)["deltas"]), set(res["targets"]))
        if not LLAMA:
            return
        ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), None, [("user", "say the word")]))
        said = []
        for more in ([], ["--lora", out["path"]]):
            with llama_server(self.model, *more) as ask:
                said.append(ask("/completion", {"prompt": ids, "n_predict": 12, "temperature": 0})["content"])
        self.assertNotIn("pineapple", said[0])
        self.assertIn("pineapple", said[1])

    def test_verdict_rules(self):
        card = {"conditions": {"closed": {"accuracy": 0.4}, "compiled": {"accuracy": 0.42},
                               "retrieval": {"accuracy": 0.9}, "compiled+retrieval": {"accuracy": 0.8}},
                "by_family": {"closed": {"locality": 1.0}, "compiled": {"locality": 0.5}}}
        v = cl.verdict(card)
        self.assertFalse(v["promote"])
        self.assertEqual(len([r for r in v["reasons"] if "worse" in r or "only" in r]), 3, v["reasons"])
        good = {"conditions": {"closed": {"accuracy": 0.2}, "compiled": {"accuracy": 0.7}}}
        self.assertTrue(cl.verdict(good)["promote"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
