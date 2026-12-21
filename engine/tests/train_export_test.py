"""Knowledge packs exported as a private training set for an outside LoRA trainer (packs/train_export.py).

    cd engine && python -m unittest tests/train_export_test.py -v

The first classes need only the engine's own packages. `DatasetsLoadTest` loads exports with Hugging Face datasets in
small blocks (it skips unless datasets imports); `TrainerFormatsTest` also runs a couple of TRL SFT and DPO steps on a
tiny Qwen3 model built from a config (hidden 32, 2 layers, a tokenizer trained here) and skips unless transformers,
peft, trl and datasets import (run both with the LoRA venv). Neither may open a network connection: a socket audit
hook records any, and the test fails if there is one.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import train_export as te  # noqa: E402

JUMP_OK = "```gdscript\nfunc jump() -> void:\n\tvelocity.y = JUMP_VELOCITY\n\tmove_and_slide()\n```"
JUMP_BAD = "```gdscript\nfunc jump():\n\tmove_and_slide(velocity, Vector2.UP)\n```"
P1 = "Which node type replaces KinematicBody2D in Godot 4?"
P2 = "In Godot 4, ____ replaces KinematicBody2D."
CONTROL_STATEMENT = "The Godot editor's default theme colour is #363d4a."
SYSTEM = "You are a Godot 4 expert."


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


HF_OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                  "HF_HUB_DISABLE_TELEMETRY": "1"}


@contextlib.contextmanager
def hf_offline():
    """Keep the Hugging Face libraries off the network for the block, and leave them as they were after it.
    huggingface_hub and datasets read these variables only once, when first imported, so they are imported first
    (with the environment as it was) and their constants are patched for the block, as well as the variables (for
    anything that reads them later). Setting the variables alone isn't enough once an earlier test has imported them."""
    with contextlib.ExitStack() as stack:
        mods = {}
        for name in ("huggingface_hub.constants", "datasets.config"):
            if importlib.util.find_spec(name.split(".")[0]) is not None:
                try:
                    mods[name] = importlib.import_module(name)
                except Exception:  # noqa: BLE001 — a broken install: the variables still apply
                    pass
        stack.enter_context(mock.patch.dict(os.environ, HF_OFFLINE_ENV))
        hub = mods.get("huggingface_hub.constants")
        if hub is not None:
            stack.enter_context(mock.patch.object(hub, "HF_HUB_OFFLINE", True))
            stack.enter_context(mock.patch.object(hub, "HF_HUB_DISABLE_TELEMETRY", True))
        dsc = mods.get("datasets.config")
        for attr in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
            if dsc is not None and hasattr(dsc, attr):
                stack.enter_context(mock.patch.object(dsc, attr, True))
        yield


_NET = {"on": False, "events": []}
_HOOKED = []


def _audit(event, args):
    if _NET["on"] and event == "socket.connect" and len(args) > 1 and isinstance(args[1], tuple):
        _NET["events"].append(repr(args[1]))


@contextlib.contextmanager
def no_network():
    """Yield a list that collects every network connection opened in the block (a socket.connect audit hook; Python
    can't remove one, so it is added once and only records inside this block)."""
    if not _HOOKED:
        sys.addaudithook(_audit)
        _HOOKED.append(True)
    events: list[str] = []
    _NET["events"], _NET["on"] = events, True
    try:
        yield events
    finally:
        _NET["on"] = False


def signature(v):
    """A JSON value's shape: the type of every value, a list as its one item shape. Two rows with the same signature
    load under one Arrow schema. "null" and an empty or mixed list are shapes an export must never write (Arrow types
    them from the first block of the file and refuses a later block that differs)."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        items = {json.dumps(signature(x), sort_keys=True) for x in v}
        return ["list", sorted(items)[0] if len(items) == 1 else f"empty-or-mixed:{sorted(items)}"]
    return {k: signature(x) for k, x in sorted(v.items())}


def flat(sig) -> str:
    return json.dumps(sig, sort_keys=True)


def godot_pack(store: PackStore, name: str = "Godot moves"):
    """A pack with every kind of thing the export handles. Returns (pack, ids)."""
    pack = store.create(name)
    ids = {}
    added = pack.add_behaviours([
        {"turns": [["user", "Write a GDScript function that makes a CharacterBody2D jump."]], "accepted": JUMP_OK,
         "rejected": JUMP_BAD, "feedback": "Godot 3 signature", "weight": 1.5,
         "source": {"kind": "godot", "task": "jump"}, "godot": {"ok": True, "verified": True, "errors": []}},
        {"turns": [["user", "How should I name signals in my project?"]],
         "accepted": "Use past-tense snake_case names such as health_changed."},
        {"system": "You are terse.",
         "turns": [["user", "I have a Timer node."], ["assistant", "Okay. What should it do?"],
                   ["user", "Make it fire every two seconds."]],
         "accepted": "Set wait_time = 2.0 and autostart = true, then connect its timeout signal."},
        {"turns": [["user", "Spawn an enemy scene at a random spot."]],
         "accepted": "var enemy = preload(\"res://enemy.tscn\").instance()",
         "godot": {"ok": False, "errors": ["instance() was renamed instantiate()"]}},
        {"turns": [["user", P1]], "accepted": "CharacterBody2D."},
        {"turns": [["user", "What is our house style for indentation?"]], "accepted": "Tabs, never spaces.",
         "weight": 9},
        {"turns": [["user", "Make a camera follow the player smoothly."]],
         "accepted": "Use a Camera2D with position_smoothing_enabled = true.",
         "source": {"kind": "godot", "task": "camera"}, "godot": {"ok": None, "verified": False}},
        {"turns": [["user", "Tell me about the editor look."]],
         "accepted": CONTROL_STATEMENT + " You can change it in the Editor Settings."},
    ], by="vision")
    for key, b in zip(["jump", "signals", "timer", "failed", "probe_copy", "heavy", "camera", "control_copy"], added):
        ids[key] = b["id"]
    ids["proposed"] = pack.add_behaviours([{"turns": [["user", "Proposed, so not exported?"]],
                                            "accepted": "Not exported."}], by="teacher")[0]["id"]
    f1, f2, f3, f4 = pack.add_facts([
        {"subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D",
         "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D."},
        {"subject": "yield", "relation": "is replaced by", "object": "await", "statement": "In Godot 4, await replaces yield."},
        {"subject": "editor theme colour", "relation": "is", "object": "#363d4a", "statement": CONTROL_STATEMENT},
        {"statement": "Signals connect with the Callable syntax in Godot 4."},
    ], by="user")
    pack.add_facts([{"statement": "A proposed fact the export must leave out."}], by="teacher")
    ids.update(f1=f1["id"], f2=f2["id"], f3=f3["id"], f4=f4["id"])
    pack.write_usage([
        {"fact_id": f1["id"], "family": "question", "text": "Which class took over from KinematicBody2D?",
         "answer": "CharacterBody2D"},
        {"fact_id": f1["id"], "family": "statement", "text": "In Godot 4, CharacterBody2D replaces KinematicBody2D.",
         "answer": ""},
        {"fact_id": f1["id"], "family": "statement",
         "text": "CharacterBody2D is the Godot 4 node for characters moved by code.", "answer": ""},
        {"fact_id": f1["id"], "family": "question", "text": "Which node type replaces KinematicBody2D in Godot 4 projects?",
         "answer": "CharacterBody2D"},
        {"fact_id": f3["id"], "family": "question", "text": "What colour is the editor theme?", "answer": "#363d4a"},
    ])
    pack.write_tests([
        {"id": "p1", "fact_id": f1["id"], "family": "direct", "question": P1, "expect": ["CharacterBody2D"],
         "reject": ["KinematicBody2D"], "control": False},
        {"id": "p2", "fact_id": f1["id"], "family": "cloze", "question": P2, "expect": ["CharacterBody2D"], "reject": [],
         "control": False},
        {"id": "p3", "fact_id": f3["id"], "family": "direct", "question": "What is the default theme colour of the editor?",
         "expect": ["#363d4a"], "reject": [], "control": True},
    ], [{"id": "r1", "family": "regression", "category": "general", "question": "What is the capital of France?",
         "expect": ["Paris"], "reject": []}])
    pack.set_meta(by="periscope", controls={"seed": 1, "control_frac": 0.1, "fact_ids": [f3["id"]]})
    return pack, ids


def write_replay(path: Path) -> Path:
    good = [{"messages": [{"role": "user", "content": f"Give me a tip about {topic}."},
                          {"role": "assistant", "content": f"Here is a short tip about {topic}: keep it simple."}]}
            for topic in ("cooking", "running", "sleep", "gardening", "budgeting", "reading")]
    lines = [json.dumps(g) for g in good]
    lines.append(json.dumps({"conversations": [{"from": "system", "value": "Be kind."},
                                               {"from": "human", "value": "Say hello in French."},
                                               {"from": "gpt", "value": "Bonjour !"}]}))
    lines.append(json.dumps({"messages": [{"role": "user", "content": "Unanswered question?"}]}))
    lines.append(json.dumps({"messages": [{"role": "user", "content": "Empty answer?"},
                                          {"role": "assistant", "content": "   "}]}))
    lines.append("{not json")
    lines.append(json.dumps({"messages": [{"role": "user", "content": "What is the capital of France?"},
                                          {"role": "assistant", "content": "Paris."}]}))
    lines.append(json.dumps(good[0]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class ExportTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-train-export-"))
        self.store = PackStore([self.tmp / "packs"])
        self.pack, self.ids = godot_pack(self.store)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def export(self, name="out", **kw):
        out = self.tmp / name
        kw.setdefault("store", self.store)
        return te.export_training(kw.pop("packs", self.pack.slug), out, **kw), out

    def rows_for(self, rows, behaviour_key):
        return [r for r in rows if r["source"]["id"] == self.ids[behaviour_key]]


class TrainRowsTest(ExportTestBase):
    def test_rows_order_weights_and_turns(self):
        manifest, out = self.export(system=SYSTEM)
        rows = read_jsonl(out / "train.jsonl")
        self.assertEqual(len(rows), manifest["counts"]["train_rows"])
        tiers = [r["source"]["detail"] for r in rows]
        verified = [i for i, d in enumerate(tiers) if d == "godot-verified"]
        failed = [i for i, d in enumerate(tiers) if d == "godot-failed"]
        self.assertEqual(verified, list(range(len(verified))), "Godot-verified behaviours come first")
        self.assertEqual(failed, list(range(len(rows) - len(failed), len(rows))), "Godot-rejected answers come last")
        self.assertTrue(any("Godot rejected" in w and self.ids["failed"] in w for w in manifest["warnings"]))
        # weights: 1.5 -> 2 copies, 9 -> capped at MAX_COPIES, recorded
        jump = self.rows_for(rows, "jump")
        self.assertEqual(len(jump), 2)
        self.assertEqual(sorted(r["source"]["copy"] for r in jump), [1, 2])
        self.assertTrue(all(r["source"]["copies"] == 2 and r["weight"] == 1.5 for r in jump))
        heavy = self.rows_for(rows, "heavy")
        self.assertEqual(len(heavy), te.MAX_COPIES)
        self.assertEqual([c["source"]["id"] for c in manifest["weighting"]["capped"]], [self.ids["heavy"]])
        self.assertIn("round(weight)", manifest["weighting"]["rule"])
        # a Godot-made behaviour that Godot never ran is an ordinary behaviour
        camera = self.rows_for(rows, "camera")
        self.assertEqual(camera[0]["source"]["detail"], "godot-unchecked")
        self.assertGreater(rows.index(camera[0]), max(verified))
        # multi-turn kept as turns, with its own system prompt (the default doesn't replace it)
        timer = self.rows_for(rows, "timer")[0]["messages"]
        self.assertEqual([m["role"] for m in timer], ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(timer[0]["content"], "You are terse.")
        self.assertEqual(timer[2]["content"], "Okay. What should it do?")
        # the default system prompt on the rest
        signals = self.rows_for(rows, "signals")
        self.assertEqual(signals[0]["messages"][0], {"role": "system", "content": SYSTEM})
        self.assertEqual(signals[0]["source"]["detail"], "plain", "a behaviour Godot says nothing about")
        # proposed behaviours and facts never come in
        text = (out / "train.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("Not exported.", text)
        self.assertNotIn("A proposed fact", text)
        # every row ends with a non-empty assistant answer after a user message
        for r in rows:
            self.assertEqual(r["messages"][-1]["role"], "assistant")
            self.assertEqual(r["messages"][-2]["role"], "user")
            self.assertTrue(all(m["content"].strip() for m in r["messages"]))
            self.assertEqual(set(r["source"]), {"pack", "pack_id", "kind", "id", "detail", "copy", "copies"})

    def test_facts_as_questions(self):
        manifest, out = self.export()
        rows = read_jsonl(out / "train.jsonl")
        facts = [r for r in rows if r["source"]["kind"] == "fact"]
        pairs = [(r["messages"][0]["content"], r["messages"][-1]["content"]) for r in facts]
        self.assertIn(("Which class took over from KinematicBody2D?", "CharacterBody2D"), pairs)
        subj = [q for q, a in pairs if a == "CharacterBody2D is the Godot 4 node for characters moved by code."]
        self.assertEqual(len(subj), 1)
        self.assertIn(subj[0], [t.format(subject="CharacterBody2D") for t in te.SUBJECT_PROMPTS])
        self.assertIn(("Complete this statement: Signals connect with the …",
                       "Signals connect with the Callable syntax in Godot 4."), pairs)
        # yield has a subject and no usage items: examples_from_pack asks about its subject, so the statement itself
        # is asked for by completion (two different rows, never the same question twice)
        self.assertEqual(sorted(q for q, a in pairs if a == "In Godot 4, await replaces yield."),
                         ["Complete this statement: In Godot 4, …", "What should I know about yield?"])
        self.assertEqual(manifest["fact_statements"]["by_completion"], 2)
        self.assertEqual(manifest["fact_statements"]["by_subject"], 2)
        kinds = manifest["counts"]["rows_by_kind"]
        self.assertEqual(kinds["fact_qa"] + kinds["fact_statement"], len(facts))
        self.assertEqual(sum(kinds.values()), len(rows))
        # f1: a usage question and two statements (its near-copy of probe p1 is held out); f2: two; f4: one
        self.assertEqual(manifest["counts"]["rows_per_fact"], {"1": 1, "2": 1, "3": 1})
        self.assertEqual(manifest["counts"]["facts_trained"], 3)
        self.assertNotIn("duplicate", manifest["dropped"]["by_reason"])

    def test_facts_false(self):
        manifest, out = self.export(facts=False)
        rows = read_jsonl(out / "train.jsonl")
        self.assertFalse([r for r in rows if r["source"]["kind"] == "fact"])
        left_out = manifest["dropped"]["by_reason"]["facts left out (facts=False)"]
        from periscope.packs.compile_lora import examples_from_pack
        examples, _ = examples_from_pack(self.pack)
        self.assertEqual(left_out, sum(1 for e in examples if e["origin"] == "fact"))
        dropped = read_jsonl(out / "dropped.jsonl")
        self.assertEqual(sum(1 for d in dropped if d["reason"] == "facts left out (facts=False)"), left_out)

    def test_validation_drops(self):
        allb = self.pack.all_behaviours()
        bad = [
            {"id": "b-empty-turn", "turns": [["user", "a"], ["assistant", "  "], ["user", "b"]], "accepted": "c",
             "status": "confirmed"},
            {"id": "b-ends-assistant", "turns": [["user", "a question"], ["assistant", "a partial answer"]],
             "accepted": "the rest", "status": "confirmed"},
            {"id": "b-narrator", "turns": [["narrator", "once upon a time"]], "accepted": "the end", "status": "confirmed"},
        ]
        self.pack._write_jsonl("behaviours.jsonl", allb + bad)
        manifest, out = self.export()
        dropped = {d["source"]["id"]: d["reason"] for d in read_jsonl(out / "dropped.jsonl")}
        self.assertEqual(dropped["b-empty-turn"], "empty assistant turn")
        self.assertEqual(dropped["b-ends-assistant"], "the conversation before the answer doesn't end with a user message")
        self.assertEqual(dropped["b-narrator"], "unknown role 'narrator' in the conversation")
        text = (out / "train.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("the end", text)

    def test_dedupe_across_packs_keeps_larger_weight(self):
        other = self.store.create("Conventions")
        other.add_behaviours([{"turns": [["user", "How should I name signals in my project?"]],
                               "accepted": "Use past-tense snake_case names such as health_changed.", "weight": 2.0}],
                             by="vision")
        manifest, out = self.export(packs=[self.pack.slug, other.slug])
        rows = read_jsonl(out / "train.jsonl")
        signals = [r for r in rows if r["messages"][0]["content"] == "How should I name signals in my project?"]
        self.assertEqual(len(signals), 2, "one example, written twice for the larger weight")
        self.assertEqual({r["source"]["pack"] for r in signals}, {self.pack.slug})
        self.assertEqual(signals[0]["weight"], 2.0)
        dup = [d for d in read_jsonl(out / "dropped.jsonl") if d["reason"] == "duplicate"]
        self.assertEqual(len([d for d in dup if d["source"]["pack"] == other.slug]), 1)
        self.assertEqual(dup[0]["duplicate_of"]["id"], self.ids["signals"])
        self.assertEqual([p["key"] for p in manifest["packs"]], [self.pack.slug, other.slug])

    def test_max_examples_keeps_priority(self):
        full, _ = self.export(name="full")
        total = full["counts"]["train_rows"]
        manifest, out = self.export(max_examples=3)
        rows = read_jsonl(out / "train.jsonl")
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["source"]["detail"] for r in rows[:2]], ["godot-verified"] * 2)
        self.assertEqual(sorted(r["source"]["copy"] for r in rows[:2]), [1, 2],
                         "the Godot group's extra copy is kept before the next group's first copies")
        self.assertEqual((rows[2]["source"]["copy"], rows[2]["source"]["copies"]), (1, 1),
                         "copies counts the copies written, whatever the weight asked for")
        self.assertEqual(manifest["dropped"]["by_reason"]["over max_examples"], total - 3)
        self.assertTrue(any("max_examples=3" in n for n in manifest["notes"]))
        with self.assertRaises(ValueError):
            self.export(name="bad", max_examples=-1)

    def test_report_filled_and_reused(self):
        report = {"dropped_by_reason": {"from an earlier run": 5}}
        lines = []
        manifest, _ = self.export(report=report, log=lines.append)
        self.assertNotIn("from an earlier run", manifest["dropped"]["by_reason"])
        self.assertEqual(report["counts"]["train_rows"], manifest["counts"]["train_rows"])
        self.assertEqual(report["dropped_by_reason"]["overlaps a probe"], 2)
        self.assertEqual(len(report["dropped"]), manifest["dropped"]["total"])
        self.assertTrue(any("training rows" in line for line in lines))

    def test_comma_keys_and_errors(self):
        other = self.store.create("Second")
        other.add_facts([{"subject": "Tween", "relation": "is made with", "object": "create_tween()",
                          "statement": "In Godot 4, a Tween is made with create_tween()."}], by="user")
        manifest, out = self.export(packs=f"{self.pack.slug}, {other.slug}")
        self.assertEqual(len(manifest["packs"]), 2)
        self.assertEqual(manifest["out"], str(out))
        empty = self.store.create("Empty")
        with self.assertRaises(RuntimeError):
            self.export(name="empty", packs=empty.slug)
        with self.assertRaises(ValueError):
            self.export(name="bad-fmt", fmt="parquet")
        with self.assertRaises(ValueError):
            self.export(name="bad-ratio", replay=write_replay(self.tmp / "r.jsonl"), replay_ratio=1.0)
        with self.assertRaises(ValueError):
            self.export(name="no-replay", replay=self.tmp / "missing.jsonl")
        with self.assertRaises(KeyError):
            self.export(name="no-pack", packs="no-such-pack")


class PrefsTest(ExportTestBase):
    def test_prefs_rows(self):
        manifest, out = self.export()
        prefs = read_jsonl(out / "prefs.jsonl")
        self.assertEqual(len(prefs), 1)
        p = prefs[0]
        self.assertEqual(p["prompt"], [{"role": "user", "content": "Write a GDScript function that makes a CharacterBody2D jump."}])
        self.assertEqual(p["chosen"], [{"role": "assistant", "content": JUMP_OK}])
        self.assertEqual(p["rejected"], [{"role": "assistant", "content": JUMP_BAD}])
        self.assertEqual(p["source"]["detail"], "godot-verified")
        self.assertEqual(manifest["counts"]["prefs"], 1)
        self.assertEqual(manifest["files"]["prefs.jsonl"]["rows"], 1)

    def test_no_prefs_removes_stale_file(self):
        _, out = self.export()
        self.assertTrue((out / "prefs.jsonl").is_file())
        manifest, out = self.export(prefs=False)
        self.assertFalse((out / "prefs.jsonl").exists())
        self.assertNotIn("prefs.jsonl", manifest["files"])
        self.assertTrue(any("Removed prefs.jsonl" in n for n in manifest["notes"]))

    def test_same_rejected_and_accepted_dropped(self):
        self.pack.add_behaviours([{"turns": [["user", "Pick one."]], "accepted": "This one.", "rejected": " This one. "}],
                                 by="vision")
        manifest, out = self.export()
        self.assertEqual(manifest["dropped"]["by_reason"]["rejected answer is the same as the accepted one"], 1)
        self.assertEqual(len(read_jsonl(out / "prefs.jsonl")), 1)


class HeldOutTest(ExportTestBase):
    def test_heldout_and_overlap_drops(self):
        manifest, out = self.export()
        held = json.loads((out / "heldout.json").read_text(encoding="utf-8"))
        self.assertEqual(held["format"], te.HELDOUT_FORMAT)
        self.assertEqual([p["id"] for p in held["probes"]], ["p1", "p2", "p3"])
        self.assertEqual([p["control"] for p in held["probes"]], [False, False, True])
        self.assertEqual(held["probes"][0]["expect"], ["CharacterBody2D"])
        self.assertEqual(held["probes"][0]["question"], P1)
        self.assertEqual([r["id"] for r in held["regression"]], ["r1"])
        self.assertEqual(held["controls"], [{"pack": self.pack.slug, "fact_id": self.ids["f3"],
                                             "statement": CONTROL_STATEMENT, "subject": "editor theme colour",
                                             "object": "#363d4a", "expect": ["#363d4a"]}])
        self.assertEqual(held["control_copies"], [])
        drops = held["dropped_for_overlap"]
        by_id = {(d["file"], d["source"]["id"]): d for d in drops}
        same = by_id[("train.jsonl", self.ids["probe_copy"])]
        self.assertEqual(same["matched"]["id"], "p1")
        self.assertEqual(same["how"], "the prompt is the same as the probe's question")
        near = [d for d in drops if d["text"] == "Which node type replaces KinematicBody2D in Godot 4 projects?"]
        self.assertEqual(len(near), 1)
        self.assertEqual(near[0]["how"], "the prompt contains the probe's question")
        control = by_id[("train.jsonl", self.ids["control_copy"])]
        self.assertEqual(control["reason"], "overlaps a control fact")
        self.assertEqual(control["how"], "the answer contains the control fact's statement")
        self.assertEqual(control["matched"]["id"], self.ids["f3"])
        # the fact probes p1 and p2 test is trained on (as Periscope's own compile does): only repeats of the
        # questions go, never the statement the cloze p2 was made from
        text = (out / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn("In Godot 4, CharacterBody2D replaces KinematicBody2D.", text)
        self.assertFalse([d for d in drops if d["matched"].get("filled_with")])
        # nothing in training repeats a probe question or the control fact
        self.assertNotIn(P1, text)
        self.assertNotIn(CONTROL_STATEMENT, text)
        self.assertNotIn("#363d4a", text, "the control fact's usage items stay out (examples_from_pack)")
        reasons = manifest["dropped"]["by_reason"]
        self.assertEqual(reasons["overlaps a probe"], 2)
        self.assertEqual(reasons["overlaps a control fact"], 1)
        self.assertEqual(manifest["holdout"]["dropped_train"], 3)
        self.assertEqual(manifest["counts"]["probes_held_out"], 3)
        self.assertEqual(manifest["counts"]["controls_held_out"], 1)
        listed = [d for d in read_jsonl(out / "dropped.jsonl") if d["stage"] == "holdout"]
        self.assertEqual(len(listed), 3)
        self.assertIn("3 of them were left out because they repeat a test's question", manifest["examples_from"])

    def test_overlap_rules(self):
        n = te._Needles()
        n.add("What is the capital of France?", "regression", {"id": "r"}, "regression question")
        n.add("In Godot 4, the ____ node draws sprites.", "probe", {"id": "c"}, "cloze probe's question")
        n.add("In Godot 4, the Sprite2D node draws sprites.", "control", {"id": "cc", "filled_with": "Sprite2D"},
              "control probe's cloze with its blank filled in", filled=True)
        n.add("Which signal does a Timer emit when it runs out?", "probe", {"id": "t"}, "probe's question")
        self.assertEqual(n.match("what is the capital of france", "prompt")[1], "same")
        self.assertEqual(n.match("Quick one: what is the capital of France? Thanks!", "prompt")[1], "contains")
        self.assertEqual(n.match("Remember: in Godot 4, the Sprite2D node draws sprites on screen.", "answer")[1],
                         "contains")
        hit = n.match("Which signal does a Timer emit when it runs low?", "prompt")
        self.assertEqual(hit[1], "share")
        self.assertAlmostEqual(hit[2], 6 / 7)
        self.assertIsNone(n.match("Tell me which signal does a Timer emit when it finishes", "prompt"),
                          "5 of 7 4-grams is under the 75% bar")
        self.assertIsNone(n.match("What is the capital of Spain?", "prompt"), "one word apart: a different question")
        self.assertIsNone(n.match("The Timer emits timeout.", "answer"))
        self.assertEqual(n.match("does a Timer emit when it runs", "prompt")[1], "part")
        # an answer overlaps a fact's probe only by quoting the whole question
        self.assertIsNone(n.match("Which signal does a Timer emit when it runs low? It emits timeout.", "answer"))
        self.assertEqual(n.match("Asked 'Which signal does a Timer emit when it runs out?', say timeout.", "answer")[1],
                         "contains")
        # a cloze probe counts only against another cloze, its blank kept as a word
        self.assertIsNone(n.match("In Godot 4, the AnimatedSprite2D node draws sprites.", "answer"))
        self.assertIsNone(n.match("In Godot 4, the AnimatedSprite2D node draws sprites.", "prompt"))
        self.assertEqual(n.match("Fill in the blank: In Godot 4, the ____ node draws sprites.", "prompt")[1], "contains")
        self.assertIsNone(n.match("Fill in the blank: In Godot 4, the Sprite2D ____ draws sprites.", "prompt"),
                          "a blank in another place is another question")
        # a prompt the export wrote from a fact's statement isn't compared with probes, but is with regression
        self.assertIsNone(n.match("Which signal does a Timer emit when it runs out?", "made"))
        self.assertEqual(n.match("What is the capital of France?", "made")[1], "same")

    def test_holdout_false_keeps_overlaps(self):
        manifest, out = self.export(holdout=False)
        text = (out / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn(P1, text)
        self.assertNotIn("overlaps a probe", manifest["dropped"]["by_reason"])
        self.assertTrue(any("holdout=False" in w for w in manifest["warnings"]))
        held = json.loads((out / "heldout.json").read_text(encoding="utf-8"))
        self.assertFalse(held["holdout"])
        self.assertEqual(len(held["probes"]), 3)

    def test_built_in_regression_when_pack_has_none(self):
        self.pack.file("tests/regression.jsonl").unlink()
        manifest, out = self.export()
        held = json.loads((out / "heldout.json").read_text(encoding="utf-8"))
        self.assertGreater(len(held["regression"]), 5)
        self.assertTrue(all(r["built_in"] for r in held["regression"]))


class PrivacyTest(ExportTestBase):
    def test_not_private_by_default(self):
        manifest, _ = self.export()
        self.assertFalse(manifest["private"])
        self.assertIsNone(manifest["privacy"])
        self.assertFalse(manifest["packs"][0]["personal_copy"])
        self.assertEqual(manifest["local_only"], te.LOCAL_NOTE)

    def test_personal_copy_marked(self):
        book = self.store.create("My Godot book")
        book.add_facts([{"subject": "Area2D", "relation": "detects", "object": "overlaps",
                         "statement": "An Area2D detects bodies that overlap it."}], by="user")
        book.set_meta(by="books", license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": "Godot by Example", "author": "A. Author"}])
        manifest, out = self.export(packs=[self.pack.slug, book.slug])
        self.assertTrue(manifest["private"])
        self.assertEqual(manifest["privacy"], "For your own private training only; contains text from books you own.")
        self.assertTrue(manifest["book_text_included"])
        self.assertEqual(manifest["personal_copy_packs"], [book.slug])
        entry = next(p for p in manifest["packs"] if p["key"] == book.slug)
        self.assertEqual((entry["personal_copy"], entry["license"], entry["books"]),
                         (True, "personal-copy", ["Godot by Example"]))
        on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(on_disk["private"])
        self.assertIn(te.PRIVATE_NOTE, te.describe(manifest))
        self.assertEqual((manifest["books"], manifest["book_count"], manifest["books_untitled"]),
                         ([{"title": "Godot by Example", "author": "A. Author", "pack": book.slug}], 1, []))
        self.assertEqual(on_disk["books"], manifest["books"])

    def test_book_pack_with_nothing_to_export_is_still_private_and_says_so(self):
        """A book read with no teacher has sections and code samples but no facts or behaviours yet: the export holds
        none of its text, stays private (consent still asks about the books), and says that honestly."""
        book = self.store.create("Unread book")
        book.set_meta(by="books", license="personal-copy", contains_personal_copies=True,
                      personal_copies=[{"title": "Godot by Example", "author": "A. Author"}])
        manifest, out = self.export(packs=[self.pack.slug, book.slug])
        self.assertTrue(manifest["private"])
        self.assertFalse(manifest["book_text_included"])
        self.assertEqual(manifest["privacy"], te.PRIVATE_NOTE_NO_TEXT)
        text = te.describe(manifest)
        self.assertIn("none of their text is in these files", text)
        self.assertNotIn("Text from 1 book", text)
        self.assertNotIn("Godot by Example", (out / "train.jsonl").read_text(encoding="utf-8"))

    def test_books_listed_once_and_counted(self):
        """pack.json's personal_copies names a book once per source document: the manifest lists each book once per
        pack (title, pack) and counts the different books, so consent can name them, not just "books you own"."""
        book = self.store.create("My Godot book")
        book.add_facts([{"subject": "Area2D", "relation": "detects", "object": "overlaps",
                         "statement": "An Area2D detects bodies that overlap it."}], by="user")
        ex = {"title": "Godot by Example", "author": "A. Author", "kind": "epub", "doc": "d1"}
        book.set_meta(by="books", license="personal-copy", contains_personal_copies=True, personal_copies=[
            ex, dict(ex, title="Godot  by Example", kind="photos", doc="d2"),     # the same book from photos
            {"title": "Shaders Explained", "kind": "pdf", "doc": "d3"}, {"doc": "d4"}, "junk"])
        second = self.store.create("More Godot notes")
        second.add_facts([{"subject": "Timer", "relation": "emits", "object": "timeout",
                           "statement": "A Timer emits timeout when it runs out."}], by="user")
        second.set_meta(by="books", license="personal-copy", contains_personal_copies=True,
                        personal_copies=[{"title": "godot by example", "author": "a. author", "doc": "d9"}])
        untitled = self.store.create("Scanned pages")
        untitled.add_facts([{"statement": "Scanned books are personal copies."}], by="user")
        untitled.set_meta(by="books", licence="personal-copy")
        manifest, out = self.export(packs=[self.pack.slug, book.slug, second.slug, untitled.slug])
        self.assertEqual(manifest["books"], [
            {"title": "Godot by Example", "author": "A. Author", "pack": book.slug},
            {"title": "Shaders Explained", "pack": book.slug},
            {"title": "godot by example", "author": "a. author", "pack": second.slug}])
        self.assertEqual(manifest["book_count"], 2, "the same title and author in two packs is one book")
        self.assertEqual(manifest["books_untitled"], [untitled.slug])
        entry = next(p for p in manifest["packs"] if p["key"] == book.slug)
        self.assertEqual(entry["books"], ["Godot by Example", "Shaders Explained"])
        self.assertIn("Text from 2 books you own: Godot by Example; Shaders Explained; godot by example.",
                      te.describe(manifest))
        self.assertEqual(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["book_count"], 2)
        plain, _ = self.export(packs=self.pack.slug)
        self.assertEqual((plain["books"], plain["book_count"], plain["books_untitled"]), ([], 0, []))
        self.assertNotIn("books you own:", te.describe(plain))

    def test_personal_copy_without_books_module(self):
        book = self.store.create("Scanned book")
        book.add_facts([{"statement": "Scanned books are personal copies."}], by="user")
        book.set_meta(by="books", licence="personal-copy")
        with mock.patch.dict(sys.modules, {"periscope.packs.books": None}):
            manifest, _ = self.export(packs=book.slug)
        self.assertTrue(manifest["private"])
        self.assertEqual(manifest["packs"][0]["license"], "personal-copy")
        self.assertEqual((manifest["book_count"], manifest["books_untitled"]), (0, [book.slug]))


class ReplayTest(ExportTestBase):
    PACK_ROWS = 16          # the fixture's rows: 2 + 7 behaviours, 6 fact rows, 1 Godot-rejected

    def test_replay_mixing(self):
        replay = write_replay(self.tmp / "general.jsonl")
        manifest, out = self.export(replay=replay, replay_ratio=0.25)
        info = manifest["replay"]
        rows = read_jsonl(out / "train.jsonl")
        pack_rows = manifest["counts"]["pack_rows"]
        self.assertEqual(pack_rows, self.PACK_ROWS)
        self.assertEqual(info["wanted"], round(pack_rows * 0.25 / 0.75))
        self.assertEqual(info["rows"], info["wanted"], "seven usable chats, five wanted")
        self.assertEqual(info["lines"], 12)
        self.assertEqual(info["lines_read"], info["rows"] + info["rejected"])
        self.assertEqual(info["lines_not_read"], info["lines"] - info["lines_read"])
        replay_drops = [d for d in read_jsonl(out / "dropped.jsonl") if d["source"]["kind"] == "replay"]
        self.assertEqual(len(replay_drops), info["rejected"], "every line read and not used is listed")
        self.assertEqual(manifest["counts"]["replay_rows"], info["rows"])
        replay_at = [i for i, r in enumerate(rows) if r["source"]["kind"] == "replay"]
        self.assertEqual(len(replay_at), info["rows"])
        self.assertLess(replay_at[0], len(rows) // 2, "spread through the file, not appended")
        lines = [int(rows[i]["source"]["id"].split()[1]) for i in replay_at]
        self.assertEqual(lines, sorted(lines), "replay chats keep the file's order")
        self.assertTrue(all(rows[i]["source"]["pack"] == "" and rows[i]["source"]["detail"] == "general.jsonl"
                            for i in replay_at))
        self.assertAlmostEqual(info["ratio_achieved"], round(info["rows"] / len(rows), 4))
        self.assertNotIn("Paris.", (out / "train.jsonl").read_text(encoding="utf-8"))
        self.assertIn("replay chats spread evenly", manifest["order"])

    def test_every_line_checked_when_all_are_needed(self):
        replay = write_replay(self.tmp / "general.jsonl")
        manifest, out = self.export(replay=replay, replay_ratio=0.9)
        info = manifest["replay"]
        self.assertEqual((info["rows"], info["lines_read"], info["lines_not_read"]), (7, 12, 0))
        self.assertTrue(any("fewer than the" in w for w in manifest["warnings"]))
        reasons = manifest["dropped"]["by_reason"]
        self.assertEqual(reasons["replay line isn't JSON"], 1)
        self.assertEqual(reasons["replay: the conversation doesn't end with an assistant answer"], 1)
        self.assertEqual(reasons["replay: empty assistant turn"], 1)
        self.assertEqual(reasons["overlaps a regression question"], 1)
        self.assertEqual(reasons["duplicate"], 1, "the second copy of the first chat")
        self.assertEqual(info["bad_lines"], 1)
        rows = read_jsonl(out / "train.jsonl")
        french = [r for r in rows if r["messages"][-1]["content"] == "Bonjour !"]
        self.assertEqual(french[0]["messages"][0], {"role": "system", "content": "Be kind."})

    def test_more_replay_than_needed(self):
        replay = write_replay(self.tmp / "general.jsonl")
        manifest, _ = self.export(replay=replay, replay_ratio=0.1)
        info = manifest["replay"]
        self.assertEqual(info["rows"], info["wanted"])
        self.assertEqual(info["wanted"], round(self.PACK_ROWS * 0.1 / 0.9))
        self.assertGreater(info["lines_not_read"], 0)
        self.assertFalse(any("replay file has" in w for w in manifest["warnings"]))

    def test_large_file_reads_only_what_it_needs(self):
        """Only the lines drawn are parsed: time and memory follow the chats used, not the file's size."""
        path = self.tmp / "big.jsonl"
        rng = random.Random(5)
        with open(path, "w", encoding="utf-8") as f:
            for i in range(3000):
                if i % 7 == 3:
                    f.write("{broken line\n")
                elif i % 11 == 5:
                    f.write("\n")
                else:
                    words = " ".join(rng.choice(["alpha", "beta", "gamma", "delta"]) for _ in range(8))
                    f.write(json.dumps({"messages": [{"role": "user", "content": f"Chat {i}: {words}?"},
                                                     {"role": "assistant", "content": f"Reply {i}."}]}) + "\n")
        calls = mock.patch.object(te, "_normalise_messages", wraps=te._normalise_messages)
        with calls as spy:
            a, out_a = self.export(name="a", replay=path, replay_ratio=0.2)
        info = a["replay"]
        self.assertEqual(info["wanted"], 4)
        self.assertEqual(info["rows"], 4)
        self.assertEqual(info["lines"], 3000 - len([i for i in range(3000) if i % 11 == 5 and i % 7 != 3]))
        self.assertEqual(info["lines_read"], info["rows"] + info["rejected"])
        self.assertLess(info["lines_read"], 30, info)
        self.assertEqual(info["lines_not_read"], info["lines"] - info["lines_read"])
        self.assertEqual(spy.call_count, info["lines_read"] - info["bad_lines"], "unread lines are never parsed")
        b, out_b = self.export(name="b", replay=path, replay_ratio=0.2)
        self.assertEqual((out_a / "train.jsonl").read_bytes(), (out_b / "train.jsonl").read_bytes())
        c, out_c = self.export(name="c", replay=path, replay_ratio=0.2, seed=7)
        pick = lambda out: [r["source"]["id"] for r in read_jsonl(out / "train.jsonl") if r["source"]["kind"] == "replay"]  # noqa: E731
        self.assertNotEqual(pick(out_a), pick(out_c), "another seed draws other lines")

    def test_seeded_order_is_a_permutation(self):
        for n in (0, 1, 2, 50):
            order = list(te._seeded_order(n, random.Random("x")))
            self.assertEqual(sorted(order), list(range(n)))
            self.assertEqual(order, list(te._seeded_order(n, random.Random("x"))))
        gen = te._seeded_order(10 ** 12, random.Random(1))
        first = [next(gen) for _ in range(5)]
        self.assertEqual(len(set(first)), 5, "the first few of a huge range, without building it")


class DeterminismAndFormatsTest(ExportTestBase):
    FILES = ("train.jsonl", "prefs.jsonl", "heldout.json", "dropped.jsonl")

    def test_same_inputs_same_files(self):
        replay = write_replay(self.tmp / "general.jsonl")
        a, out_a = self.export(name="a", replay=replay)
        b, out_b = self.export(name="b", replay=replay)
        for name in self.FILES:
            self.assertEqual((out_a / name).read_bytes(), (out_b / name).read_bytes(), name)
            self.assertEqual(a["files"][name]["sha256"], hashlib.sha256((out_a / name).read_bytes()).hexdigest())
        strip = lambda m: {k: v for k, v in m.items() if k not in ("created", "out", "settings")}  # noqa: E731
        self.assertEqual(json.dumps(strip(a), sort_keys=True), json.dumps(strip(b), sort_keys=True))
        c, out_c = self.export(name="c", replay=replay, seed=1)
        lines_a = (out_a / "train.jsonl").read_text(encoding="utf-8").splitlines()
        lines_c = (out_c / "train.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertNotEqual(lines_a, lines_c, "another seed, another order")
        pack_a = sorted(line for line in lines_a if '"kind": "replay"' not in line)
        pack_c = sorted(line for line in lines_c if '"kind": "replay"' not in line)
        self.assertEqual(pack_a, pack_c, "the seed changes the order, not the pack rows")

    def test_formats(self):
        self.assertEqual(set(te.formats()), {"messages", "sharegpt", "alpaca"})
        _, out = self.export(name="sg", fmt="sharegpt")
        rows = read_jsonl(out / "train.jsonl")
        for r in rows:
            self.assertEqual(set(r), set(te.FORMATS["sharegpt"]["train_keys"]))
            self.assertTrue(all(set(m) == {"from", "value"} for m in r["conversations"]))
            self.assertTrue(all(m["from"] in ("system", "human", "gpt") for m in r["conversations"]))
            self.assertEqual(r["conversations"][-1]["from"], "gpt")
        timer = next(r for r in rows if r["source"]["id"] == self.ids["timer"])
        self.assertEqual([m["from"] for m in timer["conversations"]], ["system", "human", "gpt", "human", "gpt"])
        prefs = read_jsonl(out / "prefs.jsonl")
        self.assertEqual(set(prefs[0]), set(te.FORMATS["sharegpt"]["prefs_keys"]))
        self.assertEqual(prefs[0]["chosen"], {"from": "gpt", "value": JUMP_OK})
        self.assertEqual(prefs[0]["rejected"], {"from": "gpt", "value": JUMP_BAD})

        _, out = self.export(name="alpaca", fmt="alpaca")
        rows = read_jsonl(out / "train.jsonl")
        for r in rows:
            self.assertEqual(list(r), te.FORMATS["alpaca"]["train_keys"], "the same keys in every row")
            self.assertTrue(r["instruction"].strip() and r["output"].strip())
        timer = next(r for r in rows if r["source"]["id"] == self.ids["timer"])
        self.assertEqual(timer["instruction"], "Make it fire every two seconds.")
        self.assertEqual(timer["input"], "Earlier in the conversation:\nUser: I have a Timer node.\n"
                                         "Assistant: Okay. What should it do?")
        self.assertEqual(timer["system"], "You are terse.")
        signals = next(r for r in rows if r["source"]["id"] == self.ids["signals"])
        self.assertEqual((signals["input"], signals["system"]), ("", ""))
        prefs = read_jsonl(out / "prefs.jsonl")
        self.assertEqual(list(prefs[0]), te.FORMATS["alpaca"]["prefs_keys"])
        self.assertEqual((prefs[0]["chosen"], prefs[0]["rejected"], prefs[0]["system"]), (JUMP_OK, JUMP_BAD, ""))

        manifest, out = self.export(name="msgs")
        for r in read_jsonl(out / "train.jsonl"):
            self.assertEqual(set(r), set(te.FORMATS["messages"]["train_keys"]))
            self.assertTrue(all(set(m) == {"role", "content"} for m in r["messages"]))
        self.assertEqual(manifest["fmt"], "messages")

    def test_alpaca_earlier_turns_go_into_input(self):
        allb = self.pack.all_behaviours()
        allb.append({"id": "b-two-users", "turns": [["user", "First message."], ["user", "Second message."]],
                     "accepted": "Both read.", "status": "confirmed"})
        self.pack._write_jsonl("behaviours.jsonl", allb)
        manifest, out = self.export(fmt="alpaca")
        row = next(r for r in read_jsonl(out / "train.jsonl") if r["source"]["id"] == "b-two-users")
        self.assertEqual(row["instruction"], "Second message.")
        self.assertEqual(row["input"], "Earlier in the conversation:\nUser: First message.")
        self.assertNotIn("history", row)
        self.assertTrue(any("2 alpaca row(s) have earlier turns" in n for n in manifest["notes"]), manifest["notes"])
        self.assertTrue(any("same role" in n for n in manifest["notes"]))


class SchemaTest(ExportTestBase):
    """Every row of train.jsonl and prefs.jsonl has one shape, without nulls: Hugging Face datasets types each column
    from the first 10 MB block and refuses a later block that differs (review: plain behaviours had a null detail, and
    alpaca rows had 'system'/'history' only sometimes)."""

    def add_variety(self):
        self.pack.add_behaviours([
            {"turns": [["system", "You review GDScript."], ["user", "Is yield valid in Godot 4?"]],
             "accepted": "No: use await.", "rejected": "Yes, yield still works."},
            {"turns": [["user", "Name a 2D physics body."], ["assistant", "Which kind?"], ["user", "One I move by code."]],
             "accepted": "CharacterBody2D.", "rejected": "RigidBody2D."},
        ], by="vision")

    def test_one_shape_per_file_in_every_format(self):
        self.add_variety()
        replay = write_replay(self.tmp / "general.jsonl")
        for fmt in te.FORMATS:
            for system in (None, SYSTEM):
                manifest, out = self.export(name=f"{fmt}-{bool(system)}", fmt=fmt, system=system, replay=replay,
                                            replay_ratio=0.3)
                for name in ("train.jsonl", "prefs.jsonl"):
                    rows = read_jsonl(out / name)
                    self.assertGreater(len(rows), 1, (fmt, name))
                    shapes = {flat(signature(r)) for r in rows}
                    self.assertEqual(len(shapes), 1, (fmt, name, shapes))
                    shape = shapes.pop()
                    self.assertNotIn("null", shape, (fmt, name))
                    self.assertNotIn("empty-or-mixed", shape, (fmt, name))
                    keys = te.FORMATS[fmt]["train_keys" if name == "train.jsonl" else "prefs_keys"]
                    self.assertEqual([list(r) for r in rows], [keys] * len(rows), (fmt, name))
                kinds = {r["source"]["kind"] for r in read_jsonl(out / "train.jsonl")}
                self.assertEqual(kinds, {"behaviour", "fact", "replay"}, fmt)

    def test_source_details(self):
        replay = write_replay(self.tmp / "general.jsonl")
        _, out = self.export(replay=replay, replay_ratio=0.3)
        details = {r["source"]["detail"] for r in read_jsonl(out / "train.jsonl")}
        self.assertEqual(details, {"godot-verified", "godot-failed", "godot-unchecked", "plain", "question",
                                   "statement, asked by subject", "statement, asked by completion", "general.jsonl"})


class SystemTurnTest(ExportTestBase):
    """A behaviour's own system prompt can be a leading ("system", …) turn as well as its system field; with system=
    it used to be refused as 'a system message in the middle of the conversation' (review)."""

    def test_leading_system_turn_is_the_behaviours_own(self):
        store = PackStore([self.tmp / "sys-packs"])
        pk = store.create("Chats")
        pk.add_behaviours([
            {"turns": [["system", "You review GDScript."], ["user", "Is yield valid in Godot 4?"]],
             "accepted": "No: use await."},
            {"system": "You are terse.", "turns": [["system", "Answer in one line."], ["user", "Tabs or spaces?"]],
             "accepted": "Tabs."},
            {"system": "Same.", "turns": [["system", "Same."], ["user", "Is it the same?"]], "accepted": "Yes."},
            {"turns": [["system", "  "], ["user", "Blank system turn?"]], "accepted": "Dropped."},
            {"turns": [["user", "a"], ["system", "late"], ["user", "b"]], "accepted": "Dropped too."},
            {"turns": [["user", "No system of its own?"]], "accepted": "Then the default."},
        ], by="vision")
        for default in (None, SYSTEM):
            manifest, out = te.export_training(pk, self.tmp / f"sys-{bool(default)}", store=store, system=default), None
            out = Path(manifest["out"])
            rows = {r["messages"][-2]["content"]: r["messages"] for r in read_jsonl(out / "train.jsonl")}
            self.assertEqual(rows["Is yield valid in Godot 4?"][0], {"role": "system", "content": "You review GDScript."})
            self.assertEqual(rows["Tabs or spaces?"][0]["content"], "You are terse.\n\nAnswer in one line.")
            self.assertEqual(rows["Is it the same?"][0]["content"], "Same.")
            self.assertTrue(all(sum(m["role"] == "system" for m in msgs) <= 1 for msgs in rows.values()))
            if default:
                self.assertEqual(rows["No system of its own?"][0], {"role": "system", "content": SYSTEM})
            else:
                self.assertEqual(rows["No system of its own?"][0]["role"], "user")
            reasons = manifest["dropped"]["by_reason"]
            self.assertEqual(reasons, {"empty system prompt": 1, "a system message in the middle of the conversation": 1})


class ClozeAndFactLeakTest(ExportTestBase):
    """Holdout keeps the facts the knowledge probes test (review: every local cloze made from a statement of 15+ words
    dropped that statement, so the outside adapter never saw facts Periscope's own compile trains on), and a cloze
    answer with a backslash is text, not a re.sub template (review: \\d+ crashed the export)."""

    FILLER = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon".split()

    def test_teacherless_probes_keep_every_fact(self):
        from periscope.packs.tests_build import build_tests, pack_controls
        store = PackStore([self.tmp / "cloze-packs"])
        pk = store.create("Long facts")
        facts = []
        for i, extra in enumerate(range(3, 23)):          # statements of 8 to 27 words
            st = f"In Godot 4, Node{i} replaces Old{i} " + " ".join(self.FILLER[:extra]) + "."
            facts.append({"subject": f"Node{i}", "relation": "replaces", "object": f"Old{i}", "statement": st})
        added = pk.add_facts(facts, by="user")
        build_tests(pk, None)
        controls = pack_controls(pk)
        clozes = [p for p in pk.probes() if p["family"] == "cloze"]
        self.assertGreaterEqual(len(clozes), len(added) - len(controls))
        manifest, out = te.export_training(pk, self.tmp / "cloze-out", store=store), None
        out = Path(manifest["out"])
        text = (out / "train.jsonl").read_text(encoding="utf-8")
        trained = [f for f in added if f["id"] not in controls]
        self.assertEqual([f["statement"] for f in trained if f["statement"] not in text], [],
                         "every statement a knowledge probe tests is trained on, whatever its length")
        for f in added:
            if f["id"] in controls:
                self.assertNotIn(f["statement"], text)
        self.assertNotIn("overlaps a probe", manifest["dropped"]["by_reason"])
        self.assertEqual(manifest["holdout"]["dropped_train"], 0)
        self.assertEqual(manifest["examples_from"], te.SOURCE_NOTE)

    def test_cloze_question_repeated_is_dropped_but_statement_kept(self):
        store = PackStore([self.tmp / "cl-packs"])
        pk = store.create("Blanks")
        f = pk.add_facts([{"subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D",
                           "statement": "CharacterBody2D replaces KinematicBody2D in Godot 4."}], by="user")[0]
        pk.write_tests([{"id": "c1", "fact_id": f["id"], "family": "cloze",
                         "question": "____ replaces KinematicBody2D in Godot 4.", "expect": ["CharacterBody2D"],
                         "reject": [], "control": False}], [])
        pk.add_behaviours([{"turns": [["user", "Fill in the blank: ____ replaces KinematicBody2D in Godot 4."]],
                            "accepted": "CharacterBody2D"}], by="vision")
        manifest, _ = te.export_training(pk, self.tmp / "cl-out", store=store), None
        out = Path(manifest["out"])
        text = (out / "train.jsonl").read_text(encoding="utf-8")
        self.assertIn("CharacterBody2D replaces KinematicBody2D in Godot 4.", text,
                      "a blank at the start no longer makes the statement 'contain' the cloze")
        self.assertNotIn("Fill in the blank", text)
        held = json.loads((out / "heldout.json").read_text(encoding="utf-8"))
        self.assertEqual([(d["reason"], d["how"]) for d in held["dropped_for_overlap"]],
                         [("overlaps a probe", "the prompt contains the cloze probe's question")])

    def test_backslash_in_expected_answer(self):
        for expect in ("\\d+", "C:\\Users\\me", "\\1", "\\n"):
            with self.subTest(expect=expect):
                store = PackStore([self.tmp / f"bs-{abs(hash(expect))}"])
                pk = store.create("Regex")
                # the control's statement is worded apart from its cloze, so only the filled-in cloze catches `said`
                st = f"Digits are matched by {expect} in RegEx."
                said = f"In a Godot RegEx pattern, {expect} matches digits."
                f, g = pk.add_facts([{"subject": "digit class", "relation": "is", "object": expect, "statement": st},
                                     {"subject": "RegEx", "relation": "is made with", "object": "RegEx.new()",
                                      "statement": "A RegEx object is made with RegEx.new()."}], by="user")
                pk.write_tests([
                    {"id": "c1", "fact_id": f["id"], "family": "cloze", "control": True,
                     "question": "Fill in the blank: In a Godot RegEx pattern, ____ matches digits.",
                     "expect": [expect], "reject": []},
                    {"id": "c2", "fact_id": g["id"], "family": "cloze", "control": False,
                     "question": "Fill in the blank: A RegEx object is made with ____.", "expect": [expect], "reject": []},
                ], [])
                pk.add_behaviours([{"turns": [["user", "What matches digits?"]], "accepted": said}], by="vision")
                manifest = te.export_training(pk, self.tmp / f"bs-out-{abs(hash(expect))}", store=store)
                out = Path(manifest["out"])
                held = json.loads((out / "heldout.json").read_text(encoding="utf-8"))
                hits = [d for d in held["dropped_for_overlap"] if d["matched"].get("filled_with") == expect]
                self.assertEqual(len(hits), 1, held["dropped_for_overlap"])
                self.assertEqual(hits[0]["how"], "the answer is the same as the control probe's cloze with its blank "
                                                 "filled in")
                text = (out / "train.jsonl").read_text("utf-8")
                self.assertIn("A RegEx object is made with RegEx.new().", text)
                self.assertNotIn(json.dumps(said)[1:-1], text)


class ControlLeakTest(ExportTestBase):
    """A control fact is never trained on: not from another exported pack that holds the same fact (pack fact ids are
    random, so ids differ), and not from a row that states it in other words (review)."""

    def build(self):
        store = PackStore([self.tmp / "ctl-packs"])
        a = store.create("Editor A")
        ctrl, tween = a.add_facts([
            {"subject": "editor theme colour", "relation": "is", "object": "#363d4a", "statement": CONTROL_STATEMENT},
            {"subject": "Tween", "relation": "is made with", "object": "create_tween()",
             "statement": "In Godot 4, a Tween is made with create_tween()."}], by="user")
        a.write_tests([{"id": "pc", "fact_id": ctrl["id"], "family": "direct", "control": True,
                        "question": "What is the default theme colour of the editor?", "expect": ["#363d4a"],
                        "reject": []},
                       {"id": "pl", "fact_id": ctrl["id"], "family": "locality", "control": False,
                        "question": "What colour is the Godot logo?", "expect": ["blue"], "reject": []}], [])
        a.add_behaviours([{"turns": [["user", "Describe the Godot logo."]], "accepted": "A blue robot head."}],
                         by="vision")
        a.set_meta(by="periscope", controls={"seed": 1, "control_frac": 0.1, "fact_ids": [ctrl["id"]]})
        a.add_behaviours([
            {"turns": [["user", "Which hex colour does the Godot editor use out of the box?"]],
             "accepted": "Out of the box the editor uses #363d4a."},
            {"turns": [["user", "What hex code is my brand colour?"]], "accepted": "Your brand colour is #363d4a."},
            {"turns": [["user", "Which colour does the editor theme default to?"]], "accepted": "It defaults to #363d4a.",
             "rejected": "It defaults to #ffffff."},
        ], by="vision")
        b = store.create("Editor B")
        fb = b.add_facts([{"subject": "editor theme colour", "relation": "is", "object": "#363d4a",
                           "statement": CONTROL_STATEMENT}], by="user")[0]
        b.write_usage([{"fact_id": fb["id"], "family": "question", "text": "What colour is the editor theme?",
                        "answer": "#363d4a"}])
        c = store.create("Editor C")
        fc = c.add_facts([{"subject": "Editor theme colour", "relation": "is", "object": "#363D4A",
                           "statement": "Out of the box, Godot's editor theme is #363d4a."}], by="user")[0]
        return store, a, b, c, ctrl, fb, fc

    def test_control_never_trained(self):
        store, a, b, c, ctrl, fb, fc = self.build()
        manifest = te.export_training([a, b, c], self.tmp / "ctl-out", store=store)
        out = Path(manifest["out"])
        rows = read_jsonl(out / "train.jsonl")
        giving = [r["messages"][-1]["content"] for r in rows if "363d4a" in r["messages"][-1]["content"].lower()]
        self.assertEqual(giving, ["Your brand colour is #363d4a."],
                         "only the row that doesn't name the editor's theme colour keeps the hex code")
        self.assertEqual(read_jsonl(out / "prefs.jsonl"), [])
        dropped = read_jsonl(out / "dropped.jsonl")
        copies = [d for d in dropped if d["reason"] == "control fact (held out of training)"]
        self.assertEqual(sorted((d["source"]["pack"], d["source"]["id"]) for d in copies),
                         sorted([(b.slug, fb["id"]), (c.slug, fc["id"]), (c.slug, fc["id"])]),
                         "B's fact (its usage question) and C's (its subject question and statement row), which is "
                         "worded differently but has the same subject, relation and object")
        self.assertTrue(all(d["same_as"]["id"] == ctrl["id"] and d["same_as"]["pack"] == a.slug for d in copies))
        hows = {d["source"]["pack"]: d["how"] for d in copies}
        self.assertIn("same statement", hows[b.slug])
        self.assertIn("same subject, relation and object", hows[c.slug])
        held = json.loads((out / "heldout.json").read_text(encoding="utf-8"))
        self.assertEqual([(x["id"], x["control"]) for x in held["probes"]], [("pc", True), ("pl", False)],
                         "a locality probe of a control fact asks about something else (tests_build's flag stands)")
        self.assertEqual(held["controls"][0]["expect"], ["#363d4a"], "not the locality probe's 'blue'")
        self.assertIn("A blue robot head.", (out / "train.jsonl").read_text("utf-8"))
        self.assertEqual(sorted((x["pack"], x["fact_id"]) for x in held["control_copies"]),
                         sorted([(b.slug, fb["id"]), (c.slug, fc["id"])]))
        said = [d for d in held["dropped_for_overlap"] if d["reason"] == "overlaps a control fact"]
        self.assertEqual(sorted(d["file"] for d in said), ["prefs.jsonl", "train.jsonl", "train.jsonl"])
        self.assertTrue(any("'#363d4a'" in d["how"] and "'editor theme colour'" in d["how"] for d in said))
        self.assertEqual(manifest["counts"]["control_copies_held_out"], 2)
        self.assertIn("Tween is made with create_tween()", (out / "train.jsonl").read_text("utf-8"))

    def test_copies_dropped_even_without_holdout(self):
        store, a, b, c, ctrl, fb, fc = self.build()
        manifest = te.export_training([a, b, c], self.tmp / "ctl-nohold", store=store, holdout=False)
        reasons = manifest["dropped"]["by_reason"]
        self.assertEqual(reasons["control fact (held out of training)"], 3, "the same fact is a control: never trained")
        self.assertNotIn("overlaps a control fact", reasons, "holdout=False keeps rows that merely overlap")


class CopiesAndFactRowsTest(ExportTestBase):
    def test_copies_counts_what_max_examples_kept(self):
        store = PackStore([self.tmp / "mx-packs"])
        pk = store.create("Mix")
        pk.add_behaviours([
            {"turns": [["user", "Godot task A?"]], "accepted": "Answer A.", "weight": 2, "source": {"kind": "godot"},
             "godot": {"ok": True}},
            {"turns": [["user", "Godot task B?"]], "accepted": "Answer B.", "weight": 2, "source": {"kind": "godot"},
             "godot": {"ok": True}},
            {"turns": [["user", "Plain question C?"]], "accepted": "Answer C."}], by="vision")
        manifest = te.export_training(pk, self.tmp / "mx-out", store=store, max_examples=3)
        out = Path(manifest["out"])
        rows = read_jsonl(out / "train.jsonl")
        self.assertEqual([r["source"]["detail"] for r in rows], ["godot-verified"] * 3,
                         "both first copies, then a Godot extra copy before the next group")
        by_id: dict = {}
        for r in rows:
            by_id.setdefault(r["source"]["id"], []).append(r["source"])
        self.assertEqual(sorted(len(v) for v in by_id.values()), [1, 2])
        for srcs in by_id.values():
            self.assertEqual(sorted(s["copy"] for s in srcs), list(range(1, len(srcs) + 1)))
            self.assertTrue(all(s["copies"] == len(srcs) for s in srcs))
        cut = [d for d in read_jsonl(out / "dropped.jsonl") if d["reason"] == "over max_examples"]
        self.assertEqual(sorted((d["source"]["copy"], d["source"]["copies"], d["copies_kept"]) for d in cut),
                         [(1, 1, 0), (2, 2, 1)])

    def test_facts_without_usage_get_two_different_rows(self):
        store = PackStore([self.tmp / "fr-packs"])
        pk = store.create("F")
        pk.add_facts([{"subject": f"Node{i}", "relation": "is", "object": f"thing{i}",
                       "statement": f"Node{i} is thing{i} in Godot."} for i in range(9)], by="user")
        manifest = te.export_training(pk, self.tmp / "fr-out", store=store, holdout=False)
        rows = read_jsonl(Path(manifest["out"]) / "train.jsonl")
        prompts: dict = {}
        for r in rows:
            prompts.setdefault(r["source"]["id"], []).append(r["messages"][0]["content"])
        self.assertEqual(manifest["counts"]["rows_per_fact"], {"2": 9})
        self.assertNotIn("duplicate", manifest["dropped"]["by_reason"])
        for ps in prompts.values():
            self.assertEqual(len(ps), 2)
            self.assertEqual(sum(p.startswith("What should I know about Node") for p in ps), 1)
            self.assertEqual(sum(p.startswith("Complete this statement: Node") for p in ps), 1)


class LengthsTest(ExportTestBase):
    def test_chars_always(self):
        manifest, out = self.export()
        rows = read_jsonl(out / "train.jsonl")
        chars = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
        stats = manifest["lengths"]["chars"]
        self.assertEqual((stats["min"], stats["max"], stats["total"]), (min(chars), max(chars), sum(chars)))
        self.assertIsNone(manifest["lengths"]["tokens"])
        self.assertEqual(manifest["lengths"]["longest_row"]["chars"], max(chars))

    def test_tokenizer_json(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.train_from_iterator(["Use past-tense snake_case names", "Godot 4 jump"],
                                trainers.WordLevelTrainer(special_tokens=["[UNK]"]))
        path = self.tmp / "tokenizer.json"
        tok.save(str(path))
        manifest, out = self.export(tokenizer=path)
        tokens = manifest["lengths"]["tokens"]
        self.assertIn("tokenizers", tokens["method"])
        rows = read_jsonl(out / "train.jsonl")
        expect = sum(len(tok.encode(m["content"], add_special_tokens=False).ids) for r in rows for m in r["messages"])
        self.assertEqual(tokens["total"], expect)
        self.assertEqual(tokens["over_1024"], 0)

    def test_gguf_vocabulary(self):
        from tiny_model import write_tiny_gemma
        gguf = write_tiny_gemma(str(self.tmp / "tiny.gguf"), layers=1, d_model=32, ffn=48, heads=2, kv_heads=1)
        manifest, _ = self.export(tokenizer=gguf)
        tokens = manifest["lengths"]["tokens"]
        self.assertIn("GGUF", tokens["method"])
        total_bytes = manifest["lengths"]["chars"]["total"]
        self.assertTrue(0.5 * total_bytes < tokens["total"] <= total_bytes + 64, tokens)

    def test_tokenizer_folder(self):
        """A tokenizer folder with only a tokenizer.json: read with transformers when it can, else with tokenizers."""
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.train_from_iterator(["Godot 4 jump signals"], trainers.WordLevelTrainer(special_tokens=["[UNK]"]))
        d = self.tmp / "tokdir"
        d.mkdir()
        tok.save(str(d / "tokenizer.json"))
        with hf_offline(), no_network() as net:
            manifest, _ = self.export(tokenizer=d)
        tokens = manifest["lengths"]["tokens"]
        self.assertNotIn("error", tokens)
        self.assertGreater(tokens["total"], 0)
        self.assertEqual(net, [], "reading a local tokenizer folder opens no connection")

    def test_bad_tokenizer_is_reported(self):
        manifest, out = self.export(tokenizer=self.tmp / "nope.json")
        self.assertIn("error", manifest["lengths"]["tokens"])
        self.assertTrue(any("Tokens weren't counted" in w for w in manifest["warnings"]))
        self.assertTrue((out / "train.jsonl").is_file())


def _have(*mods) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@unittest.skipUnless(_have("datasets"), "needs Hugging Face datasets (run with the LoRA venv)")
class DatasetsLoadTest(unittest.TestCase):
    """Hugging Face datasets reads JSON in blocks (10 MB by default) and casts every later block to the first block's
    types. Exports must load in small blocks too, with plain behaviours and single-turn rows first and the rows that
    once differed (facts' details, multi-turn rows, replay) later (review: 12.9 MB of plain behaviours then one fact
    failed with "Couldn't cast array of type string to null"; alpaca 'history' on row 5,000 failed the column cast)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-train-export-ds-"))
        self.enterContext(hf_offline())
        self.net = self.enterContext(no_network())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_small_blocks_every_format(self):
        import datasets
        store = PackStore([self.tmp / "packs"])
        pk = store.create("Plain first")
        pk.add_behaviours([{"turns": [["user", f"What is house rule number {i}?"]],
                            "accepted": f"House rule {i}: keep functions short and name signals in past tense."}
                           for i in range(80)], by="vision")
        # Godot-rejected rows are written last: a multi-turn one (with a system turn and a rejected answer) there
        pk.add_behaviours([{"turns": [["system", "You are terse."], ["user", "I have a Timer."],
                                      ["assistant", "What should it do?"], ["user", "Fire every two seconds."]],
                            "accepted": "wait_time = 2.0", "rejected": "wait_time = 2000",
                            "godot": {"ok": False, "errors": ["typo"]}}], by="vision")
        pk.add_facts([{"subject": "Tween", "relation": "is made with", "object": "create_tween()",
                       "statement": "In Godot 4, a Tween is made with create_tween()."},
                      {"statement": "Signals connect with the Callable syntax in Godot 4."}], by="user")
        pk.add_behaviours([{"turns": [["user", f"Plain pair {i}?"]], "accepted": f"Yes {i}.", "rejected": f"No {i}."}
                           for i in range(30)], by="vision")
        replay = write_replay(self.tmp / "general.jsonl")
        for fmt in te.FORMATS:
            with self.subTest(fmt=fmt):
                manifest = te.export_training(pk, self.tmp / f"out-{fmt}", store=store, fmt=fmt, replay=replay,
                                              replay_ratio=0.05)
                out = Path(manifest["out"])
                rows = read_jsonl(out / "train.jsonl")
                self.assertEqual(rows[0]["source"]["detail"], "plain")
                self.assertEqual(rows[-1]["source"]["detail"], "godot-failed")
                for name, n in (("train.jsonl", manifest["counts"]["train_rows"]), ("prefs.jsonl", manifest["counts"]["prefs"])):
                    ds = datasets.load_dataset("json", data_files=str(out / name), split="train", chunksize=2048,
                                               cache_dir=str(self.tmp / f"hf-{fmt}-{name}"))
                    self.assertEqual(ds.num_rows, n, (fmt, name))
                    self.assertEqual(ds.features["source"]["detail"].dtype, "string")
                    self.assertGreater((out / name).stat().st_size, 4 * 2048, "several blocks")
                ds = datasets.load_dataset("json", data_files=str(out / "train.jsonl"), split="train", chunksize=2048,
                                           cache_dir=str(self.tmp / f"hf2-{fmt}"))
                self.assertEqual(ds[-1]["source"]["detail"], "godot-failed")
                if fmt == "alpaca":
                    self.assertTrue(ds[-1]["input"].startswith("Earlier in the conversation:"))
                    self.assertEqual(ds[-1]["system"], "You are terse.")
        self.assertEqual(self.net, [], "datasets opened a network connection")


@unittest.skipUnless(_have("transformers", "datasets", "trl", "peft"),
                     "needs transformers, datasets, trl and peft (run with the LoRA venv)")
class TrainerFormatsTest(ExportTestBase):
    """The export as the outside trainers read it: Hugging Face datasets, a transformers tokenizer with a chat
    template, and a couple of TRL SFT (with an attention-only LoRA) and DPO steps on a tiny Qwen3. Offline: nothing
    is fetched from the Hugging Face hub (everything is built here), and a socket audit hook checks that no connection
    is opened at all (review: the variables alone didn't stop TRL's telemetry once an earlier test had imported
    huggingface_hub, which reads them only once)."""

    def setUp(self):
        super().setUp()
        self.enterContext(hf_offline())
        self.net = self.enterContext(no_network())

    def tokenizer_dir(self, texts) -> Path:
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
        from transformers import PreTrainedTokenizerFast
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(texts, trainers.BpeTrainer(
            vocab_size=400, special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<|im_end|>",
                                       pad_token="<|endoftext|>", bos_token=None)
        fast.chat_template = CHATML
        d = self.tmp / "tok"
        fast.save_pretrained(str(d))
        return d

    def test_datasets_tokens_sft_and_dpo(self):
        import datasets
        import torch
        from peft import LoraConfig
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

        manifest, out = self.export(system=SYSTEM)
        rows = read_jsonl(out / "train.jsonl")
        texts = [m["content"] for r in rows for m in r["messages"]]
        tdir = self.tokenizer_dir(texts)
        manifest, out = self.export(name="out2", system=SYSTEM, tokenizer=tdir)
        tokens = manifest["lengths"]["tokens"]
        self.assertIn("chat template", tokens["method"])
        tok = AutoTokenizer.from_pretrained(str(tdir))
        first = read_jsonl(out / "train.jsonl")[0]["messages"]
        ids = tok.apply_chat_template(first, tokenize=True)
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        self.assertGreater(len(ids), sum(len(m["content"]) for m in first) // 8)

        train = datasets.load_dataset("json", data_files=str(out / "train.jsonl"), split="train")
        prefs = datasets.load_dataset("json", data_files=str(out / "prefs.jsonl"), split="train")
        self.assertEqual(train.num_rows, manifest["counts"]["train_rows"])
        self.assertEqual(prefs.num_rows, manifest["counts"]["prefs"])
        self.assertEqual(set(train.column_names), {"messages", "source", "weight"})

        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                          tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        model = Qwen3ForCausalLM(cfg)
        lora = LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                          task_type="CAUSAL_LM")
        common = dict(per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=2, learning_rate=1e-3,
                      report_to=[], logging_steps=1, save_strategy="no", use_cpu=True, seed=0)
        sft = SFTTrainer(model=model, args=SFTConfig(output_dir=str(self.tmp / "sft"), max_length=256, **common),
                         train_dataset=train, processing_class=tok, peft_config=lora)
        res = sft.train()
        self.assertTrue(math.isfinite(res.training_loss), res)

        model = Qwen3ForCausalLM(cfg)
        dpo = DPOTrainer(model=model, args=DPOConfig(output_dir=str(self.tmp / "dpo"), max_length=256, **common),
                         train_dataset=prefs, processing_class=tok, peft_config=lora)
        res = dpo.train()
        self.assertTrue(math.isfinite(res.training_loss), res)
        self.assertEqual(self.net, [], "the trainers opened a network connection")


if __name__ == "__main__":
    unittest.main()
