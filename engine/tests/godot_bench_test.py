"""godot_bench (how well a model writes Godot 4, with and without context) and suite_seed (the suite's reference
answers as behaviours), checked with a stub model server and, where it matters, a real Godot 4 binary.

Tests that need Godot use $GODOT_BIN and are skipped (with the reason) when it isn't set or doesn't run. The rest run
anywhere, offline: they stand a fake judge in for Godot so the bookkeeping (requests, seeds, rates, failed checks,
skips, saving, compare, the summary) is checked on its own.

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_bench_test.py -v
"""
from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import evaluate as ev  # noqa: E402
from periscope.packs import godot as gd  # noqa: E402
from periscope.packs import godot_bench as gb  # noqa: E402
from periscope.packs import suite_seed as ss  # noqa: E402
from periscope.packs.retrieval import facts_block  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402
from suite_next import staged_suite  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")


def _godot_problem() -> str | None:
    if not GODOT_BIN:
        return "set $GODOT_BIN to a Godot 4 binary to run the Godot tests"
    v = gd._probe(GODOT_BIN)
    if not v:
        return f"$GODOT_BIN={GODOT_BIN} doesn't run"
    if not v.startswith("4."):
        return f"$GODOT_BIN is Godot {v}; Godot 4 is needed"
    return None


GODOT_PROBLEM = _godot_problem()
TASKS3 = ["move2d_topdown", "move3d_camera_relative", "platformer2d"]

PLATFORMER_FACT = {"subject": "platformer jump", "relation": "uses", "object": "negative velocity.y",
                   "statement": "In a Godot 4 side-view 2D platformer, gravity adds to velocity.y while the player is "
                                "not on the floor, and a jump sets velocity.y to a negative jump speed, because 2D +Y "
                                "points down the screen.",
                   "source": {"kind": "note", "ref": "suite notes"}}
UNRELATED_FACT = {"subject": "AnimationTree", "relation": "blends", "object": "animations",
                  "statement": "AnimationTree blends animations from an AnimationPlayer."}


def fenced(code: str) -> str:
    return "Here is the script:\n\n```gdscript\n" + code.rstrip("\n") + "\n```\n"


def condition_of(body: dict) -> str:
    """Which condition a request the stub got was asked under, read from the messages themselves."""
    msgs = body["messages"]
    rules = msgs[0]["role"] == "system" and msgs[0]["content"] == gb.GODOT_RULES
    facts = msgs[-1]["content"].startswith(gb.VISION_HEADER)
    return {(False, False): "closed", (True, False): "rules", (False, True): "retrieval",
            (True, True): "rules+retrieval"}[(rules, facts)]


def task_of(body: dict) -> str:
    text = body["messages"][-1]["content"]
    for t in TASKS3:
        if gd.load_task(t)["prompt"] in text:
            return t
    raise AssertionError("a request for no known task")


def make_pack(root: Path, name: str = "Godot notes", facts=(PLATFORMER_FACT, UNRELATED_FACT)):
    store = PackStore([root])
    pack = store.create(name)
    pack.add_facts([dict(f) for f in facts], by="user")
    return store, pack


# ====================================================================================================== offline


ENV_PROBLEM = ("the test itself doesn't work on Godot 4.8 here: its reference answer (good.gd), which passes every "
               "check on a working setup, fails too (1 check(s) failed: W). The script wasn't judged. " + "x" * 400)


class FakeGodot:
    """Stands in for godot.run_task: "# GOOD" passes, "onready var" doesn't load, "# RISKY" is refused by Periscope,
    "# BROKEN_TEST" runs on a Godot where the task's own test doesn't work (environment_error, with a long message),
    anything else fails W and S."""

    def __init__(self):
        self.calls = []

    def __call__(self, task_id, code, godot=None, timeout=60, allow_risky=False):
        self.calls.append((task_id, code))
        if "# RISKY" in code:
            return {"ok": False, "failed": ["W", "S", "A", "D", "no_runtime_errors"], "stage": "refused", "godot3": [],
                    "errors": [{"line": 3, "kind": "refused", "group": "files", "call": "FileAccess",
                                "message": "Not run: the script calls FileAccess (files)."}],
                    "summary": "Periscope didn't run player.gd: it calls FileAccess (line 3). A precaution, not "
                               "Godot's verdict."}
        if "# BROKEN_TEST" in code:
            return {"ok": False, "failed": ["W"], "stage": "run", "errors": [], "godot3": [],
                    "environment_error": ENV_PROBLEM,
                    "summary": "Godot 4.8 couldn't judge player.gd: the test itself fails on this Godot (its reference "
                               "answer fails too), so 6 of 7 checks passing says nothing about the script."}
        if "# GOOD" in code:
            return {"ok": True, "failed": [], "stage": "run", "errors": [], "godot3": [],
                    "summary": "Godot 4.8 ran player.gd: 7 of 7 checks passed. Every check passed."}
        if "onready var" in code:
            return {"ok": False, "failed": ["W", "S", "A", "D", "no_runtime_errors"], "stage": "parse",
                    "errors": [{"line": 2, "kind": "parse", "message": 'The "onready" keyword was removed in Godot 4.'}],
                    "godot3": [{"line": 2, "found": "onready var", "hint": '"onready var" is Godot 3: write "@onready var".'}],
                    "summary": "Godot 4.8 couldn't load player.gd: 1 error(s); nothing ran."}
        return {"ok": False, "failed": ["W", "S"], "stage": "run", "errors": [], "godot3": [],
                "summary": "Godot 4.8 ran player.gd: 5 of 7 checks passed."}


def offline_handler(move2d_closed_good: bool = False):
    """move2d: right only with the rules (or always, with move2d_closed_good); platformer: no code, and Godot 3 code
    when it sees facts; move3d: the server fails under closed, right otherwise."""
    def handler(body):
        cond, task = condition_of(body), task_of(body)
        if task == "move2d_topdown":
            good = move2d_closed_good or "rules" in cond
            return fenced("extends CharacterBody2D\n# GOOD\n" if good else "extends CharacterBody2D\n# wrong way up\n")
        if task == "platformer2d":
            if "retrieval" in cond:
                return fenced("extends CharacterBody2D\nonready var sprite = $Sprite\n")
            return "Sorry, I can't write that script."
        if cond == "closed":
            return 500, {"error": {"message": "the model is overloaded"}}
        return fenced("extends CharacterBody3D\n# GOOD\n")
    return handler


@mock.patch.object(ev, "RETRY_DELAY", 0)
class BenchOfflineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="godot-bench-test-"))
        self.fake = FakeGodot()
        patches = [mock.patch.object(gd, "_godot", lambda g=None: "/fake/godot"),
                   mock.patch.object(gd, "_probe", lambda b, fresh=False: "4.8.stable.fake"),
                   mock.patch.object(gd, "run_task", self.fake)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_rules_text(self):
        rules = gb.GODOT_RULES
        self.assertLess(len(rules), 6000, "about 1,500 tokens at most")
        for must in ("3D forward is -Z", "2D +Y is DOWN", "move_and_slide()` takes no arguments", "`@onready var`",
                     "transform.basis", "Clamp pitch", "never multiply velocity by delta", "clampf",
                     "JSON turns ints into floats", "var_to_str()", "store_var()", "ConfigFile", "user://"):
            self.assertIn(must, rules)
        before_godot3 = rules.split("# Godot 3 code")[0]
        self.assertEqual(gd.godot3_idioms(before_godot3), [], "Godot 3 forms appear only in the list of what not to write")

    def test_categories(self):
        names = {name for name, _ in gb.PAIN_POINTS}
        for t in gd.list_tasks():
            self.assertNotEqual(gb.category_of(t), gb.OTHER, t["id"])
        with staged_suite() as _:
            staged = gd.list_tasks()
        self.assertTrue(staged, "the staging folder has tasks")
        for t in staged:
            self.assertIn(gb.category_of(t), names, f"{t['id']} gets one of the pain points")
        # whole words only: "export", "viewport", "projectile" and "surface" aren't "port", "tile" and "face"
        self.assertEqual(gb.category_of({"id": "typed_exports", "title": "Typed GDScript: @export variables with "
                                                                         "types"}), "typed GDScript")
        self.assertEqual(gb.category_of({"id": "pixel_viewport", "title": "Pixel art: a SubViewport scaled to the "
                                                                          "window"}), "2D/3D art and style")
        self.assertEqual(gb.category_of({"id": "projectile_2d", "title": "2D projectiles that fly straight"}), gb.OTHER)
        self.assertEqual(gb.category_of({"id": "surface_normals", "title": "Surface normals"}), gb.OTHER)
        self.assertEqual(gb.category_of({"id": "port_to_4", "title": "Porting a Godot 3 project"}), "Godot 3 code")
        self.assertEqual(gb.category_of({"id": "move3d_camera_relative"}), gb.CAMERA)
        self.assertEqual(gb.category_of({"id": "coyote_time_2d", "title": "2D: coyote time"}), "game feel")
        self.assertEqual(gb.category_of({"id": "one_way_platform_2d", "title": "One-way platforms"}), "physics setup")
        self.assertEqual(gb.category_of({"id": "save_load_settings", "title": "Save and load"}), "architecture")
        self.assertEqual(gb.category_of({"id": "zz", "title": "Something", "category": "typed GDScript"}),
                         "typed GDScript", "a task's own category wins")
        self.assertEqual(gb.category_of({"id": "quux", "title": "Quux"}), gb.OTHER)

    def test_knowledge_context_is_visions(self):
        prompt = gd.load_task("platformer2d")["prompt"]
        _, notes = make_pack(self.tmp / "a", "Godot notes")
        _, empty = make_pack(self.tmp / "b", "Empty pack", facts=())
        _, other = make_pack(self.tmp / "c", "Animation", facts=(UNRELATED_FACT,))
        big_facts = [{"subject": f"platformer {i}", "relation": "is", "object": "long",
                      "statement": f"Platformer jump gravity floor note {i}: " + "x" * 500} for i in range(6)]
        _, big = make_pack(self.tmp / "d", "Huge", facts=big_facts)
        ctx = gb.knowledge_context([notes, empty, other, big], prompt)
        block = facts_block(notes.facts(), prompt, k=6, pack_name="Godot notes")
        self.assertTrue(block.startswith("Known facts (pack Godot notes):\n- In a Godot 4 side-view"))
        self.assertEqual(ctx["text"], gb.VISION_HEADER + block + gb.VISION_SEPARATOR)
        self.assertEqual(ctx["text"][:31], "[From your knowledge packs — us")
        shown = {b["pack"]: b for b in ctx["blocks"]}
        self.assertTrue(shown["godot-notes"]["shown"])
        self.assertEqual(shown["empty-pack"]["why"], "the pack has no confirmed, current facts")
        self.assertEqual(shown["animation"]["why"], "no fact in the pack matches the prompt")
        self.assertFalse(shown["huge"]["shown"])
        self.assertIn("didn't fit", shown["huge"]["why"])
        self.assertEqual(gb.knowledge_context([other], prompt)["text"], "", "nothing matches: nothing is shown")
        msgs = gb.build_messages("P", "rules+retrieval", "R", "CTX ")
        self.assertEqual(msgs, [{"role": "system", "content": "R"}, {"role": "user", "content": "CTX P"}])
        self.assertEqual(gb.build_messages("P", "closed", "R", "CTX "), [{"role": "user", "content": "P"}])
        self.assertEqual(gb.build_messages("P", "retrieval", "R", "CTX "), [{"role": "user", "content": "CTX P"}])

    def test_seeds(self):
        a = gb.seed_for(0, "move2d_topdown", "closed", 0)
        self.assertEqual(a, gb.seed_for(0, "move2d_topdown", "closed", 0))
        others = {gb.seed_for(0, "move2d_topdown", "closed", 1), gb.seed_for(0, "move2d_topdown", "rules", 0),
                  gb.seed_for(0, "platformer2d", "closed", 0), gb.seed_for(1, "move2d_topdown", "closed", 0)}
        self.assertNotIn(a, others)
        self.assertEqual(len(others), 4)
        self.assertIsNone(gb.seed_for(None, "move2d_topdown", "closed", 0))

    def _run(self, srv, store, **kw):
        args = dict(tasks=TASKS3, n=2, packs=["godot-notes"], store=store, out_dir=self.tmp / "out")
        args.update(kw)
        return gb.run(srv.url, "qwen-test", **args)

    def test_run_bookkeeping(self):
        store, pack = make_pack(self.tmp / "packs")
        lines = []
        with StubOpenAI(offline_handler()) as srv, self.assertLogs("periscope.packs", "WARNING") as logs:
            rep = self._run(srv, store, log=lines.append)
            requests = list(srv.requests)
        self.assertEqual(len(logs.records), 2, "each failed request is logged")
        self.assertEqual(rep["format"], "godot-bench/1")
        self.assertEqual(rep["model"], "qwen-test")
        self.assertEqual(rep["godot_version"], "4.8.stable.fake")
        self.assertEqual(rep["conditions"], ["closed", "rules", "retrieval"])
        self.assertEqual(list(rep["tasks"]), TASKS3)
        # what reached the model
        self.assertEqual(len(requests), 3 * 3 * 2 + 2, "every try once, plus one retry of each failing request")
        for body in requests:
            cond, task = condition_of(body), task_of(body)
            prompt = gd.load_task(task)["prompt"]
            self.assertEqual(body["temperature"], 0.7)
            self.assertEqual(body["max_tokens"], 3000)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            if cond == "closed":
                self.assertEqual(body["messages"], [{"role": "user", "content": prompt}])
            elif cond == "rules":
                self.assertEqual(body["messages"][1], {"role": "user", "content": prompt})
            else:
                user = body["messages"][-1]["content"]
                self.assertTrue(user.endswith(gb.VISION_SEPARATOR + prompt))
                self.assertEqual(user, rep["tasks"][task][cond]["context"] + prompt)
        plat_user = next(b for b in requests if condition_of(b) == "retrieval" and task_of(b) == "platformer2d")
        self.assertIn(PLATFORMER_FACT["statement"], plat_user["messages"][-1]["content"])
        self.assertIn("[suite notes]", plat_user["messages"][-1]["content"], "the fact's source, as facts_block shows it")
        expected_seeds = {gb.seed_for(0, t, c, i) for t in TASKS3 for c in ("closed", "rules", "retrieval") for i in range(2)}
        self.assertEqual({b["seed"] for b in requests}, expected_seeds, "one seed per (task, condition, try)")
        # rates and checks
        m2 = rep["tasks"]["move2d_topdown"]
        self.assertEqual((m2["closed"]["passed"], m2["closed"]["answered"], m2["closed"]["rate"]), (0, 2, 0.0))
        self.assertEqual(m2["closed"]["failed_checks"], {"S": 2, "W": 2})
        self.assertEqual((m2["rules"]["passed"], m2["rules"]["rate"]), (2, 1.0))
        self.assertEqual(m2["rules"]["failed_checks"], {})
        self.assertEqual(m2["closed"]["samples"][0]["summary"], "Godot 4.8 ran player.gd: 5 of 7 checks passed.")
        self.assertEqual(m2["closed"]["samples"][1]["same_code_as"], "closed#0")
        self.assertEqual(m2["retrieval"]["samples"][0]["same_code_as"], "closed#0")
        pl = rep["tasks"]["platformer2d"]
        self.assertEqual((pl["closed"]["no_code"], pl["closed"]["passed"], pl["closed"]["rate"]), (2, 0, 0.0))
        self.assertEqual(pl["closed"]["samples"][0]["reply"], "Sorry, I can't write that script.")
        self.assertEqual((pl["retrieval"]["didnt_load"], pl["retrieval"]["godot3"]), (2, 2))
        self.assertEqual(pl["retrieval"]["failed_checks"], {}, "a script that didn't load isn't counted per check")
        self.assertIn("onready", pl["retrieval"]["samples"][0]["first_error"])
        self.assertTrue(any(f["id"] == pack.facts()[0]["id"] for f in pl["retrieval"]["facts"]))
        m3 = rep["tasks"]["move3d_camera_relative"]
        self.assertEqual((m3["closed"]["errors"], m3["closed"]["answered"], m3["closed"]["rate"]), (2, 0, None))
        self.assertIn("HTTP 500", m3["closed"]["samples"][0]["error"])
        self.assertEqual(m3["rules"]["rate"], 1.0)
        self.assertEqual(rep["overall"], {"closed": 0.0, "rules": round(4 / 6, 4), "retrieval": round(2 / 6, 4)})
        self.assertEqual(rep["totals"]["closed"]["errors"], 2)
        self.assertEqual(rep["totals"]["rules"]["tasks_with_a_pass"], 2)
        self.assertEqual(rep["by_pain_point"][gb.CAMERA]["tasks"], TASKS3)
        self.assertEqual(rep["by_pain_point"][gb.CAMERA]["rate"]["rules"], round(4 / 6, 4))
        self.assertEqual(len(self.fake.calls), 4, "each distinct script judged once: move2d ×2, platformer, move3d")
        self.assertTrue(any("left out of the rates" in n for n in rep["notes"]))
        self.assertEqual(rep["skipped"], {"tasks": [], "conditions": []})
        self.assertEqual(rep["rules"]["text"], gb.GODOT_RULES)
        self.assertIn("GODOT_RULES", rep["conditions_text"]["rules"])
        self.assertTrue(lines and lines[-1].startswith("saved "))
        # saved, and the same questions on a rerun
        saved = Path(rep["saved"])
        self.assertEqual(saved.parent, self.tmp / "out")
        self.assertRegex(saved.name, r"^qwen-test-\d{8}T\d{6}Z(-\d+)?\.json$")
        self.assertEqual(json.loads(saved.read_text())["overall"], rep["overall"])
        with StubOpenAI(offline_handler(move2d_closed_good=True)) as srv, self.assertLogs("periscope.packs", "WARNING"):
            rep2 = self._run(srv, store)
            self.assertEqual({b["seed"] for b in srv.requests}, expected_seeds, "a rerun asks with the same seeds")
        self.assertNotEqual(rep2["saved"], rep["saved"])
        diff = gb.compare(rep["saved"], rep2)
        row = diff["tasks"]["move2d_topdown"]["closed"]
        self.assertEqual((row["a"], row["b"], row["delta"]), (0.0, 1.0, 1.0))
        self.assertEqual(row["fixed_checks"], ["S", "W"])
        self.assertTrue(row["checks_compared"])
        self.assertEqual((row["a_passed"], row["b_passed"]), ("0/2", "2/2"))
        plat = diff["tasks"]["platformer2d"]["closed"]
        self.assertEqual((plat["checks_compared"], plat["fixed_checks"]), (False, []))
        self.assertEqual(plat["checks_note"], "a: no script ran (2 had no code); b: no script ran (2 had no code)")
        self.assertEqual(m2["closed"]["ran"], 2)
        self.assertEqual(rep["totals"]["closed"]["request_errors"], 2)
        self.assertEqual(diff["improved"][0]["task"], "move2d_topdown")
        self.assertEqual(diff["worse"], [])
        self.assertEqual(diff["overall"]["closed"]["delta"], 0.5)
        self.assertIsNone(diff["tasks"]["move3d_camera_relative"]["closed"]["delta"], "no answers on either side")
        self.assertEqual(diff["notes"], [])
        # the summary
        text = gb.summary_text(rep)
        self.assertIn("qwen-test on 3 Godot tasks, 2 tries each, judged by Godot 4.8: closed 0% -> rules 67% -> "
                      "retrieval 33%.", text)
        self.assertIn("move2d_topdown passed 0/2 (failed S 2/2, W 2/2)", text)
        self.assertIn("Compared with closed: rules helped move2d_topdown (0/2 -> 2/2)", text)
        self.assertIn("closed: 2 of 6 had no code", text)
        self.assertIn("retrieval: 2 of 6 didn't load (2 with Godot 3 code)", text)
        self.assertIn("2 of 6 requests failed (left out)", text)
        table = text.split("\n\n", 1)[1].splitlines()
        self.assertEqual(table[0].split(), ["task", "closed", "rules", "retrieval"])
        self.assertEqual(table[2].split(), ["move2d_topdown", "0/2", "2/2", "0/2"])
        self.assertEqual(table[-1].split(), ["overall", "0%", "67%", "33%"])
        self.assertEqual([r["path"] for r in gb.list_reports(self.tmp / "out")], [rep2["saved"], rep["saved"]],
                         "newest first")

    def test_skips_and_refusals(self):
        store, _ = make_pack(self.tmp / "packs")
        with StubOpenAI(offline_handler(move2d_closed_good=True)) as srv:
            rep = gb.run(srv.url, "m", tasks=["move2d_topdown", "no_such_task", "move2d_topdown"], n=1,
                         conditions=("closed", "retrieval", "rules+retrieval"), save=False)
            self.assertIsNone(rep["saved"])
            self.assertEqual(rep["conditions"], ["closed"])
            self.assertEqual([s["condition"] for s in rep["skipped"]["conditions"]], ["retrieval", "rules+retrieval"])
            self.assertIn("no packs were given", rep["skipped"]["conditions"][0]["why"])
            self.assertEqual([s["task"] for s in rep["skipped"]["tasks"]], ["no_such_task", "move2d_topdown"])
            self.assertIn("Skipped: retrieval (no packs were given", gb.summary_text(rep))
            _, empty = make_pack(self.tmp / "empty", "Empty", facts=())
            rep = gb.run(srv.url, "m", tasks=["move2d_topdown"], n=1, conditions=("closed", "retrieval"),
                         packs=[empty], save=False)
            self.assertIn("no confirmed, current facts", rep["skipped"]["conditions"][0]["why"])
            _, anim = make_pack(self.tmp / "anim", "Animation", facts=(UNRELATED_FACT,))
            rep = gb.run(srv.url, "m", tasks=["move2d_topdown"], n=1, conditions=("retrieval",), packs=[anim],
                         save=False)
            self.assertEqual(rep["tasks"]["move2d_topdown"]["retrieval"]["facts"], [],
                             "no fact matched the top-down prompt")
            self.assertEqual(srv.requests[-1]["messages"],
                             [{"role": "user", "content": gd.load_task("move2d_topdown")["prompt"]}],
                             "with nothing to show, the prompt goes as it is (as in Vision)")
            self.assertTrue(any("no fact matched" in n for n in rep["notes"]))
            with self.assertRaisesRegex(ValueError, "No condition can run"):
                gb.run(srv.url, "m", tasks=["move2d_topdown"], conditions=("retrieval",), save=False)
            with self.assertRaisesRegex(ValueError, "conditions must be"):
                gb.run(srv.url, "m", conditions=("open-book",), save=False)
            with self.assertRaisesRegex(ValueError, "No tasks"):
                gb.run(srv.url, "m", tasks=["nope"], conditions=("closed",), save=False)
            with self.assertRaises(KeyError):
                gb.run(srv.url, "m", packs=["missing-pack"], store=store, save=False)
        with StubOpenAI(lambda body: (503, {"error": {"message": "down"}})) as srv, self.assertLogs("periscope.packs", "WARNING"):
            with self.assertRaisesRegex(ev.EvalError, "Every try failed"):
                gb.run(srv.url, "m", tasks=["move2d_topdown"], n=1, conditions=("closed",), out_dir=self.tmp / "none")
        self.assertFalse((self.tmp / "none").exists(), "nothing is saved when nothing could be asked")

    def test_unjudged_and_refused_scripts(self):
        # move2d: the task's own test doesn't work on this Godot; platformer: refused by Periscope; move3d: right
        def handler(body):
            task = task_of(body)
            mark = {"move2d_topdown": "# BROKEN_TEST", "platformer2d": "# RISKY", "move3d_camera_relative": "# GOOD"}
            return fenced(f"extends CharacterBody2D\n{mark[task]}\n")
        with StubOpenAI(handler) as srv, self.assertLogs("periscope.packs", "WARNING") as logs:
            rep = gb.run(srv.url, "m", tasks=TASKS3, n=2, conditions=("closed",), save=False)
        m2 = rep["tasks"]["move2d_topdown"]["closed"]
        self.assertEqual((m2["answered"], m2["passed"], m2["rate"], m2["errors"], m2["environment_errors"], m2["ran"]),
                         (0, 0, None, 2, 2, 0), "a script the test couldn't judge is an error, not a failure")
        self.assertEqual(m2["failed_checks"], {}, "a check the test can't run on this Godot isn't the model's fault")
        smp = m2["samples"][0]
        self.assertTrue(smp["environment_error"])
        self.assertEqual(smp["error_kind"], "environment")
        self.assertIn("couldn't judge player.gd", smp["summary"])
        self.assertTrue(smp["error"].endswith(" more characters)"), "a long message is cut in the try, marked")
        self.assertLess(len(smp["error"]), gb.ERROR_KEEP + 40)
        whole = [e["error"] for e in rep["errors"] if e["stage"].startswith("move2d_topdown/")]
        self.assertEqual(len(whole), 2)
        self.assertTrue(whole[0].endswith("x" * 400), "the errors list keeps the whole message")
        self.assertEqual(len(logs.records), 2)
        self.assertTrue(any(n.startswith("move2d_topdown: 2 script(s) weren't judged because the task's own test")
                            for n in rep["notes"]), rep["notes"])
        self.assertTrue(any("cut is marked" in n for n in rep["notes"]))
        pl = rep["tasks"]["platformer2d"]["closed"]
        self.assertEqual((pl["answered"], pl["refused"], pl["ran"], pl["failed_checks"]), (2, 2, 0, {}))
        self.assertEqual(rep["overall"], {"closed": 0.5}, "move3d 2/2 + platformer 0/2; move2d left out")
        text = gb.summary_text(rep)
        self.assertIn("2 of 6 weren't judged because the task's own test doesn't work on this Godot (left out)", text)
        self.assertIn("2 of 6 weren't run (risky calls)", text)
        self.assertNotIn("requests failed", text)
        self.assertNotIn("diagonal", text)
        # nothing judged at all: an error, not a 0% report
        with StubOpenAI(lambda body: fenced("extends CharacterBody2D\n# BROKEN_TEST\n")) as srv, \
                self.assertLogs("periscope.packs", "WARNING"):
            with self.assertRaisesRegex(ev.EvalError, "tests don't work on this Godot"):
                gb.run(srv.url, "m", tasks=["move2d_topdown"], n=1, conditions=("closed",), save=False)

    def test_thinking_that_ran_out_of_tokens(self):
        thinking = "<think>The player needs camera-relative movement. " * 40

        def handler(body):
            task = task_of(body)
            if task == "move2d_topdown":        # all thinking, stopped at max_tokens
                return {"choices": [{"index": 0, "message": {"role": "assistant", "content": thinking},
                                     "finish_reason": "length"}]}
            if task == "platformer2d":          # a separate reasoning field and an empty answer
                return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "",
                                                             "reasoning_content": "Let me think. " * 20},
                                     "finish_reason": "stop"}]}
            return {"choices": [{"index": 0, "message": {"role": "assistant",   # code, then cut off later
                                                         "content": fenced("extends CharacterBody3D\n# GOOD\n") + "Now"},
                                 "finish_reason": "length"}]}
        with StubOpenAI(handler) as srv:
            rep = gb.run(srv.url, "glm", tasks=TASKS3, n=2, conditions=("closed",), save=False, thinking=True,
                         max_tokens=1000)
            self.assertEqual({b["chat_template_kwargs"]["enable_thinking"] for b in srv.requests}, {True})
        m2 = rep["tasks"]["move2d_topdown"]["closed"]
        self.assertEqual((m2["answered"], m2["no_code"], m2["empty"], m2["cut_off"]), (2, 2, 2, 2))
        self.assertEqual(m2["samples"][0]["finish_reason"], "length")
        self.assertGreater(m2["samples"][0]["thinking_chars"], 1000)
        self.assertEqual(m2["samples"][0]["summary"],
                         "The reply was empty once the model's thinking was removed (it stopped at max_tokens=1000).")
        pl = rep["tasks"]["platformer2d"]["closed"]
        self.assertEqual((pl["empty"], pl["cut_off"]), (2, 0))
        self.assertEqual(pl["samples"][0]["thinking_chars"], len("Let me think. " * 20))
        m3 = rep["tasks"]["move3d_camera_relative"]["closed"]
        self.assertEqual((m3["passed"], m3["cut_off"], m3["empty"]), (2, 2, 0), "code that came before the cut is judged")
        notes = " | ".join(rep["notes"])
        self.assertIn("4 reply(ies) stopped at max_tokens=1000", notes)
        self.assertIn("2 of them were empty once the model's thinking was removed: it ran out of tokens while thinking "
                      "(raise max_tokens or turn thinking off)", notes)
        self.assertIn("2 reply(ies) were empty (2 once the model's thinking was removed)", notes)
        text = gb.summary_text(rep)
        self.assertIn("closed: 4 of 6 had no code (4 empty once the model's thinking was removed), 4 of 6 were cut off "
                      "(max_tokens 1000)", text)

    def test_generator_asks_what_target_generator_asks(self):
        # _Generator duplicates godot.TargetGenerator.chat's request to read finish_reason: the requests must match
        reply = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "<think>hm</think>\nHello"},
                              "finish_reason": "stop"}]}
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        for param in ("chat_template_kwargs", "reasoning_effort", None):
            with StubOpenAI(lambda body: reply) as srv:
                t = ev.Target(base_url=srv.url, model="m", thinking_param=param)
                text = gd.TargetGenerator(t, max_tokens=123, thinking=True).chat(msgs, temperature=0.3,
                                                                                 extra={"seed": 5})
                ans = gb._Generator(t, max_tokens=123, thinking=True).ask(msgs, temperature=0.3, extra={"seed": 5})
                via_chat = gb._Generator(t, max_tokens=123, thinking=True).chat(msgs, temperature=0.3)
                self.assertEqual(srv.requests[0], srv.requests[1], param)
                self.assertEqual(srv.requests[2], {k: v for k, v in srv.requests[0].items() if k != "seed"})
            self.assertEqual(text, "Hello")
            self.assertEqual((ans["text"], ans["finish_reason"], via_chat), ("Hello", "stop", "Hello"))
            self.assertGreater(ans["thinking_chars"], 0)

    def test_target_keeps_credentials_and_fills_dicts(self):
        t = ev.Target(base_url="http://user:secret@spark.local:8080/v1", model="qwen4")
        t2 = gb._target(t, "qwen4-godot", "openai", None, 300)
        self.assertEqual((t2.model, t2._basic), ("qwen4-godot", ("user", "secret")))
        self.assertEqual(t2._headers()["Authorization"], t._headers()["Authorization"])
        self.assertIs(gb._target(t, "qwen4", "openai", None, 300), t)
        d = gb._target({"base_url": "http://h/v1"}, "m", "llama-server", "KEY", 120)
        self.assertEqual((d.kind, d.api_key_env, d.timeout, d.model), ("llama-server", "KEY", 120, "m"))
        own = gb._target({"base_url": "http://h/v1", "kind": "tensorfold", "api_key_env": "MINE", "timeout": 5},
                         "", "llama-server", "KEY", 120)
        self.assertEqual((own.kind, own.api_key_env, own.timeout), ("tensorfold", "MINE", 5), "the dict's own wins")
        # end to end: a server behind basic auth, asked with another model name
        seen = []

        class Auth(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                seen.append(self.headers.get("Authorization"))
                ok = self.headers.get("Authorization") == "Basic " + base64.b64encode(b"u:pw").decode()
                data = json.dumps({"choices": [{"message": {"content": fenced("extends CharacterBody2D\n# GOOD\n")}}]}
                                  if ok else {"error": {"message": "auth required"}}).encode()
                self.send_response(200 if ok else 401)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Auth)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        target = ev.Target(base_url=f"http://u:pw@127.0.0.1:{srv.server_port}/v1", model="base")
        rep = gb.run(target, "other-model", tasks=["move2d_topdown"], n=1, conditions=("closed",), save=False)
        self.assertEqual(rep["overall"], {"closed": 1.0})
        self.assertEqual(rep["model"], "other-model")
        self.assertEqual(seen, ["Basic " + base64.b64encode(b"u:pw").decode()])
        self.assertNotIn("pw", json.dumps(rep["target"]))

    def test_a_server_echoing_the_key_in_its_error_never_gets_it_into_the_report(self):
        """A server that answers 400 with the request's Authorization header in the message: the key is replaced
        before the error reaches the samples, the report's errors or the log."""
        secret = "sk-ECHOED-test-key-123"

        class Echo(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                data = json.dumps({"error": {"message": f"bad request; you sent {self.headers.get('Authorization')}"}}).encode()
                self.send_response(400)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        target = ev.Target(base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="m", api_key=secret)
        with self.assertLogs("periscope", "WARNING") as logs, self.assertRaises(ev.EvalError) as cm:
            gb.run(target, tasks=["move2d_topdown"], n=1, conditions=("closed",), save=False)
            logging.getLogger("periscope").warning("end of run")   # so assertLogs has a line even if nothing else
        self.assertNotIn(secret, str(cm.exception))
        self.assertNotIn(secret, "\n".join(logs.output))
        self.assertIn("•••", str(cm.exception), "the echoed header is still shown, with the key replaced")

    def test_prompt_cache_off_for_llama_server(self):
        """A llama-server target gets "cache_prompt": false on every try (a cached prompt changed greedy output on
        a hybrid Qwen4 in llama.cpp); other kinds get nothing unless asked; the report says which."""
        store, _ = make_pack(self.tmp / "packs")
        with StubOpenAI(offline_handler(move2d_closed_good=True)) as srv:
            rep = self._run(srv, store, tasks=["move2d_topdown"], kind="llama-server", save=False)
            bodies = list(srv.requests)
        self.assertTrue(bodies)
        self.assertTrue(all(b.get("cache_prompt") is False for b in bodies), [b.get("cache_prompt") for b in bodies])
        self.assertEqual(rep["settings"]["prompt_cache"],
                         {"cache_prompt": False, "sent": True, "state": "off", "refused": None})
        self.assertIs(rep["target"]["cache_prompt"], False)
        with StubOpenAI(lambda b: fenced("# GOOD")) as srv:
            rep = self._run(srv, store, tasks=["move2d_topdown"], conditions=("closed",), save=False)
            self.assertTrue(all("cache_prompt" not in b for b in srv.requests))
        self.assertEqual(rep["settings"]["prompt_cache"]["state"], "server default")
        with StubOpenAI(lambda b: fenced("# GOOD")) as srv:      # opt-in for an openai kind, plus extra fields
            rep = self._run(srv, store, tasks=["move2d_topdown"], conditions=("closed",), save=False,
                            cache_prompt=False, extra_body={"top_k": 1})
            self.assertTrue(all(b.get("cache_prompt") is False and b.get("top_k") == 1 for b in srv.requests))
        self.assertEqual(rep["target"]["extra_body"], {"top_k": 1})
        # a Target passed in keeps its own setting; cache_prompt=True turns it on for a llama-server
        t = ev.Target(base_url="http://h/v1", kind="llama-server")
        self.assertIs(gb._target(t, "", "openai", None, 300).prompt_cache, False)
        self.assertIs(gb._target(t, "", "openai", None, 300, cache_prompt=True).prompt_cache, True)

    def test_plan_hash_matches_the_report(self):
        """plan() works out, without Godot or a request, the prompts_sha256 run() records; anything that changes
        what is asked changes it."""
        store, _ = make_pack(self.tmp / "packs")
        with StubOpenAI(offline_handler()) as srv:
            rep = self._run(srv, store, save=False)
        kw = dict(tasks=TASKS3, n=2, packs=["godot-notes"], store=store)
        p = gb.plan(**kw)
        self.assertEqual(p["prompts_sha256"], rep["prompts_sha256"])
        self.assertEqual(p["conditions"], rep["conditions"])
        self.assertEqual(p["tasks"], TASKS3)
        for change in ({"n": 3}, {"seed": 1}, {"rules": "other rules"}, {"tasks": TASKS3[:2]}, {"thinking": True},
                       {"conditions": ("closed", "rules")}):
            self.assertNotEqual(gb.plan(**{**kw, **change})["prompts_sha256"], p["prompts_sha256"], change)
        store.get("godot-notes").add_facts([{"subject": "Camera3D", "relation": "looks along", "object": "-Z",
                                             "statement": "A Camera3D looks along its local -Z axis, so a platformer "
                                                          "jump camera faces -Z."}], by="user")
        self.assertNotEqual(gb.plan(**kw)["prompts_sha256"], p["prompts_sha256"], "a new fact changes retrieval")

    def test_compare_checks_only_when_scripts_ran(self):
        def row(passed, answered, fails, errors=0, **kw):
            r = {"n": answered + errors, "answered": answered, "passed": passed,
                 "rate": round(passed / answered, 4) if answered else None, "errors": errors, "failed_checks": fails,
                 "no_code": 0, "didnt_load": 0, "refused": 0, "cut_off": 0, "godot3": 0, "samples": []}
            r.update(kw)
            return r

        def report(r):
            return {"format": "godot-bench/1", "conditions": ["closed"], "tasks": {"t": {"closed": r}},
                    "overall": {"closed": r["rate"]}, "settings": {"n": 3}}
        a = report(row(0, 3, {"W_yaw90": 3, "D_yaw180": 3}, ran=3))
        down = gb.compare(a, report(row(0, 0, {}, errors=3, ran=0)))["tasks"]["t"]["closed"]
        self.assertEqual((down["fixed_checks"], down["new_failures"], down["checks_compared"]), ([], [], False))
        self.assertEqual(down["checks_note"], "b: no script ran (3 got no answer or couldn't be judged)")
        godot3 = gb.compare(a, report(row(0, 3, {}, didnt_load=3, ran=0)))["tasks"]["t"]["closed"]
        self.assertEqual((godot3["fixed_checks"], godot3["checks_note"]), ([], "b: no script ran (3 didn't load)"))
        self.assertEqual(godot3["delta"], 0.0)
        fixed = gb.compare(a, report(row(2, 3, {"D_yaw180": 1, "S": 1}, ran=3)))["tasks"]["t"]["closed"]
        self.assertEqual((fixed["fixed_checks"], fixed["new_failures"], fixed["checks_compared"]),
                         (["W_yaw90"], ["S"], True))
        # reports from before "ran": counted from their tries, or from the counts when no tries are kept
        old_a = report(row(0, 2, {"W": 2}, samples=[{"stage": "run", "failed": ["W"]}, {"stage": "run", "failed": ["W"]}]))
        old_b = report(row(0, 2, {}, no_code=2, samples=[{"no_code": True}, {"no_code": True}]))
        self.assertFalse(gb.compare(old_a, old_b)["tasks"]["t"]["closed"]["checks_compared"])
        self.assertEqual(gb.compare(report(row(0, 3, {"W": 3})), report(row(3, 3, {})))["tasks"]["t"]["closed"]
                         ["fixed_checks"], ["W"])

    def test_list_reports_survives_any_json(self):
        d = self.tmp / "reports"
        d.mkdir()
        (d / "a.json").write_text(json.dumps({"format": "godot-bench/1", "model": "m", "at": "2026-01-01",
                                              "overall": {}, "tasks": {}, "conditions": []}))
        (d / "list.json").write_text("[1, 2]")
        (d / "text.json").write_text('"text"')
        (d / "bytes.json").write_bytes(b"\xff\xfe\x00garbage")
        (d / "other.json").write_text('{"format": "something-else"}')
        (d / "odd.json").write_text('{"format": "godot-bench/1", "tasks": 5}')
        listed = gb.list_reports(d)
        self.assertEqual(listed[0]["path"], str(d / "a.json"))
        bad = {Path(e["path"]).name: e["error"] for e in listed[1:]}
        self.assertEqual(set(bad), {"list.json", "text.json", "bytes.json", "other.json", "odd.json"})
        self.assertIn("holds a JSON list, not an object", bad["list.json"])
        self.assertIn("holds a JSON str", bad["text.json"])
        with self.assertRaisesRegex(ValueError, "not a Godot benchmark report"):
            gb.load_report(d / "list.json")

    def test_summary_when_pain_points_tie(self):
        def row(passed, answered):
            return {"n": answered, "answered": answered, "passed": passed, "rate": passed / answered, "errors": 0,
                    "failed_checks": {}, "no_code": 0, "didnt_load": 0, "refused": 0, "cut_off": 0, "godot3": 0,
                    "samples": []}

        def report(rates):
            tasks = {f"t_{cat[:4]}": {"closed": row(p, 2)} for cat, p in rates.items()}
            cats = {cat: {"tasks": [f"t_{cat[:4]}"], "rate": {"closed": p / 2}} for cat, p in rates.items()}
            return {"format": "godot-bench/1", "model": "m", "conditions": ["closed"], "tasks": tasks,
                    "overall": {"closed": 0.0}, "totals": {}, "by_pain_point": cats, "settings": {"n": 2},
                    "godot_version": "4.8.stable"}
        text = gb.summary_text(report({"architecture": 0, "game feel": 0, "physics setup": 0}))
        self.assertIn("Every pain point is at closed 0%, so none fails most; weakest tasks: t_arch passed 0/2; "
                      "t_game passed 0/2.", text)
        self.assertNotIn("fail most (", text)
        text = gb.summary_text(report({"architecture": 0, "game feel": 0, "physics setup": 2}))
        self.assertIn("Architecture and game feel tasks fail most (tied) (closed 0%)", text)
        text = gb.summary_text(report({"architecture": 1, "game feel": 0, "physics setup": 2}))
        self.assertIn("Game feel tasks fail most (closed 0%): t_game passed 0/2.", text)

    def test_default_folder_and_loading(self):
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.tmp / "data")}):
            with StubOpenAI(offline_handler(move2d_closed_good=True)) as srv:
                rep = gb.run(srv.url, "Qwen4 35B/A3B", tasks=["move2d_topdown"], n=1, conditions=("closed", "rules"))
            path = Path(rep["saved"])
            self.assertEqual(path.parent, self.tmp / "data" / "godot-bench")
            self.assertTrue(path.name.startswith("qwen4-35b-a3b-"))
            self.assertEqual(gb.load_report(path.name)["overall"], {"closed": 1.0, "rules": 1.0})
            (path.parent / "junk.json").write_text("{}")
            listed = gb.list_reports()
            self.assertEqual(listed[0]["model"], "Qwen4 35B/A3B")
            self.assertEqual(listed[-1]["path"], str(path.parent / "junk.json"))
            self.assertIn("error", listed[-1])
            self.assertIn("Compared with closed: rules changed no task's pass rate.", gb.summary_text(rep))


# ====================================================================================================== with Godot


def reference_handler(body):
    """move2d: always right; move3d: the body-relative mistake unless given the rules; platformer: no code unless
    the facts are in front of the prompt."""
    cond, task = condition_of(body), task_of(body)
    if task == "move2d_topdown":
        return fenced(gd.reference(task, "good"))
    if task == "move3d_camera_relative":
        return fenced(gd.reference(task, "good" if "rules" in cond else "bad"))
    if "retrieval" in cond:
        return fenced(gd.reference(task, "good"))
    return "A platformer needs a CharacterBody2D. Good luck!"


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class BenchGodotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="godot-bench-real-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_a_test_that_fails_on_this_godot_is_not_the_models_fault(self):
        # move2d's diagonal check made to fail always: the task's own good reference fails too, so godot.run_task
        # flags environment_error; the bench must leave those tries out instead of blaming the model
        with staged_suite("move2d_topdown", "platformer2d") as suite:
            h = suite / "move2d_topdown" / "harness.gd"
            src = h.read_text()
            self.assertIn('check("diagonal_not_faster", ok,', src)
            h.write_text(src.replace('check("diagonal_not_faster", ok,', 'check("diagonal_not_faster", false,'))
            prompt = gd.load_task("move2d_topdown")["prompt"]

            def handler(body):
                if prompt in body["messages"][-1]["content"]:
                    return fenced(ALT_MOVE2D)
                return fenced(gd.reference("platformer2d", "good"))
            with StubOpenAI(handler) as srv, self.assertLogs("periscope.packs", "WARNING"):
                rep = gb.run(srv.url, "m", tasks=["move2d_topdown", "platformer2d"], n=2, conditions=("closed",),
                             godot=GODOT_BIN, save=False)
        m2 = rep["tasks"]["move2d_topdown"]["closed"]
        self.assertEqual((m2["answered"], m2["passed"], m2["rate"], m2["environment_errors"]), (0, 0, None, 2))
        self.assertEqual(m2["failed_checks"], {})
        self.assertIn("couldn't judge player.gd", m2["samples"][0]["summary"])
        self.assertEqual(rep["overall"], {"closed": 1.0}, "platformer 2/2; move2d left out")
        self.assertTrue(any(n.startswith("move2d_topdown: 2 script(s) weren't judged") and "diagonal_not_faster" in n
                            for n in rep["notes"]), rep["notes"])
        text = gb.summary_text(rep)
        self.assertNotIn("diagonal_not_faster 2/2", text)
        self.assertIn("2 of 4 weren't judged because the task's own test doesn't work on this Godot", text)

    def test_three_conditions_judged_by_godot(self):
        store, _ = make_pack(self.tmp / "packs")
        with StubOpenAI(reference_handler) as srv:
            rep = gb.run(srv.url, "target", tasks=TASKS3, n=2, packs=["godot-notes"], store=store, godot=GODOT_BIN,
                         out_dir=self.tmp / "out", parallel=3)
            conds = sorted(condition_of(b) for b in srv.requests)
        self.assertEqual(conds, sorted(["closed", "rules", "retrieval"] * 6))
        self.assertTrue(rep["godot_version"].startswith("4."))
        self.assertEqual(rep["overall"], {"closed": round(2 / 6, 4), "rules": round(4 / 6, 4),
                                          "retrieval": round(4 / 6, 4)})
        m3 = rep["tasks"]["move3d_camera_relative"]["closed"]
        self.assertEqual((m3["passed"], m3["answered"]), (0, 2))
        for check in ("W_yaw90", "W_body_turned", "W_yaw-45", "D_yaw180"):
            self.assertEqual(m3["failed_checks"].get(check), 2, check)
        self.assertNotIn("W_yaw0", m3["failed_checks"], "the body-relative mistake is right while the camera faces -Z")
        self.assertTrue(m3["samples"][0]["summary"].startswith("Godot 4.8 ran player.gd:"))
        self.assertIn("transform.basis", m3["samples"][0]["code"])
        self.assertEqual(rep["tasks"]["move3d_camera_relative"]["rules"]["passed"], 2)
        pl = rep["tasks"]["platformer2d"]
        self.assertEqual((pl["closed"]["no_code"], pl["retrieval"]["passed"]), (2, 2))
        self.assertTrue(pl["retrieval"]["context"].startswith(gb.VISION_HEADER))
        self.assertEqual(rep["totals"]["closed"]["tasks_with_a_pass"], 1)
        self.assertTrue(Path(rep["saved"]).is_file())
        text = gb.summary_text(rep)
        self.assertIn("closed 33% -> rules 67% -> retrieval 67%", text)
        self.assertIn("move3d_camera_relative passed 0/2", text)
        self.assertIn("Compared with closed: rules helped move3d_camera_relative (0/2 -> 2/2)", text)
        self.assertIn("; retrieval helped platformer2d (0/2 -> 2/2)", text)

    def test_staged_suite_task_list(self):
        with staged_suite("move2d_topdown"):
            tasks = gd.list_tasks()
            with StubOpenAI(lambda body: fenced(gd.reference("move2d_topdown", "good"))) as srv:
                rep = gb.run(srv.url, "target", tasks=tasks, n=1, conditions=("closed",), godot=GODOT_BIN, save=False)
        self.assertEqual(list(rep["tasks"]), ["move2d_topdown"])
        self.assertEqual(rep["overall"], {"closed": 1.0})
        self.assertNotEqual(rep["settings"]["suite"], str(gd.SUITE), "it ran on the staged suite")

    def test_rules_forms_load_in_godot(self):
        # Every Godot 4 form GODOT_RULES tells a model to write, in one script: Godot 4 must load it.
        script = """extends CharacterBody3D

signal health_changed(value: int)
signal hit(amount: int)
signal done

@export var speed: float = 5.0
@onready var cam: Camera3D = $Pivot/Camera3D
var dir := Vector3.ZERO
var hp: int = 3:
\tset(value):
\t\thp = value
\t\thealth_changed.emit(hp)
\tget:
\t\treturn hp


func jump(height: float) -> void:
\tvelocity.y = height


func _ready() -> void:
\thit.connect(_on_hit)
\thit.emit(2)
\tawait get_tree().create_timer(1.0).timeout
\tawait done
\tvar f := FileAccess.open("user://x.txt", FileAccess.READ)
\tvar d := DirAccess.open("user://")
\tvar v = JSON.parse_string(JSON.stringify({"a": 1}))
\tvar saved := var_to_str({"pos": Vector2(1, 2), 3: 4})
\tvar back = str_to_var(saved)
\tf.store_var(back)
\tvar again = f.get_var()
\tvar cfg := ConfigFile.new()
\tcfg.set_value("player", "pos", Vector3.ONE)
\tcfg.save("user://settings.cfg")
\tprint(again)
\tvar t := Time.get_ticks_msec() + randf_range(0.0, 1.0) + snappedf(1.23, 0.1) + deg_to_rad(90.0) + rad_to_deg(1.0)
\tvar c := clampf(2.0, 0.0, 1.0) + minf(1.0, 2.0) + maxf(1.0, 2.0) + absf(-1.0) + signf(-1.0)
\tvar c2: float = clamp(2.0, 0.0, 1.0)
\tvar x := lerpf(0.0, 1.0, 1.0 - exp(-10.0 * 0.016))
\tvar pos := Vector3.ZERO
\tpos = pos.lerp(Vector3.ONE, 0.5)
\tcreate_tween().tween_property(self, "position", Vector3.ONE, 0.5)
\tvar m := Marker2D.new()
\tvar s := Sprite2D.new()
\tvar n := Node3D.new()
\tn.position = Vector3.ZERO
\tvar inst := PackedScene.new().instantiate()
\tget_tree().change_scene_to_file("res://x.tscn")
\tprint(f, d, v, t, c, c2, x, m, s, inst, Vector3.MODEL_FRONT, Vector3.FORWARD, MOUSE_BUTTON_LEFT)


func _on_hit(amount: int) -> void:
\tpass


func _unhandled_input(event: InputEvent) -> void:
\tif event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
\t\tvar head: Node3D = $Pivot
\t\thead.rotation.x = clampf(head.rotation.x, deg_to_rad(-89), deg_to_rad(89))
\tif event is InputEventKey:
\t\tprint(event.keycode)


func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity += get_gravity() * delta
\tvar g: float = ProjectSettings.get_setting("physics/3d/default_gravity")
\tvar input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
\tvar pivot: Node3D = $Pivot
\tvar direction := Basis(Vector3.UP, pivot.global_rotation.y) * Vector3(input.x, 0, input.y)
\tvar d2 := transform.basis * Vector3(input.x, 0, input.y)
\tvar model: Node3D = $Model
\tmodel.rotation.y = lerp_angle(model.rotation.y, atan2(-direction.x, -direction.z), 1.0 - exp(-10.0 * delta))
\tlook_at(global_position + Vector3.FORWARD, Vector3.UP, true)
\tif Input.is_action_just_pressed("jump"):
\t\tjump(4.5)
\tprint(g, d2, Input.is_action_pressed("jump"), Input.get_axis("move_left", "move_right"), Vector2.UP)
\tmove_and_slide()
"""
        res = gd.check_script(script, GODOT_BIN)
        self.assertTrue(res["ok"], res["errors"])
        trap = gd.check_script("extends Node\nfunc _ready() -> void:\n\tvar t := clamp(2.0, 0.0, 1.0)\n", GODOT_BIN)
        self.assertFalse(trap["ok"], "the := trap GODOT_RULES warns about is real")
        self.assertIn("inferred from a Variant", trap["errors"][0]["message"])


# ====================================================================================================== suite_seed


def write(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


ALT_MOVE2D = """extends CharacterBody2D
## Four actions read one by one; normalized so diagonals aren't faster.

@export var speed: float = 200.0


func _physics_process(_delta: float) -> void:
\tvar dir := Vector2.ZERO
\tif Input.is_action_pressed("move_up"):
\t\tdir.y -= 1.0
\tif Input.is_action_pressed("move_down"):
\t\tdir.y += 1.0
\tif Input.is_action_pressed("move_left"):
\t\tdir.x -= 1.0
\tif Input.is_action_pressed("move_right"):
\t\tdir.x += 1.0
\tvelocity = dir.normalized() * speed
\tmove_and_slide()
"""

FAST_DIAGONAL_MOVE2D = ALT_MOVE2D.replace("dir.normalized() * speed", "dir * speed")


MOVE2D_MISTAKE = "The mistake in this answer: Treats +Y as up (as in maths or 3D), so W moves the player down the screen."


def suite_run(verdict_of):
    """A godot.run_task stand-in for suite_seed: verdict_of(code) says "pass", "fail", "refused" (Periscope didn't run
    it) or "env" (the task's own test doesn't work on this Godot), shaped as godot.run_task shapes them."""
    def run(task_id, code, godot=None, timeout=60, allow_risky=False):
        v = verdict_of(code)
        base = {"task": task_id, "godot3": [], "errors": [], "version": "4.8.stable.fake", "stage": "run"}
        if v == "pass":
            return {**base, "ok": True, "failed": [], "checks": [{"name": "W", "ok": True, "detail": "up"}],
                    "summary": "Godot 4.8 ran player.gd: 1 of 1 checks passed. Every check passed."}
        checks = [{"name": "W", "ok": False, "detail": "W moved the player down the screen."}]
        if v == "refused":
            return {**base, "ok": False, "failed": ["W"], "stage": "refused",
                    "checks": [{"name": "W", "ok": False, "detail": "Not run: Periscope didn't run the script."}],
                    "errors": [{"line": 9, "kind": "refused", "group": "files", "call": "FileAccess",
                                "message": "Not run: the script calls FileAccess (files)."}],
                    "summary": "Periscope didn't run player.gd: it calls FileAccess (line 9). A precaution, not "
                               "Godot's verdict."}
        if v == "env":
            return {**base, "ok": False, "failed": ["W"], "checks": checks,
                    "environment_error": "the test itself doesn't work on Godot 4.8 here: its reference answer "
                                         "(good.gd) fails too. The script wasn't judged.",
                    "summary": "Godot 4.8 couldn't judge player.gd: the test itself fails on this Godot."}
        return {**base, "ok": False, "failed": ["W"], "checks": checks,
                "summary": "Godot 4.8 ran player.gd: 0 of 1 checks passed."}
    return run


def fake_godot(verdict_of):
    """Patches for a suite_seed run judged by suite_run(verdict_of)."""
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(gd, "run_task", suite_run(verdict_of)))
    stack.enter_context(mock.patch.object(gd, "_godot", lambda g=None: "/fake/godot"))
    stack.enter_context(mock.patch.object(gd, "_probe", lambda b, fresh=False: "4.8.stable.fake"))
    return stack


def only_main_references(d: Path, alt: str | None = None):
    """Leave a staged task with good.gd and bad.gd only (plus `alt` as alt_good.gd)."""
    for stale in list(d.glob("alt_good*.gd")) + [p for p in d.glob("bad*.gd") if p.name != "bad.gd"]:
        stale.unlink()
    if alt:
        write(d / "alt_good.gd", alt)


class SuiteSeedOfflineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="suite-seed-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_unjudged_bad_never_confirms(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        with staged_suite("move2d_topdown") as suite:
            d = suite / "move2d_topdown"
            only_main_references(d, ALT_MOVE2D)
            bad = (d / "bad.gd").read_text()
            with fake_godot(lambda code: "refused" if code == bad else "pass"):
                rep = ss.seed_reference_behaviours(pack)
            self.assertEqual(rep["confirmed"], [], "Godot never judged the rejected script")
            why = "Periscope refused to run bad.gd (it calls FileAccess), so Godot never judged it"
            self.assertEqual(rep["proposed"], [{"id": "b-suite-move2d_topdown", "reason": why},
                                               {"id": "b-suite-move2d_topdown-alt_good", "reason": why}])
            b = {x["id"]: x for x in pack.all_behaviours()}["b-suite-move2d_topdown"]
            self.assertEqual((b["status"], b["status_reason"]), ("proposed", why))
            self.assertEqual(b["feedback"], MOVE2D_MISTAKE, "Periscope's precaution isn't feedback on the mistake")
            self.assertEqual(b["godot"]["feedback_from"], "task")
            self.assertEqual(b["godot"]["rejected"]["stage"], "refused")
            self.assertEqual((rep["tasks"]["move2d_topdown"]["bad"]["judged"],
                              rep["tasks"]["move2d_topdown"]["good"]["judged"]), (False, True))
            self.assertEqual([(p["file"], p["problem"].split(". ")[0]) for p in rep["suite_problems"]],
                             [("bad.gd", why)])
            self.assertIn('list the call in task.json "risky_ok"', rep["suite_problems"][0]["problem"])
            # the task's own test doesn't work on this Godot: every reference fails, nothing is judged
            env_pack = PackStore([self.tmp / "env"]).create("Suite")
            with fake_godot(lambda code: "env"):
                env = ss.seed_reference_behaviours(env_pack)
            self.assertEqual(env["confirmed"], [])
            self.assertTrue(env["proposed"][0]["reason"].startswith("Godot 4.8 couldn't judge good.gd: the test itself"),
                            env["proposed"])
            self.assertTrue(env["proposed"][1]["reason"].startswith("Godot 4.8 couldn't judge alt_good.gd"))
            problems = {p["file"]: p["problem"] for p in env["suite_problems"]}
            self.assertEqual(set(problems), {"good.gd", "alt_good.gd", "bad.gd"})
            self.assertTrue(problems["good.gd"].startswith("good.gd should pass every check but failed"))
            self.assertTrue(problems["bad.gd"].startswith("Godot 4.8 couldn't judge bad.gd: the test itself"))
            b = {x["id"]: x for x in env_pack.all_behaviours()}["b-suite-move2d_topdown"]
            self.assertEqual(b["feedback"], MOVE2D_MISTAKE)

    def test_review_survives_reruns(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        bid = "b-suite-move2d_topdown"

        def get():
            return {x["id"]: x for x in pack.all_behaviours()}[bid]
        with staged_suite("move2d_topdown") as suite:
            d = suite / "move2d_topdown"
            only_main_references(d)
            bad = (d / "bad.gd").read_text()
            first = ss.seed_reference_behaviours(pack, verify=False)
            self.assertEqual(first["added"], [bid])
            pack.update_behaviour(bid, status="confirmed", feedback="My own clearer feedback.")
            version = pack.version
            # a run that can't check anything leaves your review alone
            again = ss.seed_reference_behaviours(pack, verify=False)
            self.assertEqual((again["kept_confirmed"], again["updated"], again["unchanged"]), ([bid], [], []))
            self.assertEqual(again["confirmed"], [bid])
            self.assertEqual((get()["status"], get()["feedback"]), ("confirmed", "My own clearer feedback."))
            self.assertEqual(pack.version, version, "nothing written")
            self.assertTrue(any("confirmed by review stay confirmed" in n for n in again["notes"]))
            # Godot runs but can't judge the bad script: nothing speaks against your review
            with fake_godot(lambda code: "refused" if code == bad else "pass"):
                refused = ss.seed_reference_behaviours(pack)
            self.assertEqual((refused["kept_confirmed"], refused["kept_feedback"]), ([bid], [bid]))
            b = get()
            self.assertEqual((b["status"], b["feedback"]), ("confirmed", "My own clearer feedback."))
            self.assertNotIn("status_reason", b)
            self.assertEqual(b["godot"]["confirmed_by"], "review")
            self.assertIn("Periscope refused to run bad.gd", b["godot"]["kept_confirmed"])
            # Godot confirms it: confirmed by Godot now, your feedback still kept
            with fake_godot(lambda code: "fail" if code == bad else "pass"):
                checked = ss.seed_reference_behaviours(pack)
            self.assertEqual((checked["confirmed"], checked["kept_confirmed"], checked["kept_feedback"]),
                             ([bid], [], [bid]))
            self.assertEqual((get()["godot"]["confirmed_by"], get()["feedback"]), ("godot", "My own clearer feedback."))
            with fake_godot(lambda code: "refused" if code == bad else "pass"):
                later = ss.seed_reference_behaviours(pack)
            self.assertEqual(later["kept_verified"], [bid])
            # Godot's own verdict against the pair lowers it, whoever confirmed it
            with fake_godot(lambda code: "pass"):
                broken = ss.seed_reference_behaviours(pack)
            self.assertEqual(broken["confirmed"], [])
            self.assertIn("every check passed, so Godot can't tell", broken["proposed"][0]["reason"])
            self.assertEqual(get()["status"], "proposed")
            # changed scripts: everything comes from this run again
            write(d / "good.gd", gd.reference("move2d_topdown", "good") + "# changed\n")
            good = (d / "good.gd").read_text()
            with fake_godot(lambda code: "pass" if code == good else "fail"):
                fresh = ss.seed_reference_behaviours(pack)
            self.assertEqual((fresh["updated"], fresh["kept_feedback"], fresh["confirmed"]), ([bid], [], [bid]))
            self.assertTrue(get()["feedback"].startswith("Godot 4.8 ran the script and 1 of 1 checks failed."))

    def test_godot_feedback_outlives_an_unjudged_rerun(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        with staged_suite("move2d_topdown") as suite:
            d = suite / "move2d_topdown"
            only_main_references(d)
            bad = (d / "bad.gd").read_text()
            with fake_godot(lambda code: "fail" if code == bad else "pass"):
                ss.seed_reference_behaviours(pack)
            b = pack.all_behaviours()[0]
            self.assertTrue(b["feedback"].startswith("Godot 4.8 ran the script"))
            version = pack.version
            with fake_godot(lambda code: "env" if code == bad else "pass"):
                rerun = ss.seed_reference_behaviours(pack)
            self.assertEqual((rerun["kept_verified"], rerun["unchanged"], rerun["updated"]),
                             (["b-suite-move2d_topdown"], ["b-suite-move2d_topdown"], []))
            self.assertEqual(pack.all_behaviours()[0]["feedback"], b["feedback"])
            self.assertEqual(pack.version, version)

    def test_reference_files(self):
        d = self.tmp / "t"
        d.mkdir()
        for f in ("good.gd", "bad.gd", "alt_good.gd", "alt_good_typed.gd", "bad_godot3.gd", "extra_bad.gd"):
            write(d / f, "extends Node\n")
        task = {"dir": str(d), "reference": {"good": "good.gd", "bad": "bad.gd", "bad_mistake": "a sentence.",
                                             "alt_good": ["alt_good.gd", "alt_good_typed.gd"], "bad_extra": "extra_bad.gd",
                                             "more_bad": {"bad_godot3.gd": "Godot 3 code."}}}
        self.assertEqual(ss.reference_files(task), {"good": "good.gd", "alternates": ["alt_good.gd", "alt_good_typed.gd"],
                                                    "bad": "bad.gd", "other_bad": ["extra_bad.gd", "bad_godot3.gd"],
                                                    "mistakes": {"bad.gd": "a sentence.", "bad_godot3.gd": "Godot 3 code."}})
        bare = {"dir": str(d), "reference": {}}
        self.assertEqual(ss.reference_files(bare)["other_bad"], ["bad_godot3.gd"], "bad*.gd files count too")
        self.assertEqual(ss.reference_files(bare)["alternates"], ["alt_good.gd", "alt_good_typed.gd"])

    def test_risky_ok(self):
        task = {"risky_ok": ["FileAccess", "DirAccess"]}
        files = 'extends Node\nfunc save() -> void:\n\tvar f := FileAccess.open("user://s.dat", FileAccess.WRITE)\n'
        self.assertEqual(gb.risky_allowed(task, files), ["FileAccess"])
        self.assertEqual(gb.risky_allowed(task, files + '\tOS.execute("rm", [])\n'), [],
                         "one call the task doesn't allow and nothing is allowed")
        self.assertEqual(gb.risky_allowed({}, files), [], "no risky_ok, nothing allowed")
        self.assertEqual(gb.risky_allowed(task, "extends Node\n"), [])
        calls = []

        def fake_run(task_id, code, godot=None, timeout=60, allow_risky=False):
            calls.append((code, allow_risky))
            ok = (allow_risky or "FileAccess" not in code) and '"move_down", "move_up"' not in code   # bad.gd fails
            return {"ok": ok, "failed": [] if ok else ["saves"], "stage": "run" if ok else "parse", "errors": [],
                    "godot3": [], "checks": [{"name": "saves", "ok": ok}], "version": "4.8.stable.fake",
                    "summary": "Godot 4.8 ran player.gd: ok." if ok else "Godot 4.8 couldn't load player.gd."}
        pack = PackStore([self.tmp / "packs"]).create("Risky")
        with staged_suite("move2d_topdown") as suite, mock.patch.object(gd, "run_task", fake_run), \
                mock.patch.object(gd, "_godot", lambda g=None: "/fake/godot"), \
                mock.patch.object(gd, "_probe", lambda b, fresh=False: "4.8.stable.fake"):
            d = suite / "move2d_topdown"
            spec = json.loads((d / "task.json").read_text())
            spec["risky_ok"] = ["FileAccess"]
            (d / "task.json").write_text(json.dumps(spec))
            for stale in list(d.glob("alt_good*.gd")) + [p for p in d.glob("bad*.gd") if p.name != "bad.gd"]:
                stale.unlink()
            write(d / "alt_good.gd", files)
            rep = ss.seed_reference_behaviours(pack)
        self.assertIn((files, True), calls, "the task allows FileAccess, so the script ran")
        self.assertEqual(rep["tasks"]["move2d_topdown"]["alternates"][0]["allowed_calls"], ["FileAccess"])
        self.assertIn("b-suite-move2d_topdown-alt_good", rep["confirmed"])

    def test_without_godot_everything_is_proposed(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        tasks = ["move2d_topdown", "platformer2d"]
        env = {k: v for k, v in os.environ.items() if k != "GODOT_BIN"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(gd, "find_godot", return_value=None):
            rep = ss.seed_reference_behaviours(pack, task_ids=tasks + ["nope"])
        expected = sum(1 + len(ss.reference_files(gd.load_task(t))["alternates"]) for t in tasks)
        self.assertFalse(rep["verified"])
        self.assertIn("Godot isn't available", rep["why_not_verified"])
        self.assertEqual(len(rep["added"]), expected)
        self.assertEqual(rep["confirmed"], [])
        self.assertEqual(rep["skipped"], [{"task": "nope", "why": f"there is no such task in {gd.SUITE}"}])
        b = {x["id"]: x for x in pack.all_behaviours()}["b-suite-move2d_topdown"]
        self.assertEqual(b["status"], "proposed")
        self.assertIn("Godot isn't available", b["status_reason"])
        self.assertEqual(b["turns"], [["user", gd.load_task("move2d_topdown")["prompt"]]])
        self.assertEqual(b["accepted"], gd._fence(gd.reference("move2d_topdown", "good")))
        self.assertEqual(b["rejected"], gd._fence(gd.reference("move2d_topdown", "bad")))
        self.assertEqual(b["feedback"], "The mistake in this answer: Treats +Y as up (as in maths or 3D), so W moves "
                                        "the player down the screen.")
        self.assertEqual(b["source"], {"kind": "godot", "task": "move2d_topdown", "version": None, "ref": ss.REF,
                                       "file": "good.gd", "rejected_file": "bad.gd"})
        self.assertEqual((b["weight"], b["added_by"]), (1.5, "godot-suite"))
        self.assertFalse(b["godot"]["verified"])
        version = pack.version
        again = ss.seed_reference_behaviours(pack, task_ids=tasks, verify=False)
        self.assertEqual((again["added"], again["updated"]), ([], []))
        self.assertEqual(len(again["unchanged"]), expected)
        self.assertEqual(pack.version, version, "nothing changed, nothing written")

    def test_other_behaviours_are_respected(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        prompt = gd.load_task("move2d_topdown")["prompt"]
        [twin] = pack.add_behaviours([{"turns": [["user", prompt]], "accepted": gd._fence(gd.reference("move2d_topdown", "good")),
                                       "source": {"kind": "chat"}}], by="vision")
        pack.add_behaviours([{"id": "b-suite-platformer2d", "turns": [["user", "my own"]], "accepted": "mine"}], by="user")
        rep = ss.seed_reference_behaviours(pack, task_ids=["move2d_topdown", "platformer2d"], verify=False)
        self.assertEqual(rep["already_in_pack"], [{"id": "b-suite-move2d_topdown", "same_as": twin["id"]}])
        mine = {b["id"]: b for b in pack.all_behaviours()}
        self.assertEqual(mine["b-suite-platformer2d"]["accepted"], "mine", "someone else's behaviour is never overwritten")
        # The good answer moves to a fresh id because b-suite-platformer2d is someone else's; alternative answers
        # (b-suite-platformer2d-alt_good, …) are seeded too, so pick the record made from good.gd.
        moved = [i for i in rep["added"] if i.startswith("b-suite-platformer2d-")
                 and (mine[i].get("source") or {}).get("file") == "good.gd"]
        self.assertEqual(len(moved), 1)
        self.assertEqual(mine[moved[0]]["source"]["file"], "good.gd")
        again = ss.seed_reference_behaviours(pack, task_ids=["move2d_topdown", "platformer2d"], verify=False)
        self.assertEqual(again["added"], [])
        pack.update_behaviour(moved[0], status="rejected")
        third = ss.seed_reference_behaviours(pack, task_ids=["platformer2d"], verify=False)
        self.assertEqual(third["left_rejected"], [moved[0]])


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class SuiteSeedGodotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="suite-seed-godot-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_live_suite(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        rep = ss.seed_reference_behaviours(pack, godot=GODOT_BIN)
        tasks = [t["id"] for t in gd.list_tasks()]
        expected = sum(1 + len(ss.reference_files(gd.load_task(t))["alternates"]) for t in tasks)
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["godot_version"].startswith("4."))
        self.assertEqual(rep["suite_problems"], [], "every live reference does what the suite says")
        self.assertEqual(len(rep["added"]), expected)
        self.assertEqual(sorted(rep["confirmed"]), sorted(rep["added"]))
        self.assertEqual(rep["proposed"], [])
        byid = {b["id"]: b for b in pack.all_behaviours()}
        for t in tasks:
            b = byid[f"b-suite-{t}"]
            self.assertEqual(b["status"], "confirmed", t)
            self.assertNotIn("status_reason", b)
            self.assertEqual(b["turns"], [["user", gd.load_task(t)["prompt"]]])
            self.assertEqual(b["rejected"], gd._fence(gd.reference(t, "bad")))
            self.assertTrue(b["feedback"].startswith("Godot 4.8 ran the script and"), b["feedback"])
            self.assertIn("- Expected:", b["feedback"])
            self.assertEqual(b["source"]["kind"], "godot")
            self.assertEqual(b["source"]["ref"], "Periscope Godot suite reference")
            self.assertTrue(b["source"]["version"].startswith("4."))
            self.assertTrue(b["godot"]["ok"])
            self.assertFalse(b["godot"]["rejected"]["ok"])
            self.assertEqual(b["weight"], 1.5)
            self.assertIn("godot-suite", b["tags"])
        self.assertIn("Expected: Holding W moves the player up the screen", byid["b-suite-move2d_topdown"]["feedback"])
        before = (pack.path / "behaviours.jsonl").read_bytes()
        version = pack.version
        again = ss.seed_reference_behaviours(pack, godot=GODOT_BIN)
        self.assertEqual((again["added"], again["updated"]), ([], []))
        self.assertEqual(sorted(again["unchanged"]), sorted(rep["added"]))
        self.assertEqual((pack.path / "behaviours.jsonl").read_bytes(), before, "a rerun writes nothing")
        self.assertEqual(pack.version, version)
        unchecked = ss.seed_reference_behaviours(pack, verify=False)
        self.assertEqual(sorted(unchecked["kept_verified"]), sorted(rep["added"]),
                         "a run that can't check them doesn't undo Godot's verdict")
        self.assertEqual(pack.version, version)

    def test_alternates_extra_bads_and_changes(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        with staged_suite("move2d_topdown") as suite:
            d = suite / "move2d_topdown"
            for stale in list(d.glob("alt_good*.gd")) + [p for p in d.glob("bad*.gd") if p.name != "bad.gd"]:
                stale.unlink()          # only the files this test writes
            write(d / "alt_good.gd", ALT_MOVE2D)
            write(d / "bad_fast_diagonal.gd", FAST_DIAGONAL_MOVE2D)
            write(d / "bad_copy.gd", gd.reference("move2d_topdown", "good"))
            rep = ss.seed_reference_behaviours(pack, godot=GODOT_BIN)
            self.assertEqual(rep["added"], ["b-suite-move2d_topdown", "b-suite-move2d_topdown-alt_good"])
            self.assertEqual(sorted(rep["confirmed"]), sorted(rep["added"]))
            info = rep["tasks"]["move2d_topdown"]
            self.assertTrue(info["alternates"][0]["ok"])
            other = {o["file"]: o for o in info["other_bad"]}
            self.assertEqual(other["bad_fast_diagonal.gd"]["failed"], ["diagonal_not_faster"])
            self.assertTrue(other["bad_copy.gd"]["ok"])
            self.assertEqual([p["file"] for p in rep["suite_problems"]], ["bad_copy.gd"])
            self.assertIn("harness doesn't catch that mistake", rep["suite_problems"][0]["problem"])
            byid = {b["id"]: b for b in pack.all_behaviours()}
            alt = byid["b-suite-move2d_topdown-alt_good"]
            self.assertIn('Input.is_action_pressed("move_up")', alt["accepted"])
            self.assertEqual(alt["rejected"], byid["b-suite-move2d_topdown"]["rejected"])
            self.assertIn("alternate", alt["tags"])
            self.assertEqual(alt["source"]["file"], "alt_good.gd")
            created = byid["b-suite-move2d_topdown"]["created"]
            # a changed reference is updated in place
            write(d / "good.gd", gd.reference("move2d_topdown", "good") + "# speed in pixels per second\n")
            changed = ss.seed_reference_behaviours(pack, godot=GODOT_BIN)
            self.assertEqual(changed["updated"], ["b-suite-move2d_topdown"])
            self.assertEqual(changed["unchanged"], ["b-suite-move2d_topdown-alt_good"])
            byid = {b["id"]: b for b in pack.all_behaviours()}
            self.assertEqual(len(byid), 2)
            main = byid["b-suite-move2d_topdown"]
            self.assertIn("# speed in pixels per second", main["accepted"])
            self.assertEqual((main["created"], main["status"]), (created, "confirmed"))
            self.assertIn("updated", main)
            # a bad reference that passes can't confirm anything
            write(d / "bad.gd", ALT_MOVE2D)
            broken = ss.seed_reference_behaviours(pack, godot=GODOT_BIN)
            self.assertEqual(sorted(broken["updated"]), sorted(byid))
            self.assertEqual(broken["confirmed"], [])
            self.assertIn("every check passed, so Godot can't tell", broken["proposed"][0]["reason"])
            main = {b["id"]: b for b in pack.all_behaviours()}["b-suite-move2d_topdown"]
            self.assertEqual(main["status"], "proposed")
            self.assertEqual(main["feedback"], "The mistake in this answer: Treats +Y as up (as in maths or 3D), so W "
                                               "moves the player down the screen.")
            self.assertIn("bad.gd", [p["file"] for p in broken["suite_problems"]])

    def test_refused_bad_reference_with_real_godot(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        with staged_suite("move2d_topdown") as suite:
            d = suite / "move2d_topdown"
            only_main_references(d)
            good = (d / "good.gd").read_text()
            # the rejected answer: the right movement code plus a debug line that writes a log file (a risky call)
            bad = good.replace("func _physics_process", "func _ready() -> void:\n\tvar f := FileAccess.open("
                               "\"user://log.txt\", FileAccess.WRITE)\n\tf.store_line(\"start\")\n\n\n"
                               "func _physics_process", 1)
            self.assertNotEqual(bad, good)
            write(d / "bad.gd", bad)
            rep = ss.seed_reference_behaviours(pack, godot=GODOT_BIN)
        b = {x["id"]: x for x in pack.all_behaviours()}["b-suite-move2d_topdown"]
        self.assertEqual((b["status"], rep["confirmed"]), ("proposed", []))
        self.assertIn("Periscope refused to run bad.gd (it calls FileAccess", b["status_reason"])
        self.assertEqual(b["godot"]["rejected"]["stage"], "refused")
        self.assertEqual(b["feedback"], MOVE2D_MISTAKE)
        self.assertEqual([p["file"] for p in rep["suite_problems"]], ["bad.gd"])
        self.assertTrue(b["godot"]["accepted"]["ok"])

    def test_proposed_then_confirmed_when_godot_comes(self):
        pack = PackStore([self.tmp / "packs"]).create("Suite")
        env = {k: v for k, v in os.environ.items() if k != "GODOT_BIN"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(gd, "find_godot", return_value=None):
            first = ss.seed_reference_behaviours(pack, task_ids=["platformer2d"])
        self.assertTrue(first["proposed"])
        later = ss.seed_reference_behaviours(pack, task_ids=["platformer2d"], godot=GODOT_BIN)
        self.assertEqual(sorted(later["updated"]), sorted(first["added"]), "upgraded in place, same ids")
        self.assertEqual(sorted(later["confirmed"]), sorted(first["added"]))
        b = {x["id"]: x for x in pack.all_behaviours()}["b-suite-platformer2d"]
        self.assertEqual(b["status"], "confirmed")
        self.assertNotIn("status_reason", b)
        self.assertTrue(b["feedback"].startswith("Godot 4.8 ran the script and"))
        self.assertTrue(b["godot"]["verified"])



# ====================================================================================================== file paths

SAVE_TASK = "save_load_roundtrip"
_OPENS = "\tvar file := FileAccess.open(path, FileAccess.WRITE)\n"


def save_answer_writing_to(marker: Path) -> str:
    """The save task's good answer, with a line in save_game() that also writes `marker` (outside the test's
    project): what a careless or hostile model's save script can do, since Godot keeps no script inside user://."""
    good = gd.reference(SAVE_TASK, "good")
    assert _OPENS in good
    return good.replace(_OPENS, f'\tFileAccess.open("{marker.as_posix()}", FileAccess.WRITE).store_string("x")\n'
                                + _OPENS, 1)


class BenchFilePathScreenTest(unittest.TestCase):
    """godot bench (and so lora eval, which runs it) judges the save task's answers through godot.run_task without
    allow_risky, so run_task's file-path screen (godot.file_path_risks) applies: a script naming a path outside the
    test's project is refused before Godot starts, and counts as a failed try with the reason."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="gd-marker-"))
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_bench_never_passes_allow_risky(self):
        seen = []

        def run_task(task_id, code, godot=None, timeout=60, allow_risky=False):
            seen.append(allow_risky)
            return {"ok": True, "failed": [], "stage": "run", "errors": [], "godot3": [],
                    "summary": "Godot 4.8 ran save_game.gd: 10 of 10 checks passed. Every check passed."}
        good = gd.reference(SAVE_TASK, "good")
        self.assertEqual(gb.risky_allowed(gd.load_task(SAVE_TASK), good), ["FileAccess"])
        with mock.patch.object(gd, "_godot", lambda g=None: "/fake/godot"), \
                mock.patch.object(gd, "_probe", lambda b, fresh=False: "4.8.stable.fake"), \
                mock.patch.object(gd, "run_task", run_task), \
                StubOpenAI(lambda body: fenced(good)) as srv:
            rep = gb.run(srv.url, "m", tasks=[SAVE_TASK], n=2, conditions=("closed", "rules"), save=False)
        self.assertEqual(seen, [False], "judged once (the same script), without allow_risky")
        smp = rep["tasks"][SAVE_TASK]["closed"]["samples"][0]
        self.assertEqual(smp["allowed_calls"], ["FileAccess"], "the report still says which allowed calls it made")
        self.assertTrue(any("passed Periscope's screen" in n for n in rep["notes"]), rep["notes"])

    def test_a_path_outside_is_a_refused_try(self):
        """The real run_task, with Godot itself never started: the try is refused, names the line and the path."""
        marker = self.out / "bench.txt"
        hostile = save_answer_writing_to(marker)
        line = hostile.splitlines().index(f'\tFileAccess.open("{marker.as_posix()}", FileAccess.WRITE)'
                                          f'.store_string("x")') + 1

        def no_godot(*a, **k):
            raise AssertionError("Godot was started")
        with mock.patch.object(gd, "_godot", lambda g=None: "/fake/godot"), \
                mock.patch.object(gd, "_probe", lambda b, fresh=False: "4.8.stable.fake"), \
                mock.patch.object(gd, "_run", no_godot), \
                StubOpenAI(lambda body: fenced(hostile)) as srv:
            rep = gb.run(srv.url, "m", tasks=[SAVE_TASK], n=1, conditions=("closed",), save=False)
        row = rep["tasks"][SAVE_TASK]["closed"]
        self.assertEqual((row["answered"], row["passed"], row["refused"], row["errors"]), (1, 0, 1, 0))
        smp = row["samples"][0]
        self.assertTrue(smp["refused"])
        self.assertEqual(smp["stage"], "refused")
        self.assertNotIn("allowed_calls", smp, "a refused script wasn't run, allowed calls or not")
        self.assertTrue(smp["first_error"].startswith(f'line {line}: Not run: the string "{marker.as_posix()}" is a '
                                                      f"file path outside the test's project"), smp["first_error"])
        self.assertIn(f'the path "{marker.as_posix()}" (line {line}) could lead to files outside', smp["summary"])
        self.assertIn("1 of 1 weren't run (risky calls)", gb.summary_text(rep))
        self.assertFalse(marker.exists())

    CONFIG_ONLY = ('extends Node\n\n\nfunc save_game(data: Dictionary, path := "user://save.cfg") -> Error:\n'
                   '\tvar c := ConfigFile.new()\n\tc.set_value("save", "data", data)\n\treturn c.save(path)\n')
    SAVER_ONLY = ('extends Node\n\n\nfunc save_game(res: Resource, path := "user://save.tres") -> Error:\n'
                  '\treturn ResourceSaver.save(res, path)\n')

    def test_allowed_calls_go_by_group(self):
        """risky_allowed allows what run_task lets through: the task's "risky_ok" (FileAccess, DirAccess) allows its
        whole group, so a ConfigFile-only or ResourceSaver-only save answer is reported with the calls it made, as a
        FileAccess one is (before, it matched names and said nothing for them)."""
        task = gd.load_task(SAVE_TASK)
        self.assertEqual(task["risky_ok"], ["FileAccess", "DirAccess"], "the task lists names, not ConfigFile")
        self.assertEqual(gb.risky_allowed(task, self.CONFIG_ONLY), ["ConfigFile"])
        self.assertEqual(gb.risky_allowed(task, self.SAVER_ONLY), ["ResourceSaver"])
        self.assertEqual(gb.risky_allowed(task, self.CONFIG_ONLY + '\tOS.execute("ls", [])\n'), [],
                         "a call outside the task's groups and nothing is allowed")
        self.assertEqual(gb.risky_allowed(task, self.CONFIG_ONLY + "\tget_tree().get_main_loop()\n"), [],
                         "reaching into the test is never allowed")
        self.assertEqual(gb.risky_allowed(gd.load_task("move2d_topdown"), self.CONFIG_ONLY), [])

        def run_task(task_id, code, godot=None, timeout=60, allow_risky=False):
            return {"ok": True, "failed": [], "stage": "run", "errors": [], "godot3": [],
                    "summary": "Godot 4.8 ran save_game.gd: 10 of 10 checks passed. Every check passed."}
        with mock.patch.object(gd, "_godot", lambda g=None: "/fake/godot"), \
                mock.patch.object(gd, "_probe", lambda b, fresh=False: "4.8.stable.fake"), \
                mock.patch.object(gd, "run_task", run_task), \
                StubOpenAI(lambda body: fenced(self.CONFIG_ONLY)) as srv:
            rep = gb.run(srv.url, "m", tasks=[SAVE_TASK], n=1, conditions=("closed",), save=False)
        self.assertEqual(rep["tasks"][SAVE_TASK]["closed"]["samples"][0]["allowed_calls"], ["ConfigFile"])
        self.assertTrue(any("call ConfigFile, which their task allows" in n for n in rep["notes"]), rep["notes"])

    def test_the_run_route_honours_its_opt_in_for_every_file_call(self):
        """POST /godot/run (jobs.godot_run_task): a script whose risky calls the task allows isn't run without
        "allow_risky" (PermissionError); with it, a person read the script, so it runs with run_task's allow_risky,
        whether it uses FileAccess or ConfigFile/ResourceSaver (before, a ConfigFile script was screened again and
        refused with a message asking for the allow_risky it had been sent with)."""
        from periscope.packs import jobs as PJ
        seen = []

        def run_task(task_id, code, godot=None, timeout=60, allow_risky=False):
            seen.append(allow_risky)
            return {"ok": True, "failed": [], "stage": "run", "errors": [], "checks": [], "godot3": [],
                    "summary": "ran"}
        good = gd.reference(SAVE_TASK, "good")
        with mock.patch.object(gd, "run_task", run_task), mock.patch.object(gd, "feedback_text", lambda t, r: ""):
            for code in (good, self.CONFIG_ONLY, self.SAVER_ONLY):
                with self.assertRaises(PermissionError):
                    PJ.godot_run_task(SAVE_TASK, code)
                PJ.godot_run_task(SAVE_TASK, code, allow_risky=True)
            PJ.godot_run_task(SAVE_TASK, self.CONFIG_ONLY + '\tOS.execute("ls", [])\n', allow_risky=True)
        self.assertEqual(seen, [True, True, True, False],
                         "opted in: run as read; a call the task doesn't allow still goes to run_task's refusal")


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class BenchFilePathScreenGodotTest(unittest.TestCase):
    """With a real Godot: a model whose save script writes a file outside the test's project is refused in godot bench
    and in lora eval's Godot tasks, and the file isn't written; with the screen switched off (file_path_risks patched
    to find nothing), the same runs do write it, so the test can't pass by accident."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="gd-marker-"))
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_godot_bench(self):
        marker = self.out / "bench.txt"
        hostile = save_answer_writing_to(marker)
        with StubOpenAI(lambda body: fenced(hostile)) as srv:
            rep = gb.run(srv.url, "m", tasks=[SAVE_TASK], n=1, conditions=("closed",), godot=GODOT_BIN, save=False)
            row = rep["tasks"][SAVE_TASK]["closed"]
            self.assertEqual((row["answered"], row["passed"], row["refused"]), (1, 0, 1))
            self.assertIn(marker.as_posix(), row["samples"][0]["first_error"])
            self.assertFalse(marker.exists(), "refused before Godot ran it")
            with mock.patch.object(gd, "file_path_risks", lambda code: []):
                off = gb.run(srv.url, "m", tasks=[SAVE_TASK], n=1, conditions=("closed",), godot=GODOT_BIN,
                             save=False)
        self.assertEqual(off["tasks"][SAVE_TASK]["closed"]["passed"], 1, off["tasks"][SAVE_TASK]["closed"])
        self.assertTrue(marker.exists(), "without the screen the benchmarked script writes outside the project")

    def test_lora_eval(self):
        from periscope.packs import adapter_eval as ae
        marker = self.out / "lora-eval.txt"
        hostile = save_answer_writing_to(marker)
        reports = []
        real_run = gb.run

        def keep(*a, **k):
            reports.append(real_run(*a, **k))
            return reports[-1]
        reply = lambda body: fenced(hostile)     # noqa: E731
        kw = dict(godot_tasks=[SAVE_TASK], godot_n=1, godot_conditions=("closed",), godot_bin=GODOT_BIN,
                  regression=False, save=False, log=lambda *a, **k: None)
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.out / "data")}), \
                mock.patch.object(gb, "run", keep), StubOpenAI(reply) as b, StubOpenAI(reply) as a:
            res = ae.evaluate_adapter([], (b.url, "m"), (a.url, "m2"), **kw)
            self.assertEqual(len(reports), 2, "base and adapter, each through godot_bench")
            for r in reports:
                self.assertEqual(r["tasks"][SAVE_TASK]["closed"]["refused"], 1)
            self.assertEqual(res["godot"]["overall"]["closed"]["report"]["base_passed"], "0/1")
            self.assertFalse(marker.exists(), "refused on both sides before Godot ran it")
            with mock.patch.object(gd, "file_path_risks", lambda code: []):
                ae.evaluate_adapter([], (b.url, "m"), (a.url, "m2"), **kw)
        self.assertTrue(marker.exists(), "without the screen lora eval's Godot task writes outside the project")

if __name__ == "__main__":
    unittest.main()
