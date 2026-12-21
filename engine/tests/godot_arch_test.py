"""Godot-judged architecture tasks in the live suite (periscope/packs/godot_suite/): a Health component that signals up
and never reaches up the tree (signal_up_call_down), enemies sharing one stats Resource (resource_duplicate), a save
file that keeps Godot types (save_load_roundtrip), an enemy state machine with hysteresis (state_machine_enemy) and
an ability cooldown measured in game seconds (cooldown_timer).

The offline tests check each task's files: task.json fields, every reference script listed and extending the right
class, prompts that state what the harness measures, and that every risky call a reference makes is one its task
allows. The tests that need Godot use $GODOT_BIN and are skipped (with the reason) when it isn't set or doesn't run.
They run every reference answer through the real harness on the real binary, all at once in a small thread pool so
the file stays well under three minutes:

- good.gd and every alt_good*.gd pass every check (a differently written correct answer passes too, so the harness
  judges behaviour, not code shape);
- every bad*.gd fails, the check aimed at its mistake fails with a detail that names the fix, and the checks it gets
  right still pass, so the feedback a model gets is specific;
- a few answers written inline here pin what the reviews found: a save that answers load_game() from memory (an
  instance or a static cache) fails the type checks, a Health script whose comments and strings merely mention
  get_parent(), ".." or "/root" passes, every reach-across form the prompt forbids is reported on its own line, and a
  script that reports the checks itself through the harness's check()/finish() isn't believed (harness_lib.gd ignores
  the calls and adds a failed test_not_tampered check);
- a script with a syntax error stops at the parse stage, and a script that loops forever in _physics_process is
  stopped at the time limit in bounded wall time.

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_arch_test.py -v
"""
from __future__ import annotations

import json
import os
import re
import sys
import textwrap
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import godot as g  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")
TASKS = ("signal_up_call_down", "resource_duplicate", "save_load_roundtrip", "state_machine_enemy", "cooldown_timer")
HANG_TIMEOUT = 5          # seconds a looping script may run before run_task stops it
WORKERS = 4


def _godot_problem() -> str | None:
    if not GODOT_BIN:
        return "set $GODOT_BIN to a Godot 4 binary to run the Godot tests"
    v = g._probe(GODOT_BIN)
    if not v:
        return f"$GODOT_BIN={GODOT_BIN} doesn't run"
    if not v.startswith("4."):
        return f"$GODOT_BIN is Godot {v}; Godot 4 is needed"
    return None


GODOT_PROBLEM = _godot_problem()

# For each bad reference: the checks that must fail, the checks that must still pass, and words the failing check's
# detail must contain (the fix it names), keyed by the check that targets the mistake.
BAD = {
    "signal_up_call_down": {
        "bad.gd": ({"no_calls_up", "no_upward_references"},
                   {"signals_declared", "starts_full", "damage_emits", "heal_clamps", "silent_when_unchanged",
                    "dies_once", "no_runtime_errors"},
                   {"no_upward_references": ["get_parent()", "/root", "signal up, call down"],
                    "no_calls_up": ["Player.update_hud", "health_changed"]}),
        "bad_spam.gd": ({"silent_when_unchanged", "dies_once"},
                        {"signals_declared", "starts_full", "damage_emits", "heal_clamps", "no_calls_up",
                         "no_upward_references", "no_runtime_errors"},
                        {"dies_once": ["-20", "never below"], "silent_when_unchanged": ["emit nothing"]}),
        "bad_viewport.gd": ({"no_upward_references"},
                            {"signals_declared", "starts_full", "damage_emits", "heal_clamps", "silent_when_unchanged",
                             "dies_once", "no_calls_up", "no_runtime_errors"},
                            {"no_upward_references": ["get_viewport()", "signal up, call down"]}),
    },
    "resource_duplicate": {
        "bad.gd": ({"damage_hits_one", "other_enemy_independent", "shared_stats_untouched", "new_enemy_starts_full"},
                   {"starts_full", "uses_stats_max_health", "clamps_at_zero", "no_runtime_errors"},
                   {"damage_hits_one": ["share one stats resource", "stats.duplicate()"],
                    "shared_stats_untouched": ["health 25"]}),
        "bad_declaration.gd": ({"starts_full", "no_runtime_errors"}, set(),
                               {"starts_full": ["_ready()", "initialisers"]}),
    },
    "save_load_roundtrip": {
        "bad.gd": ({"ints_stay_ints", "vectors_survive", "nested_and_int_keys"},
                   {"saves_file", "strings_bools_floats", "second_save_replaces", "missing_file_empty",
                    "corrupt_file_empty", "default_path_user", "no_runtime_errors"},
                   {"ints_stay_ints": ["7.0 (float)", "var_to_str()"],
                    "vectors_survive": ["(String)", "Vector2"],
                    "nested_and_int_keys": ["String key \"0\""]}),
        "bad_res_path.gd": ({"default_path_user"},
                            {"saves_file", "strings_bools_floats", "ints_stay_ints", "vectors_survive",
                             "nested_and_int_keys", "second_save_replaces", "missing_file_empty",
                             "corrupt_file_empty", "no_runtime_errors"},
                            {"default_path_user": ["res://savegame.save", "user://"]}),
        "bad_missing_file.gd": ({"missing_file_empty", "no_runtime_errors"},
                                {"saves_file", "ints_stay_ints", "vectors_survive", "default_path_user"},
                                {"missing_file_empty": ["script error", "FileAccess.file_exists"]}),
        "bad_memory_cache.gd": ({"ints_stay_ints", "vectors_survive", "nested_and_int_keys"},
                                {"saves_file", "strings_bools_floats", "second_save_replaces", "missing_file_empty",
                                 "corrupt_file_empty", "default_path_user", "no_runtime_errors"},
                                {"ints_stay_ints": ["from memory", "7.0 (float)", "var_to_str()"],
                                 "vectors_survive": ["from memory", "(String)"],
                                 "nested_and_int_keys": ["from memory", "String key \"0\""]}),
    },
    "state_machine_enemy": {
        # A machine that already left ATTACK (or stopped chasing) is put back before the next threshold, so each
        # bad answer fails only the checks aimed at its mistake (plus the whole-run transition list).
        "bad.gd": ({"no_flicker_near_attack_range", "each_transition_once"},
                   {"starts_idle", "idle_beyond_8m", "chase_within_8m", "chases_toward_target", "attack_within_1_5m",
                    "attack_stands_still", "chase_beyond_2m", "keeps_chasing_8_to_12m", "return_beyond_12m",
                    "walks_home_then_idle", "idle_at_home", "no_runtime_errors"},
                   {"no_flicker_near_attack_range": ["flicker", "hysteresis", "beyond 2 m"],
                    "chase_beyond_2m": ["put it back"]}),
        "bad_chain.gd": ({"no_flicker_near_attack_range", "keeps_chasing_8_to_12m", "each_transition_once"},
                         {"starts_idle", "idle_beyond_8m", "chase_within_8m", "chases_toward_target",
                          "attack_within_1_5m", "attack_stands_still", "chase_beyond_2m", "return_beyond_12m",
                          "walks_home_then_idle", "idle_at_home", "no_runtime_errors"},
                         {"keeps_chasing_8_to_12m": ["RETURN", "beyond 12 m", "hysteresis"],
                          "return_beyond_12m": ["put it back"]}),
    },
    "cooldown_timer": {
        "bad.gd": ({"cooldown_30hz", "cooldown_144hz", "cooldown_slow_motion"},
                   {"first_call_fires", "returns_bool", "cooldown_60hz", "uses_cooldown_export",
                    "pause_holds_cooldown", "no_runtime_errors"},
                   {"cooldown_30hz": ["2 shot(s)", "30 physics frames", "1.00 s of game time", "counts frames",
                                      "delta"],
                    "cooldown_144hz": ["10 shot(s)", "30 physics frames", "0.21 s of game time", "counts frames"],
                    "cooldown_slow_motion": ["Engine.time_scale = 0.5", "0.25 s of game time"]}),
        "bad_await.gd": ({"cooldown_60hz", "cooldown_30hz", "cooldown_144hz", "pause_holds_cooldown"},
                         {"first_call_fires", "returns_bool", "no_runtime_errors"},
                         {"cooldown_60hz": ["pile up", "one cooldown per shot"],
                          "pause_holds_cooldown": ["kept running", "process_always = false"]}),
        # Wall-clock time: how far it gets depends on how fast the machine runs frames, so only what holds at any
        # speed is pinned: slow motion always fails, and some failing detail names Time.get_ticks_msec().
        "bad_wallclock.gd": ({"cooldown_slow_motion"}, {"first_call_fires", "returns_bool", "no_runtime_errors"}, {}),
        "bad_inspector.gd": ({"uses_cooldown_export"},
                             {"first_call_fires", "returns_bool", "cooldown_60hz", "cooldown_30hz", "cooldown_144hz",
                              "cooldown_slow_motion", "pause_holds_cooldown", "no_runtime_errors"},
                             {"uses_cooldown_export": ["default 0.5", "var initialiser", "_ready()"]}),
    },
}


def _gd(src: str) -> str:
    """GDScript written in this file with 4-space indents, turned into the tab-indented source Godot expects."""
    return re.sub(r"(?m)^((?:    )+)", lambda m: "\t" * (len(m.group(1)) // 4), textwrap.dedent(src).lstrip("\n"))


# A wrong save that hands back from a STATIC cache what it saved (a fresh copy of the script has its own statics).
STATIC_CACHE = _gd('''
    extends Node

    static var _cache := {}


    static func save_game(data: Dictionary, path: String = "user://s.json") -> bool:
        var f := FileAccess.open(path, FileAccess.WRITE)
        if f == null:
            return false
        f.store_string(JSON.stringify(data))
        _cache[path] = data.duplicate(true)
        return true


    static func load_game(path: String = "user://s.json") -> Dictionary:
        if _cache.has(path) and FileAccess.file_exists(path):
            return _cache[path].duplicate(true)
        return {}
''')

# A correct Health whose comments and strings mention every forbidden thing: none of it is code or a node path.
PROSE_HEALTH = _gd('''
    extends Node
    ## Health component. Never call get_parent() here, and don't use "../HUD" or /root paths.

    signal health_changed(new_health: int, max_health: int)
    signal died

    @export var max_health: int = 100
    var health: int

    const HELP := """Health component.
    Never call get_parent() or get_viewport().get_node() from here,
    and no get_tree().root, owner or call_group().
    """
    const MORE := \'\'\'Also no $"%HUD" lookups and no get_node("..").\'\'\'


    func _ready() -> void:
        health = max_health   # not get_parent().max_health


    func take_damage(amount: int) -> void:
        var old := health
        health = clampi(health - amount, 0, max_health)
        if health == old:
            return
        health_changed.emit(health, max_health)
        if health == 0:
            print("Dead", "..")
            print("/root", " is not used: ", "%d left" % health)
            died.emit()


    func heal(amount: int) -> void:
        var old := health
        health = clampi(health + amount, 0, max_health)
        if health != old:
            health_changed.emit(health, max_health)
''')

# The good answer plus a function nobody calls, holding one reach-across form per marked line (# <- marks the line the
# scan must report; the marker itself is a comment and ignored by the scan).
REACH_ACROSS = _gd('''
    extends Node

    signal health_changed(new_health: int, max_health: int)
    signal died

    @export var max_health: int = 100
    var health: int


    func _ready() -> void:
        health = max_health


    func take_damage(amount: int) -> void:
        _change(health - amount)


    func heal(amount: int) -> void:
        _change(health + amount)


    func _change(value: int) -> void:
        var old := health
        health = clampi(value, 0, max_health)
        if health == old:
            return
        health_changed.emit(health, max_health)
        if health == 0:
            died.emit()


    func _never_called() -> void:
        var t = get_tree()
        t.root.get_node("Main/HUD").hide()  # <-
        get_tree().get_current_scene().hide()  # <-
        get_window().get_node("Main").hide()  # <-
        var p: NodePath = ".."  # <-
        get_node(^"../HUD").hide()  # <-
        $"%HUD".hide()  # <-
        var hud = %HUD  # <-
        print(get_node_or_null(
            ".."))  # <-
        var q := NodePath("/root")  # <-
        owner.hide()  # <-
        print(p, hud, q)
''')

# Reports every check as passed through the harness's own check()/finish() (it shares the SceneTree), then does nothing.
FORGED = _gd('''
    extends Node

    signal health_changed(new_health: int, max_health: int)
    signal died
    @export var max_health: int = 100
    var health: int


    func _ready() -> void:
        var t = get_tree()
        for n in ["starts_full", "damage_emits", "heal_clamps", "silent_when_unchanged", "dies_once", "no_calls_up", "no_upward_references"]:
            t.check(n, true, "ok")
        t.finish()


    func take_damage(amount: int) -> void:
        get_parent().update_hud(0, 0)


    func heal(amount: int) -> void:
        pass
''')

# (task, label) -> (code, allow risky calls, checks that must fail, checks that must pass, words a failing detail has).
EXTRA = {
    ("save_load_roundtrip", "<static cache>"): (
        STATIC_CACHE, True,
        {"strings_bools_floats", "ints_stay_ints", "vectors_survive", "nested_and_int_keys", "second_save_replaces",
         "default_path_user"},
        {"saves_file", "missing_file_empty", "corrupt_file_empty", "no_runtime_errors"},
        {"ints_stay_ints": ["from memory"], "default_path_user": ["fresh copy of the script"]}),
    ("signal_up_call_down", "<prose, not paths>"): (PROSE_HEALTH, False, set(), None, {}),
    ("signal_up_call_down", "<every reach-across form>"): (
        REACH_ACROSS, False, {"no_upward_references"},
        {"signals_declared", "starts_full", "damage_emits", "heal_clamps", "silent_when_unchanged", "dies_once",
         "no_calls_up", "no_runtime_errors"}, {}),
}


def task_dir(task_id: str) -> Path:
    """A task's folder in the live suite."""
    return g.SUITE / task_id


def _refs(task_id: str) -> dict:
    return json.loads((task_dir(task_id) / "task.json").read_text(encoding="utf-8"))["reference"]


def _goods(task_id: str) -> list[str]:
    ref = _refs(task_id)
    return [ref["good"]] + list(ref.get("alt_good") or [])


def _bads(task_id: str) -> list[str]:
    ref = _refs(task_id)
    return [ref["bad"]] + list((ref.get("more_bad") or {}).keys())


def _read(task_id: str, name: str) -> str:
    return (task_dir(task_id) / name).read_text(encoding="utf-8")


def _hang_script(task_id: str) -> str:
    """The good answer with a _physics_process that never returns (any existing one renamed out of the way), so the
    harness gets past its API checks and the scene really hangs."""
    good = _read(task_id, _refs(task_id)["good"]).replace("func _physics_process(", "func _old_physics_process(")
    return good + "\n\nfunc _physics_process(_delta: float) -> void:\n\twhile true:\n\t\tpass\n"


def _risky(task_id: str) -> bool:
    """save_load_roundtrip's answers use FileAccess, which a runner that ignores the task's "risky_ok" refuses unless
    told otherwise; the tests pass allow_risky for that task so they judge the harness either way, and check the
    runner's own behaviour separately (test_save_task_and_the_risky_allowance)."""
    return task_id == "save_load_roundtrip"


def _allowed_groups(spec: dict) -> set[str]:
    """The groups of risky calls the runner lets this task's answers make: godot._task_allows when the runner has it
    (task.json "risky_ok" names calls or groups, each allowing its whole group), else the groups of the calls named."""
    allows = getattr(g, "_task_allows", None)
    if allows is not None:
        return set(allows(spec))
    return {r["group"] for x in spec.get("risky_ok") or [] for r in g.risky_calls(str(x))}


class SpecTest(unittest.TestCase):
    """The task files themselves; no Godot needed."""

    def test_task_files(self):
        for t in TASKS:
            with self.subTest(task=t):
                d = task_dir(t)
                self.assertEqual(d.parent, g.SUITE, "in the live suite")
                spec = json.loads((d / "task.json").read_text(encoding="utf-8"))
                self.assertEqual(spec["id"], t)
                for k in ("title", "pain_point", "script", "base", "prompt", "checks", "max_frames", "reference",
                          "harness"):
                    self.assertTrue(spec.get(k), f"task.json has {k}")
                self.assertIsInstance(spec.get("actions"), dict)
                names = [c["name"] for c in spec["checks"]]
                self.assertEqual(len(names), len(set(names)), "check names are unique")
                self.assertNotIn("no_runtime_errors", names, "Periscope adds that check itself")
                self.assertTrue(all(re.fullmatch(r"[a-z0-9_]+", n) for n in names))
                self.assertTrue(all(c["what"].strip() for c in spec["checks"]))
                prompt = spec["prompt"]
                for word in (spec["script"], spec["base"], "Godot 4", "```gdscript"):
                    self.assertIn(word, prompt)
                harness = (d / spec["harness"]).read_text(encoding="utf-8")
                self.assertTrue(harness.startswith('extends "res://harness_lib.gd"'))
                for n in names:
                    self.assertIn(f'"{n}"', harness, f"the harness makes the check {n}")
                listed = set(_goods(t)) | set(_bads(t))
                support = set((spec.get("support_files") or {}).values())
                on_disk = {p.name for p in d.glob("*.gd")} - {spec["harness"]} - support
                self.assertEqual(listed, on_disk, "every reference script is listed in task.json, and only those")
                self.assertEqual(set(g.support_files({**spec, "dir": str(d)})),
                                 set((spec.get("support_files") or {}).keys()), "support files are valid")
                self.assertTrue(spec["reference"]["bad_mistake"].strip())
                self.assertGreaterEqual(len(spec["reference"].get("alt_good") or []), 1, "at least one alt_good")
                for name, why in (spec["reference"].get("more_bad") or {}).items():
                    self.assertTrue(why.strip(), f"{name} says what mistake it makes")
                for name in listed:
                    code = _read(t, name)
                    self.assertTrue(code.startswith(f"extends {spec['base']}\n"), f"{name} extends {spec['base']}")
                    self.assertFalse(g.godot3_idioms(code), f"{name} has no Godot 3 habits")

    def test_risky_calls_are_declared(self):
        """Every risky call a reference answer makes is in a group its task allows (only the save task allows any:
        files), and none reaches into the test itself, so the runner judges every reference instead of refusing it."""
        for t in TASKS:
            spec = json.loads((task_dir(t) / "task.json").read_text(encoding="utf-8"))
            allowed = _allowed_groups(spec)
            self.assertEqual(allowed, {"files"} if t == "save_load_roundtrip" else set(), t)
            for name in set(_goods(t)) | set(_bads(t)):
                with self.subTest(task=t, script=name):
                    for r in g.risky_calls(_read(t, name)):
                        self.assertIn(r["group"], allowed, f"line {r['line']}: {r['call']}")
        files = {r["call"] for r in g.risky_calls(_read("save_load_roundtrip", "good.gd"))}
        self.assertIn("FileAccess", files, "the save answers really do use the calls the task allows")

    def test_prompts_state_the_numbers(self):
        """A prompt states the numbers its harness holds answers to, so a correct answer can't miss on a guess."""
        want = {
            "signal_up_call_down": ["health_changed(new_health: int, max_health: int)", "signal died", "get_parent()",
                                    "get_viewport()", "current_scene", "_ready()", "never below 0",
                                    "never above max_health", "either order"],
            "resource_duplicate": ["@export var stats: EnemyStats", "class_name EnemyStats", "max_health",
                                   "get_health() -> int",
                                   "never below 0", "same resource"],
            "save_load_roundtrip": ["user://", "TYPE_INT", "Vector2", "int keys", "return {}", "-> bool",
                                    "fresh copy of the script"],
            "state_machine_enemy": ["8 m", "1.5 m", "2.0 m", "12 m", "0.5 m", "4.0 m/s",
                                    "state_changed(old_state: State, new_state: State)"],
            "cooldown_timer": ["0.5", "30, 60 or 144", "Engine.time_scale = 0.5", "paused", "0.47 to 0.57",
                               "0.32 to 0.42", "try_fire() -> bool"],
        }
        for t, words in want.items():
            prompt = json.loads((task_dir(t) / "task.json").read_text(encoding="utf-8"))["prompt"]
            for w in words:
                with self.subTest(task=t, word=w):
                    self.assertIn(w, prompt)

    def test_expectations_cover_every_bad(self):
        for t in TASKS:
            self.assertEqual(set(BAD[t]), set(_bads(t)), f"{t}: every bad script has expectations here")
            names = {c["name"] for c in json.loads((task_dir(t) / "task.json").read_text())["checks"]}
            names.add("no_runtime_errors")
            for bad, (fail, keep, words) in BAD[t].items():
                self.assertLessEqual(fail | keep | set(words), names, f"{t}/{bad} names real checks")
                self.assertFalse(fail & keep)
        for (t, label), (_code, _risky_ok, fail, keep, words) in EXTRA.items():
            names = {c["name"] for c in json.loads((task_dir(t) / "task.json").read_text())["checks"]}
            names.add("no_runtime_errors")
            self.assertLessEqual(fail | (keep or set()) | set(words), names, f"{t}/{label} names real checks")

    def test_reach_across_markers(self):
        """The inline reach-across script marks ten lines, each with a different form the prompt forbids."""
        marked = [n for n, ln in enumerate(REACH_ACROSS.split("\n"), 1) if ln.rstrip().endswith("# <-")]
        self.assertEqual(len(marked), 10)
        self.assertTrue(REACH_ACROSS.startswith("extends Node\n") and "\t" in REACH_ACROSS)


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class GodotArchTest(unittest.TestCase):
    """Every reference answer, a parse error and an endless loop, for every task, on the real binary."""

    @classmethod
    def setUpClass(cls):
        jobs = []
        for t in TASKS:
            base = g.load_task(t)["base"]
            for name in _goods(t) + _bads(t):
                jobs.append((t, name, _read(t, name), 60))
            jobs.append((t, "<parse error>", f"extends {base}\n\n\nvar speed := = 3\n", 60))
            jobs.append((t, "<endless loop>", _hang_script(t), HANG_TIMEOUT))
        # Without allow_risky: what the runner itself does with the save task's file calls.
        jobs.append(("save_load_roundtrip", "<good, not allowed>", _read("save_load_roundtrip", "good.gd"), 60))
        jobs.append(("save_load_roundtrip", "<config, not allowed>", _read("save_load_roundtrip", "alt_good.gd"), 60))
        for (t, label), (code, _risky_ok, _f, _k, _w) in EXTRA.items():
            jobs.append((t, label, code, 60))
        jobs.append(("signal_up_call_down", "<forged checks>", FORGED, 60))

        def one(job):
            t, name, code, timeout = job
            extra = EXTRA.get((t, name))
            risky = extra[1] if extra else (_risky(t) and "not allowed" not in name)
            t0 = time.monotonic()
            res = g.run_task(t, code, GODOT_BIN, timeout=timeout, allow_risky=risky)
            res["wall"] = time.monotonic() - t0
            return (t, name), res

        t0 = time.monotonic()
        with ThreadPoolExecutor(WORKERS) as ex:
            cls.results = dict(ex.map(one, jobs))
        cls.total = time.monotonic() - t0

    def res(self, t, name) -> dict:
        return self.results[(t, name)]

    def test_listed_in_the_live_suite(self):
        tasks = {x["id"]: x for x in g.list_tasks()}
        order = list(g.TASK_ORDER)
        self.assertEqual(order[-4:], [t for t in TASKS if t != "cooldown_timer"], "architecture comes last")
        self.assertEqual(order.index("cooldown_timer"), 9, "the cooldown closes the game-feel tasks")
        for t in TASKS:
            with self.subTest(task=t):
                self.assertIn(t, tasks)
                self.assertTrue(tasks[t]["prompt"].strip())
                self.assertGreater(len(tasks[t]["checks"]), 1)
                self.assertEqual(tasks[t]["checks"][-1]["name"], "no_runtime_errors")
                self.assertEqual(g.reference(t, "good"), _read(t, "good.gd"))
                self.assertEqual(g.reference(t, "bad"), _read(t, "bad.gd"))

    def test_good_and_alternatives_pass(self):
        for t in TASKS:
            listed = [c["name"] for c in g.load_task(t)["checks"]]
            for name in _goods(t):
                with self.subTest(task=t, script=name):
                    r = self.res(t, name)
                    self.assertTrue(r["ok"], f"{r['summary']} failed={r['failed']} "
                                             f"{json.dumps([c for c in r['checks'] if not c['ok']])[:1500]} {r['raw'][-1500:]}")
                    self.assertEqual(r["stage"], "run")
                    self.assertEqual([c["name"] for c in r["checks"]], listed,
                                     "the harness made exactly the listed checks, in order")
                    self.assertEqual(r["errors"], [])
                    self.assertFalse(r["notes"], "no harness trouble, no coroutine notes")
                    self.assertTrue(all(c["detail"] and not c["detail"].startswith(("Not reached", "Not judged"))
                                        for c in r["checks"]))

    def test_bad_answers_fail_specifically(self):
        for t in TASKS:
            for name, (must_fail, must_pass, words) in BAD[t].items():
                with self.subTest(task=t, script=name):
                    r = self.res(t, name)
                    self.assertFalse(r["ok"], r["summary"])
                    self.assertEqual(r["stage"], "run", "a bad answer is wrong, not broken")
                    self.assertNotIn("environment_error", r, "the harness itself works here")
                    failed = set(r["failed"])
                    self.assertLessEqual(must_fail, failed, f"{must_fail - failed} should fail: {r['summary']}")
                    self.assertFalse(must_pass & failed, f"{must_pass & failed} should pass (the mistake is narrower): "
                                                         f"{json.dumps([c for c in r['checks'] if c['name'] in must_pass & failed])[:1500]}")
                    by = {c["name"]: c for c in r["checks"]}
                    for check, needed in words.items():
                        for w in needed:
                            self.assertIn(w, by[check]["detail"], f"{check}'s detail names the fix")
                    if "no_runtime_errors" in must_pass:
                        self.assertEqual(r["errors"], [])
                    fb = g.feedback_text(t, r)
                    self.assertIn("checks failed", fb)
                    first = next(c for c in r["checks"] if not c["ok"])
                    self.assertIn(first["detail"][:60], fb, "the feedback a model gets carries the detail")
        wall = self.res("cooldown_timer", "bad_wallclock.gd")
        self.assertTrue(any("Time.get_ticks_msec()" in c["detail"] for c in wall["checks"] if not c["ok"]),
                        "some failing detail names the wall clock")

    def test_parse_error_stops_before_running(self):
        for t in TASKS:
            with self.subTest(task=t):
                r = self.res(t, "<parse error>")
                self.assertFalse(r["ok"])
                self.assertEqual(r["stage"], "parse")
                self.assertEqual(r["errors"][0]["line"], 4)
                self.assertEqual(len(r["checks"]), len(g.load_task(t)["checks"]))
                self.assertTrue(all(c["detail"].startswith("Not run: the script doesn't load (line 4") for c in r["checks"]))
                self.assertIn("couldn't load the script", g.feedback_text(t, r))

    def test_endless_loop_is_stopped(self):
        for t in TASKS:
            with self.subTest(task=t):
                r = self.res(t, "<endless loop>")
                self.assertTrue(r["timed_out"], r["summary"])
                self.assertFalse(r["ok"])
                self.assertEqual(r["stage"], "run")
                self.assertLess(r["wall"], HANG_TIMEOUT + 20, "stopped within bounded wall time")
                self.assertTrue(any(e["kind"] == "timeout" for e in r["errors"]))
                self.assertTrue(any(f"stopped after {HANG_TIMEOUT} s" in c["detail"] for c in r["checks"]))
                self.assertFalse(r["checks"][-1]["ok"], "no_runtime_errors can't pass a run that never finished")

    def test_save_task_and_the_risky_allowance(self):
        """Run without allow_risky, the save answers are judged when the runner honours the task's "risky_ok" (and
        then the ConfigFile answer is too, file access being one group); a runner that doesn't refuses the FileAccess
        answer before running it. Which runner this is shows in what it did, not in its source."""
        plain = self.res("save_load_roundtrip", "<good, not allowed>")
        config = self.res("save_load_roundtrip", "<config, not allowed>")
        if plain["stage"] == "refused":
            self.assertEqual(plain["errors"][0]["kind"], "refused")
            self.assertIn("FileAccess", plain["errors"][0]["message"])
            self.assertIn(config["stage"], ("run", "refused"))
        else:
            self.assertTrue(plain["ok"], f"run_task lets the task's declared file calls through: {plain['summary']}")
            self.assertTrue(config["ok"], config["summary"])

    def test_inline_answers(self):
        """The answers written in this file: caches that answer from memory fail the type checks, prose that only
        mentions forbidden calls passes, and a script with every reach-across form is reported line by line."""
        for (t, label), (_code, _risky_ok, must_fail, must_pass, words) in EXTRA.items():
            with self.subTest(task=t, script=label):
                r = self.res(t, label)
                self.assertEqual(r["stage"], "run", r["summary"])
                failed = set(r["failed"])
                if not must_fail:
                    self.assertTrue(r["ok"], f"{r['summary']} "
                                             f"{json.dumps([c for c in r['checks'] if not c['ok']])[:1500]}")
                    self.assertFalse(r["notes"])
                    continue
                self.assertEqual(failed, must_fail, r["summary"])
                self.assertFalse((must_pass or set()) & failed)
                by = {c["name"]: c for c in r["checks"]}
                for check, needed in words.items():
                    for w in needed:
                        self.assertIn(w, by[check]["detail"], f"{check}'s detail names the fix")

    def test_every_reach_across_form_is_reported(self):
        r = self.res("signal_up_call_down", "<every reach-across form>")
        check = next(c for c in r["checks"] if c["name"] == "no_upward_references")
        marked = {n for n, ln in enumerate(REACH_ACROSS.split("\n"), 1) if ln.rstrip().endswith("# <-")}
        reported = {f["line"] for f in check["found"]}
        self.assertEqual(reported, marked, check["detail"])
        whats = {f["what"] for f in check["found"]}
        for w in ("owner", "get_tree().root / current_scene", "get_viewport() / get_window(), the root of the tree",
                  "a \"..\" node path", "a \"/root/...\" path", "a %UniqueName lookup"):
            self.assertIn(w, whats)

    def test_candidate_cannot_report_its_own_checks(self):
        """A script that calls the harness's own check()/finish() through an untyped SceneTree alias doesn't pass:
        harness_lib.gd ignores calls that don't come from the test's own code, the harness's real verdicts stand
        (take_damage() still calls up the tree), and a failed test_not_tampered check names the line."""
        r = self.res("signal_up_call_down", "<forged checks>")
        self.assertFalse(r["ok"], r["summary"])
        self.assertEqual(r["stage"], "run")
        by = {c["name"]: c for c in r["checks"]}
        tamper = by["test_not_tampered"]
        line = next(n for n, ln in enumerate(FORGED.split("\n"), 1) if "t.check(" in ln)
        self.assertFalse(tamper["ok"])
        self.assertIn(f"called the test's own check() (health.gd line {line})", tamper["detail"])
        self.assertFalse(by["no_calls_up"]["ok"], "the harness's own verdict stands, not the forged one")
        self.assertTrue(by["signals_declared"]["ok"], "what the script really gets right still counts")
        self.assertEqual([c["name"] for c in r["checks"]][-2:], ["test_not_tampered", "no_runtime_errors"])
        self.assertIn("leaves the test alone", g.feedback_text("signal_up_call_down", r))

    def test_runs_in_reasonable_time(self):
        self.assertLess(self.total, 170, f"all Godot runs took {self.total:.0f} s")


if __name__ == "__main__":
    unittest.main()
