"""Godot-judged physics-setup tasks: walking on slopes, collision layers and masks, one-way platforms.

The three tasks are in the live suite, periscope/packs/godot_suite/<task>/, after the game-feel tasks.

For every task, with a real Godot 4 binary ($GODOT_BIN; skipped with the reason when it is missing):
- good.gd and every alt_good*.gd pass every check (a differently written correct script passes too, so the harness
  judges behaviour, not code shape), and two runs give the same result;
- every bad*.gd fails, with exactly the checks its mistake should break failing, and the targeted check's detail
  naming the fix;
- a few more wrong scripts, written inline below (WORDING), fail where expected with a detail that names their real
  cause and not a neighbouring one (a too-big angle limit is not "degrees", a slow walker is not a wall, an object
  level.gd never set is not the layer-number pitfall);
- a script with a syntax error stops at the parse stage, an endless loop in _physics_process is stopped cleanly
  within a bounded wall time, and a script for the wrong base class is reported as unattachable.
Without Godot: the task specs are consistent (every listed check is made by the harness, every reference file is
listed, prompts name the script, base, actions and numbers), list_tasks() lists them, and godot.py's Godot 3 patterns
include move_and_slide_with_snap() (PROPOSED_GODOT3_SNAP, in the shape godot._GODOT3_LINES needs).

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_physics_test.py -v
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import godot as g  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")
TASKS = ("slope_3d", "collision_layers", "one_way_platform_2d")
CLOSING = "Reply with the complete script in one ```gdscript code block."
HANG_TIMEOUT = 4          # seconds run_task may take on the endless-loop script
HANG_WALL = 25            # seconds the whole endless-loop run may take, Godot start-up included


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

# Every bad script of every task: the checks its mistake must fail (the first is the one it targets; no other check
# may fail, so the feedback stays specific) and words the targeted check's detail must contain (the fix).
BAD = {
    "slope_3d": {
        "bad.gd": (["blocked_by_60"], ["deg_to_rad(45)", "RADIANS"]),
        "bad_slide.gd": (["stands_still_on_30"], ["floor_stop_on_slope = true", "only while not is_on_floor()"]),
        "bad_no_snap.gd": (["walks_down_30"], ["floor_snap_length", "Don't set it to 0"]),
        "bad_overwrite.gd": (["lands_on_ramp"], ["don't overwrite velocity.y"]),
    },
    "collision_layers": {
        "bad.gd": (["enemy_bits", "player_bits", "pickup_bits", "enemies_pass_through_each_other",
                    "pickup_ignores_enemies"], ["1 << (N - 1)", "set_collision_layer_value(N, true)",
                                                "collision_layer = 3 (layers 1 and 2) but should be 4 (layer 3)"]),
        "bad_swapped.gd": (["enemy_bits", "pickup_bits", "pickup_detects_player", "enemy_blocked_by_wall",
                            "enemy_blocked_by_player"], ["layer and mask swapped", "collision_layer is what an object IS"]),
        "bad_kept_default.gd": (["enemy_bits", "player_bits", "pickup_bits", "pickup_ignores_walls",
                                 "enemies_pass_through_each_other", "pickup_ignores_enemies"],
                                ["starts with collision_layer = 1 and collision_mask = 1", "clear it first"]),
    },
    "one_way_platform_2d": {
        "bad.gd": (["lands_on_platform_again"], ["still ignored", "set_collision_mask_value(2, true)"]),
        "bad_no_drop.gd": (["drops_through"], ["instead of dropping"]),
        "bad_layer.gd": (["drops_through"], ["set_collision_mask_value(2, false)",
                                             "what a moving body collides with is its collision_mask"]),
        "bad_whole_mask.gd": (["drops_through"], ["turned off layer 1", "collision_mask = 0",
                                                  "never layer 1 or the whole mask"]),
        "bad_reenable_on_jump.gd": (["lands_on_platform_again"], ["walked off a ledge", "still ignored",
                                                                  "not only when it next jumps",
                                                                  "only comes back with a jump"]),
        "bad_air_jump.gd": (["jump_from_platform"], ["in mid-air", "jumped again", "is_on_floor()"]),
    },
}

# Wrong scripts that are not reference files: (task, why, code, the checks that must fail, words the first one's
# detail must contain, words it must not contain). Each pins down that a detail names the real cause.
_SLOPE = """extends CharacterBody3D
const SPEED := {speed}
func _ready() -> void:
	{setup}
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var i := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	velocity.x = i.x * SPEED
	velocity.z = i.y * SPEED
	move_and_slide()
"""
_LAYERS_RIGHT = """extends Node2D
func _ready() -> void:
	for w in $Walls.get_children():
		w.collision_layer = 1
	$Player.collision_layer = 2
	$Player.collision_mask = 5
	for e in $Enemies.get_children():
		e.collision_layer = 4
		e.collision_mask = 3
	for p in $Pickups.get_children():
{pickup}"""
_LAYERS_FIRST_ONLY = """extends Node2D
func _ready() -> void:
	$Walls.get_child(0).collision_layer = 1
	$Player.collision_layer = 2
	$Player.collision_mask = 5
	$Enemies.get_child(0).collision_layer = 4
	$Enemies.get_child(0).collision_mask = 3
	$Pickups.get_child(0).collision_layer = 8
	$Pickups.get_child(0).collision_mask = 2
"""
_ONE_WAY_FLOOR_OFF = """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		if Input.is_action_pressed("move_down"):
			_drop()
		else:
			velocity.y = -400.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
func _drop() -> void:
	set_collision_mask_value(1, false)
	set_collision_mask_value(2, false)
	await get_tree().create_timer(0.3).timeout
	set_collision_mask_value(1, true)
	set_collision_mask_value(2, true)
"""
WORDING = [
    ("slope_3d", "a 60° limit in radians is too big, not degrees",
     _SLOPE.format(speed="5.0", setup="floor_max_angle = deg_to_rad(60.0)"),
     ["blocked_by_60"], ["which is 60°", "deg_to_rad(45)"], ["45 means 45 radians"]),
    ("slope_3d", "a 20° limit makes the 30° ramp a wall",
     _SLOPE.format(speed="5.0", setup="floor_max_angle = deg_to_rad(20.0)"),
     ["walks_up_30", "lands_on_ramp", "stands_still_on_30", "walks_down_30"],
     ["stopped at the ramp's foot", "which is 20°", "deg_to_rad(45)"], ["too slow"]),
    ("slope_3d", "a slow walker reaches the ramp and climbs some: speed, not angle",
     _SLOPE.format(speed="3.0", setup="pass"),
     ["walks_up_30"], ["too slow", "5.0 m/s"], ["radians", "floor_max_angle"]),
    ("slope_3d", "a very slow walker never reaches the ramp",
     _SLOPE.format(speed="1.5", setup="pass"),
     ["walks_up_30", "walks_down_30"], ["never reached the 30° ramp"], ["radians"]),
    ("collision_layers", "only the first child of each group is set", _LAYERS_FIRST_ONLY,
     ["enemy_bits", "pickup_bits", "pickup_ignores_walls", "enemies_pass_through_each_other",
      "pickup_ignores_enemies"],
     ["Bat and Slime", "never set", "loop", "get_children()"], ["writing a layer's number"]),
    ("collision_layers", "the pickups' layer is never set",
     _LAYERS_RIGHT.format(pickup="\t\tp.collision_mask = 2\n"),
     ["pickup_bits"], ["collision_layer = 1 (layer 1) but should be 8", "default"], ["writing a layer's number"]),
    ("collision_layers", "right bits, but the pickups' monitoring turned off",
     _LAYERS_RIGHT.format(pickup="\t\tp.collision_layer = 8\n\t\tp.collision_mask = 2\n\t\tp.monitoring = false\n"),
     ["pickup_detects_player"], ["the layers are right", "monitoring = false"], ["pickups need mask layer 2"]),
    ("one_way_platform_2d", "layers 1 and 2 off for 0.3 s with an awaited timer", _ONE_WAY_FLOOR_OFF,
     ["drops_through"], ["turned off layer 1", "only the platforms' layer 2"], []),
]

# The rule godot._GODOT3_LINES holds for move_and_slide_with_snap(), as raw (pattern, hint, strong, name) 4-tuples
# that it compiles itself. Godot already rejects move_and_slide_with_snap() at parse time; the rule adds a
# hint that names the Godot 4 replacement (floor_snap_length) and lets lenient checks catch it in fragments.
PROPOSED_GODOT3_SNAP = (
    r"\bmove_and_slide_with_snap\s*\(",
    "move_and_slide_with_snap() is Godot 3: set floor_snap_length (e.g. 0.3) and the velocity property, then call "
    "move_and_slide() with no arguments.",
    True,
    None,
)


def task_dir(task_id: str) -> Path:
    """A task's folder in the live suite."""
    return g.SUITE / task_id


def _spec(task_id: str) -> dict:
    return json.loads((task_dir(task_id) / "task.json").read_text(encoding="utf-8"))


def _files(task_id: str, prefix: str) -> list[str]:
    return sorted(p.name for p in task_dir(task_id).glob(f"{prefix}*.gd"))


def _parse_error(base: str) -> str:
    return f"extends {base}\n\nfunc _physics_process(delta: float) -> void:\n\tvar speed := = 1.0\n"


def _endless(base: str) -> str:
    return f"extends {base}\n\nfunc _physics_process(delta: float) -> void:\n\twhile true:\n\t\tpass\n"


class SpecTest(unittest.TestCase):
    """No Godot needed: the task folders are complete and consistent."""

    def test_task_specs(self):
        for t in TASKS:
            with self.subTest(task=t):
                spec = _spec(t)
                d = task_dir(t)
                self.assertEqual(spec["id"], t)
                self.assertEqual(d.parent, g.SUITE, "in the live suite")
                names = [c["name"] for c in spec["checks"]]
                self.assertEqual(len(names), len(set(names)), "check names are unique")
                self.assertNotIn("no_runtime_errors", names, "Periscope adds that check itself")
                self.assertTrue(all(c["what"].strip() for c in spec["checks"]))
                harness = (d / spec["harness"]).read_text(encoding="utf-8")
                self.assertTrue(harness.startswith('extends "res://harness_lib.gd"'))
                quoted = set(re.findall(r'"([a-z0-9_]+)"', harness))
                self.assertEqual(set(names) - quoted, set(), "every listed check is named in the harness")
                self.assertGreater(spec["max_frames"], 0)
                prompt = spec["prompt"]
                for word in (f"`{spec['script']}`", spec["base"], "Godot 4", CLOSING):
                    self.assertIn(word, prompt)
                for action, key in spec["actions"].items():
                    self.assertIn(f"{action} ({key})", prompt, "the prompt names every action and its key")
                ref = spec["reference"]
                listed = {ref["good"], ref["bad"], *ref.get("other_bad", {}), *ref.get("alt_good", [])}
                on_disk = {p.name for p in d.glob("*.gd")} - {spec["harness"]}
                self.assertEqual(listed, on_disk, "every reference script is listed in task.json, and exists")
                self.assertEqual(set(_files(t, "bad")), set(BAD[t]), "every bad script has expectations here")
                self.assertTrue(_files(t, "alt_good"), "at least one differently written correct script")
                self.assertTrue(ref.get("bad_mistake"))
                for name in on_disk:
                    first = (d / name).read_text(encoding="utf-8").splitlines()[0]
                    self.assertEqual(first, f"extends {spec['base']}", name)

    def test_prompts_state_the_numbers(self):
        wants = {
            "slope_3d": ["5.0 m/s", "45 degrees", "0.1 and 0.5 m", "get_gravity()", "move_and_slide()"],
            "collision_layers": ["world = layer 1", "player = layer 2", "enemies = layer 3", "pickups = layer 4",
                                 "NOT with other enemies", "body_entered"],
            "one_way_platform_2d": ["200 pixels per second", "-400", "layer 2", "one_way_collision = true",
                                    "layers 1 and 2", "solid again", "layer 1 must stay in the collision_mask",
                                    "falls onto it from above", "only while standing on the floor or a platform"],
        }
        for t, words in wants.items():
            prompt = _spec(t)["prompt"]
            for w in words:
                self.assertIn(w, prompt, f"{t}: the prompt states {w!r}")

    def test_proposed_godot3_snap_rule_has_the_right_shape(self):
        # Built exactly the way godot.py builds _GODOT3_LINES, so a wrong shape fails here and not at import time.
        compiled = [(re.compile(p), h, s, n) for p, h, s, n in [PROPOSED_GODOT3_SNAP]]
        self.assertEqual(len(compiled[0]), len(g._GODOT3_LINES[0]), "same tuple length as the live list")
        pat, hint, strong, name = compiled[0]
        self.assertTrue(pat.search("\tvelocity = move_and_slide_with_snap(velocity, snap, Vector3.UP)"))
        self.assertFalse(pat.search("\tmove_and_slide()"))
        self.assertFalse(pat.search("\tfloor_snap_length = 0.3"))
        self.assertIn("floor_snap_length", hint)
        self.assertIs(strong, True)
        self.assertIsNone(name)
        found = g.godot3_idioms("extends CharacterBody3D\nfunc _physics_process(delta):\n"
                                "\tvelocity = move_and_slide_with_snap(velocity, snap, Vector3.UP)\n")
        self.assertTrue(any("move_and_slide_with_snap" in f["found"] and f["hint"] == hint and f["strong"]
                            for f in found), found)

    def test_live_suite_lists_the_tasks(self):
        listed = {t["id"]: t for t in g.list_tasks()}
        self.assertEqual(g.TASK_ORDER[10:13], TASKS, "after the game-feel tasks")
        for t in TASKS:
            with self.subTest(task=t):
                self.assertIn(t, listed)
                self.assertTrue(listed[t]["prompt"].strip())
                self.assertGreater(len(listed[t]["checks"]), 1)
                self.assertEqual(listed[t]["checks"][-1]["name"], "no_runtime_errors")
                self.assertEqual(listed[t]["category"], "physics setup")
                self.assertEqual(g.reference(t, "good"), (task_dir(t) / "good.gd").read_text(encoding="utf-8"))


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class GodotPhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.godot = GODOT_BIN

    def run_file(self, task_id: str, name: str) -> dict:
        code = (task_dir(task_id) / name).read_text(encoding="utf-8")
        return g.run_task(task_id, code, self.godot)

    def explain(self, res: dict) -> str:
        bad = [f"{c['name']}: {c.get('detail', '')}" for c in res["checks"] if not c["ok"]]
        return res["summary"] + "\n" + "\n".join(bad) + "\n" + json.dumps(res["errors"]) + "\n" + res["raw"][-1500:]

    def test_good_and_alt_goods_pass(self):
        for t in TASKS:
            task = g.load_task(t)
            for name in ["good.gd"] + _files(t, "alt_good"):
                with self.subTest(task=t, script=name):
                    res = self.run_file(t, name)
                    self.assertTrue(res["ok"], self.explain(res))
                    self.assertEqual(res["stage"], "run")
                    self.assertEqual([c["name"] for c in res["checks"]], [c["name"] for c in task["checks"]],
                                     "every listed check was made, in order, and no others")
                    self.assertEqual(res["errors"], [])
                    self.assertFalse(res["timed_out"])

    def test_runs_are_deterministic(self):
        for t in TASKS:
            with self.subTest(task=t):
                a = self.run_file(t, "good.gd")["checks"]
                b = self.run_file(t, "good.gd")["checks"]
                self.assertEqual(a, b, "same script, same numbers and words")

    def test_bad_scripts_fail_where_targeted(self):
        for t in TASKS:
            for name, (must_fail, fix_words) in BAD[t].items():
                with self.subTest(task=t, script=name):
                    res = self.run_file(t, name)
                    self.assertFalse(res["ok"], res["summary"])
                    self.assertEqual(res["stage"], "run")
                    self.assertEqual(res["errors"], [], "a bad reference is wrong, not broken")
                    self.assertEqual(set(res["failed"]), set(must_fail),
                                     "exactly the checks this mistake breaks fail:\n" + self.explain(res))
                    target = next(c for c in res["checks"] if c["name"] == must_fail[0])
                    for w in fix_words:
                        self.assertIn(w, target["detail"], "the targeted check's detail names the fix")
                    fb = g.feedback_text(t, res)
                    self.assertIn(target["detail"], fb)
                    self.assertIn(f"{len(must_fail)} of {len(res['checks'])} checks failed", fb)

    def test_details_name_the_real_cause(self):
        for t, why, code, must_fail, words, not_words in WORDING:
            with self.subTest(task=t, case=why):
                res = g.run_task(t, code, self.godot)
                self.assertEqual(res["stage"], "run", self.explain(res))
                self.assertEqual(res["errors"], [], self.explain(res))
                self.assertEqual(set(res["failed"]), set(must_fail), self.explain(res))
                detail = next(c for c in res["checks"] if c["name"] == must_fail[0])["detail"]
                for w in words:
                    self.assertIn(w, detail)
                for w in not_words:
                    self.assertNotIn(w, detail, "the detail blames a cause this script doesn't have")

    def test_main_bad_reference_is_one_of_them(self):
        for t in TASKS:
            with self.subTest(task=t):
                self.assertEqual(g.reference(t, "bad"), (task_dir(t) / "bad.gd").read_text(encoding="utf-8"))

    def test_parse_error_stops_before_running(self):
        for t in TASKS:
            task = g.load_task(t)
            with self.subTest(task=t):
                res = g.run_task(t, _parse_error(task["base"]), self.godot)
                self.assertFalse(res["ok"])
                self.assertEqual(res["stage"], "parse")
                self.assertEqual(res["errors"][0]["line"], 4)
                self.assertEqual(len(res["checks"]), len(task["checks"]))
                self.assertTrue(all(c["detail"].startswith("Not run: the script doesn't load") for c in res["checks"]))
                self.assertIn("couldn't load", res["summary"])

    def test_endless_loop_times_out_cleanly(self):
        for t in TASKS:
            task = g.load_task(t)
            with self.subTest(task=t):
                t0 = time.monotonic()
                res = g.run_task(t, _endless(task["base"]), self.godot, timeout=HANG_TIMEOUT)
                self.assertLess(time.monotonic() - t0, HANG_WALL)
                self.assertTrue(res["timed_out"])
                self.assertFalse(res["ok"])
                self.assertEqual(res["stage"], "run")
                self.assertEqual(len(res["checks"]), len(task["checks"]))
                self.assertTrue(all(not c["ok"] for c in res["checks"]))
                self.assertIn(f"stopped after {HANG_TIMEOUT} s", res["checks"][0]["detail"])
                self.assertEqual(res["errors"][-1]["kind"], "timeout")

    def test_wrong_base_is_reported(self):
        wrong = {"slope_3d": "CharacterBody2D", "collision_layers": "CharacterBody2D",
                 "one_way_platform_2d": "CharacterBody3D"}
        for t, base in wrong.items():
            task = g.load_task(t)
            with self.subTest(task=t):
                res = g.run_task(t, f"extends {base}\n\nfunc _physics_process(delta: float) -> void:\n\tpass\n",
                                 self.godot)
                self.assertFalse(res["ok"])
                self.assertIn(f"could not be attached to a {task['base']}", res.get("error", ""))
                self.assertTrue(all(c["detail"].startswith("Not reached") for c in res["checks"]
                                    if c["name"] != "no_runtime_errors"))

    def test_godot3_slope_code_fails_at_parse(self):
        g3 = ("extends CharacterBody3D\nvar snap = Vector3.DOWN\nfunc _physics_process(delta):\n"
              "\tvelocity.y -= 9.8 * delta\n"
              "\tvelocity = move_and_slide_with_snap(velocity, snap, Vector3.UP, true, 4, deg2rad(45))\n")
        res = g.run_task("slope_3d", g3, self.godot)
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "parse")
        messages = " ".join(e["message"] for e in res["errors"])
        self.assertIn("move_and_slide_with_snap", messages)
        self.assertIn("deg_to_rad", messages, "Godot itself suggests the Godot 4 name")
        self.assertIn("couldn't load the script", g.feedback_text("slope_3d", res))


if __name__ == "__main__":
    unittest.main()
