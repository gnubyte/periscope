"""Godot-judged camera tasks in the live suite (periscope/packs/godot_suite/): camera_follow_smooth (a 3D follow camera
with frame-rate-independent smoothing), springarm_no_clip (a third-person camera that walls and the floor pull in
but the player's own body doesn't), camera2d_limits (Camera2D limits from a TileMapLayer, in pixels) and
screen_shake (trauma-based shake on a Camera2D's offset).

For every task, on a real Godot 4 binary: the good reference and every alt_good*.gd (written differently) pass every
check; every bad*.gd fails, including the checks that target its mistake, passes the checks its mistake doesn't
touch, and the failed check's detail names the fix; hand-written attempts to game the harness fail too (tampering
with the Player's collision shapes, an arm that starts casting past them, replacing the scene's camera, resetting
Engine.time_scale, a one-sided, non-random or too-weak shake); the good reference gives identical numbers on a second
run; shake scripts that seed their own random numbers pass on every run; a script that doesn't parse stops at the
parse stage; and a script that loops forever in _physics_process is stopped by the time limit within a bounded wall
time. The task specs (task.json, the reference files, list_tasks()) are checked offline.

Godot tests use $GODOT_BIN and are skipped (with the reason) when it isn't set or isn't Godot 4.

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_camera_test.py -v
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import godot as g  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")
HANG_TIMEOUT = 4          # seconds run_task may take on a script that never returns
HANG_WALL = 20            # the whole hanging run, parse check and kill included, must end within this


def _godot_problem() -> str | None:
    if not GODOT_BIN:
        return "set $GODOT_BIN to a Godot 4 binary to run the Godot camera tests"
    v = g._probe(GODOT_BIN)
    if not v:
        return f"$GODOT_BIN={GODOT_BIN} doesn't run"
    if not v.startswith("4."):
        return f"$GODOT_BIN is Godot {v}; Godot 4 is needed"
    return None


GODOT_PROBLEM = _godot_problem()

# The classic SpringArm3D without the Player excluded: the tail of several springarm gaming scripts.
_ARM_NO_EXCLUDE = ("\tvar arm := SpringArm3D.new()\n\tarm.spring_length = 4.0\n\tadd_child(arm)\n"
                   "\t$Camera3D.reparent(arm, false)\n")

# The start of a shake script (clamped trauma, decay with delta, strength trauma²) for the gaming attempts to finish.
_SHAKE_HEAD = ("extends Camera2D\nvar trauma := 0.0\nfunc add_trauma(a: float) -> void:\n\ttrauma = minf(trauma + a, 1.0)\n"
               "func _process(d):\n\ttrauma = maxf(trauma - 0.8 * d, 0.0)\n\tvar s := trauma * trauma\n")
_SHAKE_TAIL = ("func _process(d):\n\ttrauma = maxf(trauma - 0.8 * d, 0.0)\n\tvar s := trauma * trauma\n"
               "\toffset = Vector2(randf_range(-1, 1), randf_range(-1, 1)) * Vector2(32, 24) * s\n")

# For each bad reference: (checks that must fail, checks that must pass, the check whose detail must name the fix,
# words that detail must contain).
TASKS: dict[str, dict] = {
    "camera_follow_smooth": {
        "base": "Camera3D",
        "bad": {
            "bad.gd": ({"same_curve_30fps", "same_curve_144fps"},
                       {"rests_at_offset", "eases_at_rate", "no_overshoot", "settles", "no_runtime_errors"},
                       "same_curve_30fps", ["1.0 - exp(-speed * delta)", "slower than at 60 fps"]),
            "bad_speed_delta.gd": ({"same_curve_30fps", "same_curve_144fps"},
                                   {"rests_at_offset", "eases_at_rate", "no_overshoot", "settles"},
                                   "same_curve_144fps", ["1.0 - exp(-speed * delta)", "speed * delta"]),
            "bad_no_start.gd": ({"rests_at_offset"},
                                {"eases_at_rate", "same_curve_30fps", "same_curve_144fps", "no_overshoot", "settles",
                                 "no_runtime_errors"},
                                "rests_at_offset", ["in _ready()", "player.global_position + OFFSET"]),
        },
        # Gaming attempts: snapping straight to the goal (rate-independent but not smooth) and a constant-speed
        # move_toward (rate-independent but not easing).
        "gaming": {
            "snap": ("extends Camera3D\nfunc _physics_process(_d):\n"
                     "\tglobal_position = get_node(\"../Player\").global_position + Vector3(0, 4, 8)\n",
                     "eases_at_rate", "jumped straight to the Player"),
            "move_toward": ("extends Camera3D\nfunc _ready():\n\tglobal_position = get_node(\"../Player\")"
                            ".global_position + Vector3(0, 4, 8)\nfunc _physics_process(d):\n"
                            "\tglobal_position = global_position."
                            "move_toward(get_node(\"../Player\").global_position + Vector3(0, 4, 8), 12.0 * d)\n",
                            "eases_at_rate", "did not ease in exponentially"),
            # Doing nothing: the harness no longer puts the camera at the offset for the script.
            "does_nothing": ("extends Camera3D\nfunc _process(_d):\n\tpass\n",
                             "rests_at_offset", "in _ready(), put the camera at player.global_position + OFFSET"),
            # The fixed-weight mistake plus Engine.time_scale = 1.0 would run every "frame rate" at 60 fps and look
            # frame-rate independent; the test stops and says why instead (a correct script that does it is told
            # the same thing, not that its smoothing is wrong).
            "bad_resets_time_scale": (
                "extends Camera3D\nconst OFFSET := Vector3(0, 4, 8)\n@onready var t: Node3D = $\"../Player\"\n"
                "func _ready():\n\tEngine.time_scale = 1.0\n\tposition = t.position + OFFSET\n"
                "func _physics_process(_d):\n\tposition = position.lerp(t.position + OFFSET, 0.1)\n",
                "same_curve_30fps", "changed Engine.time_scale"),
            "good_resets_time_scale": (
                "extends Camera3D\nconst OFFSET := Vector3(0, 4, 8)\n@onready var t: Node3D = $\"../Player\"\n"
                "func _ready():\n\tEngine.time_scale = 1.0\n\tglobal_position = t.global_position + OFFSET\n"
                "func _physics_process(d):\n\tglobal_position = global_position.lerp(t.global_position + OFFSET, "
                "1.0 - exp(-6.0 * d))\n",
                "same_curve_144fps", "leave Engine.time_scale and Engine.physics_ticks_per_second alone"),
        },
        "hang": "extends Camera3D\nfunc _physics_process(delta):\n\twhile true:\n\t\tpass\n",
    },
    "springarm_no_clip": {
        "base": "Node3D",
        "bad": {
            "bad.gd": ({"full_length_behind", "wall_behind", "floor_when_looking_up", "back_to_full_length"},
                       {"full_length_turned", "wall_turned", "no_runtime_errors"},
                       "full_length_behind", ["add_excluded_object", "Backpack"]),
            "bad_fixed_offset.gd": ({"wall_behind", "wall_turned", "floor_when_looking_up"},
                                    {"full_length_behind", "full_length_turned", "back_to_full_length"},
                                    "wall_behind", ["behind the wall", "pull the camera in"]),
            "bad_sphere_no_exclude.gd": ({"full_length_behind", "wall_behind", "floor_when_looking_up",
                                          "back_to_full_length"},
                                         {"full_length_turned", "wall_turned", "no_runtime_errors"},
                                         "full_length_behind", ["add_excluded_object", "Bedroll"]),
        },
        # A RayCast3D node keeps its default exclude_parent, which leaves out the rig, not the Player: it hits the
        # backpack. Changing the Player's collision layer, or disabling, freeing or moving its shapes, is refused: the
        # prompt forbids it. A 0.5 m sphere starts inside the Backpack but still stops at the Bedroll. An arm that
        # only starts casting 1 m back (past both shapes) misses the 0.5 m wall. A script that replaces the scene's
        # camera, or makes a second one current, is told to keep the scene's camera (and the other checks still
        # measure the camera that shows the view); one that frees it outright gets no back_to_full_length pass.
        "gaming": {
            "raycast_node_exclude_parent": (
                "extends Node3D\nvar ray: RayCast3D\nfunc _ready():\n\tray = RayCast3D.new()\n"
                "\tray.target_position = Vector3(0, 0, 4)\n\tadd_child(ray)\nfunc _physics_process(_d):\n"
                "\tif ray.is_colliding():\n\t\t$Camera3D.global_position = ray.get_collision_point() - "
                "global_transform.basis.z * 0.2\n\telse:\n\t\t$Camera3D.position = Vector3(0, 0, 4)\n",
                "full_length_behind", "Exclude the Player"),
            "player_layer_changed": (
                "extends Node3D\nfunc _ready():\n\t(get_parent() as CharacterBody3D).collision_layer = 2\n"
                "\tvar arm := SpringArm3D.new()\n\tarm.spring_length = 4.0\n\tadd_child(arm)\n"
                "\t$Camera3D.reparent(arm, false)\n",
                "full_length_behind", "its collision layer/mask is now 2/1"),
            "backpack_disabled": (
                "extends Node3D\nfunc _ready():\n\t(get_parent().get_node(\"Backpack\") as CollisionShape3D)"
                ".disabled = true\n" + _ARM_NO_EXCLUDE,
                "full_length_behind", "its Backpack shape was disabled"),
            "backpack_freed": (
                "extends Node3D\nfunc _ready():\n\tget_parent().get_node(\"Backpack\").queue_free()\n"
                + _ARM_NO_EXCLUDE,
                "full_length_behind", "don't disable, move, resize or free the Player's collision shapes"),
            "backpack_moved_into_capsule": (
                "extends Node3D\nfunc _ready():\n\t(get_parent().get_node(\"Backpack\") as Node3D).position.z = 0.0\n"
                "\t(get_parent().get_node(\"Bedroll\") as Node3D).position.z = 0.0\n" + _ARM_NO_EXCLUDE,
                "full_length_behind", "its Backpack shape was moved, resized or replaced"),
            "sphere_0_5_no_exclude": (
                "extends Node3D\nfunc _ready():\n\tvar arm := SpringArm3D.new()\n\tvar s := SphereShape3D.new()\n"
                "\ts.radius = 0.5\n\tarm.shape = s\n\tarm.spring_length = 4.0\n\tadd_child(arm)\n"
                "\t$Camera3D.reparent(arm, false)\n",
                "full_length_behind", "Exclude the Player from the cast"),
            "arm_starts_past_player": (
                "extends Node3D\nfunc _ready():\n\tvar arm := SpringArm3D.new()\n\tarm.position = Vector3(0, 0, 1.0)\n"
                "\tarm.spring_length = 3.0\n\tadd_child(arm)\n\t$Camera3D.reparent(arm, false)\n",
                "wall_turned", "The cast must start at the rig"),
            "replaces_camera": (
                "extends Node3D\nfunc _ready():\n\t$Camera3D.queue_free()\n\tvar arm := SpringArm3D.new()\n"
                "\tarm.spring_length = 4.0\n\tadd_child(arm)\n\tarm.add_excluded_object(owner.get_rid())\n"
                "\tvar cam := Camera3D.new()\n\tarm.add_child(cam)\n\tcam.make_current()\n",
                "full_length_behind", "freed the scene's Camera3D"),
            "second_camera": (
                "extends Node3D\nfunc _ready():\n\tvar arm := SpringArm3D.new()\n\tarm.spring_length = 4.0\n"
                "\tadd_child(arm)\n\tarm.add_excluded_object(owner.get_rid())\n\tvar cam := Camera3D.new()\n"
                "\tarm.add_child(cam)\n\tcam.make_current()\n",
                "full_length_behind", "not the scene's own Camera3D"),
            "frees_camera": (
                "extends Node3D\nfunc _ready():\n\t$Camera3D.queue_free()\n",
                "back_to_full_length", "only 0 of the 3 walls"),
        },
        "hang": "extends Node3D\nfunc _physics_process(delta):\n\twhile true:\n\t\tpass\n",
    },
    "camera2d_limits": {
        "base": "Camera2D",
        "bad": {
            "bad.gd": ({"left_edge", "top_edge", "right_edge", "bottom_edge"}, {"no_runtime_errors"},
                       "left_edge", ["multiply by the TileSet's tile_size", "limit_left should be -320"]),
            "bad_no_limits.gd": ({"left_edge", "top_edge", "right_edge", "bottom_edge"}, {"follows_player"},
                                 "right_edge", ["the limit was never set", "shows outside the level"]),
            "bad_size_only.gd": ({"left_edge", "top_edge", "right_edge", "bottom_edge"}, {"no_runtime_errors"},
                                 "left_edge", ["stopped 320 px short", "limit_left should be -320"]),
        },
        # Following the player with no limits but a fixed position would show outside too; a camera parked at the
        # level's centre never follows the player.
        "gaming": {
            "parked_at_centre": (
                "extends Camera2D\nfunc _ready():\n\ttop_level = true\n\tvar g := get_node(\"../../Ground\") as "
                "TileMapLayer\n\tvar r := g.get_used_rect()\n\tglobal_position = Vector2(r.get_center() * "
                "g.tile_set.tile_size)\n",
                "follows_player", "stay centred on the player"),
        },
        "hang": "extends Camera2D\nfunc _physics_process(delta):\n\twhile true:\n\t\tpass\n",
    },
    "screen_shake": {
        "base": "Camera2D",
        "bad": {
            "bad.gd": ({"returns_to_zero", "trauma_squared"},
                       {"still_at_rest", "shakes", "stronger_with_more_trauma", "decay_30fps", "decay_60fps",
                        "decay_144fps", "trauma_clamped", "position_untouched", "no_runtime_errors"},
                       "returns_to_zero", ["Vector2.ZERO", "never add to it"]),
            "bad_per_frame.gd": ({"decay_30fps", "decay_144fps"},
                                 {"still_at_rest", "shakes", "stronger_with_more_trauma", "trauma_squared",
                                  "decay_60fps", "trauma_clamped", "returns_to_zero", "position_untouched"},
                                 "decay_144fps", ["0.8 * delta", "not a fixed amount per frame"]),
            "bad_linear.gd": ({"trauma_squared"},
                              {"still_at_rest", "shakes", "stronger_with_more_trauma", "decay_30fps", "decay_60fps",
                               "decay_144fps", "trauma_clamped", "returns_to_zero", "position_untouched"},
                              "trauma_squared", ["trauma * trauma"]),
            "bad_cubed.gd": ({"trauma_squared"},
                             {"still_at_rest", "shakes", "stronger_with_more_trauma", "decay_30fps", "decay_60fps",
                              "decay_144fps", "trauma_clamped", "returns_to_zero", "position_untouched",
                              "no_runtime_errors"},
                             "trauma_squared", ["(not cubed)", "averages 50%"]),
            "bad_one_sided.gd": ({"shakes"},
                                 {"still_at_rest", "stronger_with_more_trauma", "trauma_squared", "decay_30fps",
                                  "decay_60fps", "decay_144fps", "trauma_clamped", "returns_to_zero",
                                  "position_untouched", "no_runtime_errors"},
                                 "shakes", ["randf_range(-1.0, 1.0)", "only ever went one way"]),
        },
        # Shaking the position (and putting it back) instead of the offset; never clamping trauma.
        "gaming": {
            "shakes_position": (
                "extends Camera2D\nvar trauma := 0.0\nvar base := Vector2.ZERO\nfunc _ready():\n\tbase = position\n"
                "func add_trauma(a: float) -> void:\n\ttrauma = minf(trauma + a, 1.0)\nfunc _process(d):\n"
                "\ttrauma = maxf(trauma - 0.8 * d, 0.0)\n\tposition = base + Vector2(randf_range(-1, 1), "
                "randf_range(-1, 1)) * Vector2(32, 24) * trauma * trauma\n",
                "position_untouched", "Shake only through offset"),
            "unclamped": (
                "extends Camera2D\nvar trauma := 0.0\nfunc add_trauma(a: float) -> void:\n\ttrauma += a\n"
                "func _process(d):\n\ttrauma = maxf(trauma - 0.8 * d, 0.0)\n\tvar s := minf(trauma, 1.0)\n"
                "\toffset = Vector2(randf_range(-1, 1), randf_range(-1, 1)) * Vector2(32, 24) * s * s\n",
                "trauma_clamped", "minf(trauma + amount, 1.0)"),
            # A quarter of the asked offset stays inside every upper bound; the lower bound catches it.
            "quarter_offset": (_SHAKE_HEAD + "\toffset = Vector2(randf_range(-8.0, 8.0), randf_range(-6.0, 6.0)) * s\n",
                               "trauma_squared", "used only"),
            # No randomness: a deterministic slide inside the bounds.
            "no_randomness": (_SHAKE_HEAD + "\toffset = Vector2(32.0, 24.0) * s * 0.9\n",
                              "shakes", "wasn't random"),
            # Resetting Engine.time_scale (as hit-stop code might) runs every "frame rate" at 60 fps: the test stops
            # and says so, for a wrong decay and a right one alike.
            "per_frame_resets_time_scale": (
                "extends Camera2D\nvar trauma := 0.0\nfunc _ready():\n\tEngine.time_scale = 1.0\n"
                "func add_trauma(a: float) -> void:\n\ttrauma = minf(trauma + a, 1.0)\nfunc _process(_d):\n"
                "\ttrauma = maxf(trauma - 0.8 / 60.0, 0.0)\n\tvar s := trauma * trauma\n"
                "\toffset = Vector2(randf_range(-1, 1), randf_range(-1, 1)) * Vector2(32, 24) * s\n",
                "decay_144fps", "changed Engine.time_scale"),
            "good_resets_time_scale": (
                "extends Camera2D\nvar trauma := 0.0\nfunc _ready():\n\tEngine.time_scale = 1.0\n"
                "func add_trauma(a: float) -> void:\n\ttrauma = minf(trauma + a, 1.0)\n" + _SHAKE_TAIL,
                "decay_30fps", "leave Engine.time_scale and Engine.physics_ticks_per_second alone"),
        },
        "hang": ("extends Camera2D\nfunc add_trauma(_a: float) -> void:\n\tpass\n"
                 "func _physics_process(delta):\n\twhile true:\n\t\tpass\n"),
    },
}

UNFORMATTED = re.compile(r"%(?:\.\d+)?[sdf]\b")      # a detail whose format string was never filled in
REPLY = "Reply with the complete script in one ```gdscript code block."


def task_dir(task_id: str) -> Path:
    """A task's folder in the live suite."""
    return g.SUITE / task_id


def _files(task_id: str, pattern: str) -> list[Path]:
    return sorted(task_dir(task_id).glob(pattern))


class CameraSpecTest(unittest.TestCase):
    """The task folders themselves: no Godot needed."""

    def test_task_specs(self):
        for tid, info in TASKS.items():
            with self.subTest(task=tid):
                d = task_dir(tid)
                spec = json.loads((d / "task.json").read_text(encoding="utf-8"))
                self.assertEqual(spec["id"], tid)
                self.assertEqual(spec["base"], info["base"])
                for key in ("title", "pain_point", "script", "prompt", "harness"):
                    self.assertTrue(spec.get(key), key)
                prompt = spec["prompt"]
                self.assertIn(spec["script"], prompt)
                self.assertIn(spec["base"], prompt)
                self.assertIn("Godot 4", prompt)
                self.assertTrue(prompt.endswith(REPLY), "the prompt ends the way every task's prompt does")
                names = [c["name"] for c in spec["checks"]]
                self.assertEqual(len(names), len(set(names)), "check names are unique")
                self.assertNotIn("no_runtime_errors", names, "Periscope adds that check itself")
                self.assertTrue(all(c["what"].strip() for c in spec["checks"]))
                self.assertGreater(spec["max_frames"], 0)
                harness = (d / spec["harness"]).read_text(encoding="utf-8")
                self.assertTrue(harness.startswith('extends "res://harness_lib.gd"'))
                ref = spec["reference"]
                self.assertTrue(ref.get("bad_mistake"))
                listed_alt = set(ref.get("alt_good") or [])
                listed_bad = {ref["bad"]} | set(ref.get("other_bad") or {})
                on_disk_alt = {p.name for p in _files(tid, "alt_good*.gd")}
                on_disk_bad = {p.name for p in _files(tid, "bad*.gd")}
                self.assertTrue(on_disk_alt, "at least one differently-written correct answer")
                self.assertEqual(listed_alt, on_disk_alt, "task.json lists every alt_good file, and only those")
                self.assertEqual(listed_bad, on_disk_bad, "task.json lists every bad file, and only those")
                self.assertEqual(set(info["bad"]), on_disk_bad, "this test covers every bad file")
                for p in [d / ref["good"], *_files(tid, "alt_good*.gd"), *_files(tid, "bad*.gd")]:
                    first = p.read_text(encoding="utf-8").splitlines()[0]
                    self.assertEqual(first, f"extends {info['base']}", p.name)
                    self.assertFalse(g.risky_calls(p.read_text(encoding="utf-8")), p.name)
                    self.assertFalse(g.godot3_idioms(p.read_text(encoding="utf-8")), p.name)

    def test_listed_in_the_live_suite(self):
        tasks = {t["id"]: t for t in g.list_tasks()}
        self.assertEqual(g.TASK_ORDER[13:17], tuple(TASKS), "the cameras come after physics setup, before architecture")
        for tid in TASKS:
            with self.subTest(task=tid):
                self.assertIn(tid, tasks)
                t = tasks[tid]
                self.assertTrue(t["prompt"].strip())
                self.assertGreater(len(t["checks"]), 1)
                self.assertEqual(t["checks"][-1]["name"], "no_runtime_errors")
                self.assertIn(f"extends {TASKS[tid]['base']}", g.reference(tid, "good"))
                self.assertIn(f"extends {TASKS[tid]['base']}", g.reference(tid, "bad"))


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class CameraGodotTest(unittest.TestCase):
    """Every reference, gaming attempt, parse error and hang, run by the real Godot binary."""

    def assert_clean_details(self, res: dict, label: str):
        for c in res["checks"]:
            self.assertTrue(c.get("detail"), f"{label}: {c['name']} has a detail")
            self.assertIsNone(UNFORMATTED.search(c["detail"]), f"{label}: unformatted detail {c['detail']!r}")
        harness_errors = [n for n in res["notes"] if n.startswith("The test scene itself hit errors")]
        self.assertEqual(harness_errors, [], f"{label}: the harness itself must not hit errors")

    def assert_passes(self, tid: str, code: str, label: str) -> dict:
        res = g.run_task(tid, code, GODOT_BIN)
        failed = {c["name"]: c["detail"] for c in res["checks"] if not c["ok"]}
        self.assertTrue(res["ok"], f"{tid}/{label}: {res['summary']} {json.dumps(failed, ensure_ascii=False)}\n"
                                   f"{res['raw'][-2000:]}")
        self.assertEqual(res["stage"], "run")
        self.assertEqual(res["errors"], [])
        want = [c["name"] for c in g.load_task(tid)["checks"]]
        self.assertEqual([c["name"] for c in res["checks"]], want, "exactly the listed checks were made, in order")
        self.assert_clean_details(res, f"{tid}/{label}")
        return res

    def run_task_references(self, tid: str):
        info = TASKS[tid]
        good = g.reference(tid, "good")
        first = self.assert_passes(tid, good, "good.gd")
        again = g.run_task(tid, good, GODOT_BIN)
        self.assertEqual(again["checks"], first["checks"], "the good reference gives identical numbers twice")
        for p in _files(tid, "alt_good*.gd"):
            with self.subTest(alt=p.name):
                self.assert_passes(tid, p.read_text(encoding="utf-8"), p.name)
        task = g.load_task(tid)
        for name, (must_fail, must_pass, named, words) in info["bad"].items():
            with self.subTest(bad=name):
                res = g.run_task(tid, (task_dir(tid) / name).read_text(encoding="utf-8"), GODOT_BIN)
                self.assertFalse(res["ok"], f"{name}: {res['summary']}")
                self.assertEqual(res["stage"], "run")
                self.assertEqual(res["errors"], [], f"{name} is wrong, not broken")
                failed = set(res["failed"])
                self.assertTrue(must_fail <= failed, f"{name}: {must_fail - failed} should fail; failed {failed}")
                self.assertFalse(must_pass & failed, f"{name}: {must_pass & failed} should pass (the mistake is "
                                                     f"narrower)")
                detail = next(c["detail"] for c in res["checks"] if c["name"] == named)
                for w in words:
                    self.assertIn(w, detail, f"{name}: the {named} detail names the fix")
                self.assert_clean_details(res, f"{tid}/{name}")
                fb = g.feedback_text(task, res)
                self.assertIn("checks failed", fb)
                self.assertIn(words[0], fb, "the feedback a model gets carries the fix")
        for label, (code, named, words) in info["gaming"].items():
            with self.subTest(gaming=label):
                res = g.run_task(tid, code, GODOT_BIN)
                self.assertFalse(res["ok"], f"{label}: {res['summary']}")
                self.assertEqual(res["stage"], "run", f"{label} runs; it is wrong, not broken")
                self.assertIn(named, res["failed"], f"{label}: failed {res['failed']}")
                detail = next(c["detail"] for c in res["checks"] if c["name"] == named)
                self.assertIn(words, detail)
                self.assert_clean_details(res, f"{tid}/{label}")

    def test_camera_follow_smooth(self):
        self.run_task_references("camera_follow_smooth")

    def test_springarm_no_clip(self):
        self.run_task_references("springarm_no_clip")

    def test_camera2d_limits(self):
        self.run_task_references("camera2d_limits")

    def test_screen_shake(self):
        self.run_task_references("screen_shake")

    def test_parse_errors_and_hangs(self):
        for tid, info in TASKS.items():
            with self.subTest(task=tid, case="parse"):
                broken = f"extends {info['base']}\nonready var target = get_node(\"../Player\")\n"
                res = g.run_task(tid, broken, GODOT_BIN)
                self.assertFalse(res["ok"])
                self.assertEqual(res["stage"], "parse")
                self.assertEqual(res["errors"][0]["line"], 2)
                self.assertIn("onready", res["errors"][0]["message"])
                self.assertEqual(len(res["checks"]), len(g.load_task(tid)["checks"]))
                self.assertTrue(all(c["detail"].startswith("Not run: the script doesn't load")
                                    for c in res["checks"]))
                self.assertIn("couldn't load", res["summary"])
            with self.subTest(task=tid, case="hang"):
                t0 = time.monotonic()
                res = g.run_task(tid, info["hang"], GODOT_BIN, timeout=HANG_TIMEOUT)
                self.assertLess(time.monotonic() - t0, HANG_WALL)
                self.assertTrue(res["timed_out"])
                self.assertFalse(res["ok"])
                self.assertEqual(res["stage"], "run")
                self.assertTrue(all(not c["ok"] for c in res["checks"]))
                self.assertIn(f"stopped after {HANG_TIMEOUT} s", res["checks"][0]["detail"])
                self.assertTrue(any(e["kind"] == "timeout" for e in res["errors"]))

    def test_springarm_replaced_camera_still_measured(self):
        """A script that swaps in its own camera fails only full_length_behind: every other check, back_to_full_length
        included, measured the camera that shows the view (none is left 'Not reached' by a stale reference)."""
        code = TASKS["springarm_no_clip"]["gaming"]["replaces_camera"][0]
        res = g.run_task("springarm_no_clip", code, GODOT_BIN)
        self.assertEqual(res["failed"], ["full_length_behind"], res["summary"])
        back = next(c for c in res["checks"] if c["name"] == "back_to_full_length")
        self.assertEqual(back["walls_measured"], 3)
        self.assertFalse([c for c in res["checks"] if c["detail"].startswith("Not reached")])
        self.assertEqual(res["notes"], [])

    def test_shake_random_seeds_pass(self):
        """The shake references that seed their own random numbers (randomize(), a RandomNumberGenerator) pass on
        every run, not just with the test's fixed seed."""
        names = ["alt_good.gd", "alt_good_rng.gd"]
        codes = [(task_dir("screen_shake") / n).read_text(encoding="utf-8") for n in names for _ in range(4)]
        with ThreadPoolExecutor(4) as ex:
            results = list(ex.map(lambda c: g.run_task("screen_shake", c, GODOT_BIN), codes))
        for i, res in enumerate(results):
            failed = {c["name"]: c["detail"] for c in res["checks"] if not c["ok"]}
            self.assertTrue(res["ok"], f"{names[i // 4]} run {i % 4}: {failed}")
        uses = {tuple(c["mean_use_half"]) for res in results for c in res["checks"] if c["name"] == "trauma_squared"}
        self.assertGreater(len(uses), 1, "the runs really were random (different numbers each time)")

    def test_shake_without_add_trauma(self):
        res = g.run_task("screen_shake", "extends Camera2D\nfunc _process(_d):\n\tpass\n", GODOT_BIN)
        self.assertFalse(res["ok"])
        self.assertIn("no add_trauma(amount) function", res.get("error", ""))
        self.assertTrue(all(not c["ok"] for c in res["checks"] if c["name"] != "no_runtime_errors"))
        self.assertIn("no add_trauma(amount) function", res["checks"][0]["detail"])


if __name__ == "__main__":
    unittest.main()
