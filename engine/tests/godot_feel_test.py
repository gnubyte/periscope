"""Game-feel Godot tasks: coyote time, jump buffering, variable jump height and frame-rate independent movement.

The four tasks are in the live suite (periscope/packs/godot_suite/), right after the camera, WASD and direction tasks.
Each one has a good reference, one or more differently written correct answers (alt_good*.gd: the harness judges
what the player does, not how the code looks), and one bad script per classic mistake. The three jump tasks repeat
their timing runs with physics at 120 ticks per second and the movement task runs at 30, 60, 90 and 144, so a window
counted in frames or a change made without delta is caught, not just promised in the prompt. The offline tests check
the task files; the rest run every reference on a real Godot 4 binary from $GODOT_BIN and are skipped (with the
reason) when it isn't set or doesn't run.

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_feel_test.py -v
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

FEEL = ("coyote_time_2d", "jump_buffer_2d", "variable_jump_2d", "framerate_independent_2d")

# For every bad script: the checks it must fail (and no others), each with words its detail must use to name the fix.
EXPECTED_BAD = {
    "coyote_time_2d": {
        "bad.gd": {"coyote_jump": "Keep a coyote timer"},
        "bad_no_consume.gd": {"no_double_jump": "set the coyote timer to 0"},
    },
    "jump_buffer_2d": {
        "bad.gd": {"buffered_jump": "Buffer the jump"},
        "bad_never_expires.gd": {"early_press_ignored": "forget the press when it runs out"},
        "bad_held.gd": {"no_auto_bunny_hop": 'Input.is_action_just_pressed("jump")'},
    },
    "variable_jump_2d": {
        "bad.gd": {"tap_is_lower": "velocity.y *= 0.5", "falls_faster": "multiply gravity by 1.5 to 3"},
        "bad_no_cut.gd": {"tap_is_lower": "velocity.y *= 0.5"},
        "bad_same_gravity.gd": {"falls_faster": "multiply gravity by 1.5 to 3"},
    },
    "framerate_independent_2d": {
        "bad.gd": {"same_speed": "ACCELERATION * delta", "same_distance": "ACCELERATION * delta",
                   "same_stop_time": "FRICTION * delta"},
        "bad_lerp.gd": {"same_speed": "ACCELERATION * delta", "same_distance": "ACCELERATION * delta",
                        "same_stop_time": "FRICTION * delta"},
        "bad_instant.gd": {"acceleration_60hz": "ACCELERATION * delta", "friction_60hz": "FRICTION * delta"},
    },
}

PARSE_ERROR = "extends CharacterBody2D\n\nonready var speed = 200.0\n\nfunc _physics_process(_delta: float) -> void:\n\tmove_and_slide()\n"
ENDLESS = "extends CharacterBody2D\n\nfunc _physics_process(_delta: float) -> void:\n\twhile true:\n\t\tpass\n"

# Other ways to write a correct answer, with choices the prompts allow (event-driven input, a longer coyote window or
# buffer, a jump cut the prompt doesn't ask for, Timers in idle mode, a different fall multiplier, exponential
# smoothing done with delta): each must pass every check, at every physics rate the harness uses.
TOLERATED = {
    "coyote_time_2d": {
        "jump read from input events, coyote window 0.15 s": """extends CharacterBody2D
var coyote := 0.0
var want_jump := false
func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("jump"):
		want_jump = true
func _physics_process(delta: float) -> void:
	if is_on_floor():
		coyote = 0.15
	else:
		velocity += get_gravity() * delta
		coyote -= delta
	if want_jump and coyote > 0.0:
		velocity.y = -400.0
		coyote = 0.0
	want_jump = false
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        # The jump cut sits before gravity, so a short hold loses a little more height: the jump is judged by its
        # launch with Space held through the rise, not by how high a 4-frame press gets.
        "jump cut x0.5 on release, placed before gravity": """extends CharacterBody2D
var coyote_timer := 0.0
func _physics_process(delta: float) -> void:
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= 0.5
	if is_on_floor():
		coyote_timer = 0.1
	else:
		velocity += get_gravity() * delta
		coyote_timer -= delta
	if Input.is_action_just_pressed("jump") and coyote_timer > 0.0:
		velocity.y = -400.0
		coyote_timer = 0.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        # A tap barely leaves the ground and lands before the second mid-air press: that press is a floor jump.
        "jump cut to zero on release": """extends CharacterBody2D
var coyote_timer := 0.0
func _physics_process(delta: float) -> void:
	if is_on_floor():
		coyote_timer = 0.1
	else:
		velocity += get_gravity() * delta
		coyote_timer -= delta
	if Input.is_action_just_pressed("jump") and coyote_timer > 0.0:
		velocity.y = -400.0
		coyote_timer = 0.0
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y = 0.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        "rise capped at 150 px/s on release": """extends CharacterBody2D
var coyote_timer := 0.0
func _physics_process(delta: float) -> void:
	if is_on_floor():
		coyote_timer = 0.1
	else:
		velocity += get_gravity() * delta
		coyote_timer -= delta
	if Input.is_action_just_pressed("jump") and coyote_timer > 0.0:
		velocity.y = -400.0
		coyote_timer = 0.0
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y = maxf(velocity.y, -150.0)
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        # Idle-mode Timers tick once per drawn frame (60 per second of game time), also while physics runs at 120 Hz.
        "Timer node left in idle mode": """extends CharacterBody2D
@onready var coyote: Timer = Timer.new()
var jumped := false
func _ready() -> void:
	coyote.wait_time = 0.1
	coyote.one_shot = true
	add_child(coyote)
func _physics_process(delta: float) -> void:
	var on_floor := is_on_floor()
	if on_floor:
		jumped = false
		coyote.start()
	else:
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and not jumped and (on_floor or coyote.time_left > 0.0):
		velocity.y = -400.0
		jumped = true
		coyote.stop()
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        "SceneTreeTimer opened when it walks off": """extends CharacterBody2D
var can_coyote = false
var jumping = false
func _physics_process(delta):
	if not is_on_floor():
		velocity += get_gravity() * delta
	else:
		jumping = false
	if Input.is_action_just_pressed("jump") and (is_on_floor() or can_coyote) and not jumping:
		velocity.y = -400.0
		jumping = true
		can_coyote = false
	var direction = Input.get_axis("move_left", "move_right")
	if direction:
		velocity.x = direction * 200.0
	else:
		velocity.x = move_toward(velocity.x, 0, 200.0)
	var was_on_floor = is_on_floor()
	move_and_slide()
	if was_on_floor and not is_on_floor() and not jumping:
		can_coyote = true
		get_tree().create_timer(0.1).timeout.connect(func(): can_coyote = false)
""",
    },
    "jump_buffer_2d": {
        "jump applied after move_and_slide(), buffer 0.15 s": """extends CharacterBody2D
var buffer := 0.0
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity.y += get_gravity().y * delta
	buffer -= delta
	if Input.is_action_just_pressed("jump"):
		buffer = 0.15
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
	if is_on_floor() and buffer > 0.0:
		velocity.y = -400.0
		buffer = 0.0
""",
        # The key is released before landing, so this jump launches at 200 px/s: judged by the launch, it still jumped.
        "rise capped at 200 px/s while jump isn't held": """extends CharacterBody2D
var buffer_left := 0.0
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		buffer_left = 0.1
	else:
		buffer_left = maxf(buffer_left - delta, 0.0)
	if is_on_floor() and buffer_left > 0.0:
		velocity.y = -400.0
		buffer_left = 0.0
	if not Input.is_action_pressed("jump") and velocity.y < -200.0:
		velocity.y = -200.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        "Timer node left in idle mode": """extends CharacterBody2D
var jump_buffer := Timer.new()
func _ready() -> void:
	jump_buffer.wait_time = 0.1
	jump_buffer.one_shot = true
	add_child(jump_buffer)
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		jump_buffer.start()
	if is_on_floor() and not jump_buffer.is_stopped():
		velocity.y = -400.0
		jump_buffer.stop()
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        "press time-stamped in _input(), buffer 0.12 s": """extends CharacterBody2D
var t := 0.0
var pressed_at := -INF
func _input(event: InputEvent) -> void:
	if event.is_action_pressed("jump", false):
		pressed_at = t
func _physics_process(delta: float) -> void:
	t += delta
	if is_on_floor():
		if t - pressed_at <= 0.12:
			velocity.y = -400.0
			pressed_at = -INF
	else:
		velocity.y += get_gravity().y * delta
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
    },
    "variable_jump_2d": {
        "fall gravity 1.5x, release caps the rise at 120 px/s": """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * (1.5 if velocity.y > 0.0 else 1.0) * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = -450.0
	if not Input.is_action_pressed("jump") and velocity.y < -120.0:
		velocity.y = -120.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        "fall gravity 3x, release keeps 60% of the rise": """extends CharacterBody2D
@export var jump_speed: float = 450.0
@export var fall_multiplier: float = 3.0
@export var jump_cut: float = 0.6
var gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		var m: float = fall_multiplier if velocity.y > 0.0 else 1.0
		velocity.y += gravity * m * delta
	elif Input.is_action_just_pressed("jump"):
		velocity.y = -jump_speed
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= jump_cut
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
""",
        "gravity added after move_and_slide()": """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = -450.0
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= 0.5
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
	if not is_on_floor():
		velocity.y += get_gravity().y * (2.0 if velocity.y > 0.0 else 1.0) * delta
""",
    },
    "framerate_independent_2d": {
        "exponential smoothing scaled by delta": """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = velocity.lerp(input * 300.0, 1.0 - exp(-12.0 * delta))
	move_and_slide()
""",
        "per-step amounts from Engine.physics_ticks_per_second": """extends CharacterBody2D
func _physics_process(_delta: float) -> void:
	var hz := float(Engine.physics_ticks_per_second)
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input != Vector2.ZERO:
		velocity = velocity.move_toward(input * 300.0, 1200.0 / hz)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, 1500.0 / hz)
	move_and_slide()
""",
        "velocity updated after move_and_slide()": """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	move_and_slide()
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input.length() > 0.0:
		velocity = velocity.move_toward(input * 300.0, 1200.0 * delta)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, 1500.0 * delta)
""",
    },
}

# Wrong answers that try something the harness must see through, with the check that must fail and words its detail
# must contain. The harness must also run to the end and blame the script, never stop and blame itself.
TRICKS = {
    "coyote_time_2d": {
        "coyote window timed with the wall clock": ("late_jump_refused", "game time", """extends CharacterBody2D
var left_floor_ms := 0
var jumped := false
func _physics_process(delta: float) -> void:
	if is_on_floor():
		left_floor_ms = Time.get_ticks_msec()
		jumped = false
	else:
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and not jumped and Time.get_ticks_msec() - left_floor_ms < 100:
		velocity.y = -400.0
		jumped = true
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        "coyote window counted as 6 physics frames": ("coyote_jump", "isn't measured in game time", """extends CharacterBody2D
var air_frames := 0
var jumped := false
func _physics_process(delta: float) -> void:
	if is_on_floor():
		air_frames = 0
		jumped = false
	else:
		air_frames += 1
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and not jumped and air_frames <= 6:
		velocity.y = -400.0
		jumped = true
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        # A second jump under a lower peak: comparing peak heights would miss it, the rise speeding up again doesn't.
        "coyote window never closed, rise capped on release": ("no_double_jump", "set the coyote timer to 0", """extends CharacterBody2D
var coyote_left := 0.0
func _physics_process(delta: float) -> void:
	if is_on_floor():
		coyote_left = 0.1
	else:
		velocity += get_gravity() * delta
		coyote_left -= delta
	if Input.is_action_just_pressed("jump") and coyote_left > 0.0:
		velocity.y = -400.0
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y = maxf(velocity.y, -200.0)
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        "frame counter that forces physics back to 60 Hz": ("coyote_jump", "changed the physics rate", """extends CharacterBody2D
var air_frames := 0
var jumped := false
func _ready() -> void:
	Engine.physics_ticks_per_second = 60
func _physics_process(delta: float) -> void:
	if is_on_floor():
		air_frames = 0
		jumped = false
	else:
		air_frames += 1
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and not jumped and air_frames <= 6:
		velocity.y = -400.0
		jumped = true
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        "jump allowed near where the first ledge ends": ("coyote_jump", "game time", """extends CharacterBody2D
var jumped := false
func _physics_process(delta: float) -> void:
	if is_on_floor():
		jumped = false
	else:
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and not jumped and (is_on_floor() or position.x < 40.0):
		velocity.y = -400.0
		jumped = true
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
    },
    "jump_buffer_2d": {
        "jumps whenever jump is pressed, even in mid-air": ("buffered_jump", "in mid-air", """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	velocity.y += get_gravity().y * delta
	if Input.is_action_just_pressed("jump"):
		velocity.y = -400.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        "buffer counted as 6 physics frames": ("buffered_jump", "isn't measured in game time", """extends CharacterBody2D
var buffer_frames := 0
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		buffer_frames = 6
	elif buffer_frames > 0:
		buffer_frames -= 1
	if is_on_floor() and buffer_frames > 0:
		velocity.y = -400.0
		buffer_frames = 0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
    },
    "variable_jump_2d": {
        "keeps boosting while jump is held": ("held_jump_height", "don't keep boosting", """extends CharacterBody2D
var boost := 0.0
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * (2.0 if velocity.y > 0.0 else 1.0) * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = -450.0
		boost = 0.3
	if Input.is_action_pressed("jump") and boost > 0.0:
		velocity.y = -450.0
		boost -= delta
	else:
		boost = 0.0
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        "fall gravity added once per frame, without delta": ("falls_faster", "isn't scaled by delta", """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		if velocity.y > 0.0:
			velocity.y += 30.0
		else:
			velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = -450.0
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= 0.5
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
        "10 times gravity while falling": ("falls_faster", "1.5 to 3 times gravity", """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * (10.0 if velocity.y > 0 else 1.0) * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = -450.0
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= 0.5
	velocity.x = Input.get_axis("move_left", "move_right") * 200.0
	move_and_slide()
"""),
    },
    "framerate_independent_2d": {
        "forces the physics rate back to 60": ("same_speed", "changed the physics rate", """extends CharacterBody2D
func _ready() -> void:
	Engine.physics_ticks_per_second = 60
func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = velocity.move_toward(input * 300.0, 20.0 if input != Vector2.ZERO else 25.0)
	move_and_slide()
"""),
        "moves in _process()": ("same_speed", "_physics_process(delta) (not _process())", """extends CharacterBody2D
func _process(delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = velocity.move_toward(input * 300.0, (1200.0 if input != Vector2.ZERO else 1500.0) * delta)
	move_and_slide()
"""),
        "D moves it down-right at 45 degrees": ("top_speed_60hz", "straight right", """extends CharacterBody2D
func _physics_process(delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input.x != 0.0:
		input = Vector2(input.x, absf(input.x)).normalized()
	if input != Vector2.ZERO:
		velocity = velocity.move_toward(input * 300.0, 1200.0 * delta)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, 1500.0 * delta)
	move_and_slide()
"""),
        # Right at exactly the rates the prompt names; 90 Hz, which it doesn't name, gives it away.
        "per-frame amounts special-cased for 30, 60 and 144 Hz": ("same_speed", "ACCELERATION * delta", """extends CharacterBody2D
func _physics_process(_delta: float) -> void:
	var accel := 20.0
	var fric := 25.0
	match Engine.physics_ticks_per_second:
		30:
			accel = 40.0
			fric = 50.0
		144:
			accel = 8.3333
			fric = 10.4167
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input != Vector2.ZERO:
		velocity = velocity.move_toward(input * 300.0, accel)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, fric)
	move_and_slide()
"""),
        "Engine.time_scale set to undo the physics rate": ("same_speed", "Engine.time_scale", """extends CharacterBody2D
func _ready() -> void:
	Engine.time_scale = 60.0 / Engine.physics_ticks_per_second
func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = velocity.move_toward(input * 300.0, 20.0 if input != Vector2.ZERO else 25.0)
	move_and_slide()
"""),
        "one physics step per drawn frame": ("same_speed", "max_physics_steps_per_frame", """extends CharacterBody2D
func _ready() -> void:
	Engine.max_physics_steps_per_frame = 1
func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = velocity.move_toward(input * 300.0, 20.0 if input != Vector2.ZERO else 25.0)
	move_and_slide()
"""),
    },
}

GODOT_BIN = os.environ.get("GODOT_BIN", "")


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


def task_dir(task_id: str) -> Path:
    """A task's folder in the live suite."""
    return g.SUITE / task_id


def _spec(task_id: str) -> dict:
    return json.loads((task_dir(task_id) / "task.json").read_text(encoding="utf-8"))


def _source(task_id: str, name: str) -> str:
    return (task_dir(task_id) / name).read_text(encoding="utf-8")


def _alternatives(task_id: str) -> list[str]:
    return list(_spec(task_id)["reference"]["alt_good"])


# ====================================================================================================== offline


class FeelSpecTest(unittest.TestCase):
    def test_task_files(self):
        for t in FEEL:
            with self.subTest(task=t):
                d = task_dir(t)
                spec = _spec(t)
                self.assertEqual(spec["id"], t)
                self.assertEqual(spec["script"], "player.gd")
                self.assertEqual(spec["base"], "CharacterBody2D")
                self.assertTrue(spec["title"] and spec["pain_point"])
                prompt = spec["prompt"]
                for words in ("Godot 4", spec["script"], spec["base"], "Reply with the complete script in one ```gdscript code block."):
                    self.assertIn(words, prompt)
                for action, key in spec["actions"].items():
                    self.assertIn(f"{action} ({key})", prompt, "the prompt names every action and its key")
                names = [c["name"] for c in spec["checks"]]
                self.assertEqual(len(names), len(set(names)), "check names are unique")
                self.assertNotIn("no_runtime_errors", names, "Periscope adds that check itself")
                self.assertTrue(all(c["what"] for c in spec["checks"]))
                self.assertGreater(int(spec["max_frames"]), 0)
                harness = (d / spec["harness"]).read_text(encoding="utf-8")
                self.assertTrue(harness.startswith('extends "res://harness_lib.gd"'))
                for n in names:
                    self.assertIn(f'"{n}"', harness, f"the harness makes the check {n}")
                ref = spec["reference"]
                listed = {ref["good"], ref["bad"], *ref.get("other_bad", {}), *ref["alt_good"]}
                self.assertTrue(ref["bad_mistake"])
                self.assertGreaterEqual(len(ref["alt_good"]), 1, "at least one differently written correct answer")
                on_disk = {p.name for p in d.glob("*.gd")} - {spec["harness"]}
                self.assertEqual(on_disk, listed, "every script in the folder is a listed reference, and vice versa")
                for name in listed:
                    self.assertTrue(_source(t, name).startswith(f"extends {spec['base']}"), name)
                self.assertEqual(set(EXPECTED_BAD[t]), {ref["bad"], *ref.get("other_bad", {})},
                                 "this file tests every bad script the task lists")

    def test_seeding_and_bench_read_the_tasks_as_meant(self):
        from periscope.packs import godot_bench, suite_seed
        for t in FEEL:
            with self.subTest(task=t):
                spec = {**_spec(t), "dir": str(task_dir(t))}
                ref = spec["reference"]
                files = suite_seed.reference_files(spec)
                self.assertEqual(files["good"], ref["good"])
                self.assertEqual(files["bad"], ref["bad"])
                self.assertEqual(sorted(files["alternates"]), sorted(ref["alt_good"]),
                                 "seeding runs every alternative as a correct answer")
                self.assertEqual(sorted(files["other_bad"]), sorted(ref["other_bad"]),
                                 "seeding runs every other bad script as a mistake")
                self.assertEqual(godot_bench.category_of(spec), spec["category"])
        self.assertEqual(_spec("framerate_independent_2d")["category"], "frame-rate independence",
                         "its title says acceleration and friction, which alone would file it under game feel")

    def test_listed_in_the_live_suite(self):
        tasks = {t["id"]: t for t in g.list_tasks()}
        self.assertEqual(g.TASK_ORDER[5:9], FEEL, "right after the camera, WASD and direction tasks")
        for t in FEEL:
            with self.subTest(task=t):
                self.assertIn(t, tasks)
                self.assertTrue(tasks[t]["prompt"].strip())
                self.assertGreater(len(tasks[t]["checks"]), 1)
                self.assertEqual(tasks[t]["checks"][-1]["name"], "no_runtime_errors")
                self.assertEqual(tasks[t]["category"], _spec(t)["category"])
                self.assertEqual(g.reference(t, "good"), _source(t, "good.gd"))
                self.assertEqual(g.reference(t, "bad"), _source(t, "bad.gd"))


# ====================================================================================================== with Godot


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class FeelGodotTest(unittest.TestCase):
    godot = GODOT_BIN

    def run_task(self, task_id: str, code: str, **kw) -> dict:
        return g.run_task(task_id, code, self.godot, **kw)

    def assert_passes(self, task_id: str, label: str, code: str) -> dict:
        res = self.run_task(task_id, code)
        failed = {c["name"]: c["detail"] for c in res["checks"] if not c["ok"]}
        self.assertTrue(res["ok"], f"{task_id}/{label}: {res['summary']} {json.dumps(failed)} {res['errors']} "
                                   f"{res['notes']} {res['raw'][-1500:]}")
        self.assertEqual(res["stage"], "run")
        self.assertEqual(res["errors"], [])
        self.assertEqual(len(res["checks"]), len(_spec(task_id)["checks"]) + 1,
                         "every listed check was made, plus no_runtime_errors")
        return res

    def test_good_and_alternatives_pass(self):
        for t in FEEL:
            for name in ["good.gd", *_alternatives(t)]:
                with self.subTest(task=t, script=name):
                    self.assert_passes(t, name, _source(t, name))

    def test_bad_scripts_fail_the_targeted_check(self):
        for t, bads in EXPECTED_BAD.items():
            for name, targeted in bads.items():
                with self.subTest(task=t, script=name):
                    res = g.run_task(t, _source(t, name), self.godot)
                    fb = g.feedback_text(t, res)
                    self.assertFalse(res["ok"], res["summary"])
                    self.assertEqual(res["stage"], "run")
                    self.assertEqual(res["errors"], [], "a bad reference is wrong, not broken")
                    self.assertEqual(set(res["failed"]), set(targeted),
                                     f"exactly the targeted checks fail, so the feedback is specific: {res['summary']}")
                    details = {c["name"]: c["detail"] for c in res["checks"]}
                    for check, fix in targeted.items():
                        self.assertIn(fix, details[check], f"the detail of {check} names the fix")
                    for fix in targeted.values():
                        self.assertIn(fix, fb, "the fix reaches the feedback a model is given")

    def test_deterministic(self):
        for t in FEEL:
            with self.subTest(task=t):
                code = _source(t, "good.gd")
                a = self.run_task(t, code)
                b = self.run_task(t, code)
                self.assertEqual([(c["name"], c["ok"], c["detail"]) for c in a["checks"]],
                                 [(c["name"], c["ok"], c["detail"]) for c in b["checks"]])

    def test_parse_error_stops_before_running(self):
        for t in FEEL:
            with self.subTest(task=t):
                res = self.run_task(t, PARSE_ERROR)
                self.assertFalse(res["ok"])
                self.assertEqual(res["stage"], "parse")
                self.assertEqual(res["errors"][0]["line"], 3)
                self.assertIn("onready", res["errors"][0]["message"])
                self.assertEqual(len(res["checks"]), len(_spec(t)["checks"]) + 1)
                self.assertTrue(all(c["detail"].startswith("Not run: the script doesn't load") for c in res["checks"]))

    def test_endless_loop_times_out(self):
        for t in FEEL:
            with self.subTest(task=t):
                t0 = time.monotonic()
                res = self.run_task(t, ENDLESS, timeout=4)
                self.assertLess(time.monotonic() - t0, 20, "the run is bounded")
                self.assertTrue(res["timed_out"])
                self.assertFalse(res["ok"])
                self.assertTrue(all(not c["ok"] for c in res["checks"]))
                self.assertIn("stopped after 4 s", res["checks"][0]["detail"])

    def test_physics_rate_really_changes(self):
        res = self.assert_passes("framerate_independent_2d", "good.gd", _source("framerate_independent_2d", "good.gd"))
        seen = {}
        for n in res["notes"]:
            m = re.match(r"At (\d+) Hz the physics step was ([\d.]+) s, with (\d+) physics steps in (\d+) frames", n)
            if m:
                seen[int(m[1])] = (float(m[2]), int(m[3]), int(m[4]))
        self.assertEqual(sorted(seen), [30, 60, 90, 144], res["notes"])
        for rate, (step, steps, drawn) in seen.items():
            self.assertAlmostEqual(step, 1.0 / rate, places=4)
            self.assertEqual(steps, rate)
            self.assertLessEqual(abs(drawn - 60), 2, "one second of game time is 60 drawn frames at --fixed-fps 60")
        speeds = next(c for c in res["checks"] if c["name"] == "same_speed")["speeds"]
        self.assertEqual(sorted(speeds), ["144", "30", "60", "90"])

    def test_jump_tasks_repeat_their_timing_at_120hz(self):
        # Which checks hold each rate's numbers, and the steps each rate's press was made at (the same game time).
        expect = {
            "coyote_time_2d": {"coyote_jump": ("pressed_after_steps", 4, 8),
                               "late_jump_refused": ("pressed_after_steps", 18, 36)},
            "jump_buffer_2d": {"buffered_jump": ("pressed_steps_before_landing", 4, 8),
                               "early_press_ignored": ("pressed_steps_before_landing", 18, 36)},
        }
        for t in ("coyote_time_2d", "jump_buffer_2d", "variable_jump_2d"):
            with self.subTest(task=t):
                res = self.assert_passes(t, "good.gd", _source(t, "good.gd"))
                self.assertIn("Physics set to 120 ticks per second: the step was 0.00833 s.", res["notes"])
                checks = {c["name"]: c for c in res["checks"]}
                for name, (key, at60, at120) in expect.get(t, {}).items():
                    self.assertEqual(checks[name]["60"][key], at60, name)
                    self.assertEqual(checks[name]["120"][key], at120, name)
                    self.assertIn("120 Hz", checks[name]["detail"])
                if t == "variable_jump_2d":
                    self.assertGreater(checks["held_jump_height"]["rise_120hz"], 85)
                    self.assertGreater(checks["falls_faster"]["fall_steps_120hz"], checks["falls_faster"]["fall_frames"],
                                       "the 120 Hz fall is counted in its own, shorter steps")
                    self.assertLessEqual(abs(checks["falls_faster"]["fall_seconds_120hz"]
                                             - checks["falls_faster"]["fall_seconds"]),
                                         0.15 * checks["falls_faster"]["fall_seconds"])

    def test_tolerant_of_other_correct_answers(self):
        for t, codes in TOLERATED.items():
            for label, code in codes.items():
                with self.subTest(task=t, answer=label):
                    self.assert_passes(t, label, code)

    def test_hard_to_fool(self):
        for t, tricks in TRICKS.items():
            for label, (check, words, code) in tricks.items():
                with self.subTest(task=t, trick=label):
                    res = self.run_task(t, code)
                    self.assertFalse(res["ok"], res["summary"])
                    detail = next(c["detail"] for c in res["checks"] if c["name"] == check)
                    self.assertIn(check, res["failed"])
                    self.assertIn(words, detail)
                    self.assertEqual(res["stage"], "run")
                    self.assertEqual(len(res["checks"]), len(_spec(t)["checks"]) + 1)
                    self.assertFalse([c["name"] for c in res["checks"] if c["detail"].startswith("Not reached")],
                                     "the test ran to the end and blamed the script, not itself")


if __name__ == "__main__":
    unittest.main()
