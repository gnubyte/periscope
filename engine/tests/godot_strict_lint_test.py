"""Strict typed checking (with a real Godot) and the static GDScript linter (no Godot).

godot_strict: the levels, the warning names and the message templates are checked offline; the checks that matter
run the real Godot 4 binary in $GODOT_BIN and are skipped (with the reason) when it isn't set or doesn't run.
godot_lint: every rule has cases that must fire and cases that must not, and the linter must find no errors in any
correct reference script (the Godot suite's good.gd / alt_good*.gd, staged tasks, and Vision's Godot skill files), in
two scripts from Godot's demo projects, and (when checkouts are present: $PERISCOPE_GODOT_DEMOS, $PERISCOPE_GODOT_DOCS)
in every script of godot-demo-projects and every gdscript block of godot-docs. Hints are checked by applying them:
the fixed code must pass on the real Godot (and, for a signal handler, still run).

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_strict_lint_test.py -v
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import godot as g  # noqa: E402
from periscope.packs import godot_lint as L  # noqa: E402
from periscope.packs import godot_strict as S  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")
SUITE = Path(g.__file__).with_name("godot_suite")
SUITE_NEXT = Path(g.__file__).with_name("godot_suite_next")
VISION_SKILLS = Path(os.environ.get("PERISCOPE_VISION_SKILLS",
                                    "/tmp/claude-0/s/598070380895/scratchpad/vision-skills/godot-4-gameplay"))

# Optional real-world corpora (skipped when absent): a clone of github.com/godotengine/godot-demo-projects and of
# github.com/godotengine/godot-docs.
SCRATCH = "/tmp/claude-0/s/598070380895/scratchpad/review-g2-strictlint/dl"
GODOT_DEMOS = Path(os.environ.get("PERISCOPE_GODOT_DEMOS", f"{SCRATCH}/demos"))
GODOT_DOCS = Path(os.environ.get("PERISCOPE_GODOT_DOCS", f"{SCRATCH}/docs"))

# Two scripts from godotengine/godot-demo-projects (commit 64e8cd6; MIT license, Copyright (c) 2014-present Godot
# Engine contributors), kept here because an earlier lint reported errors on correct Godot 4 code in both: the
# script's own change_scene() and a node named CollisionShape.
DEMO_BUTTON_CHANGE_SCENE = """extends Button

@export_file var scene_to_change_to: String = ""


func _ready():
	pressed.connect(change_scene)


func change_scene():
	if not scene_to_change_to.is_empty():
		get_tree().change_scene_to_file(scene_to_change_to)
"""
DEMO_GROUND_CHECK = """extends RigidBody3D


var _dir: float = 1.0 # -1.0 or 1.0
var _distance: float = 10.0
var _walk_spd: float = 100.0
var _acceleration: float = 22.0
var _is_on_floor: bool = false

@onready var _forward := -transform.basis.z
@onready var _collision_shape := $CollisionShape


func _ready() -> void:
	$CollisionShape.debug_color = Color.RED


func _process(_delta: float) -> void:
	if _is_on_floor:
		$CollisionShape.debug_color = Color.WHITE
	else:
		$CollisionShape.debug_color = Color.RED
"""

# Two correct platformer2d answers with game feel around the jump (a variable-height jump and squash and stretch):
# both pass every check of the live task, and lint must not call their jump code a sign mistake.
VARIABLE_JUMP = """extends CharacterBody2D
## Side-view platformer with a variable-height jump: releasing jump early cuts the jump with extra gravity.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const FALL_GRAVITY := 2400.0


func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tif not Input.is_action_pressed("jump") and velocity.y < 0.0:
\t\t\tvelocity.y += FALL_GRAVITY * delta
\t\telse:
\t\t\tvelocity += get_gravity() * delta
\tif Input.is_action_just_pressed("jump") and is_on_floor():
\t\tvelocity.y = JUMP_VELOCITY
\tvar direction := Input.get_axis("move_left", "move_right")
\tvelocity.x = direction * SPEED
\tmove_and_slide()
"""
SQUASH = """extends CharacterBody2D
## Side-view platformer with squash and stretch on a visual scale when jumping.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0

var visual_scale := Vector2.ONE


func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity += get_gravity() * delta
\tif Input.is_action_just_pressed("jump") and is_on_floor():
\t\tvelocity.y = JUMP_VELOCITY
\t\tvisual_scale = Vector2(0.8, 1.2)
\tvisual_scale = visual_scale.lerp(Vector2.ONE, 1.0 - exp(-12.0 * delta))
\tvelocity.x = Input.get_axis("move_left", "move_right") * SPEED
\tmove_and_slide()
"""

def _godot_problem() -> str | None:
    if not GODOT_BIN:
        return "set $GODOT_BIN to a Godot 4 binary to run the strict-checking tests"
    v = g._probe(GODOT_BIN)
    if not v:
        return f"$GODOT_BIN={GODOT_BIN} doesn't run"
    if not v.startswith("4."):
        return f"$GODOT_BIN is Godot {v}; Godot 4 is needed"
    return None


GODOT_PROBLEM = _godot_problem()

TYPED = """extends CharacterBody3D

const SPEED := 5.0

@onready var camera: Camera3D = $Pivot/Camera3D


func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity += get_gravity() * delta
\tvar input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
\tvar direction := Vector3(input.x, 0.0, input.y)
\tvelocity.x = direction.x * SPEED
\tvelocity.z = direction.z * SPEED
\tmove_and_slide()
"""

UNTYPED = """extends CharacterBody3D

var speed = 5.0
@onready var camera = $Pivot/Camera3D

func helper(a, b):
\treturn a + b

func _physics_process(delta):
\tvelocity.x = speed * delta
\tmove_and_slide()

func _unhandled_input(event: InputEvent) -> void:
\tif event is InputEventMouseMotion:
\t\trotate_y(-event.relative.x * 0.01)
"""


def codes_of(res: dict, level: str | None = None) -> list[tuple]:
    return [(w["line"], w["code"]) for w in res["warnings"] if level is None or w["level"] == level]


# ====================================================================================================== strict, offline


class StrictOfflineTest(unittest.TestCase):
    def test_every_godot_message_template_maps_to_its_code(self):
        samples = {
            'Variable "speed" has no static type.': "UNTYPED_DECLARATION",
            'Function "helper()" has no static return type.': "UNTYPED_DECLARATION",
            '"for" iterator variable "i" has no static type.': "UNTYPED_DECLARATION",
            'Parameter "delta" has no static type.': "UNTYPED_DECLARATION",
            'Constant "MAX" has an implicitly inferred static type.': "INFERRED_DECLARATION",
            'The property "relative" is not present on the inferred type "InputEvent" (but may be present on a subtype).': "UNSAFE_PROPERTY_ACCESS",
            'The method "foo()" is not present on the inferred type "Node" (but may be present on a subtype).': "UNSAFE_METHOD_ACCESS",
            'Casting "Variant" to "int" is unsafe.': "UNSAFE_CAST",
            'The argument 1 of the function "rotate_y()" requires the subtype "float" but the supertype "Variant" was provided.': "UNSAFE_CALL_ARGUMENT",
            'The function "move_and_slide()" returns a value that will be discarded if not used.': "RETURN_VALUE_DISCARDED",
            'The local variable "n" is declared but never used in the block. If this is intended, prefix it with an underscore: "_n".': "UNUSED_VARIABLE",
            'The parameter "delta" is never used in the function "_process()". If this is intended, prefix it with an underscore: "_delta".': "UNUSED_PARAMETER",
            'The local variable "speed" is shadowing an already-declared variable at line 3 in the current class.': "SHADOWED_VARIABLE",
            'The local variable "basis" is shadowing an already-declared property in the base class "Node3D".': "SHADOWED_VARIABLE_BASE_CLASS",
            'The signal "hit" is declared but never explicitly used in the class.': "UNUSED_SIGNAL",
            'The class variable "_secret" is declared but never used in the class.': "UNUSED_PRIVATE_CLASS_VARIABLE",
            'Integer division. Decimal part will be discarded.': "INTEGER_DIVISION",
            'Narrowing conversion (float is converted to int and loses precision).': "NARROWING_CONVERSION",
            'Unreachable code (statement after return) in function "f()".': "UNREACHABLE_CODE",
            'Unreachable pattern (pattern after wildcard or bind).': "UNREACHABLE_PATTERN",
            'Standalone expression (the line may have no effect).': "STANDALONE_EXPRESSION",
            'Cannot assign 7 as Enum "x.gd.State": no enum member has matching value.': "INT_AS_ENUM_WITHOUT_MATCH",
            'The variable type is being inferred from a Variant value, so it will be typed as Variant.': "INFERENCE_ON_VARIANT",
            '"@onready" will set the default value after "@export" takes effect and will override it.': "ONREADY_WITH_EXPORT",
        }
        for msg, code in samples.items():
            with self.subTest(msg=msg[:40]):
                self.assertEqual(S.warning_code(msg)[0], code)
                self.assertEqual(S.warning_code(msg + S.TREATED_AS_ERROR)[0], code, "Godot's suffix is ignored")
        self.assertEqual(S.warning_code("Something Godot 5 says.")[0], "UNKNOWN")
        # every warning Godot can produce has a template, and every template code is a real setting
        produced = {c for c, _ in S.WARNING_PATTERNS}
        self.assertEqual({S.setting_name(c) for c in produced}, set(S.GODOT_DEFAULTS))

    def test_levels(self):
        off, typed, all_ = (S.strict_settings(lv) for lv in ("off", "typed", "all"))
        self.assertEqual(off["untyped_declaration"], 0)
        self.assertEqual(off["inference_on_variant"], 2, "what Godot fails on out of the box always fails")
        self.assertEqual(off["unused_parameter"], 1, "Godot's editor warnings are listed")
        for name in S.TYPED:
            self.assertEqual(typed[name], 2, name)
        self.assertEqual(typed["inferred_declaration"], 0, "typed allows := (inferring is typed)")
        self.assertEqual(typed["unused_variable"], 1)
        self.assertEqual(all_["unused_variable"], 2)
        self.assertEqual(all_["shadowed_variable_base_class"], 2)
        self.assertEqual(all_["inferred_declaration"], 0, "left out of 'all' and not listed (Godot ignores it)")
        self.assertEqual(all_["return_value_discarded"], 0, "move_and_slide() would trip it everywhere")
        self.assertEqual(all_["unused_signal"], 1, "listed, as Godot does, never failed on")
        over = S.strict_settings("typed", {"inferred_declaration": 2, "debug/gdscript/warnings/unused_signal": 0})
        self.assertEqual((over["inferred_declaration"], over["unused_signal"]), (2, 0))
        with self.assertRaises(ValueError):
            S.strict_settings("pedantic")
        with self.assertRaises(ValueError):
            S.strict_settings("typed", {"untyped_declarations": 2})       # a typo is refused, not ignored
        with self.assertRaises(ValueError):
            S.strict_settings("typed", {"untyped_declaration": 3})
        self.assertEqual(S.LEVELS["typed"], typed)

    def test_project_godot_writes_listed_and_failing_as_error(self):
        text = S.project_godot(S.strict_settings("typed"))
        self.assertIn("config_version=5", text)
        self.assertIn("gdscript/warnings/untyped_declaration=2", text)
        self.assertIn("gdscript/warnings/unused_parameter=2", text, "listed warnings must print, so they are 2 too")
        self.assertIn("gdscript/warnings/inferred_declaration=0", text)
        info = S._strict_info("typed", S.strict_settings("typed"))
        self.assertIn("untyped_declaration", info["fail_on"])
        self.assertIn("unused_parameter", info["listed"])
        self.assertEqual(info["project_settings"]["debug/gdscript/warnings/unused_parameter"], 2)

    def test_hints(self):
        h = S.hint_for("UNTYPED_DECLARATION", 'Variable "speed" has no static type.', "var speed = 5.0")
        self.assertIn("var speed: float = 5.0", h)
        self.assertIn("var speed := 5.0", h)
        h = S.hint_for("UNTYPED_DECLARATION", 'Variable "cam" has no static type.', "@onready var cam = $Pivot/Camera3D")
        self.assertIn("@onready var cam: Camera3D = $Pivot/Camera3D", h)
        self.assertNotIn(":= $", h, "inferring from $ would only give Node")
        self.assertIn("delta: float", S.hint_for("UNTYPED_DECLARATION", 'Parameter "delta" has no static type.'))
        self.assertIn("-> void", S.hint_for("UNTYPED_DECLARATION", 'Function "_ready()" has no static return type.'))
        lines = ["func helper(a, b):", "\treturn a + b"]
        self.assertIn("-> float", S.hint_for("UNTYPED_DECLARATION", 'Function "helper()" has no static return type.',
                                             lines[0], lines))
        self.assertIn("-> void", S.hint_for("UNTYPED_DECLARATION", 'Function "tick()" has no static return type.',
                                            "func tick():", ["func tick():", "\tprint(1)"]))
        self.assertIn("as InputEventMouseMotion", S.hint_for(
            "UNSAFE_PROPERTY_ACCESS", 'The property "relative" is not present on the inferred type "InputEvent" '
                                      '(but may be present on a subtype).'))
        self.assertIn('"_delta"', S.hint_for(
            "UNUSED_PARAMETER", 'The parameter "delta" is never used in the function "_process()". If this is '
                                'intended, prefix it with an underscore: "_delta".'))

    def test_hints_follow_2d_or_3d(self):
        """Following a hint must never break the script: a 2D script gets 2D types (Godot refuses
        _integrate_forces(state: PhysicsDirectBodyState3D) on a RigidBody2D, and an Area2D handler typed Node3D never
        runs)."""
        def param(name: str, lines: list[str], **kw) -> str:
            return S.hint_for("UNTYPED_DECLARATION", f'Parameter "{name}" has no static type.',
                              next((ln for ln in lines if f"({name}" in ln), ""), lines, **kw)
        area2d = ["extends Area2D", "", "func _on_body_entered(body) -> void:", "\tprint(body)",
                  "func _on_area_entered(area) -> void:", "\tprint(area)"]
        self.assertIn("body: Node2D.", param("body", area2d))
        self.assertIn("area: Area2D.", param("area", area2d))
        self.assertNotIn("3D", param("body", area2d))
        rigid2d = ["extends RigidBody2D", "", "func _integrate_forces(state) -> void:", "\tpass"]
        self.assertIn("state: PhysicsDirectBodyState2D.", param("state", rigid2d))
        area3d = ["extends Area3D", "func _on_body_entered(body) -> void:", "\tpass"]
        self.assertIn("body: Node3D.", param("body", area3d))
        snippet = ["func _on_body_entered(body) -> void:", "\tpass"]
        self.assertIn("body: Node2D.", param("body", snippet, base="Area2D"), "the base given for a snippet counts")
        self.assertIn("Node2D", param("body", snippet), "unknown dimension: both are named")
        self.assertIn("Node3D", param("body", snippet))
        node2d = ["extends Node2D", "", "func _ready() -> void:", '\tvar n = get_node("Player")']
        h = S.hint_for("UNTYPED_DECLARATION", 'Variable "n" has no static type.', node2d[3], node2d)
        self.assertIn('var n: Node2D = get_node("Player")', h)
        h = S.hint_for("GET_NODE_DEFAULT_WITHOUT_ONREADY",
                       'The default value uses "get_node()" which won\'t return nodes in the scene tree before '
                       '"_ready()" is called. Use the "@onready" annotation to solve this.',
                       'var n = get_node("Player")', ["extends Node2D", 'var n = get_node("Player")'])
        self.assertIn('@onready var n: Node2D = get_node("Player")', h, "the hint uses the line itself")

    def test_unsafe_access_hints_follow_the_value(self):
        """The most common strict failure: the hint traces the value back to where it was declared; the InputEvent
        cast is only suggested for InputEvents."""
        def prop(p: str, t: str) -> str:
            return f'The property "{p}" is not present on the inferred type "{t}" (but may be present on a subtype).'
        sprite = ["extends CharacterBody2D", "", "@onready var sprite := $Sprite2D", "",
                  "func _physics_process(_delta: float) -> void:", "\tsprite.flip_h = velocity.x < 0.0"]
        h = S.hint_for("UNSAFE_PROPERTY_ACCESS", prop("flip_h", "Node"), sprite[5], sprite)
        self.assertIn("@onready var sprite: Sprite2D = $Sprite2D", h)
        for wrong in ("InputEvent", "motion", "event"):
            self.assertNotIn(wrong, h)
        stats = ["extends Node", "", "@export var stats: Resource", "", "func _ready() -> void:",
                 "\tprint(stats.max_health)"]
        h = S.hint_for("UNSAFE_PROPERTY_ACCESS", prop("max_health", "Resource"), stats[5], stats)
        self.assertIn("@export var stats: Stats", h)
        self.assertNotIn("motion", h)
        body = ["extends Area2D", "", "func _on_body_entered(body: Node2D) -> void:", "\tbody.health -= 1"]
        h = S.hint_for("UNSAFE_PROPERTY_ACCESS", prop("health", "Node2D"), body[3], body)
        self.assertIn("var player := body as Player", h)
        self.assertIn("player.health", h)
        h = S.hint_for("UNSAFE_PROPERTY_ACCESS", prop("flip_h", "Node"), "\t$Sprite2D.flip_h = true",
                       ["extends Node2D", "\t$Sprite2D.flip_h = true"])
        self.assertIn("@onready var sprite: Sprite2D = $Sprite2D", h)
        anim = ["extends Node2D", "@onready var anim = $AnimationPlayer", "func _ready() -> void:", '\tanim.play("run")']
        h = S.hint_for("UNSAFE_METHOD_ACCESS", 'The method "play()" is not present on the inferred type "Node" (but '
                                               'may be present on a subtype).', anim[3], anim)
        self.assertIn("@onready var anim: AnimationPlayer = $AnimationPlayer", h)
        key = ["extends Node", "func _input(event: InputEvent) -> void:", "\tif event.keycode == KEY_A:", "\t\tpass"]
        h = S.hint_for("UNSAFE_PROPERTY_ACCESS", prop("keycode", "InputEvent"), key[2], key)
        self.assertIn("var key := event as InputEventKey", h)
        self.assertIn("key.keycode", h)

    def test_call_argument_cast_and_declaration_hints(self):
        multi = ('The argument 1 of the constructor "float()" requires the subtype "float", "bool", or "int" but the '
                 'supertype "Variant" was provided.')
        self.assertEqual(S.warning_code(multi)[0], "UNSAFE_CALL_ARGUMENT")
        h = S.hint_for("UNSAFE_CALL_ARGUMENT", multi)
        self.assertIn('one of "float", "bool" or "int"', h)
        self.assertIn("var value: float = ...", h)
        self.assertNotIn('float", "bool", or "int', h, "Godot's list of types is never pasted into code")
        single = ('The argument 1 of the function "rotate_y()" requires the subtype "float" but the supertype '
                  '"Variant" was provided.')
        h = S.hint_for("UNSAFE_CALL_ARGUMENT", single)
        self.assertIn("var value: float = ...", h)
        self.assertIn("don't help", h, "float(x) and `as float` still fail 'typed' (checked on Godot 4.8)")
        node = ('The argument 1 of the function "f()" requires the subtype "CharacterBody2D" but the supertype "Node" '
                'was provided.')
        self.assertIn("as CharacterBody2D", S.hint_for("UNSAFE_CALL_ARGUMENT", node))
        self.assertIn("var x: float = value", S.hint_for("UNSAFE_CAST", 'Casting "Variant" to "float" is unsafe.'))
        h = S.hint_for("UNTYPED_DECLARATION", 'Variable "tag" has no static type.', 'var tag = "a#b"')
        self.assertIn('var tag: String = "a#b"', h, "a '#' inside a string is not a comment")
        h = S.hint_for("UNTYPED_DECLARATION", 'Variable "speed" has no static type.', "var speed = 5.0  # m/s")
        self.assertIn("var speed: float = 5.0,", h)
        self.assertNotIn("m/s", h)

    def test_not_sent_to_godot(self):
        empty = S.check_strict("", godot="/nonexistent/godot")
        self.assertEqual(empty["errors"][0]["kind"], "empty")
        self.assertEqual(empty["strict"]["level"], "typed")
        risky = S.check_strict('extends Node\nstatic var x: int = OS.execute("ls", [])\n', godot="/nonexistent")
        self.assertEqual(risky["errors"][0]["kind"], "refused")
        self.assertIn("OS.execute", risky["errors"][0]["message"])

    def test_batch_script_shape(self):
        text = S.batch_script([0, 3])
        self.assertIn("\t_check(0)\n\t_check(3)\n\tquit(0)", text)
        self.assertNotIn("for ", text, "no untyped loop variables in the loader")


# ====================================================================================================== strict, real Godot


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class StrictGodotTest(unittest.TestCase):
    godot = GODOT_BIN

    def test_strict_batch_scripts_cannot_call_each_other_while_checked(self):
        """check_many_strict, like godot.check_many: a script with load-time code (and no risky call) can't load a
        batch neighbour whose risky function only runs when called; they are checked in separate projects
        (godot.batch_groups). Refusals use godot's words."""
        tmp = Path(tempfile.mkdtemp(prefix="strict-batch-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        marker = tmp / "cross-script.txt"
        # Both are clean at the typed level (a strict project makes Godot treat every warning as an error, and a
        # script with one never loads, so its static initialiser would never run anyway).
        helper = (f'extends RefCounted\n\n\nfunc helper() -> int:\n\treturn 1 if FileAccess.open("{marker.as_posix()}", '
                  f'FileAccess.WRITE) != null else 0\n')
        loader = 'extends Node\n\nstatic var x: int = preload("res://s0.gd").new().helper()\n'
        self.assertEqual((g._refuse_risky(helper), g._refuse_risky(loader)), ([], []), "each passes on its own")
        res = S.check_many_strict([helper, loader, TYPED], self.godot)
        self.assertFalse(marker.exists(), "the loader couldn't reach its neighbour")
        self.assertTrue(res[2]["ok"], res[2]["errors"])
        with mock.patch.object(g, "batch_groups", lambda texts: [sorted(texts)]):
            S.check_many_strict([helper, loader], self.godot)
        self.assertTrue(marker.exists(), "in one project the loader calls its neighbour while Godot only checks")
        bad = S.check_many_strict(['extends Node\nstatic var _y: Variant = OS.execute("true", [])\n'], self.godot)[0]
        self.assertEqual(bad["errors"][0]["kind"], "refused")
        self.assertEqual(bad["errors"][0]["call"], "OS.execute")
        self.assertIn("has code that runs when it loads", bad["errors"][0]["message"])

    def test_typed_code_passes_untyped_fails_with_lines_and_hints(self):
        ok = S.check_strict(TYPED, self.godot)
        self.assertTrue(ok["ok"], ok["errors"])
        self.assertEqual(ok["strict"]["level"], "typed")
        self.assertTrue(ok["strict"]["version"].startswith("4."))
        bad = S.check_strict(UNTYPED, self.godot)
        self.assertFalse(bad["ok"])
        self.assertEqual(codes_of(bad, "error"), [
            (3, "UNTYPED_DECLARATION"), (4, "UNTYPED_DECLARATION"), (6, "UNTYPED_DECLARATION"),
            (6, "UNTYPED_DECLARATION"), (6, "UNTYPED_DECLARATION"), (9, "UNTYPED_DECLARATION"),
            (9, "UNTYPED_DECLARATION"), (15, "UNSAFE_PROPERTY_ACCESS"), (15, "UNSAFE_CALL_ARGUMENT")])
        first = bad["errors"][0]
        self.assertEqual((first["line"], first["kind"], first["code"]), (3, "warning", "UNTYPED_DECLARATION"))
        self.assertEqual(first["message"], 'Variable "speed" has no static type.', "Godot's suffix is removed")
        self.assertIn("var speed: float = 5.0", first["hint"])
        self.assertIn("@onready var camera: Camera3D", bad["errors"][1]["hint"])
        self.assertTrue(all(e["kind"] == "warning" for e in bad["errors"]))
        self.assertIn("passed", S.summary(ok))
        self.assertIn("UNTYPED_DECLARATION ×7", S.summary(bad))

    def test_plain_level_lists_warnings_without_failing(self):
        code = ("extends Node2D\n\nfunc _process(delta: float) -> void:\n\tvar unused := 3\n"
                "\tvar position := Vector2.ZERO\n\tprint(position)\n")
        off = S.check_strict(code, self.godot, level="off")
        self.assertTrue(off["ok"], off["errors"])
        self.assertEqual(sorted(codes_of(off, "warning")), [
            (3, "UNUSED_PARAMETER"), (4, "UNUSED_VARIABLE"), (5, "SHADOWED_VARIABLE_BASE_CLASS")])
        typed = S.check_strict(code, self.godot, level="typed")
        self.assertTrue(typed["ok"], "typed code with editor warnings still passes 'typed'")
        self.assertEqual(len(typed["warnings"]), 3)
        all_ = S.check_strict(code, self.godot, level="all")
        self.assertFalse(all_["ok"])
        self.assertEqual(sorted((e["line"], e["code"]) for e in all_["errors"]), sorted(codes_of(off)))
        self.assertIn('"_delta"', next(e["hint"] for e in all_["errors"] if e["code"] == "UNUSED_PARAMETER"))
        untyped_off = S.check_strict(UNTYPED, self.godot, level="off")
        self.assertTrue(untyped_off["ok"], "untyped code is plain-valid Godot")

    def test_settings_override_and_unsafe_access_fix(self):
        inferred = S.check_strict(TYPED, self.godot, settings={"inferred_declaration": 2})
        self.assertFalse(inferred["ok"])
        self.assertEqual({c for _, c in codes_of(inferred, "error")}, {"INFERRED_DECLARATION"})
        self.assertIn("SPEED", inferred["errors"][0]["message"])
        fixed = ("extends CharacterBody3D\n\nfunc _unhandled_input(event: InputEvent) -> void:\n"
                 "\tvar motion := event as InputEventMouseMotion\n\tif motion:\n\t\trotate_y(-motion.relative.x * 0.01)\n")
        self.assertTrue(S.check_strict(fixed, self.godot)["ok"], "casting once with `as` is the typed fix")

    def test_real_errors_still_reported_with_warnings(self):
        code = "extends Node\n\nvar speed = 5.0\n\nfunc _ready() -> void:\n\tvar n: int = \"hello\"\n\tprint(n, speed)\n"
        r = S.check_strict(code, self.godot)
        self.assertFalse(r["ok"])
        kinds = [(e["line"], e["kind"]) for e in r["errors"]]
        self.assertIn((6, "parse"), kinds)
        self.assertIn((3, "warning"), kinds)
        g3 = S.check_strict("extends Node\nonready var x = 1\n", self.godot)
        self.assertFalse(g3["ok"])
        self.assertIn("@onready", g3["errors"][0]["message"])
        self.assertTrue(g3["godot3"], "Godot 3 habits are still listed")

    def test_fragment_and_extends_hint_lines(self):
        frag = "var speed = 300.0\nvelocity.x = speed\nmove_and_slide()\n"
        r = S.check_strict(frag, self.godot, extends_hint="CharacterBody2D", fragment="auto")
        self.assertEqual(r["extends_added"], "CharacterBody2D")
        self.assertTrue(r["fragment"])
        self.assertEqual(codes_of(r, "error"), [(1, "UNTYPED_DECLARATION")], "lines are the snippet's own")
        self.assertIn("func _periscope_snippet() -> void:", r["script"], "the wrapper is typed, so it adds no warnings")

    def test_check_many_strict_matches_single_and_survives_a_hang(self):
        hang = ("extends Node\nstatic var x: int = _forever()\n\nstatic func _forever() -> int:\n\tvar i: int = 0\n"
                "\twhile i >= 0:\n\t\ti = (i + 1) % 10\n\treturn i\n")
        codes = [TYPED, UNTYPED, "extends Node\nfunc f(\n", hang, "extends Node\nvar later = 1\n", ""]
        t0 = time.monotonic()
        res = S.check_many_strict(codes, self.godot, timeout=4)
        self.assertLess(time.monotonic() - t0, 40)
        self.assertEqual([r["ok"] for r in res], [True, False, False, False, False, False])
        single = S.check_strict(UNTYPED, self.godot)
        self.assertEqual(res[1]["errors"], single["errors"], "a batch finds what a single check finds")
        self.assertEqual(res[1]["warnings"], single["warnings"])
        self.assertEqual(res[2]["errors"][0]["kind"], "parse")
        self.assertTrue(res[3]["timed_out"], "the hanging script alone is marked…")
        self.assertEqual(codes_of(res[4]), [(2, "UNTYPED_DECLARATION")], "…and the ones after it still checked")
        self.assertEqual(res[5]["errors"][0]["kind"], "empty")

    def test_check_many_strict_never_calls_the_scripts_own_functions(self):
        """The loader never calls a method on a loaded script: GDScript can send such a call to the script's own
        function of that name (a non-static one stops the loader, a static one returning false reads as "couldn't
        load"; see godot._BATCH). Batch verdicts equal check_strict's, and none waits for the time limit."""
        own = "extends Node\n\n\nfunc can_instantiate() -> bool:\n\treturn true\n"
        static_false = "extends Node\n\n\nstatic func can_instantiate() -> bool:\n\treturn false\n"
        static_tool = "extends Node\n\n\nstatic func is_tool() -> bool:\n\treturn false\n"
        fine = 'extends Node\n\n\nfunc _ready() -> void:\n\tprint("fine")\n'
        codes = [own, fine, static_false, UNTYPED, static_tool, fine]
        for level in ("typed", "all"):
            t0 = time.monotonic()
            many = S.check_many_strict(codes, self.godot, timeout=20, level=level)
            self.assertLess(time.monotonic() - t0, 10, "no script waits for the 20 s time limit")
            for code, r in zip(codes, many):
                single = S.check_strict(code, self.godot, timeout=20, level=level)
                self.assertEqual((r["ok"], r["errors"], r["warnings"]),
                                 (single["ok"], single["errors"], single["warnings"]), (level, code))
            self.assertEqual([r["ok"] for r in many], [True, True, True, False, True, True], level)
        # Should the loader itself hit a script error on a script (here: a loader that calls the script's own
        # function through Object.call), that script alone fails, at once, and the rest are still checked; the
        # whole batch is never refused for it.
        line = next(ln for ln in S._BATCH_HEAD.split("\n") if "var ok: bool" in ln)
        calling = S._BATCH_HEAD.replace(line, '\tvar ok: bool = scr != null and scr.call(&"can_instantiate")')
        self.assertNotEqual(calling, S._BATCH_HEAD)
        with mock.patch.object(S, "_BATCH_HEAD", calling):
            t0 = time.monotonic()
            got = S.check_many_strict([fine, own, fine, UNTYPED], self.godot, timeout=20)
            self.assertLess(time.monotonic() - t0, 10, "the loader's error stops Godot at once")
        self.assertEqual([r["ok"] for r in got], [True, False, True, False])
        self.assertEqual(got[1]["errors"][-1]["kind"], "load")
        self.assertIn("Periscope's loader", got[1]["errors"][-1]["message"])
        self.assertIn("can_instantiate", got[1]["errors"][-1]["message"])
        self.assertFalse(got[1]["timed_out"])
        self.assertEqual(got[3]["errors"], S.check_strict(UNTYPED, self.godot)["errors"])
        # (Through its variable typed Script, Godot 4.8 calls the engine's can_instantiate(), not the script's; the
        # loader doesn't count on that.)
        self.assertNotIn("can_instantiate", S.batch_script([0, 1]))

    def test_a_hang_in_a_long_strict_batch_costs_its_own_time(self):
        hang = ("extends Node\n\n\nstatic var x: int = _forever()\n\n\nstatic func _forever() -> int:\n"
                "\twhile true:\n\t\tpass\n\treturn 0\n")
        fine = 'extends Node\n\n\nfunc _ready() -> void:\n\tprint("fine")\n'
        codes = [fine] * 20 + [hang] + [fine] * 3
        t0 = time.monotonic()
        res = S.check_many_strict(codes, self.godot, timeout=3, allow_risky=True)
        took = time.monotonic() - t0
        self.assertLess(took, 18, f"stopped about 3 s after the hang began, not at 3 + 24 x 1 s ({took:.1f} s)")
        self.assertTrue(res[20]["timed_out"])
        self.assertEqual([r["ok"] for r in res], [True] * 20 + [False] + [True] * 3)

    def test_batch_loader_is_clean_under_every_warning(self):
        every = {n: 2 for n in S.GODOT_DEFAULTS}
        res = S.check_many_strict(["extends Node\n", TYPED], self.godot, settings=every)
        self.assertEqual(res[0]["errors"], [], "the loader's own code raised nothing")
        self.assertTrue(any(w["code"] == "RETURN_VALUE_DISCARDED" for w in res[1]["warnings"]))

    def test_suite_references_under_strict(self):
        """The live suite's good scripts load cleanly under 'typed' and 'all' (mouselook_clamp casts the event to
        InputEventMouseMotion before reading .relative; move3d_camera_relative no longer shadows `basis`)."""
        ids = ["move2d_topdown", "platformer2d", "move3d_camera_relative", "face_movement_3d", "mouselook_clamp"]
        codes = [(SUITE / t / "good.gd").read_text() for t in ids]
        for level in ("typed", "all"):
            for t, r in zip(ids, S.check_many_strict(codes, self.godot, level=level)):
                self.assertTrue(r["ok"], (level, t, r["errors"]))

    def test_abstract_class_same_in_batch_and_single(self):
        abstract = "@abstract\nclass_name PeriscopeShape\nextends RefCounted\n\n@abstract func area() -> float\n"
        single = S.check_strict(abstract, self.godot)
        self.assertTrue(single["ok"], single["errors"])
        batch = S.check_many_strict([abstract, TYPED], self.godot)
        self.assertEqual((batch[0]["ok"], batch[0]["errors"]), (True, []),
                         "an abstract class can't be instantiated, which the batch loader must not call a failure")
        self.assertTrue(g.check_many([abstract], godot=self.godot)[0]["ok"], "godot.check_many agrees")
        bad = S.check_many_strict([abstract + "\nvar untyped = 1\n"], self.godot)[0]
        self.assertEqual(codes_of(bad, "error"), [(7, "UNTYPED_DECLARATION")], "its real problems still count")

    def test_fragment_wrapper_never_fails_the_check(self):
        r = S.check_strict("velocity.y = -400.0\nreturn\n", self.godot, extends_hint="CharacterBody2D", fragment=True,
                           level="all")
        self.assertTrue(r["ok"], r["errors"])
        added = [(w["line"], w["code"], w["level"]) for w in r["warnings"] if w.get("in_added_code")]
        self.assertEqual(added, [(None, "UNREACHABLE_CODE", "warning")], "Periscope's trailing pass: listed only")
        own = S.check_strict("velocity.y = 400 / 3\nreturn\n", self.godot, extends_hint="CharacterBody2D",
                             fragment=True, level="all")
        self.assertEqual(codes_of(own, "error"), [(1, "INTEGER_DIVISION")], "the snippet's own warnings still fail")

    def test_2d_hints_applied_pass_and_run(self):
        """The hint for an untyped Area2D handler, applied, passes 'typed' AND the handler still runs: a Node3D type
        (the old hint) also passed 'typed' but Godot then refused every call ('Cannot convert argument 1')."""
        code = ("extends Area2D\n\nfunc _ready() -> void:\n\tbody_entered.connect(_on_body_entered)\n\n"
                "func _on_body_entered(body) -> void:\n\tprint(\"ENTERED \", body.name)\n")
        r = S.check_strict(code, self.godot)
        self.assertIn("body: Node2D", r["errors"][0]["hint"])
        fixed = code.replace("(body)", "(body: Node2D)")
        self.assertTrue(S.check_strict(fixed, self.godot)["ok"])
        harness = ("extends SceneTree\n\nfunc _initialize() -> void:\n\tvar area := Area2D.new()\n"
                   "\tarea.set_script(load(\"res://a.gd\"))\n\troot.add_child(area)\n"
                   "\tvar cs := CollisionShape2D.new()\n\tvar sh := CircleShape2D.new()\n\tsh.radius = 50.0\n"
                   "\tcs.shape = sh\n\tarea.add_child(cs)\n\tvar body := StaticBody2D.new()\n"
                   "\tvar cs2 := CollisionShape2D.new()\n\tvar sh2 := CircleShape2D.new()\n\tsh2.radius = 10.0\n"
                   "\tcs2.shape = sh2\n\tbody.add_child(cs2)\n\troot.add_child(body)\n\tfor i in 10:\n"
                   "\t\tawait physics_frame\n\tquit(0)\n")
        with g._Project() as proj:
            proj.write("a.gd", fixed)
            proj.write("h.gd", harness)
            run = g._run([self.godot, "--headless", "--path", str(proj.dir), "--script", "res://h.gd"], proj, 30)
        self.assertIn("ENTERED", run["output"], run["output"][-1500:])
        self.assertNotIn("Cannot convert argument", run["output"])
        rigid = "extends RigidBody2D\n\nfunc _integrate_forces(state) -> void:\n\tstate.linear_velocity.x = 0.0\n"
        hint = S.check_strict(rigid, self.godot)["errors"][0]["hint"]
        self.assertIn("state: PhysicsDirectBodyState2D", hint)
        applied = S.check_strict(rigid.replace("(state)", "(state: PhysicsDirectBodyState2D)"), self.godot)
        self.assertTrue(applied["ok"], applied["errors"])

    def test_access_and_argument_hints_applied_pass(self):
        sprite = ("extends CharacterBody2D\n\n@onready var sprite := $Sprite2D\n\n\n"
                  "func _physics_process(_delta: float) -> void:\n\tsprite.flip_h = velocity.x < 0.0\n\tmove_and_slide()\n")
        r = S.check_strict(sprite, self.godot)
        self.assertEqual(codes_of(r, "error"), [(7, "UNSAFE_PROPERTY_ACCESS")])
        self.assertIn("@onready var sprite: Sprite2D = $Sprite2D", r["errors"][0]["hint"])
        fixed = sprite.replace("@onready var sprite := $Sprite2D", "@onready var sprite: Sprite2D = $Sprite2D")
        self.assertTrue(S.check_strict(fixed, self.godot)["ok"])
        dict_arg = 'extends Node3D\nvar d: Dictionary = {"a": 1.0}\nfunc _ready() -> void:\n\trotate_y(d["a"])\n'
        r = S.check_strict(dict_arg, self.godot)
        self.assertIn("var value: float = ...", r["errors"][0]["hint"])
        fixed = dict_arg.replace('\trotate_y(d["a"])', '\tvar value: float = d["a"]\n\trotate_y(value)')
        self.assertTrue(S.check_strict(fixed, self.godot)["ok"])
        key = ("extends Node\n\nfunc _input(event: InputEvent) -> void:\n\tif event.keycode == KEY_A:\n"
               "\t\tprint(\"A\")\n")
        r = S.check_strict(key, self.godot)
        self.assertIn("var key := event as InputEventKey", r["errors"][0]["hint"])
        fixed = ("extends Node\n\nfunc _input(event: InputEvent) -> void:\n\tvar key := event as InputEventKey\n"
                 "\tif key and key.keycode == KEY_A:\n\t\tprint(\"A\")\n")
        self.assertTrue(S.check_strict(fixed, self.godot)["ok"])

    def test_off_level_agrees_with_check_script_on_every_reference(self):
        """Level "off" never rejects a script godot.check_many accepts (and the other way round), over every
        good/alt_good reference in the live and staged suites. "typed" is stricter: see the module docstring."""
        files = []
        for root in (SUITE, SUITE_NEXT):
            if root.is_dir():
                files += sorted(root.glob("*/good.gd")) + sorted(root.glob("*/alt_good*.gd"))
        codes = [f.read_text(encoding="utf-8") for f in files]
        plain = g.check_many(codes, godot=self.godot)
        off = S.check_many_strict(codes, self.godot, level="off")
        for f, p, o in zip(files, plain, off):
            with self.subTest(file=f"{f.parent.name}/{f.name}"):
                self.assertEqual(p["ok"], o["ok"], (p["errors"][:2], o["errors"][:2]))

# ====================================================================================================== lint rules


def rules_of(code: str, base: str | None = None, severity: str | None = None) -> list[tuple]:
    return [(f["line"], f["rule"]) for f in L.lint(code, base) if severity is None or f["severity"] == severity]


def fires(test: unittest.TestCase, code: str, rule: str, line: int | None = None, severity: str | None = None,
          base: str | None = None):
    found = [f for f in L.lint(code, base) if f["rule"] == rule]
    test.assertTrue(found, f"{rule} should fire on:\n{code}\nfound: {L.lint(code, base)}")
    if line is not None:
        test.assertIn(line, [f["line"] for f in found], found)
    if severity is not None:
        test.assertIn(severity, [f["severity"] for f in found], found)
    for f in found:
        test.assertTrue(f["message"] and f["hint"], f)
    return found


def quiet(test: unittest.TestCase, code: str, rule: str, base: str | None = None):
    found = [f for f in L.lint(code, base) if f["rule"] == rule]
    test.assertFalse(found, f"{rule} should not fire on:\n{code}\nfound: {found}")


def proc(body: str, head: str = "extends Node2D\n\n", fn: str = "_process") -> str:
    return head + f"func {fn}(delta: float) -> void:\n" + "".join("\t" + ln + "\n" for ln in body.split("\n"))


class LintRuleTest(unittest.TestCase):
    def test_finding_shape_and_rule_table(self):
        fs = L.lint(proc("$Sprite2D.rotation += 1.0 * delta"))
        self.assertEqual(set(fs[0]), {"line", "rule", "severity", "message", "hint"})
        for name, spec in L.RULES.items():
            with self.subTest(rule=name):
                self.assertIn(spec["severity"], L.SEVERITIES)
                self.assertGreater(len(spec["why"]), 80, "every rule says why it matters")
                self.assertTrue(spec["fix"] and spec["title"])
        self.assertEqual(L.lint(""), [])
        with self.assertRaises(ValueError):
            L.lint("extends Node\n", rules=["no_such_rule"])

    def test_node_lookup_in_process(self):
        f = fires(self, proc("$Sprite2D.rotation += 1.0 * delta"), "node_lookup_in_process", 4, "warning")
        self.assertIn("@onready var sprite: Sprite2D = $Sprite2D", f[0]["hint"])
        fires(self, proc('get_node("Body/Gun").visible = true', fn="_physics_process"), "node_lookup_in_process", 4)
        f = fires(self, proc('$"Ui/Health Bar".value = 3'), "node_lookup_in_process", 4)
        self.assertIn('= $"Ui/Health Bar"', f[0]["hint"], "paths with spaces keep their quotes in the fix")
        quiet(self, "extends Node2D\n@onready var sprite: Sprite2D = $Sprite2D\nfunc _ready() -> void:\n"
                    "\t$Label.text = \"hi\"\n\tsprite.flip_h = true\n", "node_lookup_in_process")
        quiet(self, proc('print("$Sprite2D get_node(x)")  # $Sprite2D in a comment\n%Label.text = "ok"'),
              "node_lookup_in_process")

    def test_godot3_connect_and_string_connect(self):
        f = fires(self, 'extends Node\nfunc _ready():\n\t$Button.connect("pressed", self, "_on_pressed")\n',
                  "godot3_connect", 3, "error")
        self.assertIn("$Button.pressed.connect(_on_pressed)", f[0]["hint"])
        f = fires(self, 'extends Node\nfunc _ready():\n\tget_node("Timer").connect("timeout", self, "_tick", [1])\n',
                  "godot3_connect", 3)
        self.assertIn('get_node("Timer").timeout.connect(_tick)', f[0]["hint"])
        fires(self, 'extends Node\nfunc _exit_tree():\n\tdisconnect("hit", player, "_on_hit")\n', "godot3_connect")
        f = fires(self, 'extends Node\nfunc _ready():\n\tbutton.connect("pressed", Callable(self, "_on_pressed"))\n',
                  "string_connect", 3, "info")
        self.assertIn("button.pressed.connect(_on_pressed)", f[0]["hint"])
        fires(self, 'extends Node\nfunc _ready():\n\ttimer.timeout.connect(Callable(self, "_on_t"))\n', "string_connect", 3)
        clean = 'extends Node\nfunc _ready() -> void:\n\tbutton.pressed.connect(_on_pressed)\n\thit.connect(func(): pass)\n'
        quiet(self, clean, "godot3_connect")
        quiet(self, clean, "string_connect")
        quiet(self, 'extends Node\n# connect("pressed", self, "_on_pressed") was Godot 3\n', "godot3_connect")
        self.assertEqual(rules_of('extends Node\nfunc _ready():\n\tconnect("x", _on_x)\n', severity="error"), [],
                         "the two-argument string form works in Godot 4: info, not error")

    def test_absolute_node_path(self):
        fires(self, 'extends Node\nfunc _ready() -> void:\n\tvar p := get_node("/root/Main/Player")\n',
              "absolute_node_path", 3, "warning")
        fires(self, 'extends Node\nfunc _ready() -> void:\n\t$"/root/Main/HUD".show()\n', "absolute_node_path", 3)
        f = fires(self, 'extends Node\nfunc _ready() -> void:\n\tget_node("/root/GameState").score += 1\n',
                  "absolute_node_path", 3, "info")
        self.assertIn("GameState.score", f[0]["hint"])
        quiet(self, 'extends Node\n# get_node("/root/Main/Player")\nfunc _ready() -> void:\n\t$Player.show()\n',
              "absolute_node_path")
        quiet(self, 'extends SceneTree\nfunc _initialize() -> void:\n\tprint(root.get_node("/root/A/B"))\n',
              "absolute_node_path")

    def test_get_parent_call(self):
        fires(self, "extends Node\nfunc hit() -> void:\n\tget_parent().take_damage(1)\n", "get_parent_call", 3, "info")
        fires(self, 'extends Node\nfunc hit() -> void:\n\tget_node("../Player").hide()\n', "get_parent_call", 3)
        quiet(self, "extends Node\nsignal died\nfunc hit() -> void:\n\tdied.emit()\n", "get_parent_call")
        quiet(self, "extends SceneTree\nfunc _initialize() -> void:\n\tprint(root.get_parent().name)\n",
              "get_parent_call")

    def test_await_in_process(self):
        fires(self, proc("await get_tree().create_timer(1.0).timeout\nshoot()"), "await_in_process", 4, "warning")
        quiet(self, "extends Node\nfunc _ready() -> void:\n\tawait get_tree().create_timer(1.0).timeout\n",
              "await_in_process")
        quiet(self, proc('print("await")'), "await_in_process")

    def test_raw_key_polling(self):
        fires(self, proc("if Input.is_key_pressed(KEY_W):\n\tposition.y -= 100.0 * delta"), "raw_key_polling", 4,
              "warning")
        fires(self, "extends Node\nfunc _input(event: InputEvent) -> void:\n"
                    "\tif event is InputEventKey and event.keycode == KEY_SPACE:\n\t\tjump()\n",
              "raw_key_polling", 3, "warning")
        fires(self, "extends Node\nfunc _input(event: InputEvent) -> void:\n"
                    "\tif event is InputEventKey and event.keycode == KEY_F11:\n\t\tpass\n", "raw_key_polling", 3, "info")
        quiet(self, "extends Node\nfunc _bind(action: StringName, key: Key) -> void:\n\tvar ev := InputEventKey.new()\n"
                    "\tev.physical_keycode = key\n\tInputMap.action_add_event(action, ev)\nfunc _ready() -> void:\n"
                    "\t_bind(\"move_forward\", KEY_W)\n", "raw_key_polling")
        quiet(self, proc('if Input.is_action_pressed("move_forward"):\n\tpass'), "raw_key_polling")

    def test_movement_without_delta(self):
        fires(self, proc("position += velocity"), "movement_without_delta", 4, "warning")
        fires(self, proc("position.x += speed"), "movement_without_delta", 4)
        fires(self, proc("velocity.y += GRAVITY\nmove_and_slide()", head="extends CharacterBody2D\n\n",
                         fn="_physics_process"), "movement_without_delta", 4)
        fires(self, proc("rotation.y += 0.05", head="extends Node3D\n\n"), "movement_without_delta", 4)
        fires(self, proc("rotate_y(0.02)", head="extends Node3D\n\n"), "movement_without_delta", 4)
        fires(self, proc("translate(direction * SPEED)", head="extends Node3D\n\n"), "movement_without_delta", 4)
        f = fires(self, proc("velocity += accel * delta\nposition += velocity"), "movement_without_delta", 5)
        self.assertIn("* delta", f[0]["hint"], "velocity changed by accel*delta is still a per-second value")
        for ok in ["position += velocity * delta", "var step := SPEED * delta\nposition.x += step",
                   "rotation.y += TURN_SPEED * delta", "position += Vector2(16, 0)",
                   'if Input.is_action_just_pressed("dash"):\n\tvelocity.x += DASH_SPEED',
                   "velocity.y += GRAVITY * delta", "rotate_y(spin)"]:
            quiet(self, proc(ok), "movement_without_delta")
        quiet(self, "extends Node2D\nfunc _process(_delta: float) -> void:\n\tposition += velocity * _delta\n",
              "movement_without_delta")
        quiet(self, "extends Node3D\nfunc _unhandled_input(event: InputEvent) -> void:\n"
                    "\trotation.y -= 0.01\n", "movement_without_delta")

    def test_lerp_without_delta(self):
        f = fires(self, proc("position = position.lerp(target.position, 0.1)"), "lerp_without_delta", 4, "warning")
        self.assertIn("1.0 - exp(-k * delta)", f[0]["hint"])
        self.assertIn("k ≈ 6.3", f[0]["hint"], "the matching k for a weight of 0.1 at 60 fps")
        fires(self, proc("rotation.y = lerp_angle(rotation.y, target_yaw, 0.2)", head="extends Node3D\n\n",
                         fn="_physics_process"), "lerp_without_delta", 4)
        fires(self, "extends Camera2D\nconst SMOOTHING := 0.15\nfunc _process(delta: float) -> void:\n"
                    "\tzoom = zoom.lerp(target_zoom, SMOOTHING)\n", "lerp_without_delta", 4)
        fires(self, "extends Camera3D\n@export var follow := 0.1\nfunc _process(delta: float) -> void:\n"
                    "\tglobal_position = global_position.lerp(\n\t\ttarget.global_position,\n\t\tfollow)\n",
              "lerp_without_delta", 4)
        fires(self, "extends Camera2D\n@export_range(0.0, 1.0)\nvar follow := 0.1\nfunc _process(delta: float) -> void:\n"
                    "\toffset = offset.lerp(Vector2.ZERO, follow)\n", "lerp_without_delta", 5)   # annotation on its own line
        for ok in ["position = position.lerp(target, 1.0 - exp(-8.0 * delta))",
                   "rotation.y = lerp_angle(rotation.y, yaw, TURN * delta)",
                   "var mid := lerp(a, b, 0.5)", "x = lerp(a, b, 0.5)",
                   "var w := 1.0 - exp(-SMOOTH * delta)\nposition = position.lerp(target, w)",
                   "position = position.lerp(target, weight)"]:
            quiet(self, proc(ok), "lerp_without_delta")
        quiet(self, "extends Node2D\nfunc _ready() -> void:\n\tposition = position.lerp(target, 0.1)\n",
              "lerp_without_delta")

    def test_velocity_move_and_slide_rules(self):
        fires(self, proc("velocity = Vector2.RIGHT * 100.0", head="extends CharacterBody2D\n\n", fn="_physics_process"),
              "velocity_without_move", 4, "warning")
        quiet(self, proc("velocity = Vector2.RIGHT * 100.0\nmove_and_slide()", head="extends CharacterBody2D\n\n",
                         fn="_physics_process"), "velocity_without_move")
        quiet(self, proc("velocity = Vector2.RIGHT\nmove_and_collide(velocity * delta)", head="extends CharacterBody2D\n\n",
                         fn="_physics_process"), "velocity_without_move")
        quiet(self, proc("velocity = Vector2.RIGHT", head="extends Node2D\nvar velocity := Vector2.ZERO\n"),
              "velocity_without_move")
        f = fires(self, proc("velocity = move_and_slide(velocity, Vector3.UP)", head="extends CharacterBody3D\n\n",
                             fn="_physics_process"), "move_and_slide_args", 4, "error")
        self.assertIn("no arguments", f[0]["message"])
        fires(self, proc("move_and_slide_with_snap(velocity, snap, Vector3.UP)"), "move_and_slide_args", 4)
        quiet(self, proc("move_and_slide()", fn="_physics_process"), "move_and_slide_args")
        fires(self, proc("velocity.x = 10.0\nmove_and_slide()", head="extends CharacterBody2D\n\n"),
              "body_physics_in_process", 5, "warning")
        quiet(self, proc("velocity.x = 10.0\nmove_and_slide()", head="extends CharacterBody2D\n\n",
                         fn="_physics_process"), "body_physics_in_process")

    def test_forward_plus_z(self):
        fires(self, "extends Node3D\nfunc f() -> void:\n\tvar forward := transform.basis.z\n", "forward_plus_z", 3, "info")
        fires(self, proc("velocity = transform.basis.z * SPEED", head="extends CharacterBody3D\n\n"), "forward_plus_z", 4)
        f = fires(self, proc("model.rotation.y = atan2(dir.x, dir.z)", head="extends Node3D\n\n"), "forward_plus_z", 4)
        self.assertIn("MODEL_FRONT", f[0]["message"], "+Z is right for a model whose front faces +Z: says so")
        fires(self, "extends Node3D\nvar forward_dir := Vector3(0, 0, 1)\n", "forward_plus_z", 2)
        for ok in ["var forward := -transform.basis.z", "velocity = -global_transform.basis.z * SPEED",
                   "rotation.y = atan2(-dir.x, -dir.z)", "var back := transform.basis.z",
                   "var direction := (transform.basis * Vector3(input.x, 0, input.y)).normalized()",
                   "var forward := transform.basis.z * -1.0", "position -= transform.basis.z * SPEED * delta",
                   "var forward := -(global_transform.basis.z)"]:
            quiet(self, proc(ok, head="extends Node3D\n\n"), "forward_plus_z")
        self.assertTrue(all(f["severity"] == "info" for f in L.lint(proc("var forward := basis.z", head="extends Node3D\n\n"))
                            if f["rule"] == "forward_plus_z"))

    def test_up_is_plus_y_2d(self):
        f = fires(self, (SUITE / "move2d_topdown" / "bad.gd").read_text(), "up_is_plus_y_2d", 8, "error")
        self.assertIn('Input.get_axis("move_up", "move_down")', f[0]["hint"])
        fires(self, proc('velocity.y = Input.get_axis("ui_down", "ui_up") * SPEED', head="extends CharacterBody2D\n\n"),
              "up_is_plus_y_2d", 4)
        fires(self, proc('var d := Input.get_vector("left", "right", "down", "up")', head="extends CharacterBody2D\n\n"),
              "up_is_plus_y_2d", 4)
        fires(self, "extends CharacterBody2D\nconst JUMP_SPEED := 400.0\nfunc _physics_process(delta: float) -> void:\n"
                    "\tif Input.is_action_just_pressed(\"jump\") and is_on_floor(): velocity.y = JUMP_SPEED\n"
                    "\tmove_and_slide()\n", "up_is_plus_y_2d", 4)
        fires(self, "extends CharacterBody2D\nconst JUMP_VELOCITY = 450.0\nfunc _physics_process(delta: float) -> void:\n"
                    "\tif Input.is_action_just_pressed(\"ui_accept\") and is_on_floor():\n\t\tvelocity.y = JUMP_VELOCITY\n",
              "up_is_plus_y_2d", 5)       # Godot's template jumps on ui_accept: a just-pressed action on the floor
        fires(self, proc('if Input.is_action_pressed("move_up"):\n\tdirection = Vector2.DOWN'), "up_is_plus_y_2d", 5)
        fires(self, proc('if Input.is_action_pressed("move_up"):\n\tdirection.y += 1'), "up_is_plus_y_2d", 5)
        for ok in ['velocity.y = -JUMP_SPEED', 'var d := Input.get_vector("move_left", "move_right", "move_up", "move_down")',
                   'velocity.y = -Input.get_axis("move_down", "move_up") * SPEED',
                   'if Input.is_action_pressed("move_down"):\n\tdirection.y += 1',
                   'if Input.is_action_just_pressed("jump"):\n\tvelocity.y = jump_strength',
                   'if Input.is_action_just_pressed("pickup"):\n\tvelocity.y = 100.0',
                   'if Input.is_action_pressed("move_up"):\n\tdirection = Vector2.UP']:
            quiet(self, "extends CharacterBody2D\nconst JUMP_SPEED := 400.0\n" + proc(ok, head=""), "up_is_plus_y_2d")
        quiet(self, "extends CharacterBody2D\nconst JUMP_VELOCITY := -400.0\n" +
              proc('if Input.is_action_just_pressed("ui_accept") and is_on_floor():\n\tvelocity.y = JUMP_VELOCITY', head=""),
              "up_is_plus_y_2d")
        quiet(self, "extends CharacterBody2D\nconst DROP := 300.0\n" +
              proc('if Input.is_action_just_pressed("attack") and not is_on_floor():\n\tvelocity.y = DROP', head=""),
              "up_is_plus_y_2d")
        quiet(self, "extends CharacterBody2D\nconst JUMP_VELOCITY := -400.0\n" +
              proc('if Input.is_action_just_pressed("jump"):\n\tvelocity.y = JUMP_VELOCITY', head=""), "up_is_plus_y_2d")
        quiet(self, proc('var v := Vector3(0.0, Input.get_axis("move_down", "move_up"), 0.0)', head="extends Node3D\n\n"),
              "up_is_plus_y_2d")
        quiet(self, proc('velocity.y = Input.get_axis("descend", "ascend")', head="extends CharacterBody3D\n\n"),
              "up_is_plus_y_2d")

    def test_gravity_sign(self):
        f = fires(self, (SUITE / "platformer2d" / "bad.gd").read_text(), "gravity_sign", 12, "error")
        self.assertIn("+Y is down", f[0]["message"])
        fires(self, 'extends CharacterBody2D\nvar gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")\n'
                    + proc("velocity.y -= gravity * delta", head=""), "gravity_sign", 4, "error")
        fires(self, proc("velocity -= get_gravity() * delta", head="extends CharacterBody3D\n\n"), "gravity_sign", 4, "error")
        fires(self, "extends CharacterBody3D\nconst GRAVITY := 9.8\n" + proc("velocity.y += GRAVITY * delta", head=""),
              "gravity_sign", 4, "error")
        fires(self, proc("velocity.y -= gravity * delta", head="extends CharacterBody2D\n\n"), "gravity_sign", 4, "warning")
        for code in ["extends CharacterBody2D\n" + proc("velocity.y += gravity * delta", head=""),
                     "extends CharacterBody3D\nvar gravity: float = ProjectSettings.get_setting(\"physics/3d/default_gravity\")\n"
                     + proc("velocity.y -= gravity * delta", head=""),
                     "extends CharacterBody3D\nvar gravity := -9.8\n" + proc("velocity.y += gravity * delta", head=""),
                     proc("velocity += get_gravity() * delta", head="extends CharacterBody2D\n\n"),
                     proc("velocity.y -= get_gravity().length() * delta", head="extends CharacterBody3D\n\n"),
                     "extends CharacterBody2D\nconst GRAVITY := -980.0\n" + proc("velocity.y -= GRAVITY * delta", head="")]:
            quiet(self, code, "gravity_sign")

    def test_free_and_physics_callback_state(self):
        fires(self, "extends Area2D\nfunc _on_body_entered(body: Node2D) -> void:\n\tfree()\n", "free_in_tree", 3, "error")
        fires(self, "extends Node2D\nfunc die() -> void:\n\tfree()\n", "free_in_tree", 3, "warning")
        fires(self, "extends Area2D\nfunc _on_hitbox_body_entered(body: Node2D) -> void:\n\tbody.free()\n",
              "free_in_tree", 3, "warning")
        quiet(self, "extends Node2D\nfunc die() -> void:\n\tqueue_free()\nfunc _ready() -> void:\n"
                    "\tvar tmp := Node.new()\n\ttmp.free()\n", "free_in_tree")
        quiet(self, "extends SceneTree\nfunc _initialize() -> void:\n\tfree()\n", "free_in_tree")
        f = fires(self, "extends Area2D\nfunc _on_body_entered(body: Node2D) -> void:\n\t$CollisionShape2D.disabled = true\n",
                  "physics_callback_state", 3, "warning")
        self.assertIn('$CollisionShape2D.set_deferred("disabled", true)', f[0]["hint"])
        fires(self, "extends Area2D\nfunc _on_area_entered(area: Area2D) -> void:\n\tmonitoring = false\n",
              "physics_callback_state", 3)
        fires(self, "extends Node2D\nfunc _on_pit_body_entered(body: Node2D) -> void:\n\tremove_child(body)\n",
              "physics_callback_state", 3)
        quiet(self, "extends Area2D\nfunc _on_body_entered(body: Node2D) -> void:\n"
                    "\t$CollisionShape2D.set_deferred(\"disabled\", true)\n\tbutton.disabled = true\n", "physics_callback_state")
        quiet(self, "extends Area2D\nfunc _ready() -> void:\n\t$CollisionShape2D.disabled = true\n", "physics_callback_state")

    def test_change_scene_and_godot3_syntax(self):
        f = fires(self, 'extends Node\nfunc go():\n\tget_tree().change_scene("res://a.tscn")\n', "change_scene_godot3", 3,
                  "error")
        self.assertIn("change_scene_to_file", f[0]["hint"])
        fires(self, "extends Node\nfunc go():\n\tget_tree().change_scene_to(packed)\n", "change_scene_godot3", 3)
        quiet(self, 'extends Node\nfunc go() -> void:\n\tget_tree().change_scene_to_file("res://a.tscn")\n'
                    "\tget_tree().change_scene_to_packed(scene)\n", "change_scene_godot3")
        g3 = ("extends KinematicBody2D\nonready var sprite = $Sprite\nexport var speed = 5\nfunc _ready():\n"
              "\tyield(get_tree(), \"idle_frame\")\n\tvar a = deg2rad(90)\n\tvar t = OS.get_ticks_msec()\n"
              "func _input(event):\n\tif event.scancode == KEY_W:\n\t\tpass\n")
        lines = {ln for ln, r in rules_of(g3, severity="error") if r == "godot3_syntax"}
        self.assertTrue({1, 2, 3, 5, 6, 7, 9} <= lines, lines)
        quiet(self, "extends Node\n@onready var label: Label = $Label\n@export var speed := 5.0\n"
                    "func update() -> void:\n\tpass\nfunc _process(delta: float) -> void:\n\tupdate()\n", "godot3_syntax")
        quiet(self, "extends Node\nclass Camera:\n\tvar zoom := 1.0\nvar cam := Camera.new()\n", "godot3_syntax")

    def test_untyped_function(self):
        f = fires(self, "extends Node\nfunc helper(a, b):\n\treturn a + b\n", "untyped_function", 2, "info")
        self.assertIn("func helper(a: Type, b: Type) -> Type:", f[0]["hint"])
        f = fires(self, "extends CharacterBody3D\nfunc _physics_process(delta):\n\tmove_and_slide()\n", "untyped_function", 2)
        self.assertIn("func _physics_process(delta: float) -> void:", f[0]["hint"])
        quiet(self, "extends Node\nfunc f(a: int, b := 2.0) -> void:\n\tpass\nstatic func g() -> int: return 1\n",
              "untyped_function")

    def test_masking_lines_and_ordering(self):
        code = ('extends Node2D\n\nconst TIP := """\nconnect("pressed", self, "_on")\n$Sprite2D in a doc string\n"""\n'
                'func _process(delta: float) -> void:\n\tprint("position += velocity, change_scene(x)")  # free()\n'
                '\tposition += velocity\n')
        self.assertEqual(rules_of(code), [(9, "movement_without_delta")])
        both = L.lint(proc("$A.position += velocity\nawait get_tree().process_frame"))
        self.assertEqual([f["line"] for f in both], sorted(f["line"] for f in both))
        self.assertEqual(L.counts(both)["warning"], len(both))
        self.assertFalse(L.has_errors(both))
        text = L.format_findings(both, limit=1)
        self.assertIn("more finding(s)", text, "a limit is said out loud, never silent")
        # tabs or spaces, Windows line endings: same lines
        crlf = proc("position += velocity").replace("\n", "\r\n").replace("\t", "    ")
        self.assertEqual(rules_of(crlf), [(4, "movement_without_delta")])

    # A 2D head with the constants the game-feel cases use (kept positive/negative as a real game would).
    FEEL = ("extends CharacterBody2D\nconst JUMP_VELOCITY := -400.0\nconst FALL_GRAVITY := 2400.0\n"
            "const GLIDE_GRAVITY := 200.0\nconst CLIMB_SPEED := 150.0\nconst THRUST := 900.0\n"
            "@onready var sprite: Sprite2D = $Sprite2D\n@onready var hitbox: Area2D = $Hitbox\nvar visual_scale := Vector2.ONE\n")

    def test_up_is_plus_y_2d_leaves_game_feel_alone(self):
        """Correct code around a jump that isn't a jump going the wrong way: squash and stretch, a variable-height
        jump cut (`not ...pressed`), a glide, an attack hitbox offset, a camera nudge, a ladder whose speed carries the
        sign, a one-way-platform drop. (The first answers pass the live platformer2d task: LintAgainstGodotTest.)"""
        for body in [
            'if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvelocity.y = JUMP_VELOCITY\n'
            '\tsprite.scale = Vector2(0.8, 1.2)',
            'if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvelocity.y = JUMP_VELOCITY\n'
            '\tsprite.scale.y = 1.25\n\tsprite.scale.x = 0.8',
            'if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvisual_scale = Vector2(0.8, 1.2)',
            'if not Input.is_action_pressed("jump") and velocity.y < 0.0:\n\tvelocity.y += FALL_GRAVITY * delta',
            'if not is_on_floor():\n\tif not Input.is_action_pressed("jump") and velocity.y < 0.0:\n'
            '\t\tvelocity.y += FALL_GRAVITY * delta\n\telse:\n\t\tvelocity += get_gravity() * delta',
            'if !Input.is_action_pressed("jump") and velocity.y < 0.0:\n\tvelocity.y += FALL_GRAVITY * delta',
            'if Input.is_action_pressed("jump") == false and velocity.y < 0.0:\n\tvelocity.y += FALL_GRAVITY * delta',
            'if not (Input.is_action_pressed("jump") or is_on_floor()):\n\tvelocity.y += FALL_GRAVITY * delta',
            'if Input.is_action_pressed("jump") and velocity.y > 0.0:\n\tvelocity.y += GLIDE_GRAVITY * delta',
            'if Input.is_action_just_pressed("attack") and is_on_floor():\n\thitbox.position = Vector2(16, 4)',
            'if Input.is_action_just_pressed("jump"):\n\t$Camera2D.offset.y = 8.0',
            'velocity.y = Input.get_axis("move_down", "move_up") * -CLIMB_SPEED',
            'velocity.y = -(Input.get_axis("move_down", "move_up") * CLIMB_SPEED)',
            'velocity.y = CLIMB_SPEED * -Input.get_axis("move_down", "move_up")',
            'velocity = Vector2(0.0, Input.get_axis("move_down", "move_up") * -CLIMB_SPEED)',
            'velocity.y = absf(Input.get_axis("move_down", "move_up")) * CLIMB_SPEED',
            'if Input.is_action_pressed("move_down") and Input.is_action_just_pressed("jump") and is_on_floor():\n'
            '\tposition.y += 2.0',
        ]:
            with self.subTest(body=body.split("\n")[-1].strip()[:50]):
                quiet(self, self.FEEL + proc(body, head="", fn="_physics_process"), "up_is_plus_y_2d")

    def test_up_is_plus_y_2d_still_catches_real_sign_mistakes(self):
        n = self.FEEL.count("\n") + 2        # the first body line
        for body, line in [
            ('if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvelocity.y = 400.0', n + 1),
            ('velocity.y = Input.get_axis("move_down", "move_up") * CLIMB_SPEED', n),
            ('velocity.y = move_toward(velocity.y, Input.get_axis("move_down", "move_up") * CLIMB_SPEED, 900.0 * delta)', n),
            ('velocity.y = -CLIMB_SPEED * -Input.get_axis("move_down", "move_up")', n),
            ('if Input.is_action_pressed("jump"):\n\tvelocity.y += THRUST * delta', n + 1),      # a jetpack pushing down
            ('if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvelocity = Vector2(velocity.x, 400.0)', n + 1),
            ('if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvelocity += Vector2.DOWN * 400.0', n + 1),
            ('if Input.is_action_pressed("move_down"):\n\tvelocity.y -= FALL_GRAVITY * delta', n + 1),  # fast-fall pulling up
            ('if Input.is_action_pressed("move_up"):\n\tposition.y += CLIMB_SPEED * delta', n + 1),
        ]:
            with self.subTest(body=body.split("\n")[-1].strip()[:50]):
                fires(self, self.FEEL + proc(body, head="", fn="_physics_process"), "up_is_plus_y_2d", line, "error")

    def test_change_scene_only_on_the_scene_tree(self):
        own = ("extends CanvasLayer\n\n@onready var anim: AnimationPlayer = $AnimationPlayer\n\n\n"
               "func change_scene(target: String) -> void:\n\tanim.play(\"dissolve\")\n\tawait anim.animation_finished\n"
               "\tget_tree().change_scene_to_file(target)\n\tanim.play_backwards(\"dissolve\")\n")
        autoload_call = ("extends Area2D\n\n@export_file(\"*.tscn\") var next_level: String\n\n"
                         "func _on_body_entered(body: Node2D) -> void:\n\tif body.is_in_group(\"player\"):\n"
                         "\t\tSceneTransition.change_scene(next_level)\n")
        for code in (own, autoload_call, DEMO_BUTTON_CHANGE_SCENE):
            quiet(self, code, "change_scene_godot3")
            quiet(self, code, "godot3_syntax")
        fires(self, 'extends Node\nvar tree: SceneTree\nfunc go() -> void:\n\ttree.change_scene("res://a.tscn")\n',
              "change_scene_godot3", 4, "error")
        fires(self, 'extends SceneTree\nfunc _initialize() -> void:\n\tchange_scene("res://a.tscn")\n',
              "change_scene_godot3", 3, "error")
        fires(self, 'extends Node\nfunc go() -> void:\n\tget_tree().change_scene_to(load("res://a.tscn"))\n',
              "change_scene_godot3", 3, "error")

    def test_godot3_class_names_only_as_types(self):
        """Node names are free-form in Godot 4: $Head/RayCast is a node called RayCast, not the Godot 3 class."""
        paths = ("extends CharacterBody3D\n\n@onready var ray: RayCast3D = $Head/RayCast\n"
                 "@onready var hit_shape: CollisionShape3D = $Hitbox/CollisionShape\n"
                 "@onready var mesh: MeshInstance3D = %MeshInstance\n"
                 "@onready var arm: Node3D = get_node(\"Arm/RayCast\")\n@onready var other: Node3D = $\"Body/MeshInstance\"\n"
                 "@export var target_path: NodePath = ^\"Arm/RayCast\"\n\n\nfunc _ready() -> void:\n"
                 "\t$CollisionShape.disabled = false\n\tray.enabled = true\n")
        own = ("extends Node\n\nenum Kind { Sprite, Camera }\nvar world_data: Dictionary = {}\nvar kind := Kind.Sprite\n\n\n"
               "func get_world() -> Dictionary:\n\treturn world_data\n\n\nfunc _ready() -> void:\n\tprint(get_world())\n")
        for code in (paths, own, DEMO_GROUND_CHECK):
            self.assertEqual([f for f in L.lint(code) if f["rule"] == "godot3_syntax"], [], code[:60])
        errors = {ln for ln, r in rules_of("extends KinematicBody2D\n\nfunc f(body: Node) -> void:\n"
                                           "\tvar tr: Transform = Transform()\n\tif body is KinematicBody2D:\n"
                                           "\t\tVisualServer.set_default_clear_color(Color.RED)\n\tvar q = Quat()\n",
                                           severity="error") if r == "godot3_syntax"}
        self.assertEqual(errors, {1, 4, 5, 6, 7}, "used as a type, constructor or singleton: errors")
        loose = L.lint("extends Node\nvar level: Node\nfunc _ready() -> void:\n\tprint(level.get_world())\n"
                       "\tvar c: Camera = null\n")
        self.assertEqual({(f["line"], f["severity"]) for f in loose if f["rule"] == "godot3_syntax"},
                         {(4, "warning"), (5, "warning")},
                         "someone else's get_world() and a name a project may own (Camera): warnings, not errors")

    def test_long_lines_stay_fast(self):
        """Lint runs over whole packs and raw model output: pathological long lines must stay quick (each of these
        took 2 to 50+ seconds before the backward walks and per-statement caches)."""
        cases = [proc("position = " + "a." * 20000 + "translate(1)"),
                 proc("x = " + "a." * 20000 + "lerp(b, 0.1)"),
                 "extends Area2D\nfunc _on_body_entered(b: Node2D) -> void:\n\t" + "shape" * 6000 + ".x = 1\n",
                 "extends Node3D\nvar forward := " + "a." * 20000 + "basis.z\n",
                 self.FEEL + proc("velocity.y = " + 'Input.get_axis("move_down", "move_up") * ' * 500 + "1.0",
                                  head="", fn="_physics_process"),
                 self.FEEL + proc("if " + 'Input.is_action_pressed("jump") and ' * 600 + "true:\n\tvelocity.y = 1.0",
                                  head="", fn="_physics_process"),
                 proc("velocity.y = " + "(" * 20000 + "1" + ")" * 20000, head="extends CharacterBody2D\n\n"),
                 "extends Node\nvar s = [" + "Sprite, " * 3000 + "]\n",
                 proc('a.connect("x", b, "c"); ' * 800)]
        for code in cases:
            t0 = time.monotonic()
            L.lint(code)
            self.assertLess(time.monotonic() - t0, 3.0, code[:80])

    def test_snippets_without_extends(self):
        frag = 'velocity.y -= gravity * delta\nvar d := Vector2(Input.get_axis("a", "d"), Input.get_axis("move_down", "move_up"))\n'
        got = {r for _, r in rules_of(frag)}
        self.assertIn("up_is_plus_y_2d", got, "Vector2-only code is read as 2D")
        self.assertIn("gravity_sign", got)
        self.assertEqual({r for _, r in rules_of("velocity = transform.basis.z * SPEED\n", base="CharacterBody3D")},
                         {"forward_plus_z"}, "a snippet isn't told it never calls move_and_slide()")


# ====================================================================================================== corpus and packs


def _reference_files() -> list[Path]:
    out = []
    for root in (SUITE, SUITE_NEXT):
        if root.is_dir():
            out += sorted(root.glob("*/good.gd")) + sorted(root.glob("*/alt_good*.gd"))
    if VISION_SKILLS.is_dir():
        out += sorted(VISION_SKILLS.glob("*.gd"))
    return out


class LintCorpusTest(unittest.TestCase):
    def test_correct_references_have_no_errors(self):
        files = _reference_files()
        self.assertGreaterEqual(len(files), 5)
        for f in files:
            with self.subTest(file=f"{f.parent.name}/{f.name}"):
                errs = [x for x in L.lint(f.read_text(encoding="utf-8")) if x["severity"] == "error"]
                self.assertEqual(errs, [])
        if not VISION_SKILLS.is_dir():
            self.skipTest(f"Vision's Godot skill files aren't at {VISION_SKILLS} (set $PERISCOPE_VISION_SKILLS); "
                          f"the suite's references were checked")

    def test_live_good_scripts_are_spotless(self):
        """No live reference triggers even a note, except one: a camera task's prompt names the node it follows by a
        path that climbs out (get_node("../Player")), so the reference reads that path and lint's info-level
        get_parent_call note on it is expected (dodging the rule, e.g. with ^"../Player", would be gaming lint)."""
        for f in sorted(SUITE.glob("*/good.gd")):
            with self.subTest(task=f.parent.name):
                prompt = json.loads((f.parent / "task.json").read_text(encoding="utf-8"))["prompt"]
                left = [x for x in L.lint(f.read_text())
                        if not (x["rule"] == "get_parent_call" and x["severity"] == "info"
                                and re.search(r'"(\.\.[^"]*)"', x["message"])
                                and re.search(r'"(\.\.[^"]*)"', x["message"]).group(1) in prompt)]
                self.assertEqual(left, [], "the live references don't trigger even a note")

    def test_climbing_path_hint_matches_the_dimension(self):
        two = L.lint('extends Camera2D\n@onready var ground: Node2D = get_node("../../Ground")\n')
        self.assertEqual([x["rule"] for x in two], ["get_parent_call"])
        self.assertIn("@export var target: Node2D", two[0]["hint"], "a 2D script gets a 2D type in the hint")
        three = L.lint('extends Camera3D\n@onready var p: Node3D = get_node("../Player")\n')
        self.assertIn("@export var target: Node3D", three[0]["hint"])

    def test_bad_references_are_caught_where_a_static_rule_applies(self):
        expected = {"move2d_topdown": {"up_is_plus_y_2d"}, "platformer2d": {"gravity_sign", "up_is_plus_y_2d"},
                    "face_movement_3d": {"forward_plus_z"}}
        for task, rules in expected.items():
            with self.subTest(task=task):
                got = {f["rule"] for f in L.lint((SUITE / task / "bad.gd").read_text())}
                self.assertTrue(rules <= got, got)

    def test_harnesses_lint_without_errors(self):
        for f in sorted(SUITE.glob("*/harness.gd")) + [SUITE / "harness_lib.gd"]:
            with self.subTest(file=f"{f.parent.name}/{f.name}"):
                self.assertFalse(L.has_errors(L.lint(f.read_text())))
    def test_real_world_scripts_have_no_errors(self):
        for code in (DEMO_BUTTON_CHANGE_SCENE, DEMO_GROUND_CHECK):
            self.assertEqual([f for f in L.lint(code) if f["severity"] == "error"], [], code[:40])

    def test_godot_demo_projects_have_no_errors(self):
        """Every script of a checkout of godotengine/godot-demo-projects (460 scripts at 64e8cd6): no lint errors."""
        if not GODOT_DEMOS.is_dir():
            self.skipTest(f"no godot-demo-projects checkout at {GODOT_DEMOS} (set $PERISCOPE_GODOT_DEMOS)")
        files = sorted(GODOT_DEMOS.rglob("*.gd"))
        self.assertGreater(len(files), 50)
        errors = []
        for f in files:
            errors += [(str(f.relative_to(GODOT_DEMOS)), x["line"], x["message"])
                       for x in L.lint(f.read_text(encoding="utf-8", errors="replace")) if x["severity"] == "error"]
        self.assertEqual(errors, [])

    def test_godot_docs_code_blocks_have_no_errors(self):
        """Every gdscript block in a checkout of godotengine/godot-docs: no lint errors except the known one, a real
        Godot 3 leftover that Godot 4.8 itself refuses ('Could not find type "Transform"')."""
        if not GODOT_DOCS.is_dir():
            self.skipTest(f"no godot-docs checkout at {GODOT_DOCS} (set $PERISCOPE_GODOT_DOCS)")
        import re
        import textwrap
        known = {("advanced_physics_interpolation.rst", "Transform is Godot 3: use Transform3D.")}
        blocks = 0
        errors = set()
        for f in sorted(GODOT_DOCS.rglob("*.rst")):
            lines = f.read_text(encoding="utf-8", errors="replace").split("\n")
            i = 0
            while i < len(lines):
                if re.match(r"^\s*\.\. (code-block|code-tab):: gdscript", lines[i]):
                    ind = len(lines[i]) - len(lines[i].lstrip())
                    j, body = i + 1, []
                    while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > ind):
                        if not re.match(r"^\s*:\w+:", lines[j]):
                            body.append(lines[j])
                        j += 1
                    code = textwrap.dedent("\n".join(body)).strip("\n")
                    if code.strip():
                        blocks += 1
                        errors |= {(f.name, x["message"]) for x in L.lint(code) if x["severity"] == "error"}
                    i = j
                else:
                    i += 1
        self.assertGreater(blocks, 100)
        self.assertEqual(errors - known, set())


class LintPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lint-pack-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lint_pack_records_findings_and_drops_nothing(self):
        store = PackStore([self.tmp / "packs"])
        pack = store.create("Godot lint")
        good = (SUITE / "platformer2d" / "good.gd").read_text()
        bad = (SUITE / "platformer2d" / "bad.gd").read_text()
        pack.add_behaviours([
            {"turns": [["user", "platformer"]], "accepted": f"```gdscript\n{good}```", "rejected": f"```gdscript\n{bad}```",
             "source": {"kind": "godot", "task": "platformer2d"}},
            {"turns": [["user", "connect a button"]],
             "accepted": "```gdscript\nfunc _ready():\n\t$Button.connect(\"pressed\", self, \"_on\")\n```"},
            {"turns": [["user", "hi"]], "accepted": "Hello, no code."}], by="user")
        samples = [{"id": "s1", "code": "extends Node2D\nfunc _process(delta):\n\tposition += velocity\n", "mine": "kept"},
                   {"id": "s2", "text": "No code on this page."},
                   {"id": "s3", "language": "csharp", "code": "class A {}"},
                   {"id": "s4", "code": good}]
        (pack.path / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
        v0 = pack.version
        dry = L.lint_pack(pack, write=False)
        self.assertEqual(pack.version, v0, "write=False writes nothing")
        self.assertNotIn("lint", pack._read_jsonl("samples.jsonl")[0])
        rep = L.lint_pack(pack)
        self.assertEqual(rep["by_rule"], dry["by_rule"])
        self.assertEqual(pack.version, v0 + 1, "one write, one history line")
        self.assertIn("lint checked", pack.meta["history"][-1]["what"])
        got = {s["id"]: s for s in pack._read_jsonl("samples.jsonl")}
        self.assertEqual(len(got), 4, "no sample dropped")
        self.assertEqual(got["s1"]["mine"], "kept")
        self.assertEqual(got["s1"]["lint"]["warning"], 1)
        self.assertEqual({f["rule"] for f in got["s1"]["lint"]["findings"]}, {"movement_without_delta", "untyped_function"})
        self.assertEqual({f["block"] for f in got["s1"]["lint"]["findings"]}, {0})
        self.assertEqual(got["s2"]["lint"]["skipped"], "no code")
        self.assertEqual(got["s3"]["lint"]["skipped"], "language 'csharp'")
        self.assertEqual(got["s4"]["lint"]["findings"], [])
        bs = pack.all_behaviours()
        self.assertEqual(len(bs), 3, "no behaviour dropped")
        plat = next(b for b in bs if b["turns"][0][1] == "platformer")
        self.assertEqual(plat["lint"]["error"], 0)
        self.assertEqual(plat["lint"]["rejected"]["error"], 2)
        self.assertEqual(plat["status"], next(b for b in bs if b["turns"][0][1] == "platformer")["status"])
        conn = next(b for b in bs if b["turns"][0][1] == "connect a button")
        self.assertIn("godot3_connect", {f["rule"] for f in conn["lint"]["findings"]})
        self.assertNotIn("lint", next(b for b in bs if b["turns"][0][1] == "hi"))
        self.assertEqual(rep["accepted_with_errors"], [conn["id"]])
        self.assertEqual(rep["rejected_flagged"], [plat["id"]])
        self.assertTrue(any("accepted answer with lint errors" in n for n in rep["notes"]))
        self.assertEqual(rep["counts"]["samples_without_code"], 2)
        self.assertEqual(rep["counts"]["behaviours_without_code"], 1)
        self.assertEqual(rep["by_rule"]["gravity_sign"], 1)
        self.assertEqual(sorted({(i["kind"], i["part"]) for i in rep["items"]}),
                         [("behaviour", "accepted"), ("behaviour", "rejected"), ("sample", "code")])
    def test_lint_pack_clears_stale_findings(self):
        store = PackStore([self.tmp / "packs"])
        pack = store.create("Godot lint stale")
        pack.add_behaviours([{"turns": [["user", "a"]],
                              "accepted": "```gdscript\nextends Node2D\nfunc _process(delta):\n\tposition += velocity\n```"}],
                            by="user")
        L.lint_pack(pack)
        b = pack.all_behaviours()[0]
        self.assertEqual(b["lint"]["warning"], 1)
        pack.update_behaviour(b["id"], accepted="Use position += velocity * delta.")
        rep = L.lint_pack(pack)
        b = pack.all_behaviours()[0]
        self.assertNotIn("lint", b, "findings about code that is gone are removed")
        self.assertEqual(rep["counts"]["behaviours_lint_cleared"], 1)
        self.assertIn("removed stale lint from 1 behaviour", pack.meta["history"][-1]["what"])
        self.assertNotIn("checked 0 code block", pack.meta["history"][-1]["what"])
        v = pack.version
        L.lint_pack(pack)
        self.assertEqual(pack.version, v, "nothing left to clear or check: nothing written")


class LintAgainstGodotTest(unittest.TestCase):
    """The game-feel answers lint must leave alone are really correct: they pass every check of the live
    platformer2d task on the real Godot binary."""

    @unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
    def test_quiet_game_feel_answers_pass_the_live_task(self):
        if not (SUITE / "platformer2d" / "task.json").is_file():
            self.skipTest("the live platformer2d task isn't installed")
        for name, code in (("variable jump", VARIABLE_JUMP), ("squash", SQUASH)):
            with self.subTest(answer=name):
                r = g.run_task("platformer2d", code, godot=GODOT_BIN)
                self.assertTrue(r["ok"], [c for c in r["checks"] if not c["ok"]] or r["errors"])
                self.assertFalse(L.has_errors(L.lint(code)), L.lint(code))


if __name__ == "__main__":
    unittest.main()
