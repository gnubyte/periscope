"""Strict GDScript checking: Godot itself insists on types, and on the warnings you choose.

`godot.check_script` asks "does Godot load this script?". Godot loads untyped, duck-typed code happily, and that is
the code models write most: `var speed = 5`, `func _physics_process(delta):`, `event.relative` on a plain InputEvent.
Godot 4 can be told to refuse it. Every GDScript warning has a project setting,
`debug/gdscript/warnings/<name>`, set to 0 (ignore), 1 (warn) or 2 (error). This module writes those settings into the
throwaway project's project.godot and runs `godot --headless --check-only`, so the verdict is Godot's own.

    from periscope.packs import godot_strict

    r = godot_strict.check_strict("extends Node\\nvar speed = 5.0\\n")
    r["ok"]                     # False
    r["errors"][0]              # {"line": 2, "kind": "warning", "code": "UNTYPED_DECLARATION",
                                #  "message": 'Variable "speed" has no static type.',
                                #  "hint": 'Give "speed" a type: var speed: float = 5.0, or let Godot infer it: var speed := 5.0'}
    r["warnings"]               # every warning Godot reported, each {"line", "code", "message", "level", "hint", "setting"}
    r["strict"]                 # the level, which warnings fail the check, which are only listed, the settings written

Levels (`level=`):

- "typed" (the default): untyped declarations (variables, constants, parameters, return types, loop variables) and
  unsafe access (a property or method Godot can't find on the type it knows, an unsafe cast, a Variant passed where a
  type is needed) are errors. `var x := 5.0` is fine: inferring with := is typed.
- "all": "typed" plus every warning that points at a real problem: unused variables and parameters, shadowing,
  unreachable code, integer division, narrowing conversions, enum misuse, confusable names, redundant await...
  Left out on purpose (they keep Godot's default: listed if Godot warns about them, else ignored):
  `inferred_declaration` (it forbids `:=`, which the Godot style guide recommends), `return_value_discarded` (it
  fires on every `move_and_slide()`), `unused_signal` (a signal is usually there for other scripts to connect to),
  `missing_await` (fire-and-forget coroutines are normal), and three that say nothing about one script on its own
  (`missing_tool`, `redundant_static_unload`, `empty_file`).
- "off": a plain check. Only what Godot 4.8 treats as an error out of the box fails it (`inference_on_variant`,
  `native_method_override`, `get_node_default_without_onready`, `onready_with_export`); the warnings Godot shows in
  the editor are listed.

`settings={"inferred_declaration": 2, "unused_signal": 0}` changes single warnings on top of a level (0 ignore,
1 list it, 2 fail on it).

"typed" is stricter than "correct". Plenty of correct, working Godot 4 reads a Dictionary, `str_to_var()` or
`JSON.parse_string()` (all Variant), reads `event.relative` after `if event is InputEventMouseMotion` without a cast,
or passes an untyped helper's value on. Checked on Godot 4.8 (December 2026): 3 of the 53 good/alt_good reference
scripts in godot_suite and godot_suite_next fail "typed" (5 fail "all"); every one passes "off", which agrees with
godot.check_script on all 53. The three: mouselook_clamp's good.gd reads `event.relative` on a plain InputEvent, and
resource_duplicate's good.gd and alt_good.gd read properties of `@export var stats: Resource`, which that task's
prompt asks for because its EnemyStats class is built at run time and has no class_name to type it with. "all" also
fails face_movement_3d and move3d_camera_relative (a local named `basis` shadows Node3D.basis). So use "typed" to
record how typed an answer is (or to teach typing), not to reject answers, until the references a task would judge
by are strict-clean.

Hints: every warning gets a fix in plain words, read from the code where that helps. Parameter and node types follow
the script's dimension (a 2D Area2D's `body` is Node2D, a RigidBody2D's `state` is PhysicsDirectBodyState2D), and an
unsafe property or method access is traced back to where the value was declared (`@onready var sprite := $Sprite2D`
-> `@onready var sprite: Sprite2D = $Sprite2D`; `@export var stats: Resource` -> the Resource script's class_name;
`event.relative` -> `var motion := event as InputEventMouseMotion`).

How warnings are listed: `--check-only` prints nothing for a warning left at 1 (checked on Godot 4.8), so every
warning that is to be listed or to fail is written as 2, and Godot prints each one as
'Parse Error: <message> (Warning treated as error.)' with its line. Periscope then sorts them back: the ones the level
fails on go into "errors" (and make "ok" False), the others are only listed. Godot's messages don't name the warning,
so the name ("code") comes from matching the message against Godot 4.8's message templates (WARNING_PATTERNS); a
message no template matches is still listed, with code "UNKNOWN".

Everything check_script does still applies: Godot 3 habits in "godot3", `extends_hint`, `fragment`, risky code
refused unless `allow_risky=True`, line numbers of the code as given. A warning in code Periscope added (the
`extends` line, or the function a fragment is wrapped in: its trailing `pass` is unreachable when the fragment ends
in `return`) is listed with "in_added_code" and line None, and never fails the check. Every strict run uses the same
throwaway-project and runner as godot.py (godot._Project, godot._run, godot._prepare) with its own project.godot.
"""
from __future__ import annotations

import re
import textwrap

from . import godot as _g

LEVELS_ORDER = ("off", "typed", "all")
DEFAULT_LEVEL = "typed"
WARNING_PREFIX = "debug/gdscript/warnings/"
TREATED_AS_ERROR = " (Warning treated as error.)"

# Godot 4.8's own default for every warning (0 ignore, 1 warn, 2 error), read from ProjectSettings on the real binary.
# The three "..._used_as_..." warnings are still settings but Godot never produces them, so they are left out.
GODOT_DEFAULTS: dict[str, int] = {
    "unassigned_variable": 1, "unassigned_variable_op_assign": 1, "unused_variable": 1, "unused_local_constant": 1,
    "unused_private_class_variable": 1, "unused_parameter": 1, "unused_signal": 1, "shadowed_variable": 1,
    "shadowed_variable_base_class": 1, "shadowed_global_identifier": 1, "unreachable_code": 1,
    "unreachable_pattern": 1, "standalone_expression": 1, "standalone_ternary": 1, "incompatible_ternary": 1,
    "untyped_declaration": 0, "inferred_declaration": 0, "unsafe_property_access": 0, "unsafe_method_access": 0,
    "unsafe_cast": 0, "unsafe_call_argument": 0, "unsafe_void_return": 1, "return_value_discarded": 0,
    "static_called_on_instance": 1, "missing_tool": 1, "redundant_static_unload": 1, "redundant_await": 1,
    "missing_await": 0, "assert_always_true": 1, "assert_always_false": 1, "integer_division": 1,
    "narrowing_conversion": 1, "int_as_enum_without_cast": 1, "int_as_enum_without_match": 1,
    "enum_variable_without_default": 1, "empty_file": 1, "deprecated_keyword": 1, "confusable_identifier": 1,
    "confusable_local_declaration": 1, "confusable_local_usage": 1, "confusable_capture_reassignment": 1,
    "confusable_temporary_modification": 1, "inference_on_variant": 2, "native_method_override": 2,
    "get_node_default_without_onready": 2, "onready_with_export": 2, "onready_with_cast": 1,
}

TYPED = ("untyped_declaration", "unsafe_property_access", "unsafe_method_access", "unsafe_cast",
         "unsafe_call_argument", "unsafe_void_return")
# Never failed on by "all"; they keep Godot's default (listed when Godot warns, else ignored). See the docstring.
NOT_IN_ALL = ("inferred_declaration", "return_value_discarded", "unused_signal", "missing_await", "missing_tool",
              "redundant_static_unload", "empty_file")


def _level_table(level: str) -> dict[str, int]:
    """Effective levels for a strict level: 0 ignored, 1 listed, 2 fails the check."""
    base = {name: (2 if v == 2 else 1 if v == 1 else 0) for name, v in GODOT_DEFAULTS.items()}
    if level == "off":
        return base
    if level == "typed":
        return {**base, **{n: 2 for n in TYPED}}
    if level == "all":
        out = {n: 2 for n in GODOT_DEFAULTS}
        for n in NOT_IN_ALL:
            out[n] = base[n]       # Godot's own default: listed if Godot warns about it, else ignored
        return out
    raise ValueError(f"level must be one of {', '.join(LEVELS_ORDER)}, not {level!r}")


LEVELS: dict[str, dict[str, int]] = {lv: _level_table(lv) for lv in LEVELS_ORDER}


def strict_settings(level: str = DEFAULT_LEVEL, settings: dict | None = None) -> dict[str, int]:
    """The effective level of every warning for `level` with `settings` applied on top: {name: 0 | 1 | 2}
    (0 ignored, 1 listed, 2 fails the check). Names may be given with or without the debug/gdscript/warnings/ prefix.
    Unknown names and values other than 0, 1, 2 raise ValueError (a typo must not silently check nothing)."""
    table = dict(_level_table(level))
    for raw_name, value in (settings or {}).items():
        name = str(raw_name).removeprefix(WARNING_PREFIX).strip().lower()
        if name not in GODOT_DEFAULTS:
            raise ValueError(f"unknown GDScript warning {raw_name!r}; known: {', '.join(sorted(GODOT_DEFAULTS))}")
        if value not in (0, 1, 2) or isinstance(value, bool):
            raise ValueError(f"warning {name!r}: level must be 0 (ignore), 1 (list) or 2 (error), not {value!r}")
        table[name] = int(value)
    return table


def project_godot(table: dict[str, int]) -> str:
    """The project.godot text for a strict run: every warning that is listed or fails is written as 2 (Error),
    because Godot's --check-only prints only those; ignored ones as 0."""
    lines = ['config_version=5', '', '[application]', '', f'config/name="{_g.PROJECT_NAME}-strict"',
             'run/flush_stdout_on_print=true', '', '[debug]', '', 'file_logging/enable_file_logging=false',
             'gdscript/warnings/enable=true']
    for name in sorted(table):
        lines.append(f"gdscript/warnings/{name}={2 if table[name] else 0}")
    return "\n".join(lines) + "\n"


def _strict_info(level: str, table: dict[str, int], version: str | None = None) -> dict:
    info = {"level": level,
            "fail_on": sorted(n for n, v in table.items() if v == 2),
            "listed": sorted(n for n, v in table.items() if v == 1),
            "ignored": sorted(n for n, v in table.items() if v == 0),
            "project_settings": {WARNING_PREFIX + n: (2 if v else 0) for n, v in sorted(table.items())}}
    if version:
        info["version"] = version
    return info


# ====================================================================================================== messages


def _pat(template: str) -> re.Pattern:
    """A regex for one of Godot's message templates: '%s' matches any text, everything else literally."""
    parts = [re.escape(p) for p in template.split("%s")]
    return re.compile("^" + "(.+?)".join(parts) + "$", re.S)


# (code, regex) for every warning Godot 4.8 can produce, from modules/gdscript/gdscript_warning.cpp at 4.8-stable.
# Order matters only where templates overlap: the more specific one comes first.
WARNING_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("UNASSIGNED_VARIABLE_OP_ASSIGN", _pat('The variable "%s" is modified with the compound-assignment operator "%s=" but was not previously initialized.')),
    ("UNASSIGNED_VARIABLE", _pat('The variable "%s" is used before being assigned a value.')),
    ("UNUSED_VARIABLE", _pat('The local variable "%s" is declared but never used in the block. If this is intended, prefix it with an underscore: "_%s".')),
    ("UNUSED_LOCAL_CONSTANT", _pat('The local constant "%s" is declared but never used in the block. If this is intended, prefix it with an underscore: "_%s".')),
    ("UNUSED_PRIVATE_CLASS_VARIABLE", _pat('The class variable "%s" is declared but never used in the class.')),
    ("UNUSED_PARAMETER", _pat('The parameter "%s" is never used in the function "%s()". If this is intended, prefix it with an underscore: "_%s".')),
    ("UNUSED_SIGNAL", _pat('The signal "%s" is declared but never explicitly used in the class.')),
    ("SHADOWED_VARIABLE", _pat('The local %s "%s" is shadowing an already-declared %s at line %s in the current class.')),
    ("SHADOWED_VARIABLE_BASE_CLASS", _pat('The local %s "%s" is shadowing an already-declared %s at line %s in the base class "%s".')),
    ("SHADOWED_VARIABLE_BASE_CLASS", _pat('The local %s "%s" is shadowing an already-declared %s in the base class "%s".')),
    ("SHADOWED_GLOBAL_IDENTIFIER", _pat('The %s "%s" has the same name as a %s.')),
    ("UNREACHABLE_CODE", _pat('Unreachable code (statement after return) in function "%s()".')),
    ("UNREACHABLE_PATTERN", _pat('Unreachable pattern (pattern after wildcard or bind).')),
    ("STANDALONE_EXPRESSION", _pat('Standalone expression (the line may have no effect).')),
    ("STANDALONE_TERNARY", _pat('Standalone ternary operator (the return value is being discarded).')),
    ("INCOMPATIBLE_TERNARY", _pat('Values of the ternary operator are not mutually compatible.')),
    ("UNTYPED_DECLARATION", _pat('%s "%s()" has no static return type.')),
    ("UNTYPED_DECLARATION", _pat('%s "%s" has no static type.')),
    ("INFERRED_DECLARATION", _pat('%s "%s" has an implicitly inferred static type.')),
    ("UNSAFE_PROPERTY_ACCESS", _pat('The property "%s" is not present on the inferred type "%s" (but may be present on a subtype).')),
    ("UNSAFE_METHOD_ACCESS", _pat('The method "%s()" is not present on the inferred type "%s" (but may be present on a subtype).')),
    ("UNSAFE_CAST", _pat('Casting "Variant" to "%s" is unsafe.')),
    ("UNSAFE_CALL_ARGUMENT", _pat('The argument %s of the %s "%s()" requires the subtype "%s" but the supertype "%s" was provided.')),
    ("UNSAFE_VOID_RETURN", _pat('The method "%s()" returns "void" but it\'s trying to return a call to "%s()" that can\'t be ensured to also be "void".')),
    ("RETURN_VALUE_DISCARDED", _pat('The function "%s()" returns a value that will be discarded if not used.')),
    ("STATIC_CALLED_ON_INSTANCE", _pat('The function "%s()" is a static function but was called from an instance. Instead, it should be directly called from the type: "%s.%s()".')),
    ("MISSING_TOOL", _pat('The base class script has the "@tool" annotation, but this script does not have it.')),
    ("REDUNDANT_STATIC_UNLOAD", _pat('The "@static_unload" annotation is redundant because the file does not have a class with static variables.')),
    ("REDUNDANT_AWAIT", _pat('"await" keyword is unnecessary because the expression isn\'t a coroutine nor a signal.')),
    ("MISSING_AWAIT", _pat('"await" keyword might be desired because the expression is a coroutine.')),
    ("ASSERT_ALWAYS_TRUE", _pat('Assert statement is redundant because the expression is always true.')),
    ("ASSERT_ALWAYS_FALSE", _pat('Assert statement will raise an error because the expression is always false.')),
    ("INTEGER_DIVISION", _pat('Integer division. Decimal part will be discarded.')),
    ("NARROWING_CONVERSION", _pat('Narrowing conversion (float is converted to int and loses precision).')),
    ("INT_AS_ENUM_WITHOUT_CAST", _pat('Integer used when an enum value is expected. If this is intended, cast the integer to the enum type using the "as" keyword.')),
    ("INT_AS_ENUM_WITHOUT_MATCH", _pat('Cannot %s %s as Enum "%s": no enum member has matching value.')),
    ("ENUM_VARIABLE_WITHOUT_DEFAULT", _pat('The variable "%s" has an enum type and does not set an explicit default value. The default will be set to "0".')),
    ("EMPTY_FILE", _pat('Empty script file.')),
    ("DEPRECATED_KEYWORD", _pat('The "%s" keyword is deprecated and will be removed in a future release. Please replace it with "%s".')),
    ("CONFUSABLE_IDENTIFIER", _pat('The identifier "%s" has misleading characters and might be confused with something else.')),
    ("CONFUSABLE_LOCAL_DECLARATION", _pat('The %s "%s" is declared below in the parent block.')),
    ("CONFUSABLE_LOCAL_USAGE", _pat('The identifier "%s" will be shadowed below in the block.')),
    ("CONFUSABLE_CAPTURE_REASSIGNMENT", _pat('Reassigning lambda capture does not modify the outer local variable "%s".')),
    ("CONFUSABLE_TEMPORARY_MODIFICATION", _pat('The built-in property "%s" will not be modified as a result of calling the method "%s()". Consider assigning the desired value to the property instead, or check the "%s" class for a specialized API.')),
    ("CONFUSABLE_TEMPORARY_MODIFICATION", _pat('The built-in property "%s" will not be modified in the assignment chain. Consider using a temporary variable and assigning it back instead, or check the "%s" class for a specialized API.')),
    ("INFERENCE_ON_VARIANT", _pat('The %s type is being inferred from a Variant value, so it will be typed as Variant.')),
    ("NATIVE_METHOD_OVERRIDE", _pat('The method "%s()" overrides a method from native class "%s". This won\'t be called by the engine and may not work as expected.')),
    ("GET_NODE_DEFAULT_WITHOUT_ONREADY", _pat('The default value uses "%s" which won\'t return nodes in the scene tree before "_ready()" is called. Use the "@onready" annotation to solve this.')),
    ("ONREADY_WITH_EXPORT", _pat('"@onready" will set the default value after "@export" takes effect and will override it.')),
    ("ONREADY_WITH_CAST", _pat('"as" will silently return "null" if the type of "%s" is wrong. Prefer assigning the node directly to an explicitly typed variable to get an error in such cases.')),
]


def warning_code(message: str) -> tuple[str, tuple]:
    """(CODE, the template's filled-in parts) for one of Godot's warning messages (without the "(Warning treated as
    error.)" suffix); ("UNKNOWN", ()) when no Godot 4.8 template matches."""
    msg = message.removesuffix(TREATED_AS_ERROR).strip()
    for code, pat in WARNING_PATTERNS:
        m = pat.match(msg)
        if m:
            return code, m.groups()
    return "UNKNOWN", ()


def setting_name(code: str) -> str | None:
    """The project setting name of a warning code: "UNTYPED_DECLARATION" -> "untyped_declaration"."""
    name = code.lower()
    return name if name in GODOT_DEFAULTS else None


# ====================================================================================================== hints

_ENGINE_VOID = {"_ready", "_process", "_physics_process", "_input", "_unhandled_input", "_unhandled_key_input",
                "_shortcut_input", "_enter_tree", "_exit_tree", "_init", "_draw", "_notification",
                "_integrate_forces", "_gui_input", "_initialize", "_finalize"}
# Parameter types by name; a "{d}" is filled with 2D or 3D from the script (a 2D Area2D's body_entered passes a
# Node2D, and _integrate_forces on a RigidBody2D must take PhysicsDirectBodyState2D, or Godot refuses the script).
_PARAM_TYPES = {"delta": "float", "_delta": "float", "event": "InputEvent", "_event": "InputEvent",
                "what": "int", "state": "PhysicsDirectBodyState{d}", "body": "Node{d}", "_body": "Node{d}",
                "area": "Area{d}", "_area": "Area{d}", "viewport": "Node", "shape_idx": "int", "body_rid": "RID",
                "area_rid": "RID", "body_shape_index": "int", "local_shape_index": "int", "area_shape_index": "int"}
_CLASSY = re.compile(r"^[A-Z][A-Za-z0-9]*(2D|3D)$|^(Camera3D|Camera2D|Sprite2D|Sprite3D|Label|Button|Timer|"
                     r"AnimationPlayer|AnimationTree|AudioStreamPlayer|Area2D|Area3D|RayCast2D|RayCast3D|Node2D|"
                     r"Node3D|Marker2D|Marker3D|SpringArm3D|CollisionShape2D|CollisionShape3D|MeshInstance3D|"
                     r"Control|Panel|ProgressBar|TextureRect|ColorRect|CanvasLayer|Path2D|PathFollow2D|"
                     r"NavigationAgent2D|NavigationAgent3D|GPUParticles2D|GPUParticles3D|CPUParticles2D|"
                     r"CPUParticles3D)$")
# The InputEvent subclass that has a property, and a name for the cast variable.
_EVENT_CLASS = {"relative": ("InputEventMouseMotion", "motion"), "screen_relative": ("InputEventMouseMotion", "motion"),
                "velocity": ("InputEventMouseMotion", "motion"), "pressure": ("InputEventMouseMotion", "motion"),
                "tilt": ("InputEventMouseMotion", "motion"), "keycode": ("InputEventKey", "key"),
                "physical_keycode": ("InputEventKey", "key"), "key_label": ("InputEventKey", "key"),
                "unicode": ("InputEventKey", "key"), "echo": ("InputEventKey", "key"),
                "button_index": ("InputEventMouseButton", "button"), "double_click": ("InputEventMouseButton", "button"),
                "factor": ("InputEventMouseButton", "button"), "position": ("InputEventMouse", "mouse"),
                "global_position": ("InputEventMouse", "mouse"), "button_mask": ("InputEventMouse", "mouse"),
                "axis": ("InputEventJoypadMotion", "joy"), "axis_value": ("InputEventJoypadMotion", "joy"),
                "index": ("InputEventScreenTouch", "touch")}
# Names that hold "some object" (a signal's body or area, a loop's item): no class can be read from them.
_GENERIC_NAMES = {"body", "area", "node", "other", "collider", "target", "obj", "object", "n", "child", "parent",
                  "item", "value", "result", "res", "data", "thing", "entity", "hit", "x"}


def _dims(dim: str | None) -> tuple[str, str]:
    """The script's dimension for hints ("2D", "") or ("3D", ""); ("3D", "2D") when it can't be told."""
    return ("2D", "") if dim == "2d" else ("3D", "") if dim == "3d" else ("3D", "2D")


def _dim_type(template: str, dim: str | None) -> str:
    """A type name with {d} filled in for the script's dimension ("Node{d}" -> "Node2D"); when the script doesn't
    say which, the 3D name with the 2D one in words."""
    if "{d}" not in template:
        return template
    first, other = _dims(dim)
    out = template.format(d=first)
    return out + (f" (or {template.format(d=other)} in a 2D script)" if other else "")


def _class_from_name(name: str) -> str:
    """The class name a variable suggests: "stats" -> "Stats", "enemy_data" -> "EnemyData"; "Player" for names that
    say nothing ("body", "node")."""
    n = name.strip("_")
    if not n or n.lower() in _GENERIC_NAMES:
        return "Player"
    return "".join(part[:1].upper() + part[1:] for part in n.split("_") if part)


def _guess_type(rhs: str) -> str | None:
    """The type of a declaration's initial value, when it is plain from the text."""
    r = rhs.strip()
    if re.fullmatch(r"[-+]?\d+\.\d*(e[-+]?\d+)?|[-+]?\.\d+|[-+]?\d+e[-+]?\d+", r, re.I):
        return "float"
    if re.fullmatch(r"[-+]?(0x[0-9a-fA-F_]+|0b[01_]+|\d[\d_]*)", r):
        return "int"
    if re.fullmatch(r'&?"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', r):
        return "StringName" if r.startswith("&") else "String"
    if r in ("true", "false"):
        return "bool"
    m = re.match(r"^(Vector2i?|Vector3i?|Vector4i?|Color|Rect2i?|Transform2D|Transform3D|Basis|Quaternion|"
                 r"PackedScene|NodePath|StringName|AABB|Plane|Array|Dictionary|PackedVector2Array|"
                 r"PackedVector3Array|PackedStringArray|PackedFloat32Array|PackedInt32Array)\b", r)
    if m:
        return m.group(1)
    m = re.match(r"^([A-Z]\w*)\.new\s*\(", r)
    if m:
        return m.group(1)
    m = re.match(r"^(Vector[234]i?|Color|Transform[23]D|Basis|Quaternion)\.[A-Z_]+\b", r)
    if m:
        return m.group(1)
    if r.startswith("["):
        return "Array"
    if r.startswith("{"):
        return "Dictionary"
    m = re.match(r'^(?:\$|get_node\s*\(\s*)"?([\w/.%]+)"?', r)
    if m:
        last = m.group(1).rstrip('"').split("/")[-1].lstrip("%")
        return last if _CLASSY.match(last) else "Node"
    if re.match(r'^(preload|load)\s*\(\s*"[^"]+\.tscn"', r):
        return "PackedScene"
    if re.match(r'^ProjectSettings\.get_setting\s*\(\s*"physics/[23]d/default_gravity"', r):
        return "float"
    return None


def _masked(line_text: str) -> str:
    """The line with comments and the insides of strings blanked (same length), so a '#' or '=' inside a string is
    never read as code."""
    from .godot_lint import _mask
    return _mask(line_text)[0]


_DECL_RE = (r"^(?P<pre>\s*(?:@\w+(?:\([^)]*\))?\s+)*(?:static\s+)?(?:var|const))\s+{name}\b"
            r"\s*(?::\s*(?P<type>[\w.\[\], ]*?)\s*)?(?P<op>:?=\s*(?P<rhs>.*?))?\s*$")


def _decl_full(line_text: str, name: str) -> dict | None:
    """{"pre", "type", "op", "rhs"} of `var/const name[: type] [= value]` on a line, or None. Read on the line with
    strings and comments masked; the value is taken from the original text."""
    m = re.search(_DECL_RE.replace("{name}", re.escape(name)), _masked(line_text))
    if not m:
        return None
    op = m.group("op") or ""
    rhs = line_text[m.start("rhs"):m.end("rhs")] if m.group("rhs") is not None else None
    return {"pre": m.group("pre").strip(), "type": (m.group("type") or "").strip() or None,
            "op": ":=" if op.startswith(":=") else "=" if op else None, "rhs": rhs}


def _decl(line_text: str, name: str):
    """(keyword prefix, initial value or None) of `var/const name ... = value` on a line."""
    d = _decl_full(line_text, name)
    if not d:
        return None, None
    return d["pre"], d["rhs"]


def _find_decl(code_lines: list[str] | None, name: str, typ: str = "") -> dict | None:
    """How `name` is declared in the script: {"kind": "var" | "param" | "for", "type", "rhs", "pre", "op"},
    preferring a declaration whose type is the one Godot reported (`typ`); None when it isn't found."""
    found = []
    for ln in code_lines or []:
        d = _decl_full(ln, name)
        if d:
            found.append({"kind": "var", **d})
            continue
        masked = _masked(ln)
        fm = re.match(r"^\s*(?:static\s+)?func\s+\w+\s*\((.*)\)", masked)
        if fm:
            for part in fm.group(1).split(","):
                pm = re.match(rf"\s*{re.escape(name)}\s*(?::\s*([\w.]+))?\s*(?::?=.*)?$", part)
                if pm:
                    found.append({"kind": "param", "type": pm.group(1), "rhs": None, "pre": "", "op": None})
        lm = re.match(rf"^\s*for\s+{re.escape(name)}\s*(?::\s*([\w.]+))?\s+in\b", masked)
        if lm:
            found.append({"kind": "for", "type": lm.group(1), "rhs": None, "pre": "", "op": None})
    for d in found:
        if typ and d.get("type") == typ:
            return d
    return found[0] if found else None


def _receiver_of(line_text: str, member: str) -> str:
    """What `member` is read from on a line: "sprite" for `sprite.flip_h = ...`, "$Sprite2D" for `$Sprite2D.play()`;
    "" when it isn't found."""
    from .godot_lint import _receiver
    masked = _masked(line_text)
    for m in re.finditer(rf"\.\s*({re.escape(member)})\b", masked):
        r = _receiver(masked, line_text, m.start(1))
        if r:
            return r
    return ""


def _node_var(path: str) -> str:
    """A variable name for a node path's last part: "Pivot/Sprite2D" -> "sprite", "HealthBar" -> "health_bar"."""
    last = re.sub(r"(2D|3D)$", "", path.split("/")[-1].lstrip("%")) or "node"
    return re.sub(r"\W+", "_", re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", last)).lower().strip("_") or "node"


def _access_hint(member: str, typ: str, line_text: str, code_lines: list[str] | None, dim: str | None,
                 method: bool) -> str:
    """The fix for a property or method Godot can't find on the type it knows ("Node", "Resource", "InputEvent"),
    read from where the value comes from: type the variable where it is declared, or cast once."""
    shown = f"{member}()" if method else f'"{member}"'
    head = f'Godot only knows this value as "{typ}", which has no {shown}.'

    def use(v: str) -> str:
        return f"{v}.{member}()" if method else f"{v}.{member}"

    recv = _receiver_of(line_text, member)
    if typ.startswith("InputEvent"):
        cls, var = _EVENT_CLASS.get(member, ("InputEventMouseMotion", "motion"))
        if cls == typ:
            cls, var = "InputEventMouseMotion", "motion"
        return (f"{head} Cast it once and use the typed variable: var {var} := {recv or 'event'} as {cls}, then "
                f"if {var}: ... {use(var)}.")
    node_class = "the node's class in the scene, e.g. Sprite2D, AnimationPlayer"
    pm = re.fullmatch(r"\$(\"[^\"]*\"|'[^']*'|[\w/%.]+)|%(\w+)|get_node(?:_or_null)?\(\s*[\"']([^\"']+)[\"']\s*\)", recv)
    if pm:
        path = (pm.group(1) or pm.group(2) or pm.group(3) or "").strip("\"'")
        last = path.split("/")[-1].lstrip("%")
        cls = last if _CLASSY.match(last) else "Type"
        var = _node_var(path)
        extra = f" (Type: {node_class})" if cls == "Type" else ""
        return (f"{head} Look the node up once into a typed variable: @onready var {var}: {cls} = {recv}, then "
                f"{use(var)}{extra}.")
    name = recv.removeprefix("self.") if re.fullmatch(r"(self\.)?[A-Za-z_]\w*", recv or "") else ""
    d = _find_decl(code_lines, name, typ) if name else None
    if d and d["kind"] == "var":
        rhs = (d["rhs"] or "").strip()
        kw = d["pre"] or "var"
        if re.match(r"^(\$|%|get_node)", rhs):
            guess = _guess_type(rhs)
            cls = guess if guess and guess != "Node" else "Type"
            extra = f" (Type: {node_class})" if cls == "Type" else ""
            return (f'{head} Declare "{name}" with the node\'s class: {kw} {name}: {cls} = {rhs} (:= or no type on a '
                    f"node path only gives {typ}, so every use of it is unchecked){extra}.")
        cls = _class_from_name(name)
        if d["type"]:
            return (f'{head} "{name}" is declared as {d["type"]}: declare it with the class that has {shown}, '
                    f"{kw} {name}: {cls} ({cls}: the class_name of that script).")
        if rhs:
            return (f'{head} Give "{name}" the class that has {shown}: {kw} {name}: {cls} = {rhs} ({cls}: the '
                    f"class_name of that script).")
    if d and d["kind"] in ("param", "for"):
        cls = _class_from_name(name)
        var = "player" if cls == "Player" else name.strip("_") + "_typed"
        return (f'{head} Cast it once and use the typed variable: var {var} := {name} as {cls} ({cls}: the class_name '
                f"of the script that has {shown}), then if {var}: ... {use(var)}.")
    first, _ = _dims(dim)
    what = f'"{name}"' if name else "the value"
    return (f"{head} Give {what} its exact type where it is declared (var x: Sprite{first} = ..., or your script's "
            f"class_name), or cast once: var x := {name or 'value'} as Type, then if x: ... {use('x')}.")


def _func_returns_value(code_lines: list[str], fname: str) -> bool | None:
    """Whether function `fname` in the code has a `return <value>`; None when the function isn't found."""
    start = None
    for i, ln in enumerate(code_lines):
        if re.match(rf"^\s*(static\s+)?func\s+{re.escape(fname)}\s*\(", ln):
            start = i
            break
    if start is None:
        return None
    indent = len(code_lines[start]) - len(code_lines[start].lstrip())
    for ln in code_lines[start + 1:]:
        if ln.strip() and not ln.lstrip().startswith("#") and len(ln) - len(ln.lstrip()) <= indent:
            break
        if re.match(r"^\s*return\s+\S", ln):
            return True
    return False


def _split_types(need: str) -> list[str]:
    """Godot lists several accepted types as 'float", "bool", or "int' inside one pair of quotes: ["float", "bool",
    "int"]."""
    return [x for x in re.split(r'"\s*,\s*(?:or\s+)?"|"\s+or\s+"', need) if x.strip()]


def hint_for(code: str, message: str, line_text: str = "", code_lines: list[str] | None = None,
             base: str | None = None) -> str:
    """A plain-English fix for one warning, using the line it is on when that helps ("give this variable a type:
    var speed: float = 5.0"). `code_lines` (the whole script) lets the hint look up where a value was declared;
    `base` (the class the script extends, when it has no extends line) picks 2D or 3D types, which are otherwise read
    from the script."""
    _, parts = warning_code(message)
    msg = message.removesuffix(TREATED_AS_ERROR)
    dim = None
    if code_lines is not None or base:
        from .godot_lint import dimension
        dim = dimension("\n".join(code_lines or []), base)
    first, other = _dims(dim)
    node_t = f"Node{first}"
    if code == "UNTYPED_DECLARATION":
        what, name = (parts + ("", ""))[:2]
        if "()" in msg and "return type" in msg:
            ret = None
            if name in _ENGINE_VOID:
                ret = "void"
            elif code_lines is not None:
                rv = _func_returns_value(code_lines, name)
                ret = "void" if rv is False else None
            if ret:
                return f"Add a return type: func {name}(...) -> {ret}:"
            return f"Add a return type: func {name}(...) -> float: (the type it returns; -> void if it returns nothing)."
        if what == "Parameter":
            t = _dim_type(_PARAM_TYPES.get(name, "Type"), dim)
            if t == "Type":
                return f"Give the parameter a type: {name}: Type (float, int, Vector{first[0]}, {node_t}...)."
            return f"Give the parameter a type: {name}: {t}."
        if "iterator" in what:
            return f"Type the loop variable: for {name}: int in ... (or loop over a typed Array[...])."
        pre, rhs = _decl(line_text, name)
        t = _guess_type(rhs) if rhs else None
        kw = pre or ("const" if what == "Constant" else "var")
        if rhs and rhs.strip():
            shown = rhs.strip()
            if len(shown) > 40:
                shown = shown[:37] + "..."
            node = bool(re.match(r"^(\$|%|get_node\s*\()", shown))
            if node and t and t != "Node":
                return (f'Give "{name}" the node\'s class: {kw} {name}: {t} = {shown} (:= would only know it as Node, so '
                        f'every use of it would be unchecked).')
            if t and t != "Node":
                return f'Give "{name}" a type: {kw} {name}: {t} = {shown}, or let Godot infer it: {kw} {name} := {shown}'
            if t == "Node":
                also = f" or Node{other}" if other else ""
                return (f'Give "{name}" the node\'s class: {kw} {name}: {node_t} = {shown} (use the real class{also}: '
                        f'Camera{first}, Sprite{first}...). Avoid "as": a wrong node type should be an error, not null.')
            return f'Give "{name}" a type: {kw} {name}: Type = {shown}, or infer it with := when the value\'s type is known.'
        return f'Give "{name}" a type: {kw} {name}: float (or int, Vector{first[0]}, {node_t}...).'
    if code == "INFERRED_DECLARATION":
        name = (parts + ("", ""))[1]
        pre, rhs = _decl(line_text, name)
        t = _guess_type(rhs) if rhs else None
        return (f"Write the type out instead of :=: {pre or 'var'} {name}: {t or 'Type'} = ..."
                f" (this check was asked to forbid inferred types).")
    if code == "UNSAFE_PROPERTY_ACCESS":
        prop, typ = (parts + ("", ""))[:2]
        return _access_hint(prop, typ, line_text, code_lines, dim, method=False)
    if code == "UNSAFE_METHOD_ACCESS":
        meth, typ = (parts + ("", ""))[:2]
        return _access_hint(meth, typ, line_text, code_lines, dim, method=True)
    if code == "UNSAFE_CAST":
        t = (parts + ("",))[0]
        conv = f" (and {t}(value) is not either)" if re.fullmatch(r"[a-z]\w*|String|StringName|Vector[234]i?|Color", t) else ""
        return (f'The value is untyped (Variant), so "as {t}" is not checked{conv}. Put it in a typed variable instead: '
                f'var x: {t} = value (Godot checks the type when it runs), or type it where it comes from (a typed '
                f'Array[{t}], a function that returns {t}).')
    if code == "UNSAFE_CALL_ARGUMENT":
        n, kind, fn, need, have = (parts + ("",) * 5)[:5]
        types = _split_types(need) or [need]
        t0 = types[0]
        need_words = f'"{t0}"' if len(types) == 1 else \
            "one of " + ", ".join(f'"{x}"' for x in types[:-1]) + f' or "{types[-1]}"'
        if have == "Variant":
            builtin = bool(re.fullmatch(r"[a-z]\w*|String|StringName|Vector[234]i?|Color", t0))
            neither = f'{t0}(x) and "x as {t0}" don\'t help' if builtin else f'"x as {t0}" doesn\'t help'
            return (f'Argument {n} of {fn}() must be {need_words} but the value is untyped (Variant). Put it in a typed '
                    f'variable first: var value: {t0} = ..., then pass value. ({neither}: Godot still can\'t check a '
                    f'Variant.) Values read from a Dictionary, an untyped Array or get() are Variant.')
        return (f'Argument {n} of {fn}() must be {need_words} but Godot only knows the value as "{have}". Cast it once: '
                f'var value := x as {t0}, then if value: pass value (or declare the variable as {t0}).')
    if code == "UNSAFE_VOID_RETURN":
        return "Call the function on its own line, then write a bare return."
    if code == "RETURN_VALUE_DISCARDED":
        fn = (parts + ("",))[0]
        return (f'Use what {fn}() returns, or put @warning_ignore("return_value_discarded") on the line above when '
                f'ignoring it is intended.')
    if code in ("UNUSED_VARIABLE", "UNUSED_LOCAL_CONSTANT"):
        name = (parts + ("",))[0]
        return f'Remove "{name}", or rename it "_{name}" if it is there on purpose.'
    if code == "UNUSED_PRIVATE_CLASS_VARIABLE":
        return "Remove the variable, or use it."
    if code == "UNUSED_PARAMETER":
        name, fn = (parts + ("", ""))[:2]
        return (f'Rename the parameter "_{name}" (func {fn}(_{name}: ...)) when the function must take it but doesn\'t '
                f'use it, or use it.')
    if code == "UNUSED_SIGNAL":
        name = (parts + ("",))[0]
        return f"Emit it where it happens ({name}.emit()), or remove it if nothing uses it."
    if code == "SHADOWED_VARIABLE":
        name = (parts + ("", ""))[1]
        return f'Rename the local "{name}": it hides the class member of the same name.'
    if code == "SHADOWED_VARIABLE_BASE_CLASS":
        name = (parts + ("", ""))[1]
        base = parts[-1] if parts else "the base class"
        return f'Rename the local "{name}" (e.g. my_{name}): "{name}" is already a property of {base}, and the local hides it.'
    if code == "SHADOWED_GLOBAL_IDENTIFIER":
        name = (parts + ("", ""))[1]
        return f'Rename "{name}": it hides a built-in Godot name.'
    if code == "UNREACHABLE_CODE":
        return "Remove the code after return, or move the return to the end."
    if code == "UNREACHABLE_PATTERN":
        return "Move the wildcard (_) or binding pattern to the end of the match."
    if code == "STANDALONE_EXPRESSION":
        return "This line computes a value and throws it away: assign it, return it, or remove it."
    if code == "STANDALONE_TERNARY":
        return "Use an if/else statement, or assign the ternary's result."
    if code == "INCOMPATIBLE_TERNARY":
        return "Make both branches of the ternary the same type."
    if code == "STATIC_CALLED_ON_INSTANCE":
        return "Call the static function on its class: ClassName.function()."
    if code == "REDUNDANT_AWAIT":
        return "Remove await: the expression is not a coroutine or a signal."
    if code == "MISSING_AWAIT":
        return "Add await if the rest of the code needs the coroutine to have finished."
    if code in ("ASSERT_ALWAYS_TRUE", "ASSERT_ALWAYS_FALSE"):
        return "Assert something that can actually change at runtime."
    if code == "INTEGER_DIVISION":
        return ("Both sides are ints, so the result is rounded down: write 5.0 / 2 or float(a) / b for a fraction, "
                "or put @warning_ignore(\"integer_division\") above it when that is intended.")
    if code == "NARROWING_CONVERSION":
        return "Convert explicitly: int(x), roundi(x) or floori(x)."
    if code in ("INT_AS_ENUM_WITHOUT_CAST", "INT_AS_ENUM_WITHOUT_MATCH"):
        return "Use the enum member (State.IDLE), or cast on purpose: value as State."
    if code == "ENUM_VARIABLE_WITHOUT_DEFAULT":
        return "Give it a default member: var state: State = State.IDLE."
    if code == "DEPRECATED_KEYWORD":
        return "Use the replacement keyword the message names."
    if code.startswith("CONFUSABLE_TEMPORARY"):
        return "Copy the value into a variable, change it, then assign it back to the property."
    if code.startswith("CONFUSABLE_"):
        return "Rename it, or declare it before it is used, so it can't be mistaken for another name."
    if code == "INFERENCE_ON_VARIANT":
        return "The value is untyped (Variant), so := can't infer a type: write it, var x: float = ..."
    if code == "NATIVE_METHOD_OVERRIDE":
        return "Rename the method: the engine never calls a script's version of a native method."
    if code == "GET_NODE_DEFAULT_WITHOUT_ONREADY":
        vm = re.match(r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*var\s+(\w+)\s*(?::\s*([\w.]+))?\s*:?=\s*(.+?)\s*$", _masked(line_text))
        if vm:
            name, typ = vm.group(1), vm.group(2)
            rhs = line_text[vm.start(3):vm.end(3)].strip()
            if not typ:
                guess = _guess_type(rhs)
                typ = guess if guess and guess != "Node" else node_t
            return f"Add @onready: @onready var {name}: {typ} = {rhs} (nodes exist only once the scene is ready)."
        return (f"Add @onready: @onready var camera: Camera{first} = $Camera{first} (nodes exist only once the scene "
                f"is ready).")
    if code == "ONREADY_WITH_EXPORT":
        return "Use @export for a node set in the Inspector, or @onready for a fixed path, not both."
    if code == "ONREADY_WITH_CAST":
        return f"Type the variable instead of using as: @onready var camera: Camera{first} = $Camera{first}."
    if code in ("MISSING_TOOL", "REDUNDANT_STATIC_UNLOAD", "EMPTY_FILE"):
        return "See the message."
    return "See Godot's message."


# ====================================================================================================== checking


def _classify(perrs: list[dict], prep: dict, table: dict[str, int], code_lines: list[str],
              given_lines: list[str]) -> tuple[list[dict], list[dict]]:
    """Godot's errors for one script -> (errors that fail the check, every warning). Lines are mapped back to the
    code as given. A warning in a line Periscope added (the `extends` line, or the wrapper of a fragment: its trailing
    `pass` becomes unreachable when the fragment ends in `return`) keeps line None, is marked "in_added_code" and is
    only listed: code Periscope wrote never fails the check."""
    base = prep.get("extends_added")
    errors: list[dict] = []
    warnings: list[dict] = []
    seen: set = set()
    for e in perrs:
        msg = e["message"]
        line = _g._map_line(e.get("line"), prep["map"])
        if msg.endswith(TREATED_AS_ERROR):
            clean = msg.removesuffix(TREATED_AS_ERROR)
            code, _ = warning_code(clean)
            key = (line, clean)
            if key in seen:
                continue
            seen.add(key)
            setting = setting_name(code)
            # A warning Godot reported but whose name is unknown: it was written as 2, so something asked for it.
            level = table.get(setting, 2) if setting else 2
            if setting and level == 0:      # can't happen (ignored ones are written as 0); kept for safety
                continue
            text = given_lines[line - 1] if line and 0 < line <= len(given_lines) else ""
            added = e.get("line") is not None and line is None
            if added:
                level = 1       # Periscope's own wrapper: listed, never failed on
            w = {"line": line, "code": code, "message": clean, "level": "error" if level == 2 else "warning",
                 "hint": hint_for(code, clean, text, code_lines, base), "setting": setting}
            if added:
                w["in_added_code"] = True
                w["hint"] += " (This is in code Periscope added around the snippet, so it doesn't count.)"
            warnings.append(w)
            if level == 2:
                errors.append({"line": line, "message": clean, "kind": "warning", "code": code, "hint": w["hint"]})
            continue
        rec = {"line": line, "message": msg, "kind": e["kind"]}
        if e.get("line") is not None and line is None:
            rec["in_added_code"] = True
        h = _g._hint(msg)
        if h:
            rec["hint"] = h
        errors.append(rec)
    return errors, warnings


def _result(code: str, prep: dict, perrs: list[dict], run_code, timed_out: bool, seconds, raw: str,
            table: dict[str, int], level: str, version: str, loaded: bool | None) -> dict:
    given = textwrap.dedent(code.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
    errors, warnings = _classify(perrs, prep, table, prep["text"].split("\n"), given)
    real = [e for e in perrs if not e["message"].endswith(TREATED_AS_ERROR)]
    if timed_out:
        errors.append({"line": None, "kind": "timeout",
                       "message": "Godot didn't finish checking this script in time (a static initialiser that never ends?)"})
    elif loaded is False and not real and not warnings:
        errors.append({"line": None, "kind": "load",
                       "message": f"Godot couldn't load this script but printed no error for it (exit code {run_code})"})
    res = {"ok": not errors, "errors": errors, "warnings": warnings, "raw": raw, "unresolved": [],
           "godot3": _g.godot3_idioms(code), "extends_added": prep["extends_added"], "fragment": prep["fragment"],
           "timed_out": timed_out, "exit_code": run_code, "seconds": seconds,
           "strict": _strict_info(level, table, version)}
    if prep["extends_added"] or prep["fragment"]:
        res["script"] = prep["text"]
    return res


def _not_checked(code: str, level: str, table: dict, errors: list[dict]) -> dict:
    return {"ok": False, "errors": errors, "warnings": [], "raw": "", "unresolved": [],
            "godot3": _g.godot3_idioms(code or ""), "extends_added": None, "fragment": False, "timed_out": False,
            "exit_code": None, "seconds": 0, "strict": _strict_info(level, table)}


def _precheck(code: str, level: str, table: dict, allow_risky: bool) -> dict | None:
    """A result for code that isn't sent to Godot (empty, or risky), else None."""
    if not (code or "").strip():
        return _not_checked(code, level, table, [{"line": None, "message": "No code to check.", "kind": "empty"}])
    risky = [] if allow_risky else _g._refuse_risky(code)
    if risky:   # the same entries and words as godot.check_script's refusals (a risky call, a file outside)
        return _not_checked(code, level, table, _g._refused(code, risky)["errors"])
    return None


def check_strict(code: str, godot: str | None = None, extends_hint: str | None = None,
                 timeout: float = _g.DEFAULT_TIMEOUT, level: str = DEFAULT_LEVEL, settings: dict | None = None,
                 fragment=False, allow_risky: bool = False) -> dict:
    """Does Godot accept this script with typing (and, at level "all", most warnings) enforced?

    Returns check_script's result ({"ok", "errors", "raw", "godot3", "extends_added", "fragment", "timed_out",
    "exit_code", "seconds", "script"?}) plus:

    - "warnings": [{"line", "code" (Godot's name, e.g. "UNTYPED_DECLARATION"), "message", "level" ("error": it fails
      the check at this level, "warning": listed only), "hint", "setting"}] — every warning Godot reported.
    - "strict": {"level", "fail_on", "listed", "ignored", "project_settings" (what was written into project.godot),
      "version"}.

    "errors" holds Godot's real errors and the warnings that fail at this level (kind "warning", with "code" and
    "hint"); "ok" is True when it is empty. Line numbers are lines of `code` as given. `extends_hint`, `fragment` and
    `allow_risky` work as in godot.check_script; `settings` changes single warnings on top of `level`.

    "exit_code" is Godot's own: 1 whenever Godot printed any warning, even a listed one, because listed warnings are
    raised as errors so that Godot prints them. Read "ok", not the exit code."""
    table = strict_settings(level, settings)
    pre = _precheck(code, level, table, allow_risky)
    if pre:
        return pre
    binary = _g._godot(godot)
    version = _g._probe(binary) or "unknown"
    prep = _g._prepare(code, extends_hint, fragment)
    with _g._Project() as proj:
        proj.write("project.godot", project_godot(table))
        proj.write("x.gd", prep["text"])
        run = _g._run([binary, "--headless", "--path", str(proj.dir), "--check-only", "--script", "res://x.gd"],
                      proj, timeout)
    perrs = [e for e in _g.parse_errors(run["output"]) if e["file"] == "res://x.gd" and e["kind"] != "load"]
    loaded = None if run["timed_out"] else run["code"] == 0
    return _result(code, prep, perrs, run["code"], run["timed_out"], run["seconds"], _g._raw(run["output"]), table,
                   level, version, loaded)


# The batch loader runs inside the strict project too, so it is written to pass every warning at level 2. Like
# godot.check_many's loader it never calls a method on a loaded script (GDScript can send such a call to the script's
# own function of that name: see godot._BATCH), so `scr != null` and the errors Godot prints decide.
_BATCH_HEAD = """extends SceneTree
# Periscope: load each script in turn; Godot prints its errors and warnings with the script's res:// path.


func _initialize() -> void:
@CALLS@\tquit(0)


func _check(i: int) -> void:
\tprint("PERISCOPE_START %d" % i)
\tvar res: Resource = load("res://s%d.gd" % i)
\tvar scr: Script = res as Script
\tvar ok: bool = scr != null
\tprint("PERISCOPE_CHECKED %d %d" % [i, 1 if ok else 0])
"""


def batch_script(indices: list[int]) -> str:
    """The SceneTree script that loads res://s<i>.gd for each index in turn (fully typed, so it is clean under every
    warning at level 2)."""
    return _BATCH_HEAD.replace("@CALLS@", "".join(f"\t_check({int(i)})\n" for i in indices))


def check_many_strict(codes: list[str], godot: str | None = None, extends_hint: str | None = None,
                      timeout: float = _g.DEFAULT_TIMEOUT, level: str = DEFAULT_LEVEL, settings: dict | None = None,
                      fragment=False, allow_risky: bool = False) -> list[dict]:
    """check_strict for many scripts in one Godot run (one strict project; a small typed SceneTree script loads
    each in turn and its errors and warnings are picked out by its res:// path). One result per code, in order.
    Scripts with load-time code and scripts with risky calls go in separate projects (godot.batch_groups), checked
    one after the other, as godot.check_many does.

    If that run hangs or crashes part-way, the scripts it didn't finish are checked one by one with check_strict,
    so one bad script never takes the others with it. `timeout` is per script: the run is stopped when that long
    passes with no script started or finished (godot._batch_watch), and at once when the loader itself hits a script
    error, which fails the script it was loading (as in godot.check_many)."""
    codes = list(codes)
    table = strict_settings(level, settings)
    results: list[dict | None] = [None] * len(codes)
    preps: dict[int, dict] = {}
    for i, c in enumerate(codes):
        pre = _precheck(c, level, table, allow_risky)
        if pre:
            results[i] = pre
        else:
            preps[i] = _g._prepare(c, extends_hint, fragment)
    pending = sorted(preps)
    if not pending:
        return results  # type: ignore[return-value]
    binary = _g._godot(godot)
    version = _g._probe(binary) or "unknown"
    # Scripts with code that runs as they load never share a project with scripts that make risky calls
    # (godot.batch_groups): in one project the first could load the second by its res:// name and call it while
    # Godot only checks them. The groups run one after another, each in a throwaway project of its own.
    for group in _g.batch_groups({i: preps[i]["text"] for i in pending}):
        with _g._Project() as proj:
            proj.write("project.godot", project_godot(table))
            for i in group:
                proj.write(f"s{i}.gd", preps[i]["text"])
            proj.write(_g._BATCH_FILE, batch_script(group))
            watch, markers = _g._batch_watch(_g._BATCH_FILE)
            run = _g._run([binary, "--headless", "--path", str(proj.dir), "--script", f"res://{_g._BATCH_FILE}"],
                          proj, timeout + _g.BATCH_SECONDS_PER_SCRIPT * len(group), watch=watch, watch_for=markers,
                          stall=timeout)
        out = run["output"]
        errors = _g.parse_errors(out)
        own = [e for e in errors if e["file"] == f"res://{_g._BATCH_FILE}" and e["kind"] != "load"]
        if own and not run["stopped"]:      # the loader itself was refused: never blame the scripts for it
            raise _g.GodotError("Periscope's strict batch loader didn't load on this Godot: " +
                                "; ".join(f"line {e['line']}: {e['message']}" for e in own[:3]))
        checked = {int(a): b == "1" for a, b in re.findall(r"^PERISCOPE_CHECKED (\d+) ([01])\s*$", out, re.M)}
        started = [int(x) for x in re.findall(r"^PERISCOPE_START (\d+)[ \t]*$", out, re.M)]
        stuck = [i for i in started if i not in checked and i in preps]
        if run["stopped"] and stuck:
            # The loader itself hit a script error while loading this script: the error is this script's.
            i = stuck[0]
            mine = [e for e in errors if e["file"] == f"res://s{i}.gd" and e["kind"] != "load"]
            res = _result(codes[i], preps[i], mine, run["code"], False, run["seconds"],
                          _g._raw("\n".join(_g._section(out, i))), table, level, version, None)
            res["errors"].append({"line": None, "kind": "load",
                                  "message": "Godot hit an error in Periscope's loader while loading this script"
                                             + (f" ({own[-1]['message']})" if own else "")})
            res["ok"] = False
            results[i] = res
        per_script = round(run["seconds"] / max(1, len(checked) + 1), 2)
        for i in group:
            if i in checked:
                mine = [e for e in errors if e["file"] == f"res://s{i}.gd" and e["kind"] != "load"]
                # An @abstract class loads like any other (it can't be instantiated, but the loader doesn't ask); an
                # earlier loader asked, so one without an error of its own is still counted as loaded either way.
                loaded = checked[i] or ("@abstract" in preps[i]["text"] and not mine)
                results[i] = _result(codes[i], preps[i], mine, 0, False, per_script,
                                     _g._raw("\n".join(_g._section(out, i))), table, level, version, loaded)
    for i in pending:
        if results[i] is None:       # not reached (a hang or crash in an earlier script, or this one)
            results[i] = check_strict(codes[i], godot=binary, extends_hint=extends_hint, timeout=timeout,
                                      level=level, settings=settings, fragment=fragment, allow_risky=True)
    return results  # type: ignore[return-value]


def summary(result: dict) -> str:
    """One line for a strict result: 'typed: 3 errors (UNTYPED_DECLARATION ×2, UNSAFE_PROPERTY_ACCESS), 1 warning'."""
    level = result.get("strict", {}).get("level", "?")
    errs = result.get("errors", [])
    warns = [w for w in result.get("warnings", []) if w.get("level") == "warning"]
    if result.get("ok"):
        head = f"{level}: passed"
    else:
        from collections import Counter
        kinds = Counter(e.get("code") or e.get("kind") for e in errs)
        parts = [f"{k} ×{n}" if n > 1 else str(k) for k, n in kinds.most_common()]
        head = f"{level}: {len(errs)} error(s) ({', '.join(parts)})"
    return head + (f", {len(warns)} warning(s) listed" if warns else "")
