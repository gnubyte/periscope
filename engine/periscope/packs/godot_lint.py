"""Fast static checks for GDScript habits that Godot accepts, or that only fail later, and that make games wrong.

Godot is the judge of whether a script loads (godot.check_script) and what it does (godot.run_task). Many mistakes
models make in Godot 4 load fine and even pass a short test: a smoothing `lerp(x, target, 0.1)` that runs twice as
fast at 120 fps, `$Sprite2D` looked up 60 times a second, 2D "up" as +Y, `connect("pressed", self, "_on_pressed")`
from Godot 3. `lint(code)` finds them in milliseconds, without Godot, and says why each matters and how to fix it.

    from periscope.packs import godot_lint

    for f in godot_lint.lint(code):
        print(f["line"], f["severity"], f["rule"], f["message"])
        print("   fix:", f["hint"])
    godot_lint.RULES["lerp_without_delta"]["why"]      # the reason behind a rule
    godot_lint.lint_pack(pack)                          # every sample and behaviour in a pack, findings recorded
    godot_lint.dimension(code)                          # "2d", "3d" or None, as the rules read it

Every finding is {"line", "rule", "severity", "message", "hint"}. Severities:

- "error": wrong in Godot 4: Godot 3 API that Godot 4 rejects or that does nothing, or a sign mistake that makes
  the game move the wrong way (2D up as +Y, gravity pulling up).
- "warning": works, but is frame-rate dependent, fragile, or likely to break later.
- "info": worth knowing, often fine (untyped signatures, +Z as forward, calling into the parent).

The rules (RULES has the full reasons):

- node_lookup_in_process: get_node()/$Path inside _process/_physics_process: a lookup every frame and a path
  repeated through the code; cache it once with @onready.
- godot3_connect: connect("signal", obj, "method") is Godot 3; Godot 4 refuses it.
- string_connect: connect("signal", Callable(self, "m")) works, but signal.connect(m) lets Godot check the names.
- absolute_node_path: "/root/Main/Player" paths break when the scene tree changes.
- get_parent_call: get_parent().something(): children reaching up. Signal up, call down.
- await_in_process: await in _process/_physics_process starts a new coroutine every frame.
- raw_key_polling: Input.is_key_pressed(KEY_W) / event.keycode == KEY_W instead of Input Map actions.
- movement_without_delta: position += velocity in _process: speed tied to the frame rate.
- lerp_without_delta: x = lerp(x, target, 0.1) every frame: smoothing tied to the frame rate.
- velocity_without_move: a CharacterBody sets velocity but never calls move_and_slide().
- move_and_slide_args: move_and_slide(velocity, Vector3.UP) is Godot 3.
- body_physics_in_process: move_and_slide() in _process instead of _physics_process.
- forward_plus_z: basis.z (or Vector3(0, 0, 1), or atan2(dir.x, dir.z)) used as forward; Godot's forward is -Z.
  Info only: +Z is right for a model whose front faces +Z (Vector3.MODEL_FRONT).
- up_is_plus_y_2d: in 2D, +Y is DOWN the screen. get_axis("move_down", "move_up") for y, a positive y velocity on
  jump. Only movement is judged (velocity, direction/input locals, the node's own position): squash-and-stretch
  scale, offsets and other nodes' positions are not, nor blocks for a released (`not ...pressed`) jump, nor gravity
  applied while jump is held (a glide or a variable-height jump).
- gravity_sign: gravity subtracted in 2D (where it must be added) or added with the wrong sign in 3D.
- free_in_tree: free() on nodes in the tree (use queue_free()), especially in physics callbacks.
- physics_callback_state: disabling a CollisionShape, changing monitoring or removing a child inside a
  body_entered-style callback; Godot refuses it during the physics flush (use set_deferred / call_deferred).
- change_scene_godot3: get_tree().change_scene("...") is Godot 3 (change_scene_to_file / change_scene_to_packed). A
  script's own change_scene() and calls on other objects (a scene-manager autoload) don't count.
- godot3_syntax: other Godot 3 habits (onready var, export var, yield, setget, deg2rad, renamed classes...), found
  by godot.godot3_idioms plus a few API names it doesn't cover. A renamed class is an error only where it is used as
  a type (extends, `: T`, `-> T`, is/as, T.new(), T.member); node names in $Path / %Name / ^"NodePath" are free-form
  in Godot 4 and never count, nor names the script defines itself.
- untyped_function: func f(a, b): without types (info); see godot_strict for Godot's own typed checking.

How it reads code: comments and the insides of strings are blanked first (so "get_node" in a comment or a string
never matches), lines are joined into statements (brackets and backslashes), functions and their nested blocks are
found by indentation, and `delta` is followed through local variables (`var step := SPEED * delta` makes `step`
count as using delta). Rules fire on patterns that are wrong in nearly every real script, and stay quiet when the
code is ambiguous: a low false-positive rate matters more than catching everything. Godot is still the judge;
lint is a fast first opinion that also explains itself.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .extract import _count, _note, _report
from .pack import now_iso

LINT_VERSION = 2
SEVERITIES = ("error", "warning", "info")
_SEV_ORDER = {s: i for i, s in enumerate(SEVERITIES)}

RULES: dict[str, dict] = {
    "node_lookup_in_process": {
        "severity": "warning", "title": "Node lookup every frame",
        "why": "get_node() and $Path search the scene tree by name each time they run. Inside _process or "
               "_physics_process that is 60+ lookups a second for a node that never changes, and the path string is "
               "repeated wherever it is used, so renaming the node breaks every copy. An @onready variable looks it "
               "up once, gives it a type Godot can check, and keeps the path in one place.",
        "fix": "@onready var sprite: Sprite2D = $Sprite2D at the top, then use sprite in _process."},
    "godot3_connect": {
        "severity": "error", "title": "Godot 3 connect()",
        "why": "Godot 3 connected signals with connect(\"signal\", target, \"method\"). Godot 4's connect takes a "
               "Callable, so the three-argument string form is a parse or runtime error.",
        "fix": "button.pressed.connect(_on_button_pressed)"},
    "string_connect": {
        "severity": "info", "title": "Signal connected by name",
        "why": "connect(\"pressed\", Callable(self, \"_on_pressed\")) works in Godot 4, but both names are strings, so a "
               "typo is only found when the signal fires. button.pressed.connect(_on_pressed) names the signal and "
               "the method as code: Godot checks both while parsing, and editors can follow them.",
        "fix": "button.pressed.connect(_on_pressed)"},
    "absolute_node_path": {
        "severity": "warning", "title": "Absolute /root/ node path",
        "why": "A path like \"/root/Main/World/Player\" hard-codes the whole scene tree. It breaks when a scene is "
               "renamed, nested differently, or run on its own (F6), and it hides the dependency. Pass the node in "
               "(@export var player: Node3D), find it by group (get_tree().get_first_node_in_group(\"player\")), or "
               "use signals. A single segment (\"/root/GameState\") is usually an autoload: refer to it by its name.",
        "fix": "@export var player: CharacterBody3D, or get_tree().get_first_node_in_group(\"player\")"},
    "get_parent_call": {
        "severity": "info", "title": "Reaching up to the parent",
        "why": "\"Signal up, call down\": a child that calls get_parent().method() only works under that one kind of "
               "parent, so the child scene can't be reused or tested alone. Emit a signal and let the parent "
               "connect to it; the parent already knows its children.",
        "fix": "signal died / died.emit() in the child; the parent does $Child.died.connect(_on_child_died)."},
    "await_in_process": {
        "severity": "warning", "title": "await inside _process/_physics_process",
        "why": "Godot calls _process every frame whether or not the previous call finished. With an await inside, "
               "each frame starts another paused copy of the function, so the code after the await runs many times "
               "over, late and out of order. Timed or step-by-step logic belongs in a Timer, a Tween, or a separate "
               "function called once.",
        "fix": "Start it once (from _ready or an input event): await get_tree().create_timer(0.5).timeout in its own "
               "function, or use a Timer node's timeout signal."},
    "raw_key_polling": {
        "severity": "warning", "title": "Raw key polling instead of Input Map actions",
        "why": "Input.is_key_pressed(KEY_W) and event.keycode == KEY_W hard-wire one key: no rebinding, no gamepad, "
               "and the wrong key on AZERTY keyboards. Input Map actions (Project Settings > Input Map) name what "
               "the player does; Input.is_action_pressed(\"move_forward\") and Input.get_vector(...) read them.",
        "fix": "Input.get_vector(\"move_left\", \"move_right\", \"move_forward\", \"move_back\")"},
    "movement_without_delta": {
        "severity": "warning", "title": "Movement not scaled by delta",
        "why": "_process runs once per rendered frame: 30 times a second on a slow laptop, 144 on a fast monitor. "
               "position += velocity there moves 4.8 times farther per second on the fast one. In _physics_process "
               "the step is tied to the physics tick rate instead of being a per-second value. Multiplying by delta "
               "(the seconds since the last call) makes speeds per second. (A CharacterBody's move_and_slide() "
               "already applies delta to velocity; don't also add velocity to position.)",
        "fix": "position += velocity * delta; velocity.y += gravity * delta; rotation.y += TURN_SPEED * delta"},
    "lerp_without_delta": {
        "severity": "warning", "title": "Frame-rate dependent smoothing",
        "why": "x = lerp(x, target, 0.1) every frame closes 10% of the gap per frame, so it settles twice as fast at "
               "120 fps as at 60. A weight of 1.0 - exp(-k * delta) closes the same share of the gap per second at "
               "any frame rate (k is the speed: about 5 to 20).",
        "fix": "x = lerp(x, target, 1.0 - exp(-SMOOTHING * delta))"},
    "velocity_without_move": {
        "severity": "warning", "title": "velocity set but never applied",
        "why": "On a CharacterBody2D/3D, velocity is only a property: nothing moves until move_and_slide() (or "
               "move_and_collide()) uses it. A script that sets velocity and never calls them leaves the body "
               "standing still. (Ignore this if another script calls move_and_slide() for this body.)",
        "fix": "Call move_and_slide() at the end of _physics_process, after setting velocity."},
    "move_and_slide_args": {
        "severity": "error", "title": "Godot 3 move_and_slide(velocity, ...)",
        "why": "Godot 3's move_and_slide(velocity, up, ...) took the velocity and returned the new one. In Godot 4 "
               "it takes no arguments: velocity, up_direction, floor_max_angle and floor_snap_length are properties "
               "of the body, and it returns a bool (whether it collided).",
        "fix": "velocity = direction * SPEED then move_and_slide() (no arguments, nothing assigned from it)."},
    "body_physics_in_process": {
        "severity": "warning", "title": "Body physics in _process",
        "why": "move_and_slide() and move_and_collide() belong in _physics_process, which runs in step with the "
               "physics engine at a fixed rate. In _process they run at the rendering rate: movement jitters, "
               "is_on_floor() flickers, and collisions depend on the frame rate.",
        "fix": "Move the velocity code and move_and_slide() into func _physics_process(delta: float) -> void:."},
    "forward_plus_z": {
        "severity": "info", "title": "+Z used as forward",
        "why": "Godot's forward is -Z (Vector3.FORWARD): a Camera3D looks along its -Z axis and look_at() points -Z "
               "at the target, so transform.basis.z points BACKWARD. Using basis.z (or Vector3(0, 0, 1), or "
               "atan2(dir.x, dir.z) for facing) as forward makes things walk or face backwards. It is right in one "
               "case: a model whose front faces +Z (Vector3.MODEL_FRONT, as many imported glTF characters do), so "
               "this is only a note.",
        "fix": "var forward := -global_transform.basis.z; facing: rotation.y = atan2(-dir.x, -dir.z)"},
    "up_is_plus_y_2d": {
        "severity": "error", "title": "2D up treated as +Y",
        "why": "In 2D (and in Control/UI), +Y points DOWN the screen. \"Up\" is negative Y: Vector2.UP is (0, -1), a "
               "jump sets velocity.y to a negative number, and Input.get_vector(left, right, up, down) / "
               "Input.get_axis(\"move_up\", \"move_down\") already give -1 for up. Mathematical habits (and 3D, where "
               "+Y is up) make characters move down when W is pressed and jump into the floor.",
        "fix": "Input.get_vector(\"move_left\", \"move_right\", \"move_up\", \"move_down\"); const JUMP_VELOCITY := -400.0"},
    "gravity_sign": {
        "severity": "error", "title": "Gravity pulls the wrong way",
        "why": "Gravity pulls toward +Y in 2D (down the screen) and toward -Y in 3D. In 2D it must be ADDED to "
               "velocity.y (velocity.y += gravity * delta); in 3D a positive gravity value is subtracted "
               "(velocity.y -= gravity * delta). get_gravity() returns the vector already pointing the right way, "
               "so velocity += get_gravity() * delta is right in both.",
        "fix": "velocity += get_gravity() * delta"},
    "free_in_tree": {
        "severity": "warning", "title": "free() instead of queue_free()",
        "why": "free() deletes a node immediately, even if Godot is in the middle of using it: during its own "
               "_physics_process, while emitting a signal, or while other code still holds it. queue_free() "
               "deletes it safely at the end of the frame. free() is for objects that are not in the scene tree.",
        "fix": "queue_free() (or body.queue_free())"},
    "physics_callback_state": {
        "severity": "warning", "title": "Physics state changed during a physics callback",
        "why": "body_entered / area_entered signals are emitted while Godot is flushing physics queries. Changing "
               "physics state right then (CollisionShape disabled, Area monitoring, removing a physics node) is "
               "refused with errors like \"Can't change this state while flushing queries\". Defer it to the end "
               "of the frame.",
        "fix": "$CollisionShape2D.set_deferred(\"disabled\", true); set_deferred(\"monitoring\", false); "
               "call_deferred(\"remove_child\", node)"},
    "change_scene_godot3": {
        "severity": "error", "title": "Godot 3 change_scene()",
        "why": "SceneTree.change_scene(path) and change_scene_to(packed) are Godot 3; Godot 4 renamed them to "
               "change_scene_to_file(path) and change_scene_to_packed(packed). A script's own change_scene() and a "
               "scene manager's (SceneTransition.change_scene(path), a common Godot 4 autoload) are not flagged.",
        "fix": "get_tree().change_scene_to_file(\"res://levels/level_2.tscn\")"},
    "godot3_syntax": {
        "severity": "error", "title": "Godot 3 syntax or API",
        "why": "Godot 3 keywords and names that Godot 4 removed or renamed (onready var -> @onready var, yield -> "
               "await, KinematicBody -> CharacterBody3D, deg2rad -> deg_to_rad...). Godot refuses most of them while "
               "parsing, but stops at the first; this lists all of them. A renamed class is an error only where it "
               "is used as a type (extends, `: T`, is/as, T.new()); node names such as $Head/RayCast never count, "
               "and names that might be your own (a class called Camera, a function called update) are warnings.",
        "fix": "Use the Godot 4 form given in each message."},
    "untyped_function": {
        "severity": "info", "title": "Untyped function signature",
        "why": "Typed parameters and return types (func move(dir: Vector2) -> void:) let Godot catch wrong calls "
               "while parsing, make autocompletion work, and run faster. godot_strict.check_strict(code) makes "
               "Godot itself refuse untyped code.",
        "fix": "func _physics_process(delta: float) -> void:"},
}

_PROCESS = ("_process", "_physics_process")
_NON_NODE = {"SceneTree", "MainLoop", "EditorScript", "Object", "RefCounted", "Resource", "EditorPlugin",
             "EditorImportPlugin", "EditorExportPlugin", "Node"}
_TOOLISH = {"SceneTree", "MainLoop", "EditorScript"}
_CALLBACK = re.compile(r"^_on_\w*(body|area)_(shape_)?(entered|exited)$")
_UI_2D = re.compile(r"(Control|Container|Panel|Button|Label|Rect|CanvasLayer|CanvasItem|LineEdit|TextEdit|CodeEdit|"
                    r"RichTextLabel|Slider|ProgressBar|ScrollBar|TabBar|MenuBar|Range|ItemList|^Tree|CheckBox|"
                    r"SpinBox|Popup\w*|Dialog|^Window|GraphNode|GraphEdit|Separator|Picker)$")
_RATE = re.compile(r"(?i)\b\w*(speed|velocity|vel)\w*\b")
_ACCEL = re.compile(r"(?i)\b\w*(grav|accel|friction|drag)\w*\b|\bget_gravity\s*\(")
_ONE_SHOT = re.compile(r"\bis_action_just_(pressed|released)\b|\bjust_(pressed|released)\b")
_MOVE_KEYS = {"W", "A", "S", "D", "UP", "DOWN", "LEFT", "RIGHT", "SPACE", "SHIFT", "CTRL", "Z", "Q", "E"}
_NUM = r"(?:\d+\.\d*|\.\d+|\d+)(?:e[-+]?\d+)?"


# ====================================================================================================== reading code


def _mask(code: str) -> tuple[str, list[tuple[int, int, str]]]:
    """`code` with comments and the insides of string literals replaced by spaces (quotes, newlines and every
    other character kept, so offsets and line numbers line up), plus the string literals found: [(start, end,
    value)], offsets of the content between the quotes."""
    out: list[str] = []
    strings: list[tuple[int, int, str]] = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c == "#":
            j = code.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        if c in "\"'":
            q = c * 3 if code.startswith(c * 3, i) else c
            out.append(q)
            i += len(q)
            start = i
            while i < n:
                if code[i] == "\\" and i + 1 < n:       # an escape: blank both characters, keep a newline
                    out.append(" ")
                    out.append("\n" if code[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if code.startswith(q, i):
                    break
                if len(q) == 1 and code[i] == "\n":      # an unclosed string ends at the line's end
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            strings.append((start, i, code[start:i]))
            if code.startswith(q, i):
                out.append(q)
                i += len(q)
            continue
        out.append(c)
        i += 1
    return "".join(out), strings


@dataclass
class _Stmt:
    line: int                 # 1-based line where the statement starts
    indent: int               # its indentation (tabs count as 4)
    text: str                 # masked text, lines joined with "\n", leading indentation removed
    orig: str                 # the same span of the original code
    parents: list = field(default_factory=list)      # enclosing block headers, outermost first
    header: bool = False      # ends with ":" (opens a block)
    func: "_Func | None" = None

    def line_at(self, offset: int) -> int:
        return self.line + self.text.count("\n", 0, max(0, offset))


@dataclass
class _Func:
    name: str
    line: int
    indent: int
    params: list              # [(name, type or None, default or None)]
    ret: str | None
    header: _Stmt
    body: list = field(default_factory=list)


def _indent_of(line: str) -> int:
    ws = line[:len(line) - len(line.lstrip(" \t"))]
    return ws.count(" ") + 4 * ws.count("\t")


def _depth_delta(text: str) -> int:
    return sum(text.count(c) for c in "([{") - sum(text.count(c) for c in ")]}")


def _split_top(text: str, sep: str) -> list[tuple[int, int]]:
    """Spans of `text` split on `sep` at bracket depth 0 (text is masked, so strings can't confuse it)."""
    spans, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            spans.append((start, i))
            start = i + 1
    spans.append((start, len(text)))
    return spans


def _header_colon(text: str) -> int | None:
    """Where a one-line compound statement's header ends (`if x: y` -> the colon), or None."""
    m = re.match(r"(if|elif|while|for|else)\b", text)
    if not m:
        return None
    kw = m.group(1)
    depth, after_in = 0, kw != "for"
    for i in range(m.end(), len(text)):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            if kw == "for" and text.startswith(" in ", i):
                after_in = True
            if ch == ":" and after_in and not text.startswith(":=", i):
                return i
    return None


def _func_colon(text: str) -> int | None:
    """The colon that ends a func header (after the parameter list and any -> type)."""
    m = re.match(r"(static\s+)?func\s+\w+\s*\(", text)
    if not m:
        return None
    depth = 0
    for i in range(m.end() - 1, len(text)):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            return i
    return None


def _statements(masked: str, orig: str) -> list[_Stmt]:
    """Logical statements: physical lines joined while brackets are open or a line ends with a backslash; `a; b`
    split; `if x: y` split into the header and its body (one indent deeper)."""
    mlines, olines = masked.split("\n"), orig.split("\n")
    raw: list[tuple[int, int, str, str]] = []
    i = 0
    while i < len(mlines):
        if not mlines[i].strip():
            i += 1
            continue
        start, indent = i, _indent_of(mlines[i])
        depth = _depth_delta(mlines[i])
        cont = mlines[i].rstrip().endswith("\\")
        j = i
        while (depth > 0 or cont) and j + 1 < len(mlines):
            j += 1
            depth += _depth_delta(mlines[j])
            cont = mlines[j].rstrip().endswith("\\")
        cut = len(mlines[start]) - len(mlines[start].lstrip(" \t"))
        text = "\n".join([mlines[start][cut:]] + mlines[start + 1:j + 1])
        otext = "\n".join([olines[start][cut:]] + olines[start + 1:j + 1])
        raw.append((start + 1, indent, text, otext))
        i = j + 1
    out: list[_Stmt] = []

    def add(line: int, indent: int, text: str, otext: str):
        lead = len(text) - len(text.lstrip())
        line += text[:lead].count("\n")
        text, otext = text[lead:], otext[lead:]
        if not text.strip():
            return
        stripped = text.rstrip()
        otext = otext[:len(stripped)]
        text = stripped
        cpos = _func_colon(text) if re.match(r"(static\s+)?func\b", text) else _header_colon(text)
        if cpos is not None and text[cpos + 1:].strip():
            head, body = text[:cpos + 1], text[cpos + 1:]
            out.append(_Stmt(line, indent, head, otext[:cpos + 1], header=True))
            off = cpos + 1 + (len(body) - len(body.lstrip()))
            add(line + text[:off].count("\n"), indent + 1, text[off:], otext[off:])
            return
        out.append(_Stmt(line, indent, text, otext, header=text.endswith(":")))

    for line, indent, text, otext in raw:
        for a, b in _split_top(text, ";"):
            add(line + text[:a].count("\n"), indent, text[a:b], otext[a:b])
    return out


def _params(text: str) -> list[tuple[str, str | None, str | None]]:
    out = []
    for a, b in _split_top(text, ","):
        p = text[a:b].strip()
        if not p:
            continue
        m = re.match(r"(\w+)\s*(?::\s*([^=]*?))?\s*(?::?=\s*(.*))?$", p, re.S)
        if not m:
            continue
        typ = m.group(2).strip() if m.group(2) else None
        if typ is None and re.match(r"\w+\s*:=", p):
            typ = "(inferred)"
        out.append((m.group(1), typ or None, m.group(3)))
    return out


class _Code:
    """A script read for linting: statements with their enclosing blocks, functions, constants and the class."""

    def __init__(self, code: str, base: str | None):
        self.orig = (code or "").replace("\r\n", "\n").replace("\r", "\n")
        self.masked, self.strings = _mask(self.orig)
        self.lines = self.orig.split("\n")
        self.stmts = _statements(self.masked, self.orig)
        self.funcs: list[_Func] = []
        stack: list[tuple[int, _Stmt]] = []
        cur_funcs: list[tuple[int, _Func]] = []
        for s in self.stmts:
            while stack and stack[-1][0] >= s.indent:
                stack.pop()
            while cur_funcs and cur_funcs[-1][0] >= s.indent:
                cur_funcs.pop()
            s.parents = [h for _, h in stack]
            s.func = cur_funcs[-1][1] if cur_funcs else None
            if s.func:
                s.func.body.append(s)
            m = re.match(r"(?:static\s+)?func\s+(\w+)\s*\((.*)\)\s*(?:->\s*([^:]+?))?\s*:$", s.text, re.S)
            if m:
                f = _Func(m.group(1), s.line, s.indent, _params(m.group(2)), (m.group(3) or "").strip() or None, s)
                self.funcs.append(f)
                cur_funcs.append((s.indent, f))
            if s.header:
                stack.append((s.indent, s))
        self.extends = None
        for s in self.stmts:
            m = re.match(r"(?:class_name\s+\w+\s+)?extends\s+([\w.]+|\"[^\"]*\"|'[^']*')", s.orig)
            if m and not s.parents:
                self.extends = m.group(1).strip("\"'")
                break
        self.base = self.extends or base
        self.consts: dict[str, float | None] = {}
        self.tunables: set[str] = set()      # consts and @export vars: the same every frame
        self.signs: dict[str, int] = {}      # names whose sign is known (gravity read from the project settings)
        pending_annots = ""      # annotations on a line of their own apply to the next declaration
        for s in self.stmts:
            if re.fullmatch(r"(@\w+(?:\([^)]*\))?\s*)+", s.text):
                pending_annots += " " + s.text
                continue
            m = re.match(r"((?:@\w+(?:\([^)]*\))?\s+)*)(?:static\s+)?(const|var)\s+(\w+)\s*(?::\s*[\w.\[\]]*\s*)?(?::?=\s*(.+))?$",
                         s.text, re.S)
            annots, pending_annots = pending_annots, ""
            if not m:
                continue
            kind, name = m.group(2), m.group(3)
            annots += m.group(1) or ""
            rhs = s.orig[m.start(4):m.end(4)].strip() if m.group(4) else ""
            value = _number(rhs)
            if kind == "const":
                self.consts[name] = value
                self.tunables.add(name)
            elif "@export" in annots:
                self.tunables.add(name)
                if value is not None:
                    self.consts.setdefault(name, value)
            elif value is not None and s.func is None:
                self.consts.setdefault(name, value)
            if re.match(r'ProjectSettings\.get_setting\s*\(\s*"physics/[23]d/default_gravity"', rhs) or \
                    re.match(r"get_gravity\s*\(\s*\)\s*\.\s*length\s*\(", rhs):
                self.signs[name] = 1
        self.dim = _dim_of(self.base, self.masked)


def _dim_of(base: str | None, masked: str) -> str | None:
    """"2d" / "3d" from the class a script extends, else from which of Vector2/Vector3 (and friends) it uses; None
    when it can't tell."""
    b = base or ""
    if b.endswith("2D") or _UI_2D.search(b):
        return "2d"
    if b.endswith("3D"):
        return "3d"
    n2 = len(re.findall(r"\b(Vector2i?|Node2D|Sprite2D|CharacterBody2D|Rect2|Transform2D)\b", masked))
    n3 = len(re.findall(r"\b(Vector3i?|Node3D|Basis|Transform3D|CharacterBody3D|Camera3D)\b", masked))
    if n2 and not n3:
        return "2d"
    if n3 and not n2:
        return "3d"
    return None


def dimension(code: str, base: str | None = None) -> str | None:
    """Whether a script is 2D or 3D: "2d", "3d", or None when it can't tell. Read from its `extends` line (or
    `base` when it has none: a snippet), else from the Vector2/Vector3-style names it uses. godot_strict uses it to
    give 2D scripts 2D hints (Node2D, Area2D, PhysicsDirectBodyState2D)."""
    masked, _ = _mask((code or "").replace("\r\n", "\n").replace("\r", "\n"))
    m = re.search(r"^[ \t]*(?:class_name[ \t]+\w+[ \t]+)?extends[ \t]+([\w.]+)", masked, re.M)
    return _dim_of(m.group(1) if m else base, masked)


def _number(expr: str) -> float | None:
    m = re.fullmatch(rf"\s*([-+]?)\s*({_NUM})\s*", expr or "", re.I)
    if not m:
        return None
    v = float(m.group(2))
    return -v if m.group(1) == "-" else v


def _args(text: str, open_pos: int) -> tuple[list[tuple[int, int]], int]:
    """Top-level argument spans of the call whose "(" is at open_pos, and the position of its ")"."""
    depth, start, spans = 0, open_pos + 1, []
    for i in range(open_pos, len(text)):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                if text[start:i].strip() or spans:
                    spans.append((start, i))
                return spans, i
        elif ch == "," and depth == 1:
            spans.append((start, i))
            start = i + 1
    return spans, len(text)


_RECEIVER_MAX = 300       # a receiver longer than this is never one a rule cares about; bounds every backward walk


def _tail(text: str, pos: int, n: int = 80) -> str:
    """The `n` characters before `pos`: what a "...$" regex needs to look at, without searching (and slicing) the
    whole prefix again for every match on a long line."""
    return text[max(0, pos - n):pos]


def _receiver(text: str, orig: str, pos: int) -> str:
    """The object a method is called on: for `$Button.connect(` at pos -> "$Button" ("" when called on self).
    Walks back over names, dots, $ / % paths, strings and balanced brackets (at most _RECEIVER_MAX characters)."""
    j = pos
    while j > 0 and text[j - 1] in " \t":
        j -= 1
    if j == 0 or text[j - 1] != ".":
        return ""
    end = j - 1
    k = end
    depth = 0
    lo = max(0, end - _RECEIVER_MAX)
    while k > lo:
        ch = text[k - 1]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and not (ch.isalnum() or ch in "_.$%/\"' "):
            break
        elif depth == 0 and ch == " " and not text[k - 2:k - 1] in ("$", "%"):
            break
        k -= 1
    return orig[k:end].strip()


def _is_str(masked_arg: str) -> bool:
    return bool(re.fullmatch(r"\s*[&^]?(\"[^\"\n]*\"|'[^'\n]*')\s*", masked_arg))


def _str_value(orig_arg: str) -> str:
    return orig_arg.strip().lstrip("&^").strip()[1:-1]


def _norm(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "").removeprefix("self.")


def _mentions(expr: str, names: set[str]) -> bool:
    return any(re.search(rf"\b{re.escape(n)}\b", expr) for n in names)


def _delta_names(f: _Func) -> set[str]:
    """`delta` (the first parameter, whatever it is called), the delta-time functions, and every local or member
    assigned from them inside `f`, followed through assignments."""
    names = {"delta", "get_process_delta_time", "get_physics_process_delta_time"}
    if f.params:
        names.add(f.params[0][0])
    for _ in range(3):
        grew = False
        for s in f.body:
            m = re.match(r"(?:var\s+)?(?:self\.)?(\w+)(?:\.[\w.]+)?\s*(?::\s*[\w.\[\]]*\s*)?(?P<op>:=|=|\+=|-=)\s*(?P<rhs>.+)$",
                         s.text, re.S)
            if not m or m.group(1) in names:
                continue
            rhs = m.group("rhs").strip()
            # `step = SPEED * delta` makes step a per-frame amount; `elapsed += delta` makes elapsed a time. But
            # `velocity.y += gravity * delta` leaves velocity a per-second value: position += velocity still needs delta.
            if (m.group("op") in ("=", ":=") and _mentions(rhs, names)) or rhs in names:
                names.add(m.group(1))
                grew = True
        if not grew:
            break
    return names


def _one_shot(s: _Stmt) -> bool:
    """Inside an `if` that only holds for one frame (an action just pressed or released)."""
    return any(re.match(r"(if|elif)\b", h.text) and _ONE_SHOT.search(h.text + h.orig) for h in s.parents)


def _constant_expr(expr: str, code: _Code) -> bool:
    """Only numbers, constants/@export values, PI/TAU, deg_to_rad() and arithmetic: the same value every frame."""
    e = expr.strip()
    if not e:
        return False
    rest = re.sub(rf"\b{_NUM}\b|\b(PI|TAU|deg_to_rad|INF)\b", " ", e, flags=re.I)
    for name in re.findall(r"\b[A-Za-z_]\w*\b", rest):
        if not (name in code.tunables or re.fullmatch(r"[A-Z][A-Z0-9_]*", name)):
            return False
    return not re.search(r"[^\s\d.+\-*/()A-Za-z_]", rest)


def _sign(expr: str, code: _Code) -> int | None:
    """+1 / -1 for an expression whose sign is plain from the text (numbers, known constants, delta, products and
    quotients of those, unary minus); None otherwise."""
    e = expr.strip()
    neg = 1
    while e.startswith(("-", "+")):
        if e[0] == "-":
            neg = -neg
        e = e[1:].strip()
    for _ in range(20):         # deeper nesting than this is read as "can't tell"
        if not _wrapped(e):
            break
        e = e[1:-1].strip()
        if e.startswith(("-", "+")):
            inner = _sign(e, code)
            return None if inner is None else neg * inner
    else:
        return None
    factors = re.split(r"\s*[*/]\s*", e)
    total = neg
    for fac in factors:
        f = fac.strip()
        fneg = 1
        while f.startswith(("-", "+")):
            if f[0] == "-":
                fneg = -fneg
            f = f[1:].strip()
        v = _number(f)
        if v is None:
            if f in ("delta", "_delta") or re.fullmatch(r"get_(physics_)?process_delta_time\(\)", f):
                v = 1.0
            elif f in code.signs:
                v = float(code.signs[f])
            elif f in code.consts and code.consts[f] is not None:
                v = code.consts[f]
            elif re.fullmatch(r"get_gravity\(\)\.length\(\)", f):
                v = 1.0
            else:
                return None
        if v == 0:
            return 0
        total *= fneg * (1 if v > 0 else -1)
    return total


def _finding(line: int, rule: str, message: str, hint: str | None = None, severity: str | None = None) -> dict:
    return {"line": line, "rule": rule, "severity": severity or RULES[rule]["severity"], "message": message,
            "hint": hint or RULES[rule]["fix"]}


def _snake(name: str) -> str:
    """A variable name for a node: "Sprite2D" -> "sprite", "HealthBar" -> "health_bar"."""
    base = re.sub(r"(2D|3D)$", "", name.lstrip("%")) or name
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", base).lower()
    s = re.sub(r"\W+", "_", s).strip("_")
    return s or "node"


# ====================================================================================================== rules


def _rule_node_lookup(code: _Code) -> list[dict]:
    out = []
    for f in code.funcs:
        if f.name not in _PROCESS:
            continue
        for s in f.body:
            for m in re.finditer(r"\$(?=[\"'A-Za-z_%/])|\bget_node(?:_or_null)?\s*\(", s.text):
                path = None
                pm = re.match(r"\$(\"[^\"]*\"|'[^']*'|%?[A-Za-z_][\w/%]*)", s.orig[m.start():])
                if pm:
                    path = pm.group(1).strip("\"'")
                else:
                    gm = re.match(r"get_node(?:_or_null)?\s*\(\s*(\"[^\"]*\"|'[^']*')", s.orig[m.start():])
                    path = gm.group(1).strip("\"'") if gm else None
                what = f"${path}" if pm else (f'get_node("{path}")' if path else "get_node()")
                if path:
                    last = path.split("/")[-1].lstrip("%")
                    typ = last if re.fullmatch(r"[A-Z]\w*(2D|3D)|[A-Z]\w*(Player|Timer|Label|Button|Sprite|Camera)", last) else "Node"
                    ref = f"${path}" if re.fullmatch(r"%?[A-Za-z_]\w*(/[A-Za-z_]\w*)*", path) else f'$"{path}"'
                    hint = (f"Look it up once: @onready var {_snake(last)}: {typ} = {ref} at the top of the script, "
                            f"then use {_snake(last)} in {f.name}()." + (" (Use the node's real class as the type.)" if typ == "Node" else ""))
                else:
                    hint = None
                out.append(_finding(s.line_at(m.start()), "node_lookup_in_process",
                                    f"{what} looks the node up again every frame inside {f.name}().", hint))
    return out


def _rule_connect(code: _Code) -> list[dict]:
    out = []
    flagged_lines = set()
    for s in code.stmts:
        for m in re.finditer(r"\b(connect|disconnect|is_connected)\s*\(", s.text):
            if re.search(r"\bfunc\s+$", _tail(s.text, m.start())):
                continue        # a method of the script's own called connect
            spans, _ = _args(s.text, m.end() - 1)
            if not spans or not _is_str(s.text[slice(*spans[0])]):
                continue
            sig = _str_value(s.orig[slice(*spans[0])])
            obj = _receiver(s.text, s.orig, m.start())
            src = f"{obj}.{sig}" if obj and obj != "self" else sig
            line = s.line_at(m.start())
            if len(spans) >= 3 and _is_str(s.text[slice(*spans[2])]):
                target = s.orig[slice(*spans[1])].strip()
                method = _str_value(s.orig[slice(*spans[2])])
                call = f"{target}.{method}" if target not in ("self", "") else method
                fn = m.group(1)
                fixed = {"connect": f"{src}.connect({call})", "disconnect": f"{src}.disconnect({call})",
                         "is_connected": f"{src}.is_connected({call})"}[fn]
                out.append(_finding(line, "godot3_connect",
                                    f'{fn}("{sig}", {target}, "{method}") is the Godot 3 form; Godot 4 takes a Callable.',
                                    f"Write {fixed}: the signal is a property of the object that emits it, and the "
                                    f"method is passed as a Callable (no strings)."))
                flagged_lines.add(line)
            elif m.group(1) == "connect" and 2 <= len(spans) <= 3:
                second = s.orig[slice(*spans[1])].strip()
                cm = re.fullmatch(r"Callable\s*\(\s*self\s*,\s*[\"'](\w+)[\"']\s*\)", second)
                callee = cm.group(1) if cm else second
                out.append(_finding(line, "string_connect",
                                    f'connect("{sig}", ...) names the signal as a string, so a typo only shows when it '
                                    f'fires.', f"Write {src}.connect({callee}): Godot then checks the signal and the method."))
                flagged_lines.add(line)
        for m in re.finditer(r"\bCallable\s*\(\s*self\s*,\s*[\"']", s.text):
            line = s.line_at(m.start())
            if line in flagged_lines:
                continue
            nm = re.match(r"Callable\s*\(\s*self\s*,\s*[\"'](\w+)[\"']", s.orig[m.start():])
            name = nm.group(1) if nm else "method"
            out.append(_finding(line, "string_connect",
                                f'Callable(self, "{name}") names the method as a string.',
                                f"Pass the method itself: {name} (e.g. timer.timeout.connect({name})); Godot then checks it exists."))
            flagged_lines.add(line)
    return out


def _rule_paths(code: _Code) -> list[dict]:
    if code.base in _TOOLISH:
        return []
    out = []
    for start, end, value in code.strings:
        if not value.startswith("/root/"):
            continue
        segs = [p for p in value[len("/root/"):].split("/") if p]
        line = code.orig.count("\n", 0, start) + 1
        if len(segs) >= 2:
            out.append(_finding(line, "absolute_node_path",
                                f'"{value}" hard-codes the scene tree from the root; it breaks when scenes are renamed, '
                                f'nested differently or run on their own.'))
        elif segs:
            out.append(_finding(line, "absolute_node_path",
                                f'"{value}" looks like an autoload.', f"Autoloads are global names in Godot 4: use "
                                f"{segs[0]} directly (e.g. {segs[0]}.score) instead of get_node(\"{value}\").", "info"))
    for s in code.stmts:
        for m in re.finditer(r"\bget_tree\s*\(\s*\)\s*\.\s*root\s*\.\s*get_node(?:_or_null)?\s*\(", s.text):
            spans, _ = _args(s.text, m.end() - 1)
            if spans and _is_str(s.text[slice(*spans[0])]) and "/" in _str_value(s.orig[slice(*spans[0])]):
                out.append(_finding(s.line_at(m.start()), "absolute_node_path",
                                    "get_tree().root.get_node(\"...\") is an absolute path from the root of the tree."))
    return out


def _rule_parent(code: _Code) -> list[dict]:
    if code.base in _TOOLISH:
        return []
    out = []
    for s in code.stmts:
        for m in re.finditer(r"\bget_parent\s*\(\s*\)\s*\.\s*(\w+)", s.text):
            out.append(_finding(s.line_at(m.start()), "get_parent_call",
                                f"get_parent().{m.group(1)} reaches up into the parent, so this script only works "
                                f"under that kind of parent.",
                                "Signal up, call down: emit a signal (signal hit / hit.emit()) and let the parent "
                                "connect to it, or have the parent pass in what the child needs."))
        for m in re.finditer(r"(\$|\bget_node(?:_or_null)?\s*\(\s*)([\"'])", s.text):
            q = m.end()
            rel = s.orig[q:].split(m.group(2), 1)[0]
            if rel == ".." or rel.startswith("../"):
                node = "Node2D" if code.dim == "2d" else "Node3D" if code.dim == "3d" else "Node"
                out.append(_finding(s.line_at(m.start()), "get_parent_call",
                                    f'The path "{rel}" climbs out of this node to reach a parent or sibling.',
                                    f"Signal up, call down: export a NodePath/node (@export var target: {node}) set "
                                    f"in the parent scene, or emit a signal the parent handles."))
    return out


def _rule_await(code: _Code) -> list[dict]:
    out = []
    for f in code.funcs:
        if f.name in _PROCESS:
            for s in f.body:
                for m in re.finditer(r"\bawait\b", s.text):
                    out.append(_finding(s.line_at(m.start()), "await_in_process",
                                        f"await inside {f.name}() starts another paused copy of {f.name}() every frame."))
    return out


def _rule_keys(code: _Code) -> list[dict]:
    out = []
    for s in code.stmts:
        for m in re.finditer(r"\bInput\s*\.\s*is_(physical_)?key_pressed\s*\(\s*(KEY_\w+)?", s.text):
            key = m.group(2) or "a key"
            out.append(_finding(s.line_at(m.start()), "raw_key_polling",
                                f"Input.is_{m.group(1) or ''}key_pressed({key}) hard-wires one key.",
                                "Add an Input Map action for it (e.g. \"move_forward\" on W) and read "
                                "Input.is_action_pressed(\"move_forward\"), or Input.get_vector(...) for movement."))
        for m in re.finditer(r"\b(?:physical_)?keycode\s*(?:==|!=)\s*(KEY_(\w+))|\b(KEY_(\w+))\s*(?:==|!=)\s*[\w.]*keycode\b",
                             s.text):
            key, short = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            sev = "warning" if short in _MOVE_KEYS else "info"
            out.append(_finding(s.line_at(m.start()), "raw_key_polling",
                                f"Comparing the event's keycode to {key} hard-wires one key.",
                                "Use an Input Map action: if event.is_action_pressed(\"jump\"): ...", sev))
    return out


def _rule_delta(code: _Code) -> list[dict]:
    out = []
    for f in code.funcs:
        if f.name not in _PROCESS:
            continue
        dnames = _delta_names(f)
        where = ("every rendered frame, so it changes with the frame rate" if f.name == "_process" else
                 "every physics tick, so it is tied to the tick rate instead of being a per-second value")
        for s in f.body:
            if _one_shot(s):
                continue
            m = re.match(r"(?:self\.)?(?P<t>(?:global_)?(?:position|rotation_degrees|rotation)|velocity)"
                         r"(?P<axis>\.[xyz])?\s*(?P<op>[+-])=\s*(?P<rhs>.+)$", s.text, re.S)
            if m:
                rhs, target = m.group("rhs"), m.group("t") + (m.group("axis") or "")
                if _mentions(rhs, dnames) or re.fullmatch(r"\s*0(\.0*)?\s*", rhs):
                    continue
                shown = f"{target} {m.group('op')}= {s.orig[m.start('rhs'):].strip()}"
                if "position" in m.group("t") and _RATE.search(rhs):
                    out.append(_finding(s.line, "movement_without_delta", f"{shown} in {f.name}() moves {where}.",
                                        f"Scale it by delta: {target} {m.group('op')}= ({s.orig[m.start('rhs'):].strip()}) * delta."))
                elif m.group("t") == "velocity" and _ACCEL.search(rhs):
                    out.append(_finding(s.line, "movement_without_delta",
                                        f"{shown} in {f.name}() adds a whole second's worth {where}.",
                                        f"Scale it by delta: {target} {m.group('op')}= {s.orig[m.start('rhs'):].strip()} * delta "
                                        f"(or velocity += get_gravity() * delta)."))
                elif "rotation" in m.group("t") and _constant_expr(rhs, code):
                    out.append(_finding(s.line, "movement_without_delta", f"{shown} in {f.name}() turns {where}.",
                                        f"Use a per-second speed: {target} {m.group('op')}= TURN_SPEED * delta."))
                continue
            m = re.match(r"(?:[\w.]+\.)?(translate|translate_object_local|global_translate|move_local_[xyz]|"
                         r"rotate_object_local|global_rotate|rotate(?:_[xyz])?)\s*\(", s.text)
            if not m:
                continue
            spans, _ = _args(s.text, m.end() - 1)
            if not spans:
                continue
            args = s.text[spans[0][0]:spans[-1][1]]
            if _mentions(args, dnames):
                continue
            name = m.group(1)
            if name.startswith(("translate", "global_translate", "move_local")) and _RATE.search(args):
                out.append(_finding(s.line, "movement_without_delta",
                                    f"{name}({s.orig[spans[0][0]:spans[-1][1]].strip()}) in {f.name}() moves {where}.",
                                    f"Scale the step by delta: {name}(... * delta)."))
            elif name.startswith(("rotate", "global_rotate")) and _constant_expr(s.text[slice(*spans[-1])], code):
                out.append(_finding(s.line, "movement_without_delta",
                                    f"{name}({s.orig[spans[0][0]:spans[-1][1]].strip()}) in {f.name}() turns {where}.",
                                    f"Use a per-second speed: {name}(TURN_SPEED * delta)."))
    return out


_LERP_FN = re.compile(r"\b(lerp|lerpf|lerp_angle)\s*\(")
_LERP_DOT = re.compile(r"\.\s*(lerp|slerp|slerpni|interpolate_with)\s*\(")


def _name_before(text: str, pos: int, chars: str = "_.[]", skip_space: bool = True) -> int:
    """Where the run of name characters (letters, digits and `chars`) that ends at `pos` (after any spaces, when
    `skip_space`) starts, looking back at most _RECEIVER_MAX characters; `pos` when there is none. A plain backward
    walk: a regex like ([\\w.]+)\\.lerp would retry from every start and take quadratic time on a long dotted run."""
    k = pos
    while skip_space and k > 0 and text[k - 1] in " \t":
        k -= 1
    end, lo = k, max(0, k - _RECEIVER_MAX)
    while k > lo and (text[k - 1].isalnum() or text[k - 1] in chars):
        k -= 1
    return k if k < end else pos


def _rule_lerp(code: _Code) -> list[dict]:
    out = []
    for f in code.funcs:
        if f.name not in _PROCESS:
            continue
        dnames = _delta_names(f)
        for s in f.body:
            m = re.match(r"(?:self\.)?([\w.\[\]]+)\s*=(?!=)\s*(.+)$", s.text, re.S)
            if not m:
                continue
            lhs = _norm(m.group(1))
            rhs_off = m.start(2)
            hits = []
            for c in _LERP_FN.finditer(s.text, rhs_off):
                if s.text[c.start() - 1:c.start()] == ".":
                    continue
                spans, _ = _args(s.text, c.end() - 1)
                if len(spans) == 3 and _norm(s.text[slice(*spans[0])]) == lhs:
                    hits.append((c.start(), c.group(0).strip(), spans[2]))
            for c in _LERP_DOT.finditer(s.text, rhs_off):
                k = _name_before(s.text, c.start())
                recv = s.text[k:c.start()]
                if not recv.strip():
                    continue
                spans, _ = _args(s.text, c.end() - 1)
                if len(spans) == 2 and _norm(recv) == lhs:
                    hits.append((k, recv.strip() + "." + c.group(1) + "(", spans[1]))
            for start, shown_call, wspan in hits:
                weight = s.text[slice(*wspan)]
                if _mentions(weight, dnames) or not _constant_expr(weight, code):
                    continue
                w_orig = s.orig[slice(*wspan)].strip()
                v = _number(weight)
                extra = ""
                if v is not None and 0 < v < 1:
                    k = -math.log(1 - v) * 60
                    extra = f" A weight of {w_orig} at 60 fps matches k ≈ {k:.1f}."
                out.append(_finding(s.line_at(start), "lerp_without_delta",
                                    f"{m.group(1).strip()} = ...{shown_call}..., {w_orig}) in {f.name}() smooths by a "
                                    f"fixed share per frame, so it settles faster at higher frame rates.",
                                    f"Use a weight that depends on delta: 1.0 - exp(-k * delta), with k the speed per "
                                    f"second.{extra}"))
    return out


def _rule_velocity(code: _Code) -> list[dict]:
    out = []
    # Whole scripts only (an `extends` line and functions): a snippet may well call move_and_slide() off-page.
    if code.extends in ("CharacterBody2D", "CharacterBody3D") and code.funcs and \
            not re.search(r"\bmove_and_slide\s*\(|\bmove_and_collide\s*\(", code.masked):
        for s in code.stmts:
            if re.match(r"(?:self\.)?velocity(?:\.[xyz])?\s*(?:[-+*/]?=)(?!=)", s.text):
                out.append(_finding(s.line, "velocity_without_move",
                                    f"This {code.base} sets velocity but never calls move_and_slide(), so it never moves."))
                break
    for m in re.finditer(r"\bmove_and_slide\s*\(\s*[^)\s]|\bmove_and_slide_with_snap\s*\(", code.masked):
        line = code.masked.count("\n", 0, m.start()) + 1
        out.append(_finding(line, "move_and_slide_args",
                            "move_and_slide(velocity, ...) is Godot 3: in Godot 4 it takes no arguments and returns a bool."))
    for f in code.funcs:
        if f.name == "_process":
            for s in f.body:
                for m in re.finditer(r"\b(move_and_slide|move_and_collide)\s*\(", s.text):
                    out.append(_finding(s.line_at(m.start()), "body_physics_in_process",
                                        f"{m.group(1)}() is called from _process(); it belongs in _physics_process()."))
    return out


def _unnegated_basis_z(text: str) -> tuple[int, str] | None:
    """(start, text) of the first `...basis.z` in `text` that isn't negated (-basis.z, -(t.basis.z), * -1), or None."""
    for m in re.finditer(r"\bbasis\s*\.\s*z\b", text):
        k = _name_before(text, m.start(), "_.", skip_space=False)
        before = text[:k].rstrip()
        if re.search(r"-[\s(]*$", before) or re.search(r"\*\s*-\s*1(\.0*)?\b", text) or \
                re.search(r"\b-\s*1(\.0*)?\s*\*", text):
            continue
        return k, text[k:m.end()]
    return None


def _rule_forward(code: _Code) -> list[dict]:
    out = []
    note = ("Godot's forward is -Z (Vector3.FORWARD), so basis.z points backward. This is only right for a model whose "
            "front faces +Z (Vector3.MODEL_FRONT).")
    for s in code.stmts:
        m = re.match(r"(?:var\s+)?(?P<name>\w*(?:forward|fwd|front|ahead)\w*)\s*(?::\s*\w+\s*)?(?::=|=)\s*(?P<rhs>.+)$",
                     s.text, re.S | re.I)
        if m and not re.search(r"(?i)back", m.group("name")):
            rhs = m.group("rhs")
            if _unnegated_basis_z(rhs) or re.search(r"Vector3\s*\(\s*0(\.0*)?\s*,\s*0(\.0*)?\s*,\s*1(\.0*)?\s*\)|Vector3\.BACK\b", rhs):
                out.append(_finding(s.line, "forward_plus_z", f'"{m.group("name")}" is set to +Z. {note}',
                                    "If it is where the node looks or moves: var forward := -global_transform.basis.z."))
                continue
        m = re.match(r"(?:self\.)?(?P<t>velocity|(?:global_)?position)\s*(?P<op>\+?=)\s*(?P<rhs>.+)$", s.text, re.S)
        if m:
            rhs = m.group("rhs")
            bz = _unnegated_basis_z(rhs)
            if bz:
                others = [p.strip() for p in re.split(r"\*", rhs.replace(bz[1], "", 1)) if p.strip()]
                if all(_constant_expr(p, code) or re.fullmatch(r"\w*(speed|delta|SPEED)\w*", p, re.I) for p in others):
                    out.append(_finding(s.line, "forward_plus_z", f"{m.group('t')} follows +basis.z: the node moves "
                                        f"backward. {note}", "Move along -basis.z: velocity = -global_transform.basis.z * SPEED."))
                    continue
        for a in re.finditer(r"\batan2\s*\(\s*(?P<v>[\w.]+)\.x\s*,\s*(?P=v)\.z\s*\)", s.text):
            out.append(_finding(s.line_at(a.start()), "forward_plus_z",
                                f"atan2({a.group('v')}.x, {a.group('v')}.z) turns a node so its +Z points along "
                                f"{a.group('v')}; Godot's forward is -Z, so cameras and models built facing -Z end up "
                                f"facing backwards. Right only for a model whose front is +Z (Vector3.MODEL_FRONT).",
                                f"rotation.y = atan2(-{a.group('v')}.x, -{a.group('v')}.z) (or look_at(global_position + "
                                f"{a.group('v')}))."))
    return out


_UPISH = re.compile(r"(?i)(^|[_\s-])(up|jump)($|[_\s-])")
_DOWNISH = re.compile(r"(?i)(^|[_\s-])down($|[_\s-])")
_NOT_MOVE_ACTION = re.compile(r"(?i)look|aim|cam|zoom|scroll|page|power|pick|level|volume")
# What up_is_plus_y_2d judges: the body's velocity, the node's own position, and locals that hold a movement
# direction. Scale (squash and stretch), offsets and other nodes' positions say nothing about which way is up.
_VELOCITY_NAME = re.compile(r"(?i)^(?:\w*_)?(velocity|vel|motion)$")
_MOVE_NAME = re.compile(r"(?i)^(?:\w*_)?(velocity|vel|motion|movement|move|dir|direction|input|wish_?dir|heading)"
                        r"(?:_\w*)?$")
_GRAVITY_LIKE = re.compile(r"(?i)grav|fall|glide|drop|sink|descen")
_ACTION_CALL = re.compile(r"is_action_(just_)?pressed\s*\(\s*&?[\"']([^\"']+)[\"']\s*\)")
# Calls the sign of an argument passes straight through (for the sign of a get_axis() inside them).
_SIGN_KEEP = {"move_toward", "lerp", "lerpf", "clamp", "clampf", "clampi", "min", "max", "minf", "maxf", "mini",
              "maxi", "snapped", "snappedf", "round", "roundf", "float", "sign", "signf"}


def _actions(header: _Stmt, cache: dict | None = None) -> list[tuple[str, bool]]:
    """(action, held) for each Input.is_action_pressed / is_action_just_pressed in an if/elif header that counts as
    pressed: a negated call (`not Input.is_action_pressed("jump")`, `!...`, `... == false`) is the opposite and is
    left out. held: is_action_pressed (true while the key is down) rather than just_pressed (one frame). `cache`
    (one dict per lint run) keeps a header from being read again for every statement in its block."""
    if cache is not None and id(header) in cache:
        return cache[id(header)]
    out = []
    for m in _ACTION_CALL.finditer(header.orig):
        k = m.start()
        pre = re.search(r"(Input\s*\.\s*)$", _tail(header.orig, k))
        if pre:
            k -= len(pre.group(1))
        before = re.sub(r"[\s(]+$", "", _tail(header.orig, k))
        after = header.orig[m.end():m.end() + 40]
        if re.search(r"(\bnot|!)$", before) or re.match(r"\s*(==\s*false|!=\s*true)\b", after):
            continue
        out.append((m.group(2), not m.group(1)))
    if cache is not None:
        cache[id(header)] = out
    return out


def _additive_spans(e: str) -> list[tuple[int, int, int]]:
    """`e` split into its top-level sum: [(+1 or -1, start, end)]. A + or - counts as binary after an operand (a
    name, number, closing bracket or string), not in an exponent (1e-5) or after a keyword (`and -x`)."""
    terms, depth, start, sign = [], 0, 0, 1
    for i, ch in enumerate(e):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch in "+-" and depth == 0 and i > 0:
            prev = _tail(e, i, 12).rstrip()
            if prev and (prev[-1].isalnum() or prev[-1] in "_)]\"'") and \
                    not re.search(r"(?<![\w.])\d+(\.\d*)?[eE]$", prev) and \
                    not re.search(r"\b(and|or|not|in|if|else|return)$", prev):
                terms.append((sign, start, i))
                sign = 1 if ch == "+" else -1
                start = i + 1
    terms.append((sign, start, len(e)))
    return terms


def _wrapped(e: str) -> bool:
    """Whether `e` is one bracketed group: (a * b), not (a) * (b)."""
    if not (e.startswith("(") and e.endswith(")")):
        return False
    depth = 0
    for i, ch in enumerate(e):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and i < len(e) - 1:
                return False
    return True


def _split_top_any(text: str, seps: str) -> list[tuple[int, int]]:
    """Spans of `text` split on any character of `seps` at bracket depth 0."""
    spans, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch in seps and depth == 0:
            spans.append((start, i))
            start = i + 1
    spans.append((start, len(text)))
    return spans


def _trim(text: str, lo: int, hi: int) -> tuple[int, int, int]:
    """(start, end, sign) of text[lo:hi] without surrounding spaces and leading unary +/- (sign: their product)."""
    neg = 1
    while lo < hi and text[lo] in " \t\n":
        lo += 1
    while hi > lo and text[hi - 1] in " \t\n":
        hi -= 1
    while lo < hi and text[lo] in "+-":
        neg = -neg if text[lo] == "-" else neg
        lo += 1
        while lo < hi and text[lo] in " \t\n":
            lo += 1
    return lo, hi, neg


def _axis_signs(text: str, lo: int, hi: int, code: _Code, sign: int | None = 1, out: dict | None = None,
                depth: int = 0) -> dict[int, int | None]:
    """The sign the expression text[lo:hi] gives each get_axis() call in it, keyed by where "get_axis" starts:
    +1, -1, 0, or None when it can't be read (inside abs(), times another get_axis...). Unary minus and constants of
    known sign count; other names count as positive (SPEED, CLIMB_SPEED), so a sign is only flipped by something
    written in the code. Each level of brackets is read once, so a long statement stays linear."""
    out = {} if out is None else out
    e = text[lo:hi]
    if "get_axis" not in e:
        return out
    if depth > 12:
        for m in re.finditer(r"\bget_axis\s*\(", e):
            out.setdefault(lo + m.start(), None)
        return out
    terms = _additive_spans(e)
    if len(terms) > 1:
        for sg, a, b in terms:
            _axis_signs(text, lo + a, lo + b, code, None if sign is None else sign * sg, out, depth + 1)
        return out
    a, b, neg = _trim(text, lo, hi)
    sign = None if sign is None else sign * neg
    if _wrapped(text[a:b]):
        return _axis_signs(text, a + 1, b - 1, code, sign, out, depth + 1)
    others: int | None = 1
    holders = []
    for fa, fb in _split_top_any(text[a:b], "*/"):
        x, y, fneg = _trim(text, a + fa, a + fb)
        if "get_axis" in text[x:y]:
            holders.append((x, y, fneg))
            continue
        v = _sign(text[x:y], code)
        if v == 0:
            others = 0
        elif others:
            others *= fneg * (v if v is not None else 1)
    base = None if sign is None or len(holders) > 1 else sign * others
    for x, y, fneg in holders:
        st = None if base is None else base * fneg
        f = text[x:y]
        m = re.match(r"(?:Input\s*\.\s*)?get_axis\s*\(", f)
        if m and _args(f, m.end() - 1)[1] == len(f) - 1:
            out[x + f.index("get_axis")] = st
            continue
        if _wrapped(f):
            _axis_signs(text, x + 1, y - 1, code, st, out, depth + 1)
            continue
        cm = re.match(r"([\w.]+)\s*\(", f)
        if cm:
            spans, close = _args(f, cm.end() - 1)
            keep = close == len(f) - 1 and cm.group(1).split(".")[-1] in _SIGN_KEEP
            for p, q in spans:
                _axis_signs(text, x + p, x + q, code, st if keep else None, out, depth + 1)
            continue
        for m2 in re.finditer(r"\bget_axis\s*\(", f):
            out.setdefault(x + m2.start(), None)
    return out


def _vector2_y_args(text: str) -> list[tuple[int, int]]:
    """Spans of the y argument of every Vector2(x, y) in `text`, found with one pass over its brackets."""
    close: dict[int, int] = {}
    commas: dict[int, list[int]] = {}
    stack: list[int] = []
    for i, ch in enumerate(text):
        if ch in "([{":
            stack.append(i)
            commas[i] = []
        elif ch in ")]}":
            if stack:
                close[stack.pop()] = i
        elif ch == "," and stack:
            commas[stack[-1]].append(i)
    out = []
    for v in re.finditer(r"\bVector2\s*\(", text):
        o = v.end() - 1
        if o in close and len(commas.get(o, [])) == 1:
            out.append((commas[o][0] + 1, close[o]))
    return out


def _rule_y2d(code: _Code) -> list[dict]:
    if code.dim != "2d":
        return []
    out = []
    seen_headers: dict = {}     # the statements (and so their headers) live as long as `code`: ids stay unique
    for s in code.stmts:
        vec_maps = None         # the signs, read once per statement (a statement can hold many calls)
        y_map = None
        for m in re.finditer(r"\bget_axis\s*\(", s.text):
            spans, close = _args(s.text, m.end() - 1)
            if len(spans) != 2 or not all(_is_str(s.text[slice(*sp)]) for sp in spans):
                continue
            neg, pos = (_str_value(s.orig[slice(*sp)]) for sp in spans)
            if not (_DOWNISH.search(neg) and _UPISH.search(pos)):
                continue
            # The whole product decides: -Input.get_axis(...) * SPEED and Input.get_axis(...) * -SPEED both go up.
            if vec_maps is None:
                vec_maps = [(lo, hi, _axis_signs(s.text, lo, hi, code)) for lo, hi in _vector2_y_args(s.text)]
            signs = [mp.get(m.start()) for lo, hi, mp in vec_maps if lo <= m.start() < hi]
            if not signs:
                ym = re.match(r"(?:self\.)?[\w.]*\.y\s*=(?!=)\s*", s.text)
                if ym and ym.end() <= m.start():
                    if y_map is None:
                        y_map = _axis_signs(s.text, ym.end(), len(s.text), code)
                    signs.append(y_map.get(m.start()))
            if any(sg == 1 for sg in signs):
                out.append(_finding(s.line_at(m.start()), "up_is_plus_y_2d",
                                    f'get_axis("{neg}", "{pos}") gives +1 for "{pos}", and +Y is DOWN in 2D, so '
                                    f'pressing {pos} moves down the screen.',
                                    f'Swap them: Input.get_axis("{pos}", "{neg}"), or for movement '
                                    f'Input.get_vector("move_left", "move_right", "{pos}", "{neg}").'))
        for m in re.finditer(r"\bget_vector\s*\(", s.text):
            spans, _ = _args(s.text, m.end() - 1)
            if len(spans) < 4 or not all(_is_str(s.text[slice(*sp)]) for sp in spans[:4]):
                continue
            names = [_str_value(s.orig[slice(*sp)]) for sp in spans[:4]]
            if _DOWNISH.search(names[2]) and _UPISH.search(names[3]):
                out.append(_finding(s.line_at(m.start()), "up_is_plus_y_2d",
                                    f'get_vector(..., "{names[2]}", "{names[3]}") puts "{names[2]}" on -Y, which is UP '
                                    f'in 2D: the vertical keys are swapped.',
                                    f'Input.get_vector("{names[0]}", "{names[1]}", "{names[3]}", "{names[2]}") (negative '
                                    f'y first: up).'))
        # Movement set inside an if/elif that runs while an "up"/"jump" (or "down") action is pressed.
        conds = [h for h in s.parents if re.match(r"(if|elif)\b", h.text)]
        if not conds:
            continue
        acts = [a for h in conds for a in _actions(h, seen_headers)]
        if not acts:
            continue
        tm = re.match(r"(?:self\.)?(?P<t>\w+)(?P<y>\.y)?\s*(?P<op>[+-]?=)(?!=)\s*(?P<rhs>.+)$", s.text, re.S)
        if not tm:
            continue
        target = tm.group("t")
        is_velocity = bool(_VELOCITY_NAME.match(target)) or target == "linear_velocity"
        is_move = is_velocity or bool(_MOVE_NAME.match(target)) or target in ("position", "global_position")
        if not is_move:
            continue        # scale, offset, a timer, another node's position: not a direction
        # A jump is an "up" action by name, or (for velocity only) any action just pressed while on the floor:
        # Godot's own template jumps on "ui_accept".
        floor_jump = is_velocity and any(
            any(not held for _, held in _actions(h, seen_headers)) and re.search(r"\bis_on_floor\s*\(", h.text)
            and not re.search(r"(\bnot|!)\s*is_on_floor", h.text) for h in conds)
        up_acts = [(a, held) for a, held in acts if _UPISH.search(a) and not _NOT_MOVE_ACTION.search(a)]
        up = floor_jump or bool(up_acts)
        down = any(_DOWNISH.search(a) for a, _ in acts)
        if up == down:
            continue
        rhs = tm.group("rhs")
        if up and _GRAVITY_LIKE.search(rhs):
            continue        # gravity while jump is held (a glide, a variable-height jump) is falling, not the jump
        sign_wanted = -1 if up else 1
        what = "up/jump" if up else "down"
        bad = None
        op = tm.group("op")
        if tm.group("y"):
            sg = _sign(rhs, code)
            if sg:
                eff = -sg if op == "-=" else sg
                if eff == -sign_wanted:
                    bad = s.orig[:len(s.text)].strip()
        else:
            vm = re.match(r"Vector2\s*(\.\s*(?P<c>UP|DOWN)\b|\()", rhs)
            if vm:
                flip = -1 if op == "-=" else 1
                if vm.group("c"):
                    dir_sign = (1 if vm.group("c") == "DOWN" else -1) * flip
                    if dir_sign == -sign_wanted:
                        bad = s.orig.strip()
                else:
                    vs, _ = _args(rhs, rhs.index("(", vm.start(1)))
                    if len(vs) == 2:
                        sg = _sign(rhs[slice(*vs[1])], code)
                        if sg and sg * flip == -sign_wanted:
                            bad = s.orig.strip()
        if bad:
            out.append(_finding(s.line, "up_is_plus_y_2d",
                                f"`{bad}` runs for {what} but moves toward {'+Y (down the screen)' if up else '-Y (up the screen)'}: "
                                f"in 2D, +Y is DOWN.",
                                "Up is negative Y in 2D: a jump sets velocity.y = JUMP_VELOCITY with "
                                "JUMP_VELOCITY := -400.0; Vector2.UP is (0, -1)."))
    return out


def _rule_gravity(code: _Code) -> list[dict]:
    out = []
    for s in code.stmts:
        m = re.match(r"(?:self\.)?velocity(?P<axis>\.y)?\s*(?P<op>[+-])=\s*(?P<rhs>.+)$", s.text, re.S)
        if not m:
            continue
        rhs, op = m.group("rhs"), m.group("op")
        vector_gravity = re.search(r"\bget_gravity\s*\(\s*\)(?!\s*\.\s*(length|length_squared)\b)", rhs)
        if op == "-" and vector_gravity:
            out.append(_finding(s.line, "gravity_sign",
                                f"`{s.orig.strip()}` pushes the body up: get_gravity() already points down.",
                                "velocity += get_gravity() * delta"))
            continue
        if not m.group("axis") or not re.search(r"(?i)grav", rhs) or vector_gravity:
            continue
        sg = _sign(rhs, code)
        if sg is None:
            names = [n for n in re.findall(r"\b\w*grav\w*\b", rhs, re.I) if n in code.signs]
            if names:
                sg = 1
        eff = None if sg is None else (sg if op == "+" else -sg)
        shown = s.orig.strip()
        if code.dim == "2d":
            if eff == -1:
                out.append(_finding(s.line, "gravity_sign",
                                    f"`{shown}` pulls the body up the screen: in 2D, +Y is down, so gravity is added.",
                                    "velocity.y += gravity * delta (or velocity += get_gravity() * delta)."))
            elif eff is None and op == "-":
                out.append(_finding(s.line, "gravity_sign",
                                    f"`{shown}` subtracts gravity in 2D, where +Y is down; unless that value is negative, "
                                    f"the body falls up.", "velocity.y += gravity * delta (or velocity += get_gravity() * delta).",
                                    "warning"))
        elif code.dim == "3d" and eff == 1:
            out.append(_finding(s.line, "gravity_sign",
                                f"`{shown}` pulls the body up: in 3D, +Y is up, so a positive gravity is subtracted.",
                                "velocity.y -= gravity * delta (or velocity += get_gravity() * delta)."))
    return out


def _rule_free(code: _Code) -> list[dict]:
    if code.base in _NON_NODE - {"Node"}:
        return []
    out = []
    for s in code.stmts:
        fname = s.func.name if s.func else ""
        in_cb = fname in ("_physics_process", "_integrate_forces") or bool(_CALLBACK.match(fname))
        for m in re.finditer(r"(?<![\w.])(?:self\s*\.\s*)?free\s*\(\s*\)", s.text):
            if in_cb:
                out.append(_finding(s.line_at(m.start()), "free_in_tree",
                                    f"free() deletes this node immediately while Godot is still running {fname}() on it.",
                                    "queue_free()", "error"))
            else:
                out.append(_finding(s.line_at(m.start()), "free_in_tree",
                                    "free() deletes this node immediately, even if Godot is still using it.", "queue_free()"))
        if in_cb:
            for m in re.finditer(r"\b(\w+)\s*\.\s*free\s*\(\s*\)", s.text):
                if m.group(1) == "self":
                    continue
                out.append(_finding(s.line_at(m.start()), "free_in_tree",
                                    f"{m.group(1)}.free() in {fname}() deletes a node in the middle of physics processing.",
                                    f"{m.group(1)}.queue_free()"))
    return out


def _rule_callback_state(code: _Code) -> list[dict]:
    out = []
    for f in code.funcs:
        if not _CALLBACK.match(f.name):
            continue
        for s in f.body:
            # `<collision shape>.disabled = value`; the target is checked with plain searches (a regex with a lazy
            # prefix and a greedy suffix around the keyword takes quadratic time on a long name)
            m = re.search(r"\s*\.\s*disabled\s*=(?!=)\s*(?P<v>.+)$", s.text, re.S)
            if m and re.fullmatch(r"[\w$\"'/.%]+", s.text[:m.start()].replace(" ", "x")) and \
                    re.search(r"(?i)collision|shape|hitbox|hurtbox", s.orig[:m.start()]):
                tgt = s.orig[:m.start()].strip()
                out.append(_finding(s.line, "physics_callback_state",
                                    f"Setting {tgt}.disabled inside {f.name}() is refused while Godot flushes physics queries.",
                                    f'{tgt}.set_deferred("disabled", {s.orig[m.start("v"):].strip()})'))
                continue
            m = re.match(r"(?:(?P<o>[\w$.]+)\s*\.\s*)?(?P<p>monitoring|monitorable)\s*=(?!=)\s*(?P<v>.+)$", s.text, re.S)
            if m:
                obj = (m.group("o") + ".") if m.group("o") else ""
                out.append(_finding(s.line, "physics_callback_state",
                                    f"Changing {obj}{m.group('p')} inside {f.name}() is blocked during the area's signal.",
                                    f'{obj}set_deferred("{m.group("p")}", {s.orig[m.start("v"):].strip()})'))
                continue
            for r in re.finditer(r"\bremove_child\s*\(", s.text):
                out.append(_finding(s.line_at(r.start()), "physics_callback_state",
                                    f"remove_child() inside {f.name}() removes a node during the physics flush.",
                                    'call_deferred("remove_child", node), or node.queue_free() to delete it.'))
    return out


def _rule_change_scene(code: _Code) -> list[dict]:
    """SceneTree.change_scene()/change_scene_to() calls: on get_tree() (or a tree variable), or bare in a script that
    doesn't define them. A script's own change_scene() and other objects' (a scene-manager autoload's
    SceneTransition.change_scene(path), a common Godot 4 idiom) are not Godot 3."""
    out = []
    own = set(re.findall(r"^[ \t]*(?:static[ \t]+)?func[ \t]+(change_scene(?:_to)?)[ \t]*\(", code.masked, re.M))
    for s in code.stmts:
        for m in re.finditer(r"\b(change_scene(_to)?)\s*\(", s.text):
            if re.search(r"\bfunc\s+$", _tail(s.text, m.start())):
                continue        # the script's own definition
            recv = _norm(_receiver(s.text, s.orig, m.start()))
            if not recv or recv == "self":
                if m.group(1) in own:
                    continue
            elif not re.search(r"get_tree\(\)$|SceneTree|get_main_loop\(\)|(^|\.)\w*tree$", recv, re.I):
                continue        # someone else's change_scene(): a scene manager's own method
            line = s.line_at(m.start())
            if m.group(2):
                out.append(_finding(line, "change_scene_godot3", "change_scene_to(packed) is Godot 3.",
                                    "get_tree().change_scene_to_packed(packed_scene)"))
            else:
                out.append(_finding(line, "change_scene_godot3", "change_scene(path) is Godot 3.",
                                    "get_tree().change_scene_to_file(\"res://levels/level_2.tscn\")"))
    return out


_EXTRA_G3 = [
    (re.compile(r"\bscancode\b"), "scancode", "InputEventKey.scancode is Godot 3: use keycode (or physical_keycode), "
                                              "or better an Input Map action.", "error"),
    (re.compile(r"\bOS\s*\.\s*(get_ticks_msec|get_ticks_usec|get_unix_time|get_system_time_secs|get_datetime)\b"),
     None, "These OS time functions are Godot 3: use Time.get_ticks_msec(), Time.get_unix_time_from_system(), "
           "Time.get_datetime_dict_from_system().", "error"),
    (re.compile(r"\bOS\s*\.\s*(window_size|window_fullscreen|set_window_fullscreen|window_position|vsync_enabled|"
                r"set_window_size|window_maximized)\b"),
     None, "OS window properties are Godot 3: use DisplayServer.window_set_size(), window_set_mode(), "
           "window_set_vsync_mode() or get_window().", "error"),
    (re.compile(r"\b(deg2rad|rad2deg|stepify|rand_range|range_lerp|linear2db|db2linear)\s*\("), None,
     "Godot 3 math name: Godot 4 uses deg_to_rad, rad_to_deg, snappedf, randf_range, remap, linear_to_db, "
     "db_to_linear.", "error"),
    (re.compile(r"\bBUTTON_(LEFT|RIGHT|MIDDLE|WHEEL_UP|WHEEL_DOWN)\b"), None,
     "BUTTON_* mouse constants are Godot 3: use MOUSE_BUTTON_LEFT, MOUSE_BUTTON_RIGHT...", "error"),
    (re.compile(r"\bKEY_CONTROL\b"), "KEY_CONTROL", "KEY_CONTROL is Godot 3: use KEY_CTRL.", "error"),
    (re.compile(r"\b(get_world)\s*\(\s*\)"), None, "get_world() is Godot 3: use get_world_3d() (or get_world_2d()).",
     "error"),
    (re.compile(r"\bis_network_master\s*\("), None, "is_network_master() is Godot 3: use is_multiplayer_authority().",
     "error"),
]
_G3_KEYWORD = re.compile(r"^(onready|export|setget|tool|yield|remote|master|puppet|remotesync|mastersync|puppetsync)\b|"
                         r"\.instance|^rect_|^margin_|^(rect|margin)_")
_G3_GENERIC = {"Camera", "Area", "Sprite", "Joint", "Listener", "File", "Directory", "Reference", "Navigation",
               "Particles", "Light2D"}


# Node paths: $Path/To/Node, $"Quoted path" (masked to spaces inside), %UniqueName, ^"NodePath". Node names are
# free-form in Godot 4, so a node called RayCast or CollisionShape is not the Godot 3 class.
_NODE_PATH_SPANS = re.compile(r"\$[\w/.%]+|\$\"[^\"\n]*\"|\$'[^'\n]*'|(?<![\w)\]\"'])%[A-Za-z_][\w/]*|\^\"[^\"\n]*\"")


def _type_position(line: str, start: int, end: int) -> bool:
    """Whether the name at line[start:end] is used as a type or class: extends T, `: T`, `-> T`, is T, as T,
    Array[T], T.new(), T(...) (a built-in constructor such as Quat(...)) or T.member (a singleton or constant)."""
    before = _tail(line, start, 60).rstrip()
    after = line[end:end + 20].lstrip()
    if re.search(r"(\bextends|\bis|\bas|->|(?<!:):|\[|\bclass_name\s+\w+\s+extends)$", before):
        return True
    return bool(re.match(r"(\.|\()", after))


def _rule_godot3(code: _Code) -> list[dict]:
    from . import godot as _godot
    out = []
    masked_lines = code.masked.split("\n")
    orig_lines = code.orig.split("\n")
    declared = set(re.findall(r"^[ \t]*(?:@\w+(?:\([^)\n]*\))?[ \t]+)*(?:static[ \t]+)?(?:func|var|const|signal|enum|class|"
                              r"class_name)[ \t]+(\w+)", code.masked, re.M))
    ambiguous = set(getattr(_godot, "GODOT3_AMBIGUOUS", ())) | _G3_GENERIC
    verdicts: dict = {}         # (line, name) -> severity or None: a name repeated on a line is judged once
    for h in _godot.godot3_idioms(code.orig):
        found = h["found"]
        if found.startswith(("move_and_slide", "connect")) or "change_scene" in found:
            continue        # their own rules say more
        if found.startswith("update") and "update" in declared:
            continue
        if found in declared:
            continue        # the script's own class, function or variable
        n = h.get("line") or 0
        line = masked_lines[n - 1] if 0 < n <= len(masked_lines) else ""
        if _G3_KEYWORD.search(found):
            sev = "error"
        elif re.fullmatch(r"[A-Z]\w*", found):
            key = (n, found)
            if key not in verdicts:
                plain = _NODE_PATH_SPANS.sub(lambda m: " " * len(m.group(0)), line)
                uses = [m for m in re.finditer(rf"(?<![\w.$%]){re.escape(found)}\b", plain)]
                if (line and not uses) or re.match(r"\s*enum\b", line):
                    # only in a node path ($Head/RayCast), as a member (.Sprite), or an enum member: not the class
                    verdicts[key] = None
                else:
                    typed = any(_type_position(plain, m.start(), m.end()) for m in uses)
                    # an error only where it is used as a type; a name a project might well use for its own class
                    # (Camera, World) stays a warning even then
                    verdicts[key] = "error" if typed and found not in ambiguous else "warning"
            sev = verdicts[key]
            if sev is None:
                continue
        elif found.startswith(("update", "translation")):
            sev = "warning"
        else:
            sev = "warning"
        fix = h["hint"].split("Godot 3:", 1)[-1].strip()
        out.append(_finding(h["line"], "godot3_syntax", h["hint"], fix[:1].upper() + fix[1:], sev))
    for n, ln in enumerate(masked_lines, 1):
        for pat, _, hint, sev in _EXTRA_G3:
            for m in pat.finditer(ln):
                name = re.match(r"\w+", m.group(0))
                ident = name.group(0) if name else ""
                if ident in declared:
                    continue        # the script defines it (its own get_world(), a const BUTTON_LEFT...)
                level = sev
                recv = _norm(_receiver(ln, orig_lines[n - 1] if n <= len(orig_lines) else ln, m.start()))
                if ident in ("get_world", "is_network_master") and recv and recv != "self" and \
                        not re.match(r"(\$|%|get_node|get_parent|get_owner|owner|get_tree)", recv):
                    level = "warning"       # someone else's method of the same name
                fix = hint.split("Godot 3:", 1)[-1].strip()
                out.append(_finding(n, "godot3_syntax", f"{m.group(0).strip()}: {hint}", fix[:1].upper() + fix[1:], level))
    return out


def _rule_untyped(code: _Code) -> list[dict]:
    out = []
    for f in code.funcs:
        untyped = [p for p, t, _ in f.params if not t]
        if not untyped and f.ret:
            continue
        parts = []
        if untyped:
            parts.append(f"parameter{'s' if len(untyped) > 1 else ''} {', '.join(untyped)}")
        if not f.ret:
            parts.append("the return type")
        types = {"delta": "float", "_delta": "float", "event": "InputEvent", "_event": "InputEvent",
                 "body": "Node2D" if code.dim == "2d" else "Node3D", "area": "Area2D" if code.dim == "2d" else "Area3D"}
        sig = ", ".join(f"{p}: {t or types.get(p, 'Type')}" for p, t, _ in f.params)
        returns_value = any(re.match(r"return\s+\S", s.text) for s in f.body)
        ret = f.ret or ("void" if not returns_value or f.name in ("_ready", "_process", "_physics_process", "_init")
                        else "Type")
        out.append(_finding(f.line, "untyped_function", f"func {f.name}() has no type for {' and '.join(parts)}.",
                            f"func {f.name}({sig}) -> {ret}:"))
    return out


_RULE_FUNCS = [_rule_node_lookup, _rule_connect, _rule_paths, _rule_parent, _rule_await, _rule_keys, _rule_delta,
               _rule_lerp, _rule_velocity, _rule_forward, _rule_y2d, _rule_gravity, _rule_free, _rule_callback_state,
               _rule_change_scene, _rule_godot3, _rule_untyped]


# ====================================================================================================== API


def lint(code: str, base: str | None = None, rules: list[str] | None = None) -> list[dict]:
    """Static findings for one GDScript script or snippet: [{"line", "rule", "severity", "message", "hint"}],
    sorted by line, errors first on a line. `base` is the class the code extends when it has no `extends` line
    (a snippet); it decides 2D vs 3D and CharacterBody rules (without either, 2D/3D is guessed from Vector2/Vector3).
    `rules` limits the check to those rule names. Line numbers are lines of `code` as given."""
    if not (code or "").strip():
        return []
    unknown = [r for r in (rules or []) if r not in RULES]
    if unknown:
        raise ValueError(f"unknown lint rule(s) {unknown}; known: {', '.join(RULES)}")
    parsed = _Code(code, base)
    found: list[dict] = []
    for fn in _RULE_FUNCS:
        found += fn(parsed)
    if rules:
        found = [f for f in found if f["rule"] in rules]
    seen, out = set(), []
    for f in found:
        key = (f["line"], f["rule"], f["message"])
        if key not in seen:
            seen.add(key)
            out.append(f)
    out.sort(key=lambda f: (f["line"] or 0, _SEV_ORDER[f["severity"]], f["rule"]))
    return out


def counts(findings: list[dict]) -> dict:
    """{"error": n, "warning": n, "info": n} for a list of findings."""
    c = Counter(f["severity"] for f in findings)
    return {s: c.get(s, 0) for s in SEVERITIES}


def has_errors(findings: list[dict]) -> bool:
    return any(f["severity"] == "error" for f in findings)


def format_findings(findings: list[dict], limit: int | None = None) -> str:
    """Findings as text for a model's feedback or a terminal: one line each plus the fix. With `limit`, the rest are
    counted, never silently left out."""
    shown = findings if limit is None else findings[:limit]
    lines = [f"line {f['line']}: [{f['severity']}] {f['message']} Fix: {f['hint']}" for f in shown]
    if limit is not None and len(findings) > limit:
        lines.append(f"... and {len(findings) - limit} more finding(s).")
    return "\n".join(lines)


def _verdict(blocks: list[str], base: str | None, at: str) -> dict:
    findings = []
    for b, code in enumerate(blocks):
        findings += [{**f, "block": b} for f in lint(code, base=base)]
    return {**counts(findings), "findings": findings, "blocks": len(blocks), "checked": at, "version": LINT_VERSION}


def _task_base(task_id) -> str | None:
    if not task_id:
        return None
    try:
        from .godot import load_task
        return load_task(str(task_id)).get("base")
    except Exception:          # noqa: BLE001 — a task that isn't installed only means no base hint
        return None


def lint_pack(pack, write: bool = True, by: str = "lint", report: dict | None = None) -> dict:
    """Lint every piece of GDScript in a pack's samples.jsonl and behaviours (accepted and rejected answers), and
    record the findings. Nothing is dropped, demoted or changed except the added "lint" field:

    - samples.jsonl records: "lint": {"error", "warning", "info", "findings": [... "block"], "blocks", "checked",
      "version"} (records with no GDScript get "lint": {"skipped": why}).
    - behaviours: "lint" for the accepted answer, with the rejected answer's under "lint"["rejected"]. A behaviour
      that no longer has any GDScript (its answer was edited to prose) loses an old "lint" field, so stale findings
      never stay behind; the report counts these as "behaviours_lint_cleared".

    With write=False nothing is written; the report is the same. Returns the report: counts (blocks, records,
    findings by severity), "by_rule" (how often each rule fired), "items" (records with findings: kind, id, part,
    counts, the rules that fired), "accepted_with_errors" (behaviour ids whose accepted answer has lint errors,
    listed for you to look at), "rejected_flagged" (rejected answers lint also catches), notes."""
    from .godot import _sample_blocks, extract_code
    rep = _report(report)
    at = now_iso()
    by_rule: Counter = Counter()
    items: list[dict] = []
    accepted_errors, rejected_flagged = [], []
    cleared: list = []          # behaviours whose old lint field was removed (no code any more)
    samples = pack._read_jsonl("samples.jsonl")
    behaviours = pack.all_behaviours()

    def tally(kind: str, rid, part: str, verdict: dict):
        _count(rep, "blocks", verdict["blocks"])
        for sev in SEVERITIES:
            _count(rep, f"findings_{sev}", verdict[sev])
        for f in verdict["findings"]:
            by_rule[f["rule"]] += 1
        if verdict["findings"]:
            items.append({"kind": kind, "id": rid, "part": part, **{s: verdict[s] for s in SEVERITIES},
                          "rules": sorted({f["rule"] for f in verdict["findings"]})})

    for i, s in enumerate(samples):
        blocks, why = _sample_blocks(s)
        if not blocks:
            _count(rep, "samples_without_code")
            s["lint"] = {"skipped": why, "checked": at, "version": LINT_VERSION}
            continue
        v = _verdict(blocks, s.get("base"), at)
        s["lint"] = v
        _count(rep, "samples_linted")
        tally("sample", s.get("id", i), "code", v)
    for b in behaviours:
        src = b.get("source") or {}
        base = _task_base(src.get("task")) if isinstance(src, dict) else None
        acc = extract_code(b.get("accepted") or "")
        rej = extract_code(b.get("rejected") or "")
        if not acc and not rej:
            _count(rep, "behaviours_without_code")
            if b.pop("lint", None) is not None:
                cleared.append(b.get("id"))
            continue
        lint_rec: dict = {}
        if acc:
            v = _verdict(acc, base, at)
            lint_rec.update(v)
            tally("behaviour", b.get("id"), "accepted", v)
            _count(rep, "behaviours_accepted_linted")
            if v["error"]:
                accepted_errors.append(b.get("id"))
        if rej:
            rv = _verdict(rej, base, at)
            lint_rec["rejected"] = rv
            tally("behaviour", b.get("id"), "rejected", rv)
            _count(rep, "behaviours_rejected_linted")
            if rv["error"] or rv["warning"]:
                rejected_flagged.append(b.get("id"))
        b["lint"] = lint_rec
    rep["by_rule"] = dict(by_rule.most_common())
    rep["items"] = items
    rep["accepted_with_errors"] = accepted_errors
    rep["rejected_flagged"] = rejected_flagged
    rep["version"] = LINT_VERSION
    if accepted_errors:
        _note(rep, f"{len(accepted_errors)} behaviour(s) have an accepted answer with lint errors: "
                   f"{', '.join(map(str, accepted_errors))}. Nothing was changed; look at them (their lint.findings say why).")
    if cleared:
        _count(rep, "behaviours_lint_cleared", len(cleared))
        _note(rep, f"{len(cleared)} behaviour(s) no longer contain GDScript, so their old lint findings were removed: "
                   f"{', '.join(map(str, cleared))}.")
    if write:
        changed = []
        if samples:
            pack._write_jsonl("samples.jsonl", samples)
            changed.append("samples")
        linted = [b for b in behaviours if "lint" in b]
        if linted or cleared:
            pack._write_jsonl("behaviours.jsonl", behaviours)
            changed.append("behaviours")
        if changed:
            c = rep["counts"]
            scope = [x for x in changed if x != "behaviours" or linted]
            parts = []
            if scope:
                parts.append(f"lint checked {c.get('blocks', 0)} code block(s) in {', '.join(scope)}: "
                             f"{c.get('findings_error', 0)} error(s), {c.get('findings_warning', 0)} warning(s), "
                             f"{c.get('findings_info', 0)} note(s)")
            if cleared:
                parts.append(f"{'' if scope else 'lint: '}removed stale lint from {len(cleared)} behaviour(s) that "
                             f"no longer contain code")
            pack.touch(by, "; ".join(parts))
    return rep
