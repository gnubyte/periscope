extends SceneTree
## The part of Periscope's Godot behaviour tests that every task shares.
##
## A task's harness.gd starts with `extends "res://harness_lib.gd"` and overrides run(). run() builds a scene,
## attaches the script being tested (the candidate: res://player.gd, or whatever --candidate=res://... names after
## "--" on the command line), presses keys or moves the mouse, waits physics frames and calls check() for each
## thing it measures.
##
## Every check is printed the moment it is made, as one line "CHECK <secret> {json}", so a test that is killed
## part-way still shows what it found. At the end everything is printed once more as one line "RESULT <secret> {json}":
## {"checks": [{"name", "ok", "detail", ...numbers}], "notes": [...], "frames": N, "error": "..." (only on failure)}.
##
## <secret> is a random word Periscope writes to res://periscope_nonce.txt for each run. The harness reads it and
## deletes the file before the candidate script is loaded, so the candidate (which shares this process and its output)
## can't print a line Periscope would take for the test's own: Periscope ignores CHECK and RESULT lines without it.
## The secret is kept inside a lambda, not in a variable the candidate could read through get_tree(). Run by hand (no
## file), the lines are printed without a secret.
##
## The candidate can still reach the test's own functions through get_tree(). check(), note(), finish() and _emit()
## therefore only work when the test's own code calls them (see _from_harness): a call from the candidate's file, or
## one with no script caller at all (a deferred call, a signal or a thread the candidate set up), is ignored, and
## finish() then adds a failed "test_not_tampered" check. A harness must never add a function that passes its own
## caller's verdict on to check(), and makes each check exactly once. Periscope also compares the RESULT line with the
## CHECK lines printed during the run and distrusts a run where they differ (a script that rewrote `checks`), where
## RESULT is printed twice, or where a check is made twice (a script that called one of the harness's own functions
## to measure a scenario of its choosing under a check's name).
##
## The test never waits forever: after --max-frames=N physics frames it stops and reports what it has. Run it with
## `--headless --fixed-fps 60` so physics frames run as fast as the machine allows, each one 1/60 s of game time.

var candidate_path: String = "res://player.gd"
var max_frames: int = 5000
var candidate: Script = null
var checks: Array = []
var notes: Array = []
var _frames: int = 0
var _finished: bool = false
var _keys: Dictionary = {}
var _tampered: String = ""        # why the run isn't trusted (the candidate called the test's own functions), or ""
var _say: Callable = Callable()   # prints one CHECK/RESULT line with this run's secret (see _keep_secret)


func _initialize() -> void:
	_keep_secret(_read_nonce())
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--candidate="):
			candidate_path = a.trim_prefix("--candidate=")
		elif a.begins_with("--max-frames="):
			max_frames = int(a.trim_prefix("--max-frames="))
	# One mouse event per InputEventMouseMotion, not several merged into one: the mouse tests count on it.
	Input.use_accumulated_input = false
	var loaded = load(candidate_path)
	candidate = loaded as Script
	if candidate == null or not candidate.can_instantiate():
		finish("The script %s has errors, so it could not be loaded." % candidate_path)
		return
	_main.call_deferred()


func _main() -> void:
	await run()
	finish()


## The secret for this run's CHECK and RESULT lines (see the top of this file), read once and the file deleted.
func _read_nonce() -> String:
	var path := "res://periscope_nonce.txt"
	if not FileAccess.file_exists(path):
		return ""
	var text := FileAccess.get_file_as_string(path).strip_edges()
	DirAccess.remove_absolute(ProjectSettings.globalize_path(path))
	return text


## Keep this run's secret where the candidate can't read it: captured by a lambda rather than held in a variable of
## the test (the candidate could read any of those through get_tree()). The lambda prints only for _emit().
func _keep_secret(nonce: String) -> void:
	var prefix := " " + nonce if nonce != "" else ""
	_say = func(kind: String, payload: Dictionary) -> void:
		if _from_harness("_emit"):
			print(kind + prefix + " " + JSON.stringify(payload))


func _emit(kind: String, payload: Dictionary) -> void:
	if _from_harness("_emit"):
		_say.call(kind, payload)


## What the task tests. Each harness overrides this.
func run() -> void:
	pass


func _physics_process(_delta: float) -> bool:
	_frames += 1
	if _frames > max_frames and not _finished:
		finish("The test stopped after %d physics frames without finishing." % max_frames)
	return false


# ------------------------------------------------------------------------------------------------ time and input

## Wait n physics frames.
func frames(n: int) -> void:
	for i in n:
		await physics_frame


## Add these input actions, each bound to a key: {"move_forward": KEY_W, ...}.
func ensure_actions(map: Dictionary) -> void:
	for action in map:
		if not InputMap.has_action(action):
			InputMap.add_action(action)
		var ev := InputEventKey.new()
		ev.keycode = map[action]
		ev.physical_keycode = map[action]
		InputMap.action_add_event(action, ev)
		_keys[action] = map[action]


## Hold an action down: Input.action_press, and the key bound to it, so scripts that poll actions, poll keys or
## react to input events all see it.
func press(action: String) -> void:
	Input.action_press(action)
	_key_event(action, true)


func release(action: String) -> void:
	Input.action_release(action)
	_key_event(action, false)


func release_all() -> void:
	for action in _keys:
		release(action)


func _key_event(action: String, pressed: bool) -> void:
	if not _keys.has(action):
		return
	var ev := InputEventKey.new()
	ev.keycode = _keys[action]
	ev.physical_keycode = _keys[action]
	ev.pressed = pressed
	Input.parse_input_event(ev)


## Move the mouse by `rel` pixels (right and down are positive, as Godot reports them).
func mouse_motion(rel: Vector2) -> void:
	var ev := InputEventMouseMotion.new()
	ev.relative = rel
	ev.screen_relative = rel
	ev.velocity = rel * 60.0
	ev.screen_velocity = rel * 60.0
	ev.position = Vector2(320, 240)
	ev.global_position = ev.position
	Input.parse_input_event(ev)


# ------------------------------------------------------------------------------------------------ the scene

## Give `node` the candidate script. False (and the test finished with the reason) when Godot won't attach it,
## which happens when the script extends a class the node isn't.
func attach(node: Node) -> bool:
	node.set_script(candidate)
	if node.get_script() != candidate:
		finish("The script could not be attached to a %s. Does it start with \"extends %s\"?" % [node.get_class(), node.get_class()])
		return false
	return true


## A large flat floor whose top is at y = 0.
func add_floor_3d() -> StaticBody3D:
	var ground := StaticBody3D.new()
	ground.name = "Floor"
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(400, 1, 400)
	cs.shape = box
	ground.add_child(cs)
	ground.position = Vector3(0, -0.5, 0)
	root.add_child(ground)
	return ground


## Player (CharacterBody3D, origin at its feet) with CollisionShape3D, [Model (Node3D)], Pivot (Node3D, head
## height) and Pivot/Camera3D. Not yet in the tree and no script yet.
func make_body_3d(with_model: bool = false) -> CharacterBody3D:
	var body := CharacterBody3D.new()
	body.name = "Player"
	var cs := CollisionShape3D.new()
	cs.name = "CollisionShape3D"
	var cap := CapsuleShape3D.new()
	cap.radius = 0.4
	cap.height = 1.8
	cs.shape = cap
	cs.position = Vector3(0, 0.9, 0)
	body.add_child(cs)
	if with_model:
		var model := Node3D.new()
		model.name = "Model"
		body.add_child(model)
	var pivot := Node3D.new()
	pivot.name = "Pivot"
	pivot.position = Vector3(0, 1.5, 0)
	var cam := Camera3D.new()
	cam.name = "Camera3D"
	pivot.add_child(cam)
	body.add_child(pivot)
	body.position = Vector3(0, 0.05, 0)
	return body


## Player (CharacterBody2D) with a CollisionShape2D of this size. Not yet in the tree and no script yet.
func make_body_2d(size: Vector2) -> CharacterBody2D:
	var body := CharacterBody2D.new()
	body.name = "Player"
	var cs := CollisionShape2D.new()
	cs.name = "CollisionShape2D"
	var rect := RectangleShape2D.new()
	rect.size = size
	cs.shape = rect
	body.add_child(cs)
	return body


## A wide floor whose top edge is at y = top (2D: +Y is down).
func add_floor_2d(top: float) -> StaticBody2D:
	var ground := StaticBody2D.new()
	ground.name = "Floor"
	var cs := CollisionShape2D.new()
	var rect := RectangleShape2D.new()
	rect.size = Vector2(8000, 40)
	cs.shape = rect
	ground.add_child(cs)
	ground.position = Vector2(0, top + 20.0)
	root.add_child(ground)
	return ground


# ------------------------------------------------------------------------------------------------ measuring

func flat(v: Vector3) -> Vector3:
	return Vector3(v.x, 0.0, v.z)


## Where a Node3D looks (its -Z axis, Godot's forward), flattened onto the ground and normalised.
func forward_of(n: Node3D) -> Vector3:
	return flat(-n.global_transform.basis.z).normalized()


func right_of(n: Node3D) -> Vector3:
	return flat(n.global_transform.basis.x).normalized()


## How far up (+) or down (-) a Node3D looks, in degrees.
func pitch_of(n: Node3D) -> float:
	return rad_to_deg(asin(clampf(-n.global_transform.basis.z.y, -1.0, 1.0)))


func r3(x: float) -> float:
	return snappedf(x, 0.001)


## x rounded to 0.01 for messages (and never "-0.00").
func num(x: float) -> float:
	return snappedf(x, 0.01) + 0.0


func vec(v) -> Array:
	if v is Vector2:
		return [r3(v.x), r3(v.y)]
	return [r3(v.x), r3(v.y), r3(v.z)]


## (x, z) of a 3D vector, for messages.
func xz(v: Vector3) -> String:
	return "(%.2f, %.2f)" % [snappedf(v.x, 0.01) + 0.0, snappedf(v.z, 0.01) + 0.0]


func xy(v: Vector2) -> String:
	return "(%.1f, %.1f)" % [snappedf(v.x, 0.1) + 0.0, snappedf(v.y, 0.1) + 0.0]


## Plain words for a camera yaw in degrees.
func yaw_words(yaw: float) -> String:
	if is_zero_approx(yaw):
		return "the camera facing -Z (not turned)"
	if absf(absf(yaw) - 180.0) < 0.01:
		return "the camera turned around (180°)"
	return "the camera turned %d° %s" % [int(absf(yaw)), "left" if yaw > 0.0 else "right"]


# ------------------------------------------------------------------------------------------------ reporting

func check(name: String, ok: bool, detail: String, data: Dictionary = {}) -> void:
	if not _from_harness("check"):
		return
	var c := {"name": name, "ok": ok, "detail": detail}
	for k in data:
		c[k] = data[k]
	c = c.duplicate(true)      # a copy, so an array the harness goes on changing reads in RESULT as it did in CHECK
	checks.append(c)
	_emit("CHECK", c)


func note(text: String) -> void:
	if not _from_harness("note"):
		return
	notes.append(text)


func finish(error: String = "") -> void:
	if not _from_harness("finish") or _finished:
		return
	_finished = true
	if _tampered != "":
		var c := {"name": "test_not_tampered", "ok": false, "detail": _tampered}
		checks.append(c)
		_emit("CHECK", c)
	var out := {"checks": checks, "notes": notes, "frames": _frames}
	if error != "":
		out["error"] = error
	_emit("RESULT", out)
	quit(0)


## Whether the function asking (check(), note(), finish() or _emit()) was called by the test's own code: its caller's
## frame must come from one of the test's scripts (harness.gd, this file). The candidate shares this process and can
## reach the test through get_tree(), so a call made from its file, or one with no script caller at all (a deferred
## call, a signal or a thread it set up), is refused and the run marked tampered, and finish() then adds a failed
## "test_not_tampered" check: a script can't report its own checks as passed. Only the immediate caller counts, so a
## harness that checks something inside a signal handler the candidate's code triggered is still the harness calling.
## Nothing here reads a variable the candidate could change.
func _from_harness(what: String) -> bool:
	var stack := get_stack()
	if stack.is_empty():
		# A Godot that keeps no script backtraces (get_stack() is always empty) can't tell the callers apart: every
		# call on the main thread is let through, and Periscope's own cross-check of RESULT and CHECK still applies.
		return OS.get_thread_caller_id() == OS.get_main_thread_id()
	# stack[0] is this function, stack[1] the one asking, stack[2] its caller.
	var caller: Dictionary = stack[2] if stack.size() > 2 else {}
	var source := str(caller.get("source", ""))
	if source != "" and _is_harness_script(source):
		return true
	if _tampered == "":
		var how := "through a deferred call, a signal or a thread it set up"
		if source != "":
			how = "(%s line %d)" % [source.get_file(), int(caller.get("line", 0))]
		_tampered = ("The script called the test's own %s() %s, so this run's result isn't trusted: a script must "
				+ "never call the test harness.") % [what.trim_prefix("_"), how]
	return false


## Whether `path` is one of the test's own scripts: this script's (harness.gd) and every script it extends, down to
## this file.
func _is_harness_script(path: String) -> bool:
	var s := get_script() as Script
	while s != null:
		if s.resource_path == path:
			return true
		s = s.get_base_script()
	return false
