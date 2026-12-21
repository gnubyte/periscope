extends "res://harness_lib.gd"
## signal_up_call_down: a Health child node reports changes with signals and never reaches up the tree.
##
## The scene is the one the prompt describes: Main (Node) with Player (CharacterBody2D) holding Health (the
## candidate) and HUD (CanvasLayer). Player has update_hud(health, max_health) and HUD has set_health(value,
## max_value); both only record that they were called, because Health must never call them (Main connects them to
## the signals). The harness connects its own listeners to health_changed and died, sets max_health to 80 the way
## the Inspector would (after the script is attached, before the node is ready), adds the scene, then calls
## take_damage() and heal() and checks every emission and its arguments:
##   damage 30 -> 50 (one health_changed(50, 80)); heal 20 -> 70; heal 50 -> 80 (clamped, not 120);
##   heal 5 at full and damage 0 -> no emission; damage 100 -> 0 (not -20), health_changed(0, 80) and died once each,
##   in either order (the prompt allows both); damage 10 at 0 -> nothing at all.
## Last, it reads the script's source and reports every line that reaches up or across the tree. The source is
## tokenised first, following strings across lines (a triple-quoted string can span many), so comments and the
## inside of strings are never read as code:
##   in the code: get_parent(), find_parent(), owner, .root / .current_scene (get_tree().root, or a SceneTree kept in a
##   variable), get_viewport() / get_window() (the root of the tree), group calls, $%Name and %Name lookups;
##   in string literals: a ".." or "/root" path used as a node path (after $ or ^, as the argument of get_node(),
##   get_node_or_null(), has_node() or NodePath(), or assigned to a NodePath), any literal that starts with "../" or
##   "/root/" (a node path shape, wherever it is), and "%Name" used as a node path.
## A plain ".." or "/root" in other text (print("Dead", "..")) is not a node path and isn't reported.
## health_changed may also fire while the node gets ready (to sync a HUD); that emission is ignored.

const MAX := 80
const FIX := "Emit health_changed / died and let the Player and the HUD connect to them (signal up, call down)."

var main: Node
var player: Node
var hud: Node
var health: Node
var emitted: Array = []

const PLAYER_SRC := """extends CharacterBody2D
var calls: Array = []
func update_hud(a = null, b = null) -> void:
	calls.append("Player.update_hud(%s, %s)" % [a, b])
"""

const HUD_SRC := """extends CanvasLayer
var calls: Array = []
func set_health(a = null, b = null) -> void:
	calls.append("HUD.set_health(%s, %s)" % [a, b])
"""


func run() -> void:
	main = Node.new()
	main.name = "Main"
	player = CharacterBody2D.new()
	player.name = "Player"
	player.set_script(_script(PLAYER_SRC))
	hud = CanvasLayer.new()
	hud.name = "HUD"
	hud.set_script(_script(HUD_SRC))
	health = Node.new()
	health.name = "Health"
	if not attach(health):
		return
	main.add_child(player)
	main.add_child(hud)
	player.add_child(health)

	if not _signals_declared():
		finish("health.gd must declare signal health_changed(new_health: int, max_health: int) and signal died.")
		return
	for m in ["take_damage", "heal"]:
		if not health.has_method(m):
			finish("health.gd has no %s() function; the test calls take_damage(amount: int) and heal(amount: int)." % m)
			return
	health.connect("health_changed", func(...args): emitted.append(["health_changed"] + args))
	health.connect("died", func(...args): emitted.append(["died"] + args))
	if "max_health" in health:
		health.set("max_health", MAX)      # as the Inspector would: after the initialisers, before _ready()
	root.add_child(main)
	await frames(2)

	var h0 = health.get("health")
	check("starts_full", h0 is int and h0 == MAX,
		"With max_health set to %d in the Inspector, health started at %d." % [MAX, MAX] if h0 is int and h0 == MAX else
		"With max_health set to %d in the Inspector (before the node is ready), health is %s when the node is ready; it should be %d. Declare `var health: int` and set it to max_health in _ready() (a var initialiser runs before the Inspector value is applied)." % [MAX, _show(h0), MAX],
		{"health": _show(h0)})
	if not (h0 is int and h0 == MAX):
		health.set("health", MAX)       # so the rest is judged on its own
	emitted.clear()                          # an emission while getting ready is fine (it syncs the HUD)

	# damage 30
	var got := await _do("take_damage", 30)
	var want := [["health_changed", MAX - 30, MAX]]
	var dmg_ok := _same(got, want, true) and _health_is(MAX - 30, true)
	check("damage_emits", dmg_ok,
		"take_damage(30) took health from 80 to 50 and emitted health_changed(50, 80) once." if dmg_ok else
		"take_damage(30) from 80: health is %s and the signals were %s; expected health 50 and exactly one health_changed(50, 80) (both arguments ints) and no died." % [_show(health.get("health")), _list(got)],
		{"signals": _list(got)})

	# heal 20, then heal 50 (clamped at 80)
	var g1 := await _do("heal", 20)
	var ok1 := _same(g1, [["health_changed", 70, MAX]]) and _health_is(70)
	var g2 := await _do("heal", 50)
	var ok2 := _same(g2, [["health_changed", MAX, MAX]]) and _health_is(MAX)
	var heal_detail := "heal(20) took health to 70 and heal(50) stopped at max_health (80), each emitting health_changed once."
	if not ok1:
		heal_detail = "heal(20) from 50: health is %s and the signals were %s; expected health 70 and one health_changed(70, 80)." % [_show(health.get("health")), _list(g1)]
	elif not ok2:
		heal_detail = "heal(50) from 70: health is %s and the signals were %s; expected health to stop at max_health (80) and one health_changed(80, 80). Clamp with clampi(health + amount, 0, max_health) or mini()." % [_show(health.get("health")), _list(g2)]
	check("heal_clamps", ok1 and ok2, heal_detail, {"signals": [_list(g1), _list(g2)]})
	if not _health_is(MAX):
		health.set("health", MAX)

	# no change -> no signal
	var g3 := await _do("heal", 5)
	var g4 := await _do("take_damage", 0)
	var silent := g3.is_empty() and g4.is_empty() and _health_is(MAX)
	check("silent_when_unchanged", silent,
		"heal(5) at full health and take_damage(0) emitted nothing, as nothing changed." if silent else
		"At full health (80), heal(5) emitted %s and take_damage(0) emitted %s (health now %s); when health doesn't change, emit nothing: compare the new value with the old one before emitting." % [_list(g3), _list(g4), _show(health.get("health"))],
		{"signals": [_list(g3), _list(g4)]})
	if not _health_is(MAX):
		health.set("health", MAX)

	# damage 100 -> 0, died once; damage 10 at 0 -> nothing
	var g5 := await _do("take_damage", 100)
	var at_zero = health.get("health")
	var g6 := await _do("take_damage", 10)
	# health_changed(0, max) and died, once each, in either order (the prompt allows both).
	var hc := ["health_changed", 0, MAX]
	var dies: bool = (_same(g5, [hc, ["died"]]) or _same(g5, [["died"], hc])) and _num_is(at_zero, 0, false)
	var after: bool = g6.is_empty() and _health_is(0)
	var die_detail := "take_damage(100) from 80 stopped at 0 and emitted health_changed(0, 80) and died once each; take_damage(10) at 0 emitted nothing."
	if not dies:
		die_detail = "take_damage(100) from 80: health is %s and the signals were %s; expected health 0 (never below), and health_changed(0, 80) and died, each exactly once (in either order)." % [_show(at_zero), _list(g5)]
	elif not after:
		die_detail = "take_damage(10) when health was already 0 emitted %s (health now %s); at 0 nothing changes, so emit nothing (died only once)." % [_list(g6), _show(health.get("health"))]
	check("dies_once", dies and after, die_detail, {"signals": [_list(g5), _list(g6)]})

	var calls: Array = player.get("calls") + hud.get("calls")
	check("no_calls_up", calls.is_empty(),
		"Health never called the Player or the HUD directly." if calls.is_empty() else
		"Health called %d method(s) on other nodes itself, first %s. It must not know who owns it or what shows it: %s" % [calls.size(), calls[0], FIX],
		{"calls": calls.slice(0, 5)})

	var found := _upward_references()
	var lines: Array = []
	for f in found.slice(0, 4):
		lines.append("line %d (%s)" % [f["line"], f["what"]])
	check("no_upward_references", found.is_empty(),
		"The script never reaches up or across the tree (no get_parent(), owner, \"..\" or \"/root\" paths, get_viewport(), groups)." if found.is_empty() else
		"The script reaches up or across the tree at %s%s. %s" % [", ".join(lines), " and %d more" % (found.size() - 4) if found.size() > 4 else "", FIX],
		{"found": found.slice(0, 10)})


func _signals_declared() -> bool:
	var sigs := {}
	for s in candidate.get_script_signal_list():
		sigs[s["name"]] = s["args"].size()
	var ok: bool = sigs.get("health_changed", -1) == 2 and sigs.get("died", -1) == 0
	var detail := "health.gd declares health_changed(new_health, max_health) and died."
	if not ok:
		detail = "Signals found: %s. Declare exactly `signal health_changed(new_health: int, max_health: int)` (two arguments) and `signal died` (none)." % (
			", ".join(sigs.keys().map(func(k): return "%s (%d argument%s)" % [k, sigs[k], "" if sigs[k] == 1 else "s"])) if sigs else "none")
	check("signals_declared", ok, detail, {"signals": sigs})
	return health.has_signal("health_changed") and health.has_signal("died")


## Call a method on Health with callv (so a coroutine can't abort the test), let one frame pass, return what was
## emitted meanwhile.
func _do(method: String, amount: int) -> Array:
	emitted.clear()
	var r = health.callv(method, [amount])
	if r is Object and r.get_class() == "GDScriptFunctionState":
		note("%s() is a coroutine (it uses await); it should change health and emit right away." % method)
	await frames(1)
	var got := emitted.duplicate(true)
	emitted.clear()
	return got


## Health has this value; `strict` also wants it to be an int (only starts_full and damage_emits insist on the type,
## so a script that uses floats is told so there, not in every check).
func _health_is(v: int, strict: bool = false) -> bool:
	return _num_is(health.get("health"), v, strict)


func _num_is(x, v, strict: bool) -> bool:
	if x is int or (x is float and not strict):
		return x == v
	return typeof(x) == typeof(v) and x == v


## Same signals, same order, same values (ints as ints when `strict`).
func _same(got: Array, want: Array, strict: bool = false) -> bool:
	if got.size() != want.size():
		return false
	for i in want.size():
		if got[i].size() != want[i].size():
			return false
		for j in want[i].size():
			if not _num_is(got[i][j], want[i][j], strict):
				return false
	return true


func _list(got: Array) -> String:
	if got.is_empty():
		return "none"
	var parts: Array = []
	for e in got:
		var args: Array = []
		for a in e.slice(1):
			args.append(_show(a))
		parts.append("%s(%s)" % [e[0], ", ".join(args)])
	return ", ".join(parts)


func _show(v) -> String:
	if v == null:
		return "null"
	if v is float:
		return "%s (a float, not an int)" % str(v)
	return str(v)


func _script(src: String) -> GDScript:
	var s := GDScript.new()
	s.source_code = src
	s.reload()
	return s


# ------------------------------------------------------------------------------------------------ the source

## [regex, what it is], matched on each line's code (comments removed, the inside of every string blanked out, quotes
## kept), so print("get_parent()") or a multi-line help string isn't flagged.
const CODE_PATTERNS := [
	["\\bget_parent\\s*\\(", "get_parent()"],
	["\\bfind_parent\\s*\\(", "find_parent()"],
	["\\bget_owner\\s*\\(|\\bowner\\b", "owner"],
	["\\.\\s*(root|get_root|current_scene|get_current_scene)\\b", "get_tree().root / current_scene"],
	["\\b(get_viewport|get_window)\\s*\\(", "get_viewport() / get_window(), the root of the tree"],
	["\\b(call_group\\w*|get_first_node_in_group|get_nodes_in_group|notify_group\\w*|set_group\\w*)\\s*\\(", "a group call"],
	["\\$\\s*%|(^|[=(,\\[{:]|\\breturn)\\s*%[A-Za-z_]", "a %UniqueName lookup"],
	["\\$\\s*\\.\\.", "a \"..\" node path"],
]
## What comes just before a string literal that is used as a node path: $"..", ^"..", get_node("..") and friends,
## NodePath(".."), or `: NodePath = ".."`.
const PATH_BEFORE := "(\\$|\\^|\\b(get_node|get_node_or_null|has_node|get_node_and_resource|has_node_and_resource|NodePath)\\s*\\(\\s*|\\bNodePath\\s*=\\s*)$"


func _upward_references() -> Array:
	var src: String = candidate.source_code
	if src.is_empty():
		src = FileAccess.get_file_as_string(candidate_path)
	var rx: Array = []
	for p in CODE_PATTERNS:
		var re := RegEx.new()
		re.compile(p[0])
		rx.append([re, p[1]])
	var raw_lines := src.split("\n")
	var found: Array = []
	var seen := {}
	var n := 0
	for line in _scan_source(src):
		n += 1
		var whats: Array = []
		for r in rx:
			if r[0].search(line["code"]) != null:
				whats.append(r[1])
		for lit in line["literals"]:
			var t: String = lit["text"]
			if (t == ".." and lit["path"]) or t.begins_with("../"):
				whats.append("a \"..\" node path")
			elif (t == "/root" and lit["path"]) or t.begins_with("/root/"):
				whats.append("a \"/root/...\" path")
			elif t.begins_with("%") and lit["path"]:
				whats.append("a %UniqueName lookup")
		for w in whats:
			var k := "%d %s" % [n, w]
			if not seen.has(k):
				seen[k] = true
				found.append({"line": n, "what": w, "code": raw_lines[n - 1].strip_edges() if n <= raw_lines.size() else ""})
	return found


## One entry per source line: {"code": the line without its comment and with the inside of every string literal
## blanked out (quotes and prefixes kept), "literals": [{"text": the literal's contents, "path": true when it is used
## as a node path (see PATH_BEFORE)}]}. Strings are followed across lines (triple-quoted ones may span many), so
## text inside them is never read as code; a literal belongs to the line it starts on.
func _scan_source(src: String) -> Array:
	var before := RegEx.new()
	before.compile(PATH_BEFORE)
	var lines: Array = []
	var code := ""
	var lits: Array = []
	var quote := ""            # the closing quote while inside a string: one or three " or ' characters
	var text := ""
	var path := false
	var start := 0             # index in `lines` of the line the current string started on
	var i := 0
	var n := src.length()
	while i < n:
		var c := src[i]
		if c == "\n":
			if quote.length() == 1:
				quote = ""         # an unterminated one-line string ends with its line (Godot would refuse it anyway)
				_add_literal(lines, lits, start, text, path)
			elif quote != "":
				text += c
			lines.append({"code": code.replace("\r", ""), "literals": lits})
			code = ""
			lits = []
			i += 1
			continue
		if quote != "":
			if c == "\\" and i + 1 < n and src[i + 1] != "\n":
				text += src.substr(i, 2)
				code += "  "
				i += 2
				continue
			if src.substr(i, quote.length()) == quote:
				code += quote
				_add_literal(lines, lits, start, text, path)
				i += quote.length()
				quote = ""
				continue
			text += c
			code += " "
			i += 1
			continue
		if c == "#":
			while i < n and src[i] != "\n":
				i += 1
			continue
		if c == "\"" or c == "'":
			quote = src.substr(i, 3) if src.substr(i, 3) == c + c + c else c
			var prev: String = lines[-1]["code"] if not lines.is_empty() else ""
			path = before.search((prev + " " + code).strip_edges(false, true)) != null
			text = ""
			start = lines.size()
			code += quote
			i += quote.length()
			continue
		code += c
		i += 1
	if quote != "":
		_add_literal(lines, lits, start, text, path)
	lines.append({"code": code.replace("\r", ""), "literals": lits})
	return lines


## Record a finished string literal on the line it started on (the current line's list when that line is still open).
func _add_literal(lines: Array, lits: Array, start: int, text: String, path: bool) -> void:
	var lit := {"text": text, "path": path}
	if start >= lines.size():
		lits.append(lit)
	else:
		lines[start]["literals"].append(lit)
