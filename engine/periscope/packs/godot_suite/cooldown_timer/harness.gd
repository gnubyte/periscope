extends "res://harness_lib.gd"
## cooldown_timer: an ability that fires at most once per cooldown, measured in game seconds.
##
## Each run builds a fresh Ability (Node, the candidate) under a Player and calls try_fire() on every physics frame
## (through callv, so a try_fire that uses await shows up as a coroutine instead of stopping the test). The harness
## keeps its own game clock: each physics frame is 1/ticks-per-second x Engine.time_scale seconds of game time.
## A shot is a `fired` emission; its time is the game time of the call that caused it.
##
##   first call on a fresh ability returns true and fires; a second call in the same frame returns false.
##   60, 30 and 144 physics ticks per second, and slow motion (Engine.time_scale 0.5 at 60 ticks), each for 2 s of
##   game time: the first shot at 0 s, every gap between shots 0.47-0.57 s (0.5 s; one or two frames late is fine,
##   and up to 0.03 s early, because a countdown in _process follows process frames, which drift a little against
##   physics frames at 144 Hz), and no stretch at the end longer than 0.57 s without a shot. That is 4 shots (a 5th
##   just before 2 s only if every gap ran early). Judging the spacing rather than an exact count keeps that drift
##   from flipping the result.
##   cooldown = 0.35 set before the node is ready (as the Inspector would): gaps 0.32-0.42 s, 6 shots in 2 s.
##   pause: fire, 0.2 s of calls, get_tree().paused for 1 s, unpause, keep calling: the next shot must come 0.5 s of
##   unpaused game time after the first (the cooldown doesn't run down while paused).
## Engine.physics_ticks_per_second and Engine.time_scale are put back to 60 and 1 after every run.

const COOLDOWN := 0.5
const WINDOW := 2.0
const EARLY := 0.03
const LATE := 0.07

var player: CharacterBody2D
var ability: Node
var shots: Array = []
var now := 0.0
var coroutine := false


func run() -> void:
	player = make_body_2d(Vector2(24, 48))
	root.add_child(player)

	# The first call fires, a second call in the same frame doesn't.
	if not await spawn(-1.0):
		return
	now = 0.0
	var r1 = fire()
	var after1 := shots.size()
	var r2 = fire()
	var after2 := shots.size()
	var ok: bool = r1 is bool and r1 == true and after1 == 1 and r2 is bool and r2 == false and after2 == 1
	check("first_call_fires", ok,
		"A fresh ability fired on the first try_fire() (returned true) and refused a second call in the same frame (false)." if ok else
		"On a fresh ability the first try_fire() returned %s with %d `fired` emission(s), and a second call right after returned %s with %d more; expected true and one shot, then false and none (it is ready at the start)." % [
			show(r1), after1, show(r2), after2 - after1],
		{"first": show(r1), "second": show(r2)})
	await despawn()

	var res60 := await burst(60, 1.0, -1.0)
	var bools: Array = res60["mismatch"]
	ok = bools.is_empty() and not res60["coroutine"]
	check("returns_bool", ok,
		"try_fire() returned true exactly on the calls that fired and false on the others." if ok else
		("try_fire() is a coroutine (it uses await), so callers get a GDScriptFunctionState instead of true/false; it must decide and return right away. Start the cooldown with a Timer node or a countdown in _process, not await.") if res60["coroutine"] else
		"try_fire() returned %s; it must return true when it fires (and emits `fired`) and false when it is cooling down." % ", ".join(bools.slice(0, 3)),
		{"mismatches": bools.slice(0, 5)})
	judge("cooldown_60hz", res60, 60, 1.0, COOLDOWN)
	judge("cooldown_30hz", await burst(30, 1.0, -1.0), 30, 1.0, COOLDOWN)
	judge("cooldown_144hz", await burst(144, 1.0, -1.0), 144, 1.0, COOLDOWN)
	judge("cooldown_slow_motion", await burst(60, 0.5, -1.0), 60, 0.5, COOLDOWN)
	judge("uses_cooldown_export", await burst(60, 1.0, 0.35), 60, 1.0, 0.35)
	await pause_test()


## A fresh Ability under the Player, cooldown set first when >= 0. False (test finished) if the API is missing.
func spawn(cooldown: float) -> bool:
	ability = Node.new()
	ability.name = "Ability"
	if not attach(ability):
		return false
	if not ability.has_method("try_fire"):
		finish("ability.gd has no try_fire() function; the test calls try_fire() -> bool.")
		return false
	if not ability.has_signal("fired"):
		finish("ability.gd has no `fired` signal; declare `signal fired`.")
		return false
	if cooldown >= 0.0:
		if not "cooldown" in ability:
			finish("ability.gd has no `cooldown` property; declare `@export var cooldown: float = 0.5`.")
			return false
		ability.set("cooldown", cooldown)
	ability.connect("fired", func(...args): shots.append(now))
	shots.clear()
	coroutine = false
	player.add_child(ability)
	await frames(1)
	return true


func despawn() -> void:
	ability.queue_free()
	await frames(1)


func fire():
	var r = ability.callv("try_fire", [])
	if r is Object and r.get_class() == "GDScriptFunctionState":
		coroutine = true
		return "a coroutine"
	return r


## Call try_fire() on every physics frame for 2 s of game time at `rate` ticks per second and this time scale.
func burst(rate: int, scale: float, cooldown: float) -> Dictionary:
	Engine.physics_ticks_per_second = rate
	Engine.time_scale = scale
	await frames(3)
	var out := {"shots": [], "mismatch": [], "coroutine": false, "error": ""}
	if not await spawn(cooldown):
		out["error"] = "not set up"
		_reset()
		return out
	var tick := scale / float(rate)
	var calls := int(round(WINDOW / tick))
	for i in calls:
		now = i * tick
		var before := shots.size()
		var r = fire()
		var shot := shots.size() > before
		if not (r is bool) or r != shot:
			out["mismatch"].append("%s at %.2f s when it %s" % [show(r), now, "fired" if shot else "didn't fire"])
		if i < calls - 1:
			await frames(1)
	out["shots"] = shots.duplicate()
	out["coroutine"] = coroutine
	await despawn()
	_reset()
	await frames(2)
	return out


func _reset() -> void:
	Engine.physics_ticks_per_second = 60
	Engine.time_scale = 1.0


func judge(name: String, res: Dictionary, rate: int, scale: float, cooldown: float) -> void:
	var s: Array = res["shots"]
	var gaps: Array = []
	for i in range(1, s.size()):
		gaps.append(s[i] - s[i - 1])
	var lo := cooldown - EARLY
	var hi := cooldown + LATE
	var gaps_ok := gaps.all(func(g): return g >= lo and g <= hi)
	var tail: float = WINDOW - s[-1] if not s.is_empty() else WINDOW
	var want := int(ceil(WINDOW / cooldown - 0.001))
	var ok: bool = not s.is_empty() and s[0] < 0.001 and gaps_ok and tail <= hi
	var where := "%d physics ticks per second" % rate
	if scale != 1.0:
		where += " in slow motion (Engine.time_scale = %s)" % str(scale)
	if cooldown != COOLDOWN:
		where += " with cooldown = %s" % str(cooldown)
	var times := ", ".join(s.slice(0, 8).map(func(t): return "%.2f" % t)) + (" ..." if s.size() > 8 else "")
	var detail := "At %s, 2 s of try_fire() every physics frame gave %d shots at %s s." % [where, s.size(), times]
	if not ok:
		detail = "At %s, calling try_fire() every physics frame for 2 s of game time gave %d shot(s)%s; expected a shot at 0 s and then one every %s s (each gap %.2f-%.2f s, so %d shots in 2 s). %s" % [
			where, s.size(), " at " + times + " s" if not s.is_empty() else "", str(cooldown), lo, hi, want, hint(s, gaps, rate, scale, cooldown)]
	check(name, ok, detail, {"shots": s.map(func(t): return r3(t)), "gaps": gaps.map(func(g): return r3(g))})


## A guess at the cause, from the shape of the shots.
func hint(s: Array, gaps: Array, rate: int, scale: float, cooldown: float) -> String:
	if s.is_empty():
		return "try_fire() never emitted `fired`."
	if s.size() == 1:
		return "The cooldown never ran out in game time. Wall-clock time (Time.get_ticks_msec()) doesn't follow game time (pauses, Engine.time_scale, fast tests); count down with delta or use a Timer node."
	var shortest: float = gaps.min()
	var mean: float = (s[-1] - s[0]) / gaps.size()
	if gaps.all(func(g): return g >= cooldown - EARLY and g <= cooldown + LATE):
		return "It stopped firing: the last shot was at %.2f s although try_fire() was called until 2 s." % s[-1]
	if shortest < 0.1:
		return "Some shots came %.3f s apart: something makes the ability ready again almost every frame, e.g. a new await or create_timer() started on every _process call, so the coroutines pile up. Start exactly one cooldown per shot." % shortest
	var frame_counted := cooldown * 60.0 * scale / rate
	if absf(mean - frame_counted) < 0.03 and absf(mean - cooldown) > 0.03:
		var tick := scale / float(rate)                 # game seconds per physics frame here
		var here := "%d ticks per second" % rate + (" with Engine.time_scale = %s" % str(scale) if scale != 1.0 else "")
		return "Each gap is %d physics frames, which is %s s only at 60 ticks per second and normal speed; here, at %s, %d frames are %.2f s of game time. The cooldown counts frames instead of seconds, so it changes with the frame rate and time scale. Count down with delta (game time) or use a Timer node." % [
			int(round(mean / tick)), str(cooldown), here, int(round(mean / tick)), mean]
	if cooldown != COOLDOWN and absf(mean - COOLDOWN) <= LATE:
		return "The gaps (%.2f s) match the default 0.5 s, not the cooldown of %s s that was set before the node was ready (as the Inspector does): the script doesn't use the value set in the Inspector. Read `cooldown` each time a shot starts the cooldown (or in _ready()); a var initialiser (var _wait := cooldown) or _init() runs before the Inspector value is applied, and a hard-coded 0.5 never follows it." % [mean, str(cooldown)]
	return "The cooldown must last %s s of game time: count down with delta in _process/_physics_process or use a one-shot Timer node with wait_time = cooldown." % str(cooldown)


func pause_test() -> void:
	_reset()
	await frames(2)
	if not await spawn(-1.0):
		return
	var tick := 1.0 / 60.0
	now = 0.0
	fire()
	for i in range(1, 13):
		await frames(1)
		now = i * tick
		fire()
	var early := shots.size()
	paused = true
	await frames(60)
	paused = false
	var next := -1.0
	for j in range(1, 61):
		await frames(1)
		now = 12 * tick + j * tick
		fire()
		if shots.size() > early:
			next = shots[early]
			break
	var ok := early == 1 and next >= COOLDOWN - EARLY and next <= COOLDOWN + LATE
	var detail := "Fired at 0 s, paused for 1 s at 0.2 s, and after unpausing fired again at %.2f s of unpaused game time." % next
	if early != 1:
		detail = "Before the pause it fired %d times in 0.2 s of calls; expected 1." % early
	elif next < 0.0:
		detail = "After a 1 s pause at 0.2 s, 1 s of calls after unpausing never fired again; the cooldown should finish 0.3 s after unpausing."
	elif next < COOLDOWN - EARLY:
		detail = "Fired at 0 s, then the game was paused at 0.2 s for 1 s; right after unpausing it fired again at %.2f s of unpaused game time, so the cooldown kept running while get_tree().paused was true. Use a Timer node or count down with delta in _process/_physics_process (both stop while paused); get_tree().create_timer() keeps running during pause unless you pass process_always = false, and Time.get_ticks_msec() never stops." % next
	elif next > COOLDOWN + LATE:
		detail = "Fired at 0 s, paused at 0.2 s for 1 s; after unpausing it fired again only at %.2f s of unpaused game time; expected 0.5 s (the time before the pause counts)." % next
	check("pause_holds_cooldown", ok, detail, {"next_shot": r3(next)})
	await despawn()


func show(v) -> String:
	if v == null:
		return "null"
	return str(v) if v is bool or v is String else "%s (%s)" % [str(v), type_string(typeof(v))]
