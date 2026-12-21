extends "res://harness_lib.gd"
## state_machine_enemy: an enemy with IDLE, CHASE, ATTACK and RETURN states, with hysteresis at every boundary.
##
## A floor, the enemy (CharacterBody3D at the origin, origin at its feet, capsule 0.4 x 1.8) and a target Node3D
## (the player, no collision). The harness sets `target`, connects state_changed and records every transition with
## the distance at that moment. Distances are measured on the ground (x and z); the target is always put at the
## enemy's height. To test a threshold the harness places the target at an exact distance from the enemy on every
## frame (so it doesn't matter how the enemy moves); to test movement it leaves the target in one place.
##
##   20 frames, target 20 m away: IDLE, standing still, no transitions.
##   9 m for 15 frames: still IDLE.  7 m: IDLE -> CHASE within 5 frames.
##   target left at 7 m: the enemy walks toward it at 4 m/s (3.4-4.6 accepted) ... CHASE -> ATTACK below 1.5 m,
##   then stands still in ATTACK for 20 frames.
##   the target sways between 1.45 and 1.6 m every 2 frames for 40 frames, then 1.9 m for 20: no transition at all
##   (ATTACK is left only beyond 2 m; a machine that leaves at 1.5 m flickers here).
##   2.4 m: ATTACK -> CHASE (an enemy that already left ATTACK is first put back by holding the target at 1.2 m for
##   up to 5 frames, so this is judged on its own).  7.8/8.3 m sway, then 10 m and 11.5 m: still CHASE (it gives up only beyond 12 m).
##   13 m: CHASE -> RETURN (an enemy that already stopped chasing is first put back by holding the target at 7 m for
##   up to 5 frames). The target is then left 40 m away: the enemy walks home at 4 m/s, RETURN -> IDLE within
##   0.5 m of home (0.6 m accepted), then stays IDLE and still for 20 frames.
##   In all: IDLE->CHASE, CHASE->ATTACK, ATTACK->CHASE, CHASE->RETURN, RETURN->IDLE, each exactly once.

const DIR := Vector3(0.6, 0.0, -0.8)       # where the target is put, seen from the enemy (unit length)
const SPEED_MIN := 3.4
const SPEED_MAX := 4.6
const REACT := 5                           # frames a transition may take after the distance crosses its threshold
const HYSTERESIS := "Use a larger distance to leave a state than to enter it (hysteresis): enter ATTACK below 1.5 m but leave it only beyond 2 m; enter CHASE below 8 m but give up only beyond 12 m."

var enemy: CharacterBody3D
var target: Node3D
var S := {"IDLE": 0, "CHASE": 1, "ATTACK": 2, "RETURN": 3}
var events: Array = []
var home := Vector3.ZERO


func run() -> void:
	add_floor_3d()
	target = Node3D.new()
	target.name = "Player"
	root.add_child(target)
	target.global_position = DIR * 20.0
	enemy = CharacterBody3D.new()
	enemy.name = "Enemy"
	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.4
	cap.height = 1.8
	cs.shape = cap
	cs.position = Vector3(0, 0.9, 0)
	enemy.add_child(cs)
	enemy.position = Vector3(0, 0.05, 0)
	if not attach(enemy):
		return
	if not _read_api():
		return
	enemy.set("target", target)
	enemy.connect("state_changed", _on_state_changed)
	root.add_child(enemy)
	await frames(20)
	home = enemy.global_position

	# IDLE at the start.
	var moved := flat(enemy.global_position - Vector3(0, 0.05, 0)).length()
	var ok: bool = events.is_empty() and state() == S.IDLE and moved < 0.05
	check("starts_idle", ok,
		"With the target 20 m away the enemy stayed IDLE and still." if ok else
		"With the target 20 m away, after 20 frames the enemy is %s, made the transitions %s and moved %.2f m; it should stay IDLE and still." % [sname(state()), seq(events), moved],
		{"state": sname(state()), "moved": r3(moved)})

	# 9 m: still IDLE. 7 m: CHASE.
	var n0 := events.size()
	await hold(9.0, 15)
	ok = events.size() == n0 and state() == S.IDLE
	check("idle_beyond_8m", ok,
		"With the target 9 m away the enemy stayed IDLE." if ok else
		"With the target 9 m away (beyond the 8 m detection range) the enemy %s; it should stay IDLE until the target is within 8 m." % did(n0),
		{"events": seq(events.slice(n0))})
	n0 = events.size()
	await wait_for(S.CHASE, REACT, 7.0)
	ok = state() == S.CHASE and _new_are(n0, [["IDLE", "CHASE"]])
	check("chase_within_8m", ok,
		"With the target 7 m away the enemy went IDLE -> CHASE (once)." if ok else
		"With the target 7 m away (within 8 m) the enemy %s within %d frames and is %s; it should go IDLE -> CHASE once." % [did(n0), REACT, sname(state())],
		{"events": seq(events.slice(n0))})

	# Target left in place: walks toward it, then ATTACK below 1.5 m.
	var spot := target.global_position
	await frames(10)
	var walk := await measure(15, spot)
	ok = state() == S.CHASE and walk[0] >= SPEED_MIN and walk[0] <= SPEED_MAX and walk[1] >= 0.95
	check("chases_toward_target", ok,
		"In CHASE it walked toward the target at %.2f m/s (alignment %.2f)." % [walk[0], walk[1]] if ok else
		"In CHASE (state now %s) the enemy moved at %.2f m/s, alignment %.2f with the direction to the target; it should walk toward the target at 4.0 m/s (%.1f-%.1f accepted, alignment >= 0.95) using velocity and move_and_slide()." % [sname(state()), walk[0], walk[1], SPEED_MIN, SPEED_MAX],
		{"speed": r3(walk[0]), "alignment": r3(walk[1])})
	n0 = events.size()
	await wait_for(S.ATTACK, 150, -1.0)
	var at_d: float = events[n0]["d"] if events.size() > n0 else -1.0
	ok = state() == S.ATTACK and _new_are(n0, [["CHASE", "ATTACK"]]) and at_d >= 1.0 and at_d <= 1.6
	check("attack_within_1_5m", ok,
		"It reached the target and went CHASE -> ATTACK at %.2f m." % at_d if ok else
		"Walking up to a target that stood still, the enemy %s and is %s (%.2f m from the target); it should go CHASE -> ATTACK once, when closer than 1.5 m." % [did(n0), sname(state()), dist()],
		{"events": seq(events.slice(n0)), "distance": r3(dist())})
	n0 = events.size()
	var p0 := enemy.global_position
	await frames(20)
	moved = flat(enemy.global_position - p0).length()
	ok = state() == S.ATTACK and events.size() == n0 and moved < 0.05
	check("attack_stands_still", ok,
		"In ATTACK it stood still for 20 frames." if ok else
		"In ATTACK (state now %s) the enemy moved %.2f m in 20 frames and %s; it should stand still (velocity zero) while attacking." % [sname(state()), moved, did(n0)],
		{"moved": r3(moved)})

	# The flicker test: sway inside the 1.5-2 m band.
	n0 = events.size()
	var was = state()
	for i in 40:
		place(1.45 if (i / 2) % 2 == 0 else 1.6)
		await frames(1)
	await hold(1.9, 20)
	ok = was == S.ATTACK and events.size() == n0 and state() == S.ATTACK
	var flick := "Not judged: the enemy was %s, not ATTACK, when this step began." % sname(was)
	if was == S.ATTACK:
		flick = "While the target swayed between 1.45 m and 1.9 m the enemy stayed in ATTACK." if ok else \
			"While the target swayed between 1.45 m and 1.9 m (never beyond 2 m) the state changed %d time(s): %s. That is flicker. %s" % [
				events.size() - n0, seq(events.slice(n0, n0 + 4)) + (" ..." if events.size() - n0 > 4 else ""), HYSTERESIS]
	check("no_flicker_near_attack_range", ok, flick, {"transitions": events.size() - n0})

	# 2.4 m: back to CHASE. An enemy that already left ATTACK in the band above (no_flicker_near_attack_range has
	# reported that) is first put back: the target is held 1.2 m away for up to REACT frames, so this check is judged
	# on its own.
	var put_back := false
	if state() != S.ATTACK:
		await wait_for(S.ATTACK, REACT, 1.2)
		put_back = state() == S.ATTACK
	n0 = events.size()
	was = state()
	await wait_for(S.CHASE, REACT, 2.4)
	ok = was == S.ATTACK and state() == S.CHASE and _new_are(n0, [["ATTACK", "CHASE"]])
	check("chase_beyond_2m", ok,
		"With the target 2.4 m away it went ATTACK -> CHASE (once)%s." % (" (it had left ATTACK in the step before, so the target was first held 1.2 m away to put it back)" if put_back else "") if ok else
		("Not judged: the enemy was %s, not ATTACK, when the target moved 2.4 m away, even after the target was held 1.2 m away for %d frames to put it back in ATTACK." % [sname(was), REACT]) if was != S.ATTACK else
		"With the target 2.4 m away (beyond 2 m) the enemy %s and is %s; it should go ATTACK -> CHASE once." % [did(n0), sname(state())],
		{"events": seq(events.slice(n0)), "put_back": put_back})

	# 8-12 m: keeps chasing.
	n0 = events.size()
	was = state()
	var first_bad := ""
	for i in 20:
		var sway := 7.8 if (i / 2) % 2 == 0 else 8.3
		place(sway)
		await frames(1)
		if state() != S.CHASE and first_bad == "":
			first_bad = "%s at %.1f m" % [sname(state()), sway]
	for d in [10.0, 11.5]:
		for i in 15:
			place(d)
			await frames(1)
			if state() != S.CHASE and first_bad == "":
				first_bad = "%s at %.1f m" % [sname(state()), d]
	ok = was == S.CHASE and events.size() == n0 and first_bad == ""
	check("keeps_chasing_8_to_12m", ok,
		"Between 7.8 m and 11.5 m it kept chasing." if ok else
		("Not judged: the enemy was %s, not CHASE, when this step began." % sname(was)) if was != S.CHASE else
		"With the target between 7.8 m and 11.5 m the enemy became %s (%s); it should keep chasing until the target is beyond 12 m. %s" % [first_bad, seq(events.slice(n0, n0 + 3)), HYSTERESIS],
		{"events": seq(events.slice(n0))})

	# 13 m: RETURN. An enemy that already stopped chasing (keeps_chasing_8_to_12m has reported that) is first put back:
	# the target is held 7 m away for up to REACT frames, so this check is judged on its own.
	var put_back_chase := false
	if state() != S.CHASE:
		await wait_for(S.CHASE, REACT, 7.0)
		put_back_chase = state() == S.CHASE
	n0 = events.size()
	was = state()
	await wait_for(S.RETURN, REACT, 13.0)
	ok = was == S.CHASE and state() == S.RETURN and _new_are(n0, [["CHASE", "RETURN"]])
	check("return_beyond_12m", ok,
		"With the target 13 m away it gave up: CHASE -> RETURN (once)%s." % (" (it had stopped chasing in the step before, so the target was first held 7 m away to put it back)" if put_back_chase else "") if ok else
		("Not judged: the enemy was %s, not CHASE, when the target moved 13 m away, even after the target was held 7 m away for %d frames to put it back in CHASE." % [sname(was), REACT]) if was != S.CHASE else
		"With the target 13 m away (beyond 12 m) the enemy %s and is %s; it should go CHASE -> RETURN once." % [did(n0), sname(state())],
		{"events": seq(events.slice(n0)), "put_back": put_back_chase})

	# Walk home, then IDLE.
	n0 = events.size()
	target.global_position = enemy.global_position + DIR * 40.0
	var far := flat(enemy.global_position - home).length()
	await frames(5)
	walk = await measure(15, home)
	var limit := int(far / SPEED_MIN * 60.0) + 60
	await wait_for(S.IDLE, limit, -1.0)
	var off := flat(enemy.global_position - home).length()
	var walk_ok: bool = walk[0] >= SPEED_MIN and walk[0] <= SPEED_MAX and walk[1] >= 0.95
	ok = walk_ok and state() == S.IDLE and _new_are(n0, [["RETURN", "IDLE"]]) and off <= 0.6
	var home_detail := "It walked home at %.2f m/s from %.1f m away and went RETURN -> IDLE %.2f m from home." % [walk[0], far, off]
	if not walk_ok:
		home_detail = "In RETURN, %.1f m from home, the enemy moved at %.2f m/s with alignment %.2f toward home; it should walk to its starting position at 4.0 m/s (%.1f-%.1f accepted)." % [far, walk[0], walk[1], SPEED_MIN, SPEED_MAX]
	elif not ok:
		home_detail = "Walking home from %.1f m away, after %.1f s the enemy is %s, %.2f m from home, and %s; it should go RETURN -> IDLE once it is within 0.5 m of where it started." % [far, limit / 60.0, sname(state()), off, did(n0)]
	check("walks_home_then_idle", ok, home_detail, {"speed": r3(walk[0]), "alignment": r3(walk[1]), "off_home": r3(off)})

	n0 = events.size()
	p0 = enemy.global_position
	await frames(20)
	moved = flat(enemy.global_position - p0).length()
	ok = state() == S.IDLE and events.size() == n0 and moved < 0.05
	check("idle_at_home", ok,
		"Back home it stayed IDLE and still." if ok else
		"Back home (state %s) the enemy moved %.2f m in 20 frames and %s; it should stay IDLE and still." % [sname(state()), moved, did(n0)],
		{"moved": r3(moved)})

	var want := [["IDLE", "CHASE"], ["CHASE", "ATTACK"], ["ATTACK", "CHASE"], ["CHASE", "RETURN"], ["RETURN", "IDLE"]]
	ok = _matches(events, want)
	check("each_transition_once", ok,
		"state_changed fired exactly 5 times, in order: %s." % seq(events) if ok else
		"state_changed fired %d time(s): %s. Expected exactly IDLE->CHASE, CHASE->ATTACK, ATTACK->CHASE, CHASE->RETURN, RETURN->IDLE, each once, with (old_state, new_state) and `state` set to new_state." % [events.size(), seq(events.slice(0, 8)) + (" ..." if events.size() > 8 else "")],
		{"events": seq(events.slice(0, 20))})


## The enum, the `state` and `target` properties and the signal. False (test finished with the reason) if missing.
func _read_api() -> bool:
	var consts := candidate.get_script_constant_map()
	var e = consts.get("State")
	if e is Dictionary and e.has("IDLE") and e.has("CHASE") and e.has("ATTACK") and e.has("RETURN"):
		S = {"IDLE": e["IDLE"], "CHASE": e["CHASE"], "ATTACK": e["ATTACK"], "RETURN": e["RETURN"]}
	else:
		finish("enemy.gd has no `enum State { IDLE, CHASE, ATTACK, RETURN }`.")
		return false
	if not "state" in enemy:
		finish("enemy.gd has no `state` variable (var state: State = State.IDLE).")
		return false
	if not "target" in enemy:
		finish("enemy.gd has no `target` property (@export var target: Node3D).")
		return false
	var args := -1
	for s in candidate.get_script_signal_list():
		if s["name"] == "state_changed":
			args = s["args"].size()
	if args != 2:
		finish("enemy.gd must declare signal state_changed(old_state: State, new_state: State) with two arguments (found: %s)." % ("no such signal" if args < 0 else "%d arguments" % args))
		return false
	return true


func _on_state_changed(...args) -> void:
	events.append({"from": args[0] if args.size() > 0 else null, "to": args[1] if args.size() > 1 else null,
		"d": dist(), "frame": _frames})


func state():
	return enemy.get("state")


func sname(v) -> String:
	for k in S:
		if typeof(v) == typeof(S[k]) and v == S[k]:
			return k
	return str(v)


## Distance from the enemy to the target on the ground.
func dist() -> float:
	return flat(target.global_position - enemy.global_position).length()


## Put the target d metres from the enemy (along DIR, at the enemy's height).
func place(d: float) -> void:
	target.global_position = enemy.global_position + DIR * d


func hold(d: float, n: int) -> void:
	for i in n:
		place(d)
		await frames(1)


## Wait up to n frames for a state; d >= 0 keeps the target d metres away every frame, d < 0 leaves it alone.
func wait_for(want, n: int, d: float) -> void:
	for i in n:
		if d >= 0.0:
			place(d)
		await frames(1)
		if state() == want:
			return


## [speed in m/s on the ground, alignment of the movement with the direction to `goal`] over n frames.
func measure(n: int, goal: Vector3) -> Array:
	var p0 := enemy.global_position
	var to_goal := flat(goal - p0).normalized()
	await frames(n)
	var moved := flat(enemy.global_position - p0)
	var speed := moved.length() / (n / 60.0)
	var align := moved.normalized().dot(to_goal) if moved.length() > 0.001 else 0.0
	return [speed, align]


## The transitions since index n0 are exactly these.
func _new_are(n0: int, want: Array) -> bool:
	return _matches(events.slice(n0), want)


func _matches(got: Array, want: Array) -> bool:
	if got.size() != want.size():
		return false
	for i in want.size():
		if sname(got[i]["from"]) != want[i][0] or sname(got[i]["to"]) != want[i][1]:
			return false
	return true


## "made no transition" / "went IDLE->CHASE (7.00 m), ..." for the transitions since n0.
func did(n0: int) -> String:
	var got := events.slice(n0)
	if got.is_empty():
		return "made no transition"
	return "went " + seq(got.slice(0, 4)) + (" ..." if got.size() > 4 else "")


func seq(got: Array) -> String:
	if got.is_empty():
		return "none"
	var parts: Array = []
	for e in got:
		parts.append("%s->%s (%.2f m)" % [sname(e["from"]), sname(e["to"]), e["d"]])
	return ", ".join(parts)
