extends "res://harness_lib.gd"
## coyote_time_2d: jump still works for 0.1 s after walking off a ledge, and not after that, at any physics rate.
##
## The level: a ledge whose top is at y = 180 and whose right edge is at x = 0, a second ledge at the same height
## whose right edge is at x = 2800 (for the 120 Hz runs, so a script can't key on where the ledge is), and a wide
## lower floor 300 px below them (top at y = 480). The Player is 24x48 px, so standing on a ledge its centre is at
## y = 156. Every run uses a fresh Player dropped 4 px above a ledge and given 1/3 s to land.
##
## "Jumped" is judged by the launch, not by the height: a jump makes the Player move up at 300 px/s or more (the
## prompt asks for 400) within 4 frames (0.067 s) of the press. Space is held for 0.5 s, through the whole rise, so a
## script that also cuts the jump short when Space is released (a common extra the prompt doesn't forbid) is judged
## the same as one that doesn't.
##
## Run 1 (floor_jump): standing on the ledge, Space must launch it and lift it at least 40 px.
## Run 2 (no_double_jump): it jumps from the ledge (Space held 1 frame) and Space is pressed again 3 frames after
## the press (inside the coyote window, if the script forgets to close it on a jump) and 14 frames after (in mid-air
## whatever the script does on release). Until it lands, gravity can only slow its rise (by 980/60 px/s each frame):
## if its upward speed ends a frame more than 20 px/s faster than gravity alone would leave it, it jumped again in
## mid-air. Comparing speeds, not peak heights, means a script that cuts the rise on release can't hide a second jump
## under a lower peak, and one that cuts it can't be mistaken for a second jump (a cut only slows the rise).
## Run 3 (coyote_jump): holding D it runs off the ledge; Space pressed 0.067 s after it left the floor (4 frames at
## 60 Hz) must still launch it and lift it at least 30 px.
## Run 4 (late_jump_refused): as run 3, but Space is pressed 0.3 s after it left the floor (18 frames); it must not
## rise (less than 2 px) in the 0.4 s after, while it is still far above the lower floor.
## Runs 3 and 4 are then repeated with physics at 120 ticks per second (Engine.physics_ticks_per_second, so 8 and 36
## steps after leaving the floor), on the second ledge. A coyote window counted in game time (delta or a Timer) is the
## same 0.1 s at both rates; the usual frame counter (6 frames, 0.1 s only at 60 Hz) is 0.05 s at 120 Hz and fails
## coyote_jump. A counter of 8 to 17 frames would still get through, because the window accepted here is anything
## from 0.067 s to 0.3 s (the prompt's 0.1 s, with room for reasonable choices). The rate is set back to 60 at the end.
## After each timed run the test checks that the script left Engine.physics_ticks_per_second and Engine.time_scale
## alone; if it changed them, the check fails and says so.
##
## A window measured by how far the Player has dropped since leaving the floor, instead of by time, behaves the same
## under the prompt's gravity and isn't told apart.
##
## "Left the floor" is when the Player's own move_and_slide() stopped reporting is_on_floor(), so the windows count
## from the step it really went over the edge, whatever its speed.

const SIZE := Vector2(24, 48)
const LEDGE_TOP := 180.0
const LEDGE_EDGE := 0.0
const FAR_EDGE := 2800.0
const LOW_TOP := 480.0
const REST_Y := LEDGE_TOP - 24.0
const TOLERANCE := 3.0
const SETTLE := 1.0 / 3.0           # s given to land after being dropped
const WALK_LIMIT := 2.0             # s holding D to reach the edge
const COYOTE_PRESS := 4.0 / 60.0    # s after leaving the floor: inside the 0.1 s window
const LATE_PRESS := 0.3             # s after leaving the floor: well outside it
const HOLD := 0.5                   # s Space is held for a jump: past the top of a 400 px/s jump (0.41 s)
const WATCH := 0.6                  # s watched after a floor or coyote jump
const LATE_WATCH := 0.4             # s watched after the late press (it reaches the lower floor about 0.48 s later)
const LAUNCH := 300.0               # px/s upward within LAUNCH_TIME of the press: a jump
const LAUNCH_TIME := 4.0 / 60.0
const MIN_JUMP := 40.0
const MIN_COYOTE_RISE := 30.0
const MAX_LATE_RISE := 2.0
const RELAUNCH := 20.0              # px/s: upward speed this much above what gravity leaves it, in mid-air
const GRAVITY := 980.0              # px/s², the project's default gravity the prompt names
const DOUBLE_PRESSES := [3, 14]     # frames after the first press (60 Hz)
const RATES := [60, 120]
const KEYS := {"move_left": KEY_A, "move_right": KEY_D, "jump": KEY_SPACE}


func run() -> void:
	ensure_actions(KEYS)
	add_ledge(LEDGE_EDGE)
	add_ledge(FAR_EDGE)
	add_floor_2d(LOW_TOP)
	await run_floor_jump()
	if _finished:
		return
	await run_double_jump()
	if _finished:
		return
	var coyote := {}
	var late := {}
	for rate in RATES:
		if rate != 60:
			var rate_ok: bool = await set_rate(rate)
			if not rate_ok:
				return
		var edge := LEDGE_EDGE if rate == 60 else FAR_EDGE
		coyote[rate] = await run_walk_off(rate, edge, COYOTE_PRESS, WATCH)
		if _finished:
			break
		late[rate] = await run_walk_off(rate, edge, LATE_PRESS, LATE_WATCH)
		if _finished:
			break
	Engine.physics_ticks_per_second = 60
	Engine.time_scale = 1.0
	if _finished:
		return
	await frames(2)
	judge_coyote(coyote)
	judge_late(late)


## A ledge 1200 px wide whose top is at y = 180 and whose right edge is at x = edge.
func add_ledge(edge: float) -> void:
	var ledge := StaticBody2D.new()
	ledge.name = "Ledge%d" % int(edge)
	var cs := CollisionShape2D.new()
	var rect := RectangleShape2D.new()
	rect.size = Vector2(1200, 40)
	cs.shape = rect
	ledge.add_child(cs)
	ledge.position = Vector2(edge - 600.0, LEDGE_TOP + 20.0)
	root.add_child(ledge)


## Set the physics rate and confirm the step really changed. False (and the test finished) when it didn't: then the
## harness, not the script, is at fault.
func set_rate(rate: int) -> bool:
	Engine.physics_ticks_per_second = rate
	Engine.time_scale = 1.0
	await frames(3)
	var dt := root.get_physics_process_delta_time()
	note("Physics set to %d ticks per second: the step was %.5f s." % [rate, dt])
	if absf(dt - 1.0 / rate) > 1e-6:
		finish("The test couldn't run physics at %d ticks per second (the step was %.5f s); its results would mean nothing." % [rate, dt])
		return false
	return true


## Why the timing can't be trusted after a run at `rate` (the script changed the physics rate or the time scale), or "".
func timing_tampered(rate: int) -> String:
	if Engine.physics_ticks_per_second != rate:
		return "The script changed the physics rate (the test set %d ticks per second; it is now %d). Leave Engine.physics_ticks_per_second alone and count time with delta." % [rate, Engine.physics_ticks_per_second]
	if not is_equal_approx(Engine.time_scale, 1.0):
		return "The script changed Engine.time_scale (to %.3f). Leave it at 1 and count time with delta." % Engine.time_scale
	return ""


## A fresh Player with the candidate script, dropped onto the ledge at x. null if the script couldn't be attached
## (the test is then finished).
func spawn(x: float, rate: int) -> CharacterBody2D:
	var body := make_body_2d(SIZE)
	body.position = Vector2(x, REST_Y - 4.0)
	if not attach(body):
		return null
	root.add_child(body)
	await frames(roundi(SETTLE * rate))
	return body


func on_ledge(body: CharacterBody2D) -> bool:
	return body.is_on_floor() and absf(body.position.y - REST_Y) < TOLERANCE


func not_landed(body: CharacterBody2D) -> String:
	return "Dropped 4 px above the ledge, after %.2f s it is at y = %.1f with is_on_floor() = %s; it should stand on the ledge at y = %.0f. Apply gravity (get_gravity()) when not on the floor and call move_and_slide()." % [
		SETTLE, body.position.y, body.is_on_floor(), REST_Y]


func remove(body: CharacterBody2D) -> void:
	release_all()
	body.queue_free()
	await frames(1)


## Step `count` physics steps, pressing and releasing actions on the given steps ({step: ["press"|"release",
## action]}). Returns {"ys": the height before the first step and after each one, "floor": is_on_floor() after each}.
func play(body: CharacterBody2D, count: int, schedule: Dictionary) -> Dictionary:
	var ys := [body.position.y]
	var on_floor := [body.is_on_floor()]
	for i in count:
		if schedule.has(i):
			var step: Array = schedule[i]
			if step[0] == "press":
				press(step[1])
			else:
				release(step[1])
		await frames(1)
		ys.append(body.position.y)
		on_floor.append(body.is_on_floor())
	release_all()
	return {"ys": ys, "floor": on_floor}


## Upward speed (px/s) during step k (k >= 1).
func up_speed(ys: Array, k: int, rate: int) -> float:
	return (float(ys[k - 1]) - float(ys[k])) * rate


## The fastest upward speed in the first `n` steps.
func launch_speed(ys: Array, n: int, rate: int) -> float:
	var best := 0.0
	for k in range(1, mini(n, ys.size() - 1) + 1):
		best = maxf(best, up_speed(ys, k, rate))
	return best


func rise_of(ys: Array) -> float:
	var top: float = ys[0]
	for y in ys:
		top = minf(top, y)
	return float(ys[0]) - top


func jump_schedule(rate: int) -> Dictionary:
	return {0: ["press", "jump"], roundi(HOLD * rate): ["release", "jump"]}


func run_floor_jump() -> void:
	var body := await spawn(-400.0, 60)
	if body == null:
		return
	if not on_ledge(body):
		check("floor_jump", false, not_landed(body), {"y": r3(body.position.y)})
		await remove(body)
		return
	var p := await play(body, roundi(WATCH * 60), jump_schedule(60))
	var launch := launch_speed(p["ys"], roundi(LAUNCH_TIME * 60), 60)
	var rise := rise_of(p["ys"])
	var ok := launch >= LAUNCH and rise >= MIN_JUMP
	var detail := ""
	if ok:
		detail = "Standing on the ledge, Space launched it at %.0f px/s and it jumped %.1f px up." % [launch, rise]
	elif launch < LAUNCH:
		detail = "Standing on the ledge, Space didn't launch it: in the 4 frames after the press it moved up at %.0f px/s at most (a jump starts at 400 px/s) and rose %.1f px. When jump is just pressed on the floor, set velocity.y = -400 (up is -Y in 2D)." % [launch, rise]
	else:
		detail = "Standing on the ledge with Space held, it left the floor at %.0f px/s but rose only %.1f px (needs at least %.0f; 400 px/s against 980 px/s² gravity rises about 80 px). Use the project's gravity (get_gravity()) and don't cut the jump while Space is held." % [launch, rise, MIN_JUMP]
	check("floor_jump", ok, detail, {"rise": r3(rise), "launch_speed": r3(launch)})
	await remove(body)


func run_double_jump() -> void:
	var body := await spawn(-700.0, 60)
	if body == null:
		return
	if not on_ledge(body):
		check("no_double_jump", false, not_landed(body), {"y": r3(body.position.y)})
		await remove(body)
		return
	var schedule := {0: ["press", "jump"], 1: ["release", "jump"]}
	for at in DOUBLE_PRESSES:
		schedule[at] = ["press", "jump"]
		schedule[at + 2] = ["release", "jump"]
	var p := await play(body, 80, schedule)
	var ys: Array = p["ys"]
	var on_floor: Array = p["floor"]
	# Take-off: the first step it moved up; landed: the first step after that with is_on_floor().
	var takeoff := -1
	for k in range(1, ys.size()):
		if up_speed(ys, k, 60) > 1.0:
			takeoff = k
			break
	var landed := ys.size()
	if takeoff > 0:
		for k in range(takeoff + 1, ys.size()):
			if on_floor[k]:
				landed = k
				break
	var worst := 0.0
	var worst_at := -1
	if takeoff > 0:
		for k in range(takeoff + 1, landed):
			var gain := up_speed(ys, k, 60) - (up_speed(ys, k - 1, 60) - GRAVITY / 60.0)
			if gain > worst:
				worst = gain
				worst_at = k
	var rise := rise_of(ys)
	var data := {"rise": r3(rise), "largest_speed_gain": r3(worst), "takeoff_frame": takeoff,
			"landed_frame": landed if landed < ys.size() else -1}
	var ok := takeoff > 0 and worst <= RELAUNCH
	var detail := ""
	if takeoff < 0:
		detail = "Couldn't test: pressing Space on the ledge didn't make it leave the floor (it rose %.1f px)." % rise
	elif ok:
		detail = "Pressing Space again in mid-air (%d and %d frames after the first press) didn't make it jump again: its upward speed only fell until it landed." % DOUBLE_PRESSES
	else:
		var pressed := 0
		for at in DOUBLE_PRESSES:
			if at < worst_at:
				pressed = at
		detail = "Pressing Space again in mid-air (%d frames after the first press) made it jump again: in one frame its upward speed went from %.0f to %.0f px/s, where gravity alone would have slowed it to %.0f. Allow one jump per take-off: when the player jumps, close the coyote window (set the coyote timer to 0) so it can't be used in the air." % [
			pressed, up_speed(ys, worst_at - 1, 60), up_speed(ys, worst_at, 60), up_speed(ys, worst_at - 1, 60) - GRAVITY / 60.0]
	check("no_double_jump", ok, detail, data)
	await remove(body)


## At this physics rate, run off the ledge whose edge is at `edge` holding D, and press Space `after` seconds after
## the Player left the floor. Returns what happened.
func run_walk_off(rate: int, edge: float, after: float, watch: float) -> Dictionary:
	var out := {"rate": rate, "steps": roundi(after * rate), "problem": ""}
	var body := await spawn(edge - 60.0, rate)
	if body == null:
		return out
	if not on_ledge(body):
		out["problem"] = not_landed(body)
		await remove(body)
		return out
	var x0 := body.position.x
	press("move_right")
	var waited := -1
	for i in roundi(WALK_LIMIT * rate):
		await frames(1)
		if not body.is_on_floor():
			waited = i + 1
			break
	if waited < 0:
		out["problem"] = "Holding D for %.1f s moved it from x = %.1f to x = %.1f without leaving the ledge (its edge is at x = %.0f); holding D should run right at 200 px/s." % [
			WALK_LIMIT, x0, body.position.x, edge]
		await remove(body)
		return out
	if body.position.x < edge:
		note("At %d Hz the Player left the floor at x = %.1f, before reaching the ledge's edge at x = %.0f." % [rate, body.position.x, edge])
	# The step we see it off the floor is the step after the one in which it left; wait so that Space is pressed
	# exactly `steps` steps after leaving.
	await frames(out["steps"] - 1)
	var y_press := body.position.y
	out["dropped"] = y_press - REST_Y
	var p := await play(body, roundi(watch * rate), jump_schedule(rate))
	out["launch"] = launch_speed(p["ys"], roundi(LAUNCH_TIME * rate), rate)
	out["rise"] = rise_of(p["ys"])
	out["problem"] = timing_tampered(rate)
	await remove(body)
	return out


## "4 frames (0.067 s)" at 60 Hz, "8 steps (0.067 s)" at other rates (the message names the rate).
func rate_words(r: Dictionary) -> String:
	return "%d %s (%.3f s)" % [r["steps"], "frames" if r["rate"] == 60 else "steps", r["steps"] / float(r["rate"])]


## A run's problem, prefixed with the physics rate when it wasn't 60.
func problem_at(r: Dictionary) -> String:
	var text: String = r["problem"]
	if r["rate"] == 60:
		return text
	return "At %d ticks per second, %s" % [r["rate"], text.substr(0, 1).to_lower() + text.substr(1)]


func walk_data(runs: Dictionary) -> Dictionary:
	var data := {}
	for rate in runs:
		var r: Dictionary = runs[rate]
		data[str(rate)] = {"rise": r3(r.get("rise", -1.0)), "launch_speed": r3(r.get("launch", -1.0)),
				"dropped": r3(r.get("dropped", -1.0)), "pressed_after_steps": r["steps"]}
	return data


func judge_coyote(runs: Dictionary) -> void:
	var name := "coyote_jump"
	var parts := []
	for rate in RATES:
		if not runs.has(rate):
			check(name, false, "Not reached: the test stopped before the run at %d ticks per second." % rate, walk_data(runs))
			return
		var r: Dictionary = runs[rate]
		if r["problem"] != "":
			check(name, false, problem_at(r), walk_data(runs))
			return
		var ok: bool = r["launch"] >= LAUNCH and r["rise"] >= MIN_COYOTE_RISE
		if not ok and rate == 60:
			var how := "it moved up at %.0f px/s at most and rose %.1f px" % [r["launch"], r["rise"]]
			if r["launch"] >= LAUNCH:
				how = "it launched at %.0f px/s but rose only %.1f px (needs at least %.0f)" % [r["launch"], r["rise"], MIN_COYOTE_RISE]
			check(name, false, "Pressed %s after it ran off the ledge (it had dropped %.1f px), Space didn't make it jump: %s. Within the 0.1 s coyote time it should jump as if on the floor. Keep a coyote timer: set it to 0.1 while is_on_floor(), count it down with delta in the air, and allow the jump while it is above 0, not only when is_on_floor()." % [
				rate_words(r), r["dropped"], how], walk_data(runs))
			return
		if not ok:
			check(name, false, "At 60 ticks per second a press 0.067 s after running off the ledge jumped, but at %d ticks per second a press %s after did nothing (it moved up at %.0f px/s at most): the coyote time isn't measured in game time (a count of physics frames is 0.1 s only at 60 Hz). Count the coyote timer down with delta (or use a Timer) so 0.1 s is 0.1 s at any physics rate." % [
				rate, rate_words(r), r["launch"]], walk_data(runs))
			return
		parts.append("%.1f px at %d Hz" % [r["rise"], rate])
	check(name, true, "Pressed 0.067 s after it ran off the ledge (4 frames at 60 Hz, 8 steps at 120 Hz), Space still made it jump (%s)." % " and ".join(parts), walk_data(runs))


func judge_late(runs: Dictionary) -> void:
	var name := "late_jump_refused"
	for rate in RATES:
		if not runs.has(rate):
			check(name, false, "Not reached: the test stopped before the run at %d ticks per second." % rate, walk_data(runs))
			return
		var r: Dictionary = runs[rate]
		if r["problem"] != "":
			check(name, false, problem_at(r), walk_data(runs))
			return
		if r["rise"] >= MAX_LATE_RISE:
			if rate == 60:
				check(name, false, "Pressed %s after it ran off the ledge, Space made it rise %.1f px in mid-air; the coyote time is only 0.1 s. Count the coyote timer down with delta (game time) and refuse the jump once it reaches 0." % [
					rate_words(r), r["rise"]], walk_data(runs))
			else:
				check(name, false, "At 60 ticks per second a press 0.3 s after running off the ledge was refused, but at %d ticks per second a press %s after made it rise %.1f px: the coyote time isn't measured in game time (a count of physics frames is 0.1 s only at 60 Hz). Count the coyote timer down with delta (or use a Timer) and refuse the jump once 0.1 s has passed." % [
					rate, rate_words(r), r["rise"]], walk_data(runs))
			return
	check(name, true, "Pressed 0.3 s after it ran off the ledge (18 frames at 60 Hz, 36 steps at 120 Hz), Space did nothing: it kept falling.", walk_data(runs))
