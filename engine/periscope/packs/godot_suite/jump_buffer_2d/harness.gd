extends "res://harness_lib.gd"
## jump_buffer_2d: a jump pressed just before landing happens on landing; one pressed long before is forgotten, at
## any physics rate.
##
## The level is a wide floor whose top is at y = 180; the Player is 24x48 px, so standing on it its centre is at
## y = 156. Every run uses a fresh Player.
##
## Run 1 (floor_jump, no_auto_bunny_hop): standing on the floor, Space is pressed and held for 2.5 s. It must jump
## (rise at least 40 px), land, and then stay on the floor (rise less than 2 px) although Space is still held.
## Run 2 (a probe, no check): the Player is dropped from 150 px above where it would stand, nothing pressed, and
## the physics step in which it lands is noted. Physics is deterministic, so the same drop lands on the same step.
## Run 3 (buffered_jump): the same drop; Space is tapped (held 2 frames) 0.067 s (4 frames) before that landing step
## and released before it lands. It must not jump in mid-air, and within 0.1 s of landing it must launch upward at
## 100 px/s or more. That it jumped is judged by the launch, not by the height: the key was released before the jump,
## so a script that also cuts the jump short on release (a common extra the prompt doesn't forbid) jumps lower, and
## that is fine here (floor_jump checks the full jump with the key held).
## Run 4 (early_press_ignored): the same drop; Space is tapped 0.3 s (18 frames) before the landing step. It must
## land and stay on the floor (rise less than 2 px in the 0.5 s after landing).
## Runs 2-4 are then repeated with physics at 120 ticks per second (Engine.physics_ticks_per_second; presses 8 and 36
## steps before landing). A buffer counted in game time (delta or a Timer) is the same 0.1 s at both rates; the usual
## frame counter (6 frames, 0.1 s only at 60 Hz) is 0.05 s at 120 Hz and loses the press. A counter of 8 to 17 frames
## would still get through, because the buffer accepted here is anything from 0.067 s to 0.3 s (the prompt's 0.1 s,
## with room for reasonable choices). The rate is set back to 60 at the end.
## After each timed run the test checks that the script left Engine.physics_ticks_per_second and Engine.time_scale
## alone; if it changed them, the check fails and says so.

const SIZE := Vector2(24, 48)
const FLOOR_TOP := 180.0
const REST_Y := FLOOR_TOP - 24.0
const DROP := 150.0
const SETTLE := 20
const TOLERANCE := 3.0
const FALL_LIMIT := 2.0             # s to wait for a landing
const BUFFER_PRESS := 4.0 / 60.0    # s before landing: inside the 0.1 s buffer
const EARLY_PRESS := 0.3            # s before landing: well outside it
const TAP := 2.0 / 60.0             # s Space is held for a tap
const LAND_WINDOW := 0.1            # s after landing in which a buffered jump must launch
const BUFFER_WATCH := 1.0 / 3.0     # s watched after landing (buffered press)
const EARLY_WATCH := 0.5            # s watched after landing (early press)
const LAUNCH := 100.0               # px/s upward after landing: it jumped
const MIN_JUMP := 40.0
const MAX_STAY_RISE := 2.0
const RATES := [60, 120]
const KEYS := {"move_left": KEY_A, "move_right": KEY_D, "jump": KEY_SPACE}


func run() -> void:
	ensure_actions(KEYS)
	add_floor_2d(FLOOR_TOP)
	await run_held_jump()
	if _finished:
		return
	var buffered := {}
	var early := {}
	for rate in RATES:
		if rate != 60:
			var rate_ok: bool = await set_rate(rate)
			if not rate_ok:
				return
		var probe: Dictionary = await probe_drop(rate)
		if _finished:
			break
		buffered[rate] = await run_drop(rate, probe, BUFFER_PRESS, BUFFER_WATCH)
		if _finished:
			break
		early[rate] = await run_drop(rate, probe, EARLY_PRESS, EARLY_WATCH)
		if _finished:
			break
	Engine.physics_ticks_per_second = 60
	Engine.time_scale = 1.0
	if _finished:
		return
	await frames(2)
	judge_buffered(buffered)
	judge_early(early)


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


func spawn(y: float) -> CharacterBody2D:
	var body := make_body_2d(SIZE)
	body.position = Vector2(0, y)
	if not attach(body):
		return null
	root.add_child(body)
	return body


func done(body: CharacterBody2D) -> void:
	release_all()
	body.queue_free()
	await frames(1)


func run_held_jump() -> void:
	var body := spawn(REST_Y - 4.0)
	if body == null:
		return
	await frames(SETTLE)
	if not (body.is_on_floor() and absf(body.position.y - REST_Y) < TOLERANCE):
		var why := "Dropped 4 px above the floor, after %d frames it is at y = %.1f with is_on_floor() = %s; it should stand on the floor at y = %.0f. Apply gravity (get_gravity()) when not on the floor and call move_and_slide()." % [
			SETTLE, body.position.y, body.is_on_floor(), REST_Y]
		check("floor_jump", false, why, {"y": r3(body.position.y)})
		check("no_auto_bunny_hop", false, "Couldn't test: " + why, {"y": r3(body.position.y)})
		await done(body)
		return
	var y0 := body.position.y
	var first_top := y0
	var landed_at := -1
	var second_top := y0
	var left := false
	press("jump")
	for i in 150:
		await frames(1)
		var y := body.position.y
		if landed_at < 0:
			first_top = minf(first_top, y)
			if y < y0 - TOLERANCE:
				left = true
			elif left:
				landed_at = i + 1
		else:
			second_top = minf(second_top, y)
	var rise := y0 - first_top
	var again := y0 - second_top
	check("floor_jump", rise >= MIN_JUMP,
		("Standing on the floor, Space made it jump %.1f px up." % rise) if rise >= MIN_JUMP else
		"Standing on the floor with Space held, it rose only %.1f px (needs at least %.0f; 400 px/s against 980 px/s² gravity rises about 80 px). A jump from the floor sets velocity.y to -400 (up is -Y in 2D)." % [rise, MIN_JUMP],
		{"rise": r3(rise)})
	var ok := landed_at > 0 and again < MAX_STAY_RISE
	var detail := ""
	if rise < MIN_JUMP:
		detail = "Couldn't test: Space didn't make it jump from the floor."
	elif landed_at < 0:
		detail = "With Space held after a jump it didn't come back down to the floor within 2.5 s (lowest y = %.1f, floor at y = %.0f)." % [body.position.y, REST_Y]
	elif ok:
		detail = "With Space still held after the jump, it landed (frame %d) and stayed on the floor: one press, one jump." % landed_at
	else:
		detail = "With Space still held after the jump, it jumped again (%.1f px) as soon as it landed: holding the key bunny-hops. Every jump needs a new press: start the jump buffer only on Input.is_action_just_pressed(\"jump\") (or a pressed InputEvent), not on Input.is_action_pressed()." % again
	check("no_auto_bunny_hop", ok, detail, {"second_rise": r3(again), "landed_frame": landed_at})
	await done(body)


## Drop a fresh Player from DROP px above its resting height with nothing pressed, at this physics rate. Returns
## {"land": the step on which it is first seen standing (it landed during the step before), or -1; "ys": its height
## after each step}.
func probe_drop(rate: int) -> Dictionary:
	var out := {"rate": rate, "land": -1, "ys": []}
	var body := spawn(REST_Y - DROP)
	if body == null:
		return out
	for i in roundi(FALL_LIMIT * rate):
		await frames(1)
		out["ys"].append(body.position.y)
		if body.is_on_floor() and absf(body.position.y - REST_Y) < TOLERANCE:
			out["land"] = i + 1
			break
	note("At %d Hz, dropped from %.0f px up with nothing pressed, the Player was first seen on the floor on step %d." % [rate, DROP, out["land"]])
	await done(body)
	return out


## The same drop as the probe, with Space tapped `before` seconds before the step it lands on. Returns what happened.
func run_drop(rate: int, probe: Dictionary, before_s: float, watch_s: float) -> Dictionary:
	var before := roundi(before_s * rate)
	var land_frame: int = probe["land"]
	var probe_ys: Array = probe["ys"]
	var out := {"rate": rate, "before": before, "problem": "", "landed": -1, "air_rise": 0.0, "rise": 0.0,
			"launch": 0.0, "launch_after": -1.0}
	if land_frame < 0:
		out["problem"] = "Dropped from %.0f px up, it never landed on the floor within %.1f s; apply gravity (get_gravity()) when not on the floor and call move_and_slide()." % [DROP, FALL_LIMIT]
		return out
	# Seen on the floor on step land_frame means it landed while that step's predecessor ran; pressing on step
	# press_at means the script sees the press while step press_at runs.
	var press_at := land_frame - 1 - before
	if press_at < 1:
		out["problem"] = "It fell %.0f px in only %.2f s, too fast to press Space %.2f s before it lands; use the project's gravity (get_gravity()), 980 px/s² by default." % [DROP, land_frame / float(rate), before_s]
		return out
	var body := spawn(REST_Y - DROP)
	if body == null:
		return out
	var tap := roundi(TAP * rate)
	var window := roundi(LAND_WINDOW * rate)
	var watch := roundi(watch_s * rate)
	var y_press := 0.0
	var air_top := INF
	var landed := -1
	var prev_y := 0.0
	var top := REST_Y
	for i in roundi(FALL_LIMIT * rate):
		await frames(1)
		var k := i + 1
		var y := body.position.y
		if landed < 0:
			if k > press_at:
				air_top = minf(air_top, y)
			if k > press_at and y >= REST_Y - TOLERANCE:
				landed = k
		else:
			top = minf(top, y)
			var up := (prev_y - y) * rate
			if k - landed <= window:
				out["launch"] = maxf(out["launch"], up)
			if up >= LAUNCH and out["launch_after"] < 0.0:
				out["launch_after"] = (k - landed) / float(rate)
			if k - landed >= watch:
				break
		prev_y = y
		if k == press_at:
			if k <= probe_ys.size() and absf(float(probe_ys[k - 1]) - y) > 0.01:
				note("At %d Hz the drop didn't repeat exactly (y = %.2f on step %d, the probe had %.2f)." % [rate, y, k, probe_ys[k - 1]])
			press("jump")
			y_press = y
			air_top = y
		elif k == press_at + tap:
			release("jump")
	if landed > 0 and landed != land_frame:
		note("At %d Hz, with the press %.2f s before landing, it landed on step %d, not on step %d as in the drop with nothing pressed, so pressing or releasing jump changed its fall; the press was %d steps before the real landing." % [
			rate, before_s, landed, land_frame, landed - 1 - press_at])
	out["landed"] = landed
	out["air_rise"] = y_press - air_top if air_top != INF else 0.0
	out["rise"] = REST_Y - top
	if landed < 0:
		out["problem"] = "Tapped %.2f s before it would land, it then didn't land within %.1f s (y = %.1f, floor at y = %.0f)." % [before_s, FALL_LIMIT, body.position.y, REST_Y]
	var tampered := timing_tampered(rate)
	if tampered != "":
		out["problem"] = tampered
	await done(body)
	return out


func when(r: Dictionary) -> String:
	return "%d %s (%.3f s)" % [r["before"], "frames" if r["rate"] == 60 else "steps", r["before"] / float(r["rate"])]


func drop_data(runs: Dictionary) -> Dictionary:
	var data := {}
	for rate in runs:
		var r: Dictionary = runs[rate]
		data[str(rate)] = {"rise_after_landing": r3(r["rise"]), "rise_in_air": r3(r["air_rise"]),
				"launch_speed": r3(r["launch"]), "pressed_steps_before_landing": r["before"], "landed_step": r["landed"]}
	return data


## The first problem common to both checks (no landing, a jump in mid-air, tampering), or "".
func drop_problem(r: Dictionary) -> String:
	var at := "" if r["rate"] == 60 else "At %d ticks per second, " % r["rate"]
	if r["problem"] != "":
		var text: String = r["problem"]
		return text if at == "" else at + text.substr(0, 1).to_lower() + text.substr(1)
	if r["air_rise"] > MAX_STAY_RISE:
		var text := "Tapped %s before it landed, Space made it jump in mid-air (it rose %.1f px before touching the floor). Don't jump in the air: remember the press (a jump buffer) and jump when it lands." % [when(r), r["air_rise"]]
		return text if at == "" else at + text.substr(0, 1).to_lower() + text.substr(1)
	return ""


func judge_buffered(runs: Dictionary) -> void:
	var name := "buffered_jump"
	var parts := []
	for rate in RATES:
		if not runs.has(rate):
			check(name, false, "Not reached: the test stopped before the run at %d ticks per second." % rate)
			return
		var r: Dictionary = runs[rate]
		var problem := drop_problem(r)
		if problem != "":
			check(name, false, problem, drop_data(runs))
			return
		if r["launch"] >= LAUNCH:
			parts.append("%.0f px/s at %d Hz" % [r["launch"], rate])
			continue
		if rate != 60:
			check(name, false, "At 60 ticks per second a tap 0.067 s before landing was buffered, but at %d ticks per second a tap %s before landing was lost (in the 0.1 s after landing it moved up at %.0f px/s at most): the buffer isn't measured in game time (a count of physics frames is 0.1 s only at 60 Hz). Count the buffer timer down with delta (or use a Timer) so 0.1 s is 0.1 s at any physics rate." % [
				rate, when(r), r["launch"]], drop_data(runs))
			return
		var how := "in the 0.1 s after landing it moved up at %.0f px/s at most (a jump starts at 400 px/s)" % r["launch"]
		if r["launch_after"] >= 0.0:
			how = "it only jumped %.2f s after landing, by when a 0.1 s buffer has run out" % r["launch_after"]
		check(name, false, "Tapped %s before it landed (released before touching down), Space was lost: %s. Buffer the jump: when jump is just pressed, set a buffer timer to 0.1 s, count it down with delta, and jump as soon as is_on_floor() while it is above 0." % [
			when(r), how], drop_data(runs))
		return
	check(name, true, "Tapped 0.067 s before it landed (4 frames at 60 Hz, 8 steps at 120 Hz) and released before touching down, Space made it jump on landing (launching at %s)." % " and ".join(parts), drop_data(runs))


func judge_early(runs: Dictionary) -> void:
	var name := "early_press_ignored"
	for rate in RATES:
		if not runs.has(rate):
			check(name, false, "Not reached: the test stopped before the run at %d ticks per second." % rate)
			return
		var r: Dictionary = runs[rate]
		var problem := drop_problem(r)
		if problem != "":
			check(name, false, problem, drop_data(runs))
			return
		if r["rise"] < MAX_STAY_RISE:
			continue
		if rate != 60:
			check(name, false, "At 60 ticks per second a tap 0.3 s before landing was forgotten, but at %d ticks per second a tap %s before landing still made it jump %.1f px: the buffer isn't measured in game time (a count of physics frames is 0.1 s only at 60 Hz). Count the buffer timer down with delta (or use a Timer) and forget the press when 0.1 s has passed." % [
				rate, when(r), r["rise"]], drop_data(runs))
		else:
			check(name, false, "Tapped %s before it landed, Space still made it jump %.1f px on landing; the buffer is only 0.1 s. Count the buffer timer down with delta and forget the press when it runs out." % [
				when(r), r["rise"]], drop_data(runs))
		return
	check(name, true, "Tapped 0.3 s before it landed (18 frames at 60 Hz, 36 steps at 120 Hz), Space was forgotten: it landed and stayed on the floor.", drop_data(runs))
