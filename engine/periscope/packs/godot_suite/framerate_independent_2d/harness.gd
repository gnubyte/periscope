extends "res://harness_lib.gd"
## framerate_independent_2d: speeding up, distance covered and stopping are the same at 30, 60, 90 and 144 physics
## ticks per second.
##
## The same scenario runs four times, with Engine.physics_ticks_per_second set to 60, 30, 144 and 90 (90 is a rate
## the prompt doesn't name, so a script can't special-case the rates it was told about). Each run checks that the
## physics step really is 1/rate s before it starts, and afterwards that the script left the engine's timing alone
## (the physics rate, Engine.time_scale and Engine.max_physics_steps_per_frame); the test puts all three back before
## every run and at the end. A fresh 16x16 Player, top-down with no floor, is left alone for 2 steps, then D is held.
## The clock starts at the physics step in which it first moves (so input that arrives one step later through
## _unhandled_input() isn't punished) and after 1/6 s, 0.5 s and 1.0 s of simulated time (whole numbers of steps at
## all four rates) its distance to the right and its speed (how far it moved in the last step, divided by the step)
## are recorded. Then D is released and the time until a step in which it moves slower than 2 px/s is recorded (at
## most 2 s).
##
## At 60 Hz the numbers must follow the prompt: moving straight right (the up/down part of its motion under 5% of its
## speed) at 285-315 px/s after 1 s (300 asked); 95% of top speed reached in 0.15-0.35 s (0.24 s at 1200 px/s²), not
## instantly; stopped 0.1-0.45 s after release (0.2 s at 1500 px/s²). At 30, 90 and 144 Hz the speeds at all three
## times and the distances after 0.5 s and 1.0 s must be within 5% of the 60 Hz values, and the stopping time within
## 0.07 s (or 15%, if larger) of it.

const RATES := [60, 30, 144, 90]
const SAMPLES := [1.0 / 6.0, 0.5, 1.0]
const DISTANCE_SAMPLES := [0.5, 1.0]
const SIZE := Vector2(16, 16)
const START_LIMIT := 0.25        # s to wait for the first movement after D is pressed
const STOP_LIMIT := 2.0          # s to wait for it to stop after D is released
const STOP_SPEED := 2.0          # px/s: slower than this counts as stopped
const TOP_SPEED := 300.0
const TOP_SPEED_TOLERANCE := 0.05
const ACCEL_TIME := [0.15, 0.35]
const STOP_TIME := [0.1, 0.45]
const MATCH := 0.05
const STOP_MATCH := 0.07
const STOP_MATCH_RELATIVE := 0.15
const MIN_COMPARE_SPEED := 50.0
const MAX_SIDEWAYS := 0.05       # the up/down part of the motion, as a fraction of the speed, when only D is held
const KEYS := {"move_up": KEY_W, "move_down": KEY_S, "move_left": KEY_A, "move_right": KEY_D}


var max_steps := 8           # Engine.max_physics_steps_per_frame when the test started
var scripted := false        # has the candidate script run yet?


func run() -> void:
	ensure_actions(KEYS)
	max_steps = Engine.max_physics_steps_per_frame
	var runs := {}
	for rate in RATES:
		var r: Dictionary = await scenario(rate)
		if _finished:
			restore_timing(60)
			return
		runs[rate] = r
	restore_timing(60)
	await frames(2)
	judge_60(runs[60])
	compare(runs)


## Put the engine's timing back as the test wants it: this physics rate, time scale 1, the usual steps per frame.
func restore_timing(rate: int) -> void:
	Engine.physics_ticks_per_second = rate
	Engine.time_scale = 1.0
	Engine.max_physics_steps_per_frame = max_steps


## What the script changed in the engine's timing during a run at `rate`, as advice, or "".
func timing_tampered(rate: int, dt: float) -> String:
	if Engine.physics_ticks_per_second != rate:
		return "The script changed the physics rate (it was set to %d ticks per second, and is now %d); leave Engine.physics_ticks_per_second alone and scale movement by delta instead." % [rate, Engine.physics_ticks_per_second]
	if not is_equal_approx(Engine.time_scale, 1.0):
		return "The script changed Engine.time_scale (to %.3f at %d ticks per second), which changes how much game time each physics step is; leave Engine.time_scale alone and scale movement by delta instead." % [Engine.time_scale, rate]
	if Engine.max_physics_steps_per_frame != max_steps:
		return "The script changed Engine.max_physics_steps_per_frame (from %d to %d), which slows the game down at high physics rates; leave it alone and scale movement by delta instead." % [max_steps, Engine.max_physics_steps_per_frame]
	if absf(root.get_physics_process_delta_time() - dt) > 1e-6:
		return "The script changed the engine's timing: at %d ticks per second the physics step should be %.5f s, but it is now %.5f s. Leave the engine's timing alone and scale movement by delta instead." % [rate, dt, root.get_physics_process_delta_time()]
	return ""


## Set the physics rate and confirm the step really changed. False (and the test finished) when it didn't: then the
## harness, not the script, is at fault.
func set_rate(rate: int) -> bool:
	restore_timing(rate)
	await frames(3)
	var p0 := Engine.get_physics_frames()
	var f0 := Engine.get_process_frames()
	await frames(rate)
	var dt := root.get_physics_process_delta_time()
	var steps := Engine.get_physics_frames() - p0
	var drawn := Engine.get_process_frames() - f0
	note("At %d Hz the physics step was %.5f s, with %d physics steps in %d frames (one second of game time)." % [rate, dt, steps, drawn])
	if absf(dt - 1.0 / rate) > 1e-6 or absi(drawn - 60) > 2:
		var why := "its results would mean nothing"
		if scripted:
			why = "the script ran before this and may have changed the engine's timing in a way the test couldn't undo; leave the engine's timing alone and scale movement by delta"
		finish("The test couldn't run physics at %d ticks per second (the step was %.5f s, %d steps in %d frames); %s." % [rate, dt, steps, drawn, why])
		return false
	return true


## Hold D for 1 s on a fresh Player at this physics rate, then release it. Returns what was measured.
func scenario(rate: int) -> Dictionary:
	var out := {"rate": rate, "moved": false, "samples": [], "speeds": [], "stop_time": -1.0, "tampered": ""}
	if not await set_rate(rate):
		return out
	var body := make_body_2d(SIZE)
	body.position = Vector2(0, 0)
	if not attach(body):
		return out
	scripted = true
	root.add_child(body)
	await frames(2)
	var start := body.position
	var dt := 1.0 / rate
	press("move_right")
	var waited := 0
	for i in ceili(START_LIMIT * rate):
		await frames(1)
		waited = i + 1
		if body.position.distance_to(start) > 0.0001:
			out["moved"] = true
			break
	if out["moved"]:
		out["start_steps"] = waited
		# The first movement happened during the step before this one: 1 step of motion so far.
		var steps := 1
		var still := 0
		var last := body.position - start
		out["speeds"].append(last.length() / dt)
		for t in SAMPLES:
			var n := roundi(t * rate)
			while steps < n:
				var before := body.position
				await frames(1)
				steps += 1
				last = body.position - before
				if last.length() < 0.0001:
					still += 1
				out["speeds"].append(last.length() / dt)
			out["samples"].append({"t": t, "distance": body.position.x - start.x, "speed": last.length() / dt,
					"vx": last.x / dt, "vy": last.y / dt, "velocity": vec(last / dt)})
		out["still_steps"] = still
		out["held_steps"] = steps
		release("move_right")
		var limit := ceili(STOP_LIMIT * rate)
		for k in range(1, limit + 1):
			var before := body.position
			await frames(1)
			if (body.position - before).length() / dt < STOP_SPEED:
				out["stop_time"] = k * dt
				break
	release_all()
	out["tampered"] = timing_tampered(rate, dt)
	body.queue_free()
	await frames(1)
	return out


func sample(r: Dictionary, t: float) -> Dictionary:
	for s in r["samples"]:
		if is_equal_approx(s["t"], t):
			return s
	return {}


func secs(t: float) -> String:
	return "1/6 s" if is_equal_approx(t, 1.0 / 6.0) else "%.1f s" % t


## Time for the speed to reach 95% of the top speed, or -1.
func accel_time(r: Dictionary) -> float:
	var speeds: Array = r["speeds"]
	if speeds.is_empty():
		return -1.0
	var top: float = speeds[speeds.size() - 1]
	for i in speeds.size():
		if speeds[i] >= 0.95 * top:
			return (i + 1) / float(r["rate"])
	return -1.0


func judge_60(r: Dictionary) -> void:
	var never := "Holding D for %.2f s didn't move the player at all at 60 Hz; it should accelerate to the right." % START_LIMIT
	if r["tampered"] != "":
		for name in ["top_speed_60hz", "acceleration_60hz", "friction_60hz"]:
			check(name, false, r["tampered"])
		return
	if not r["moved"]:
		for name in ["top_speed_60hz", "acceleration_60hz", "friction_60hz"]:
			check(name, false, never)
		return
	var last := sample(r, 1.0)
	var top: float = last["vx"]
	var sideways: float = absf(last["vy"])
	var straight: bool = sideways <= MAX_SIDEWAYS * maxf(last["speed"], 1.0)
	var in_range := absf(top - TOP_SPEED) <= TOP_SPEED * TOP_SPEED_TOLERANCE
	var ok_top := straight and in_range
	var range_words := "%.0f-%.0f" % [TOP_SPEED * (1.0 - TOP_SPEED_TOLERANCE), TOP_SPEED * (1.0 + TOP_SPEED_TOLERANCE)]
	var detail_top := ""
	if ok_top:
		detail_top = "At 60 Hz, after 1 s holding D it moved right at %.1f px/s." % top
	elif not straight:
		detail_top = "At 60 Hz, after 1 s holding D it moved %s at %.1f px/s and %s at %.1f px/s: D should move it straight right, at 300 px/s (%s). Build the direction from the four actions (Input.get_vector(\"move_left\", \"move_right\", \"move_up\", \"move_down\")) and don't add up/down motion of your own." % [
			"right" if top >= 0.0 else "left", absf(top), "down" if last["vy"] > 0.0 else "up", sideways, range_words]
	elif top <= 0.0:
		detail_top = "At 60 Hz, after 1 s holding D it moved %s at %.1f px/s: D (move_right) should move it right (+X), at 300 px/s (%s)." % [
			"left" if top < 0.0 else "nowhere", absf(top), range_words]
	else:
		detail_top = "At 60 Hz, after 1 s holding D it moved right at %.1f px/s; the top speed should be 300 px/s (%s)." % [top, range_words]
	check("top_speed_60hz", ok_top, detail_top, {"speed": r3(top), "velocity": last["velocity"]})
	var ta := accel_time(r)
	var ok_a := ta >= ACCEL_TIME[0] and ta <= ACCEL_TIME[1]
	var detail_a := ""
	if ok_a:
		detail_a = "At 60 Hz it reached 95%% of its top speed %.2f s after starting to move." % ta
	elif ta < ACCEL_TIME[0]:
		detail_a = "At 60 Hz it reached 95%% of its top speed only %.3f s after starting: it jumps to full speed almost at once. Accelerating at 1200 px/s² should take about 0.24 s: change the velocity by ACCELERATION * delta each physics frame (velocity.move_toward(target, ACCELERATION * delta))." % ta
	else:
		detail_a = "At 60 Hz it took %.2f s to reach 95%% of its top speed; at 1200 px/s² up to 300 px/s it should take about 0.24 s (%.2f-%.2f)." % [ta, ACCEL_TIME[0], ACCEL_TIME[1]]
	check("acceleration_60hz", ok_a, detail_a, {"seconds_to_95_percent": r3(ta)})
	var ts: float = r["stop_time"]
	var ok_s := ts >= STOP_TIME[0] and ts <= STOP_TIME[1]
	var detail_s := ""
	if ts < 0.0:
		detail_s = "At 60 Hz, after D was released it was still moving %.1f s later; with no input it should slow down at 1500 px/s² and stop (about 0.2 s from full speed)." % STOP_LIMIT
	elif ok_s:
		detail_s = "At 60 Hz it stopped %.2f s after D was released." % ts
	elif ts < STOP_TIME[0]:
		detail_s = "At 60 Hz it stopped only %.3f s after D was released: it stops dead. Slowing down at 1500 px/s² should take about 0.2 s: velocity.move_toward(Vector2.ZERO, FRICTION * delta)." % ts
	else:
		detail_s = "At 60 Hz it took %.2f s to stop after D was released; at 1500 px/s² it should take about 0.2 s (%.2f-%.2f)." % [ts, STOP_TIME[0], STOP_TIME[1]]
	check("friction_60hz", ok_s, detail_s, {"stop_seconds": r3(ts)})


func compare(runs: Dictionary) -> void:
	var base: Dictionary = runs[60]
	var fix := " Multiply every change by delta: velocity = velocity.move_toward(target, ACCELERATION * delta), not velocity += ACCELERATION or velocity.lerp(target, 0.2) once per frame."
	var stop_fix := " Slow down by FRICTION * delta each physics frame: velocity.move_toward(Vector2.ZERO, FRICTION * delta)."
	for rate in RATES:
		var r: Dictionary = runs[rate]
		if r.get("still_steps", 0) > 0:
			fix = " At %d Hz it stood still on %d of the %d physics steps while D was held, so it isn't moved once in every physics step: move it in _physics_process(delta) (not _process()) with move_and_slide(), and scale every change by delta." % [
				rate, r["still_steps"], r["held_steps"]]
			stop_fix = fix
			break
	var why_not := ""
	for rate in RATES:
		var r: Dictionary = runs[rate]
		if r["tampered"] != "":
			why_not = r["tampered"]
			break
		if not r["moved"]:
			why_not = "Couldn't compare: at %d Hz holding D didn't move the player within %.2f s." % [rate, START_LIMIT]
			break
	if why_not == "" and sample(base, 1.0)["speed"] < MIN_COMPARE_SPEED:
		why_not = "Couldn't compare: at 60 Hz the player only reached %.1f px/s." % sample(base, 1.0)["speed"]
	if why_not != "":
		for name in ["same_speed", "same_distance", "same_stop_time"]:
			check(name, false, why_not)
		return

	# Speeds.
	var worst := 0.0
	var worst_text := ""
	var table := []
	for t in SAMPLES:
		var b: float = sample(base, t)["speed"]
		var row := ["%s: 60 Hz %.1f" % [secs(t), b]]
		for rate in others():
			var s: float = sample(runs[rate], t)["speed"]
			var diff := absf(s - b) / maxf(b, MIN_COMPARE_SPEED)
			row.append("%d Hz %.1f" % [rate, s])
			if diff > worst:
				worst = diff
				worst_text = "after %s of holding D it moved at %.1f px/s at %d Hz but %.1f px/s at 60 Hz (%d%% apart)" % [secs(t), s, rate, b, roundi(diff * 100.0)]
		table.append(", ".join(row))
	var ok := worst <= MATCH
	check("same_speed", ok,
		("Its speed was the same at %s Hz (at most %.1f%% apart; px/s at %s)." % [rate_list(), worst * 100.0, "; ".join(table)]) if ok else
		("Its speed depends on the frame rate: %s; at most %d%% is allowed (px/s at %s)." % [worst_text, roundi(MATCH * 100.0), "; ".join(table)]) + fix,
		{"worst_difference": r3(worst), "speeds": speed_data(runs)})

	# Distances.
	worst = 0.0
	worst_text = ""
	table = []
	for t in DISTANCE_SAMPLES:
		var b: float = sample(base, t)["distance"]
		var row := ["%s: 60 Hz %.1f" % [secs(t), b]]
		for rate in others():
			var d: float = sample(runs[rate], t)["distance"]
			var diff := absf(d - b) / maxf(absf(b), 1.0)
			row.append("%d Hz %.1f" % [rate, d])
			if diff > worst:
				worst = diff
				worst_text = "after %s of holding D it had gone %.1f px at %d Hz but %.1f px at 60 Hz (%d%% apart)" % [secs(t), d, rate, b, roundi(diff * 100.0)]
		table.append(", ".join(row))
	ok = worst <= MATCH
	check("same_distance", ok,
		("It covered the same distance at %s Hz (at most %.1f%% apart; px at %s)." % [rate_list(), worst * 100.0, "; ".join(table)]) if ok else
		("The distance it covers depends on the frame rate: %s; at most %d%% is allowed (px at %s)." % [worst_text, roundi(MATCH * 100.0), "; ".join(table)]) + fix,
		{"worst_difference": r3(worst)})

	# Stopping.
	var b_stop: float = base["stop_time"]
	var parts := []
	var bad_text := ""
	for rate in RATES:
		var ts: float = runs[rate]["stop_time"]
		parts.append("%d Hz %s" % [rate, ("%.3f s" % ts) if ts >= 0.0 else "still moving after %.0f s" % STOP_LIMIT])
		if rate == 60:
			continue
		if ts < 0.0 or b_stop < 0.0:
			if (ts < 0.0) != (b_stop < 0.0) and bad_text == "":
				bad_text = "at %d Hz it %s, at 60 Hz it %s" % [rate, "never stopped" if ts < 0.0 else "stopped after %.3f s" % ts,
						"never stopped" if b_stop < 0.0 else "stopped after %.3f s" % b_stop]
			continue
		var allowed := maxf(STOP_MATCH, STOP_MATCH_RELATIVE * b_stop)
		if absf(ts - b_stop) > allowed and bad_text == "":
			bad_text = "it stopped %.3f s after release at %d Hz but %.3f s at 60 Hz (at most %.2f s apart allowed)" % [ts, rate, b_stop, allowed]
	if b_stop < 0.0 and bad_text == "":
		bad_text = "it never stopped within %.0f s of releasing D, at any rate" % STOP_LIMIT
	ok = bad_text == ""
	check("same_stop_time", ok,
		("After D was released it stopped in the same time at every rate (%s)." % ", ".join(parts)) if ok else
		("Stopping depends on the frame rate: %s (%s)." % [bad_text, ", ".join(parts)]) + stop_fix,
		{"stop_seconds": stop_data(runs)})


## The rates compared with 60 Hz, lowest first.
func others() -> Array:
	var out := []
	for rate in RATES:
		if rate != 60:
			out.append(rate)
	out.sort()
	return out


## "30, 60, 90 and 144".
func rate_list() -> String:
	var all := RATES.duplicate()
	all.sort()
	var words := []
	for rate in all:
		words.append(str(rate))
	return ", ".join(words.slice(0, words.size() - 1)) + " and " + words[words.size() - 1]


func speed_data(runs: Dictionary) -> Dictionary:
	var out := {}
	for rate in RATES:
		var row := []
		for s in runs[rate]["samples"]:
			row.append(r3(s["speed"]))
		out[str(rate)] = row
	return out


func stop_data(runs: Dictionary) -> Dictionary:
	var out := {}
	for rate in RATES:
		out[str(rate)] = r3(runs[rate]["stop_time"])
	return out
