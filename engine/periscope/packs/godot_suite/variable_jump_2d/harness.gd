extends "res://harness_lib.gd"
## variable_jump_2d: a tap gives a low hop, a held jump a high one, and the fall is quicker than the rise, at any
## physics rate.
##
## The level is a wide floor whose top is at y = 180; the Player is 24x48 px, so standing on it its centre is at
## y = 156. Every run uses a fresh Player dropped 4 px above the floor and given 1/3 s to land.
##
## Run 1 (held_jump_height, falls_faster): Space is pressed and held until the Player is back on the floor (at most
## 2.5 s). The highest point must be 85-130 px above the floor (450 px/s with 980 px/s² gravity rises about 105 px).
## The time from pressing Space to the highest point (the rise) and from there back to the floor (the fall) is
## measured: the fall must take 50-90% as long as the rise. With the same gravity both ways they take the same time;
## 1.5x gravity when falling makes the fall about 82% of the rise and 3x about 58%, so 50-90% is the prompt's 1.5 to 3
## times gravity with room for frame rounding.
## Run 2 (tap_is_lower): Space is held for 3 frames, then released. The hop must peak at least 5 px up and at most
## 70% as high as run 1's held jump.
## Run 3: run 1 again with physics at 120 ticks per second (Engine.physics_ticks_per_second). The held jump must again
## peak 85-130 px up (held_jump_height), its fall must again take 50-90% of its rise, and the fall must take the same
## time as at 60 Hz, within 15% (falls_faster). A change added once per frame without delta (velocity.y += 30.0) is
## twice as strong per second at 120 Hz and fails. The rate is set back to 60 at the end.
## After each timed run the test checks that the script left Engine.physics_ticks_per_second and Engine.time_scale
## alone; if it changed them, the check fails and says so.

const SIZE := Vector2(24, 48)
const FLOOR_TOP := 180.0
const REST_Y := FLOOR_TOP - 24.0
const SETTLE := 1.0 / 3.0       # s given to land after being dropped
const TOLERANCE := 3.0
const AIR_LIMIT := 2.5          # s to wait for it to land after a jump
const TAP := 3                  # frames (60 Hz) Space is held for a tap
const MIN_HELD := 85.0
const MAX_HELD := 130.0
const MAX_TAP_RATIO := 0.7
const MIN_TAP := 5.0
const MIN_FALL_RATIO := 0.5
const MAX_FALL_RATIO := 0.9
const FALL_MATCH := 0.15        # the 120 Hz fall time may differ from the 60 Hz one by this fraction
const RATES := [60, 120]
const KEYS := {"move_left": KEY_A, "move_right": KEY_D, "jump": KEY_SPACE}


func run() -> void:
	ensure_actions(KEYS)
	add_floor_2d(FLOOR_TOP)
	var held := {}
	held[60] = await run_jump(60, -1)
	if _finished:
		return
	var tap: Dictionary = await run_jump(60, TAP)
	if _finished:
		return
	var rate_ok: bool = await set_rate(120)
	if not rate_ok:
		return
	held[120] = await run_jump(120, -1)
	Engine.physics_ticks_per_second = 60
	Engine.time_scale = 1.0
	if _finished:
		return
	await frames(2)
	judge_held(held)
	judge_tap(held[60], tap)
	judge_fall(held)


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
		return "The script changed the physics rate (the test set %d ticks per second; it is now %d). Leave Engine.physics_ticks_per_second alone and scale every change by delta." % [rate, Engine.physics_ticks_per_second]
	if not is_equal_approx(Engine.time_scale, 1.0):
		return "The script changed Engine.time_scale (to %.3f). Leave it at 1 and scale every change by delta." % Engine.time_scale
	return ""


func not_landed(body: CharacterBody2D) -> String:
	if body.is_on_floor() and absf(body.position.y - REST_Y) < TOLERANCE:
		return ""
	return "Dropped 4 px above the floor, after %.2f s it is at y = %.1f with is_on_floor() = %s; it should stand on the floor at y = %.0f. Apply gravity (get_gravity()) when not on the floor and call move_and_slide()." % [
		SETTLE, body.position.y, body.is_on_floor(), REST_Y]


## At this physics rate, drop a fresh Player onto the floor and jump with Space held for `hold` steps (or until it
## lands when hold < 0). Returns {"rate", "problem" (why nothing could be measured, or ""), "top": rise in px,
## "apex": step of the highest point, "land": step it was back on the floor (-1 if never)}.
func run_jump(rate: int, hold: int) -> Dictionary:
	var out := {"rate": rate, "problem": "", "top": 0.0, "apex": 0, "land": -1}
	var body := make_body_2d(SIZE)
	body.position = Vector2(0, REST_Y - 4.0)
	if not attach(body):
		return out
	root.add_child(body)
	await frames(roundi(SETTLE * rate))
	out["problem"] = not_landed(body)
	if out["problem"] == "":
		var y0 := body.position.y
		var top_y := y0
		press("jump")
		for i in roundi(AIR_LIMIT * rate):
			await frames(1)
			var k := i + 1
			if k == hold:
				release("jump")
			var y := body.position.y
			if y < top_y - 0.0001:
				top_y = y
				out["apex"] = k
			elif out["apex"] > 0 and y >= y0 - 0.5:
				out["land"] = k
				break
		out["top"] = y0 - top_y
		out["y"] = body.position.y
		var tampered := timing_tampered(rate)
		if tampered != "":
			out["problem"] = tampered
	release_all()
	body.queue_free()
	await frames(1)
	return out


func rise_s(j: Dictionary) -> float:
	return j["apex"] / float(j["rate"])


func fall_s(j: Dictionary) -> float:
	return (j["land"] - j["apex"]) / float(j["rate"])


func judge_held(held: Dictionary) -> void:
	var a: Dictionary = held[60]
	var b: Dictionary = held[120]
	var data := {"rise": r3(a["top"]), "rise_120hz": r3(b["top"])}
	if a["problem"] != "":
		check("held_jump_height", false, a["problem"], data)
		return
	var h: float = a["top"]
	if h < MIN_HELD:
		check("held_jump_height", false, "With Space held all the way, the jump peaked only %.1f px above the floor; it should rise about 105 px (%.0f-%.0f): launch at 450 px/s upward (velocity.y = -450) and cut the rise only when jump is released." % [h, MIN_HELD, MAX_HELD], data)
		return
	if h > MAX_HELD:
		check("held_jump_height", false, "With Space held all the way, the jump peaked %.1f px above the floor; it should rise about 105 px (%.0f-%.0f): launch at 450 px/s upward with the project's gravity while rising, and don't keep boosting while the key is held." % [h, MIN_HELD, MAX_HELD], data)
		return
	if b["problem"] != "":
		var text: String = b["problem"]
		check("held_jump_height", false, "At 120 ticks per second, " + text.substr(0, 1).to_lower() + text.substr(1), data)
		return
	var h2: float = b["top"]
	if h2 < MIN_HELD or h2 > MAX_HELD:
		check("held_jump_height", false, "At 60 ticks per second the held jump peaked %.1f px up, but at 120 ticks per second %.1f px (%.0f-%.0f at any rate): a change to the velocity isn't scaled by delta. Add gravity as velocity += get_gravity() * delta each physics frame, and set the jump speed once, not per frame." % [h, h2, MIN_HELD, MAX_HELD], data)
		return
	check("held_jump_height", true, "With Space held, the jump peaked %.1f px above the floor (%.1f px at 120 ticks per second)." % [h, h2], data)


func judge_tap(held: Dictionary, tap: Dictionary) -> void:
	var held_height: float = held["top"] if held["problem"] == "" else -1.0
	var data := {"tap_rise": r3(tap["top"]), "held_rise": r3(held_height)}
	if tap["problem"] != "":
		check("tap_is_lower", false, tap["problem"], data)
		return
	if held_height < MIN_HELD * 0.5:
		check("tap_is_lower", false, "Couldn't compare: the held jump only rose %.1f px." % maxf(held_height, 0.0), data)
		return
	var h: float = tap["top"]
	var ratio := h / held_height
	data["ratio"] = r3(ratio)
	var ok := h >= MIN_TAP and ratio <= MAX_TAP_RATIO
	var detail := ""
	if h < MIN_TAP:
		detail = "A %d-frame tap of Space lifted it only %.1f px; a short tap should still hop (at least %.0f px)." % [TAP, h, MIN_TAP]
	elif ok:
		detail = "A %d-frame tap of Space peaked at %.1f px, %d%% of the held jump's %.1f px." % [TAP, h, roundi(ratio * 100.0), held_height]
	else:
		detail = "A %d-frame tap of Space peaked at %.1f px, %d%% of the held jump's %.1f px (at most %d%% allowed): the jump height doesn't depend on how long jump is held. When jump is released while rising, cut the rise: if Input.is_action_just_released(\"jump\") and velocity.y < 0: velocity.y *= 0.5." % [TAP, h, roundi(ratio * 100.0), held_height, roundi(MAX_TAP_RATIO * 100.0)]
	check("tap_is_lower", ok, detail, data)


## The fall/rise problem of one held jump, or "".
func fall_problem(j: Dictionary) -> String:
	if j["top"] < 1.0:
		return "Couldn't time the jump: Space didn't make it leave the floor."
	if j["land"] < 0:
		return "After jumping it didn't come back down to the floor within %.1f s (y = %.1f, floor at y = %.0f)." % [AIR_LIMIT, j["y"], REST_Y]
	return ""


func judge_fall(held: Dictionary) -> void:
	var a: Dictionary = held[60]
	var b: Dictionary = held[120]
	var data := {"rise_frames": a["apex"], "fall_frames": (a["land"] - a["apex"]) if a["land"] > 0 else -1,
			"rise_steps_120hz": b["apex"], "fall_steps_120hz": (b["land"] - b["apex"]) if b["land"] > 0 else -1}
	if a["problem"] != "":
		check("falls_faster", false, "Couldn't test: " + a["problem"], data)
		return
	var why := fall_problem(a)
	if why != "":
		check("falls_faster", false, why, data)
		return
	var up: int = a["apex"]
	var down: int = a["land"] - a["apex"]
	var ratio := float(down) / float(up)
	data["ratio"] = r3(ratio)
	if ratio > MAX_FALL_RATIO:
		check("falls_faster", false, "It rose for %d frames and fell for %d (the fall takes %d%% of the rise; at most %d%% allowed), so the jump feels floaty. While falling (velocity.y > 0) multiply gravity by 1.5 to 3: velocity += get_gravity() * FALL_MULTIPLIER * delta." % [
			up, down, roundi(ratio * 100.0), roundi(MAX_FALL_RATIO * 100.0)], data)
		return
	if ratio < MIN_FALL_RATIO:
		check("falls_faster", false, "It rose for %d frames and fell for only %d (the fall takes %d%% of the rise; at least %d%% expected), so it drops like a stone. Fall faster, but not that much: while falling use 1.5 to 3 times gravity (velocity += get_gravity() * FALL_MULTIPLIER * delta with FALL_MULTIPLIER between 1.5 and 3)." % [
			up, down, roundi(ratio * 100.0), roundi(MIN_FALL_RATIO * 100.0)], data)
		return
	if b["problem"] != "":
		var text: String = b["problem"]
		check("falls_faster", false, "At 120 ticks per second, " + text.substr(0, 1).to_lower() + text.substr(1), data)
		return
	why = fall_problem(b)
	if why != "":
		check("falls_faster", false, "At 120 ticks per second: " + why, data)
		return
	var ratio2 := fall_s(b) / rise_s(b)
	var apart := absf(fall_s(b) - fall_s(a)) / fall_s(a)
	data["ratio_120hz"] = r3(ratio2)
	data["fall_seconds"] = r3(fall_s(a))
	data["fall_seconds_120hz"] = r3(fall_s(b))
	if apart > FALL_MATCH or ratio2 < MIN_FALL_RATIO or ratio2 > MAX_FALL_RATIO:
		check("falls_faster", false, "The fall from the top of a held jump took %.3f s at 60 ticks per second but %.3f s at 120 (%d%% apart; at most %d%% allowed), so the fall depends on the frame rate: the fall gravity isn't scaled by delta. Use velocity += get_gravity() * FALL_MULTIPLIER * delta, not a fixed amount per frame." % [
			fall_s(a), fall_s(b), roundi(apart * 100.0), roundi(FALL_MATCH * 100.0)], data)
		return
	check("falls_faster", true, "It rose for %d frames and fell for %d (the fall takes %d%% of the rise): it falls faster than it rises, and the fall took the same time at 120 ticks per second (%.3f s against %.3f s)." % [
		up, down, roundi(ratio * 100.0), fall_s(b), fall_s(a)], data)
