extends "res://harness_lib.gd"
## platformer2d: gravity pulls DOWN (+Y in 2D), so a jump needs a NEGATIVE y velocity.
##
## A Player 24x48 px is dropped from 46 px above a floor whose top is at y = 180, so it should come to rest with its
## centre at y = 156. Run 1: it must land within 1.5 s, then stand still for 0.5 s with nothing pressed, then jump
## (Space held for 4 frames): it must leave the floor and rise at least 10 px, then land again where it started
## within 2.5 s. 12 frames after it leaves the floor (0.2 s: later than any coyote-time window), Space is pressed
## again for 3 frames: the jump only works on the floor, so its upward speed must not jump back up (a second kick of
## more than 60 px/s fails). Runs 2 and 3 (fresh Players): after landing, holding D (A) for 30 frames must move it
## at least 10 px right (left) while staying on the floor.

const FLOOR_TOP := 180.0
const SIZE := Vector2(24, 48)
const REST_Y := FLOOR_TOP - 24.0
const SPAWN := Vector2(0, 110)
const LAND_FRAMES := 90
const TOLERANCE := 3.0
const AIR_PRESS_FRAME := 12
const AIR_KICK := 60.0
const KEYS := {"move_left": KEY_A, "move_right": KEY_D, "jump": KEY_SPACE}


func run() -> void:
	ensure_actions(KEYS)
	add_floor_2d(FLOOR_TOP)

	# Run 1: fall, land, stand still, jump, land again.
	var body := await spawn()
	if body == null:
		return
	var landed := body.is_on_floor() and absf(body.position.y - REST_Y) < TOLERANCE
	if landed:
		check("falls_and_lands", true, "Dropped from 46 px up, it landed on the floor (centre at y = %.1f, floor top at y = %.0f)." % [body.position.y, FLOOR_TOP], {"y": r3(body.position.y)})
	else:
		var where := "above the floor, not on it" if body.position.y < REST_Y - TOLERANCE else "below the floor's top"
		if body.position.y < SPAWN.y - 1.0:
			where = "higher than where it started: it fell UP. In 2D +Y is down, so gravity must ADD to velocity.y"
		check("falls_and_lands", false, "Dropped from 46 px up, after 1.5 s it is at y = %.1f (%s); it should rest on the floor at y = %.0f with is_on_floor() true (is_on_floor() = %s)." % [
			body.position.y, where, REST_Y, body.is_on_floor()], {"y": r3(body.position.y)})

	var p0 := body.position
	await frames(30)
	var drift := body.position - p0
	check("stands_still", landed and drift.length() < 0.5,
		("With nothing pressed it stayed put (moved %.2f px in 0.5 s)." % drift.length()) if landed and drift.length() < 0.5 else
		("With nothing pressed it moved %s px in 0.5 s; it should stand still on the floor." % xy(drift)) if landed else
		"It never landed, so it can't stand still (moved %s px in 0.5 s)." % xy(drift),
		{"drift": vec(drift)})

	var y0 := body.position.y
	var min_y := y0
	var left_floor := false
	var landed_again := false
	var air_frames := 0
	var air_press_at := -1
	var air_kick := 0.0         # the biggest upward kick in vertical speed after the mid-air press, px/s
	var prev_y := y0
	var prev_vy := 0.0
	var prev_air := false
	press("jump")
	for i in 150:
		await frames(1)
		if i == 3:
			release("jump")
		var y := body.position.y
		var vy := (y - prev_y) * 60.0
		var in_air := not body.is_on_floor()
		min_y = minf(min_y, y)
		if in_air:
			left_floor = true
			air_frames += 1
			if air_frames == AIR_PRESS_FRAME:
				press("jump")
				air_press_at = i
			elif air_press_at >= 0 and i == air_press_at + 3:
				release("jump")
			if air_press_at >= 0 and i > air_press_at and prev_air and vy < 0.0:
				air_kick = maxf(air_kick, prev_vy - vy)
		elif left_floor and i > 2:
			landed_again = true
			break
		prev_y = y
		prev_vy = vy
		prev_air = in_air
	release("jump")
	var rise := y0 - min_y
	check("jump_leaves_floor", landed and left_floor and rise >= 10.0,
		"It never landed on the floor, so it can't jump from it." if not landed else
		("Space made it jump %.1f px up." % rise) if left_floor and rise >= 10.0 else
		"Space did not make it jump: the highest it got was %.1f px above where it stood (needs 10). A jump sets a NEGATIVE velocity.y in 2D (up is -Y) and only works from the floor." % rise,
		{"rise": r3(rise)})
	var air_ok := landed and left_floor and air_press_at >= 0 and air_kick <= AIR_KICK
	check("no_air_jump", air_ok,
		"It never landed on the floor, so a jump in mid-air couldn't be tried." if not landed else
		"It never left the floor, so a jump in mid-air couldn't be tried." if not left_floor else
		("It was in the air for only %d frames, too short to press jump again in mid-air (at frame %d)." % [air_frames, AIR_PRESS_FRAME]) if air_press_at < 0 else
		("Pressing jump again in mid-air (%d frames after leaving the floor) did nothing: no second jump." % AIR_PRESS_FRAME) if air_ok else
		"Pressing jump again in mid-air (%d frames after leaving the floor) made it jump again: its upward speed jumped by %.0f px/s. Only jump while is_on_floor() is true." % [AIR_PRESS_FRAME, air_kick],
		{"air_kick": r3(air_kick), "air_frames": air_frames})
	var back := absf(body.position.y - y0)
	check("jump_lands", landed and left_floor and landed_again and back < TOLERANCE,
		"It never landed on the floor in the first place." if not landed else
		("It came back down and landed (y = %.1f, started at %.1f)." % [body.position.y, y0]) if left_floor and landed_again and back < TOLERANCE else
		("It didn't land again within 2.5 s of jumping (y = %.1f, started at %.1f, is_on_floor() = %s)." % [body.position.y, y0, body.is_on_floor()]) if left_floor else
		"It never left the floor, so it can't land.",
		{"y": r3(body.position.y)})
	body.queue_free()
	await frames(1)

	# Runs 2 and 3: run right, run left.
	for spec in [["move_right", "D", 1.0, "runs_right", "right"], ["move_left", "A", -1.0, "runs_left", "left"]]:
		body = await spawn()
		if body == null:
			return
		var start := body.position
		var was_on_floor := body.is_on_floor()
		press(spec[0])
		await frames(30)
		var moved := body.position - start
		release(spec[0])
		var ok: bool = moved.x * spec[2] >= 10.0 and absf(moved.y) < TOLERANCE and was_on_floor
		var detail := ""
		if ok:
			detail = "Holding %s moved it %.1f px %s along the floor." % [spec[1], absf(moved.x), spec[4]]
		elif not was_on_floor:
			detail = "It never landed on the floor, so it can't run %s (holding %s moved it %s px)." % [spec[4], spec[1], xy(moved)]
		else:
			detail = "Holding %s for 0.5 s moved it %s px (x, y); it should move at least 10 px %s and stay on the floor." % [spec[1], xy(moved), spec[4]]
		check(spec[3], ok, detail, {"moved": vec(moved)})
		body.queue_free()
		await frames(1)


## A fresh Player with the candidate script, dropped above the floor and given 1.5 s to land. null if the script
## couldn't be attached (the test is then finished).
func spawn() -> CharacterBody2D:
	var body := make_body_2d(SIZE)
	body.position = SPAWN
	if not attach(body):
		return null
	root.add_child(body)
	await frames(LAND_FRAMES)
	return body
