extends "res://harness_lib.gd"
## mouselook_clamp: mouse right turns right, mouse up looks up, and looking up/down stops at about 89°.
##
## One Player with Pivot/Camera3D gets a series of mouse movements, one InputEventMouseMotion at a time with two
## physics frames after each. What is measured is where the camera really looks (its global -Z axis), so it doesn't
## matter whether the script turns the body or the Pivot, or tilts the Pivot or the camera. Then 40 big upward
## movements (300 to 3000 px each, varied so no sensitivity can step neatly over the gap by whole turns) and 40
## downward ones: after every one the camera must not have flipped over (its
## up axis still points up, so pitch never passed 90°) and at the end it must look nearly straight up (down). A mix
## of diagonal movements must never roll the camera (its right axis stays level), and the Player body itself must
## stay upright throughout (pitching a CharacterBody3D tilts its collision shape).

const HUGE_STEPS := 40
const MIN_TURN_DEG := 0.5
const MIN_LIMIT_DEG := 60.0
const MAX_ROLL := 0.02

var body: CharacterBody3D
var cam: Camera3D
var lowest_body_up := 1.0


func run() -> void:
	add_floor_3d()
	body = make_body_3d()
	if not attach(body):
		return
	root.add_child(body)
	await frames(5)
	cam = body.get_node("Pivot/Camera3D")

	# Turning: mouse right turns right (clockwise seen from above), mouse left turns left.
	for spec in [[Vector2(120, 0), "mouse_right_turns_right", "right", 1.0], [Vector2(-240, 0), "mouse_left_turns_left", "left", -1.0]]:
		var f0 := forward_of(cam)
		var r0 := right_of(cam)
		await look(spec[0])
		var f1 := forward_of(cam)
		var turned := rad_to_deg(f0.signed_angle_to(f1, Vector3.UP))   # + = to the left (counter-clockwise from above)
		var toward_right := f1.dot(r0)
		var ok: bool = absf(turned) >= MIN_TURN_DEG and toward_right * spec[3] > 0.0
		var detail := ""
		if absf(turned) < MIN_TURN_DEG:
			detail = "Moving the mouse %d px %s turned the view only %.2f°; it should turn %s." % [int(absf(spec[0].x)), spec[2], absf(turned), spec[2]]
		else:
			detail = "Moving the mouse %d px %s turned the view %.1f° to the %s; it should turn %s." % [
				int(absf(spec[0].x)), spec[2], absf(turned), "left" if turned > 0.0 else "right", spec[2]]
			if not ok:
				detail += " Rotate by -relative.x around the Y axis (rotate_y(-event.relative.x * sensitivity))."
		check(spec[1], ok, detail, {"turned_deg": r3(turned)})

	# Looking up and down from where it is now.
	for spec in [[Vector2(0, -60), "mouse_up_looks_up", "up", 1.0], [Vector2(0, 120), "mouse_down_looks_down", "down", -1.0]]:
		var p0 := pitch_of(cam)
		await look(spec[0])
		var p1 := pitch_of(cam)
		var change := p1 - p0
		var ok: bool = change * spec[3] >= MIN_TURN_DEG
		var detail := ""
		if absf(change) < MIN_TURN_DEG:
			detail = "Moving the mouse %d px %s tilted the view only %.2f°; it should look %s." % [int(absf(spec[0].y)), spec[2], absf(change), spec[2]]
		else:
			detail = "Moving the mouse %d px %s tilted the view %.1f° %s; it should look %s (not inverted)." % [
				int(absf(spec[0].y)), spec[2], absf(change), "up" if change > 0.0 else "down", spec[2]]
		check(spec[1], ok, detail, {"pitch_change_deg": r3(change)})

	# Huge movements: the pitch must stop at the limit and never flip over.
	for spec in [[-1.0, "pitch_clamped_up", "up", 1.0], [1.0, "pitch_clamped_down", "down", -1.0]]:
		var lowest_up := 1.0
		var flipped_at := -1
		for i in HUGE_STEPS:
			await look(Vector2(0, spec[0] * big(i)))
			var up_y := cam.global_transform.basis.y.y
			if up_y < lowest_up:
				lowest_up = up_y
			if up_y < -0.01 and flipped_at < 0:
				flipped_at = i + 1
		var final := pitch_of(cam)
		var reached: bool = final * spec[3] >= MIN_LIMIT_DEG
		var ok: bool = flipped_at < 0 and reached
		var detail := ""
		if flipped_at >= 0:
			detail = "After %d big mouse movements %s (300 to 3000 px each) the camera flipped over: it turned past straight %s, so the world is upside down. Clamp the camera's rotation.x to about ±89° (deg_to_rad(89))." % [
				flipped_at, spec[2], spec[2]]
		elif not reached:
			detail = "After %d big mouse movements %s the camera looks only %.1f° %s; it should reach about 89°." % [HUGE_STEPS, spec[2], absf(final), spec[2]]
		else:
			detail = "After %d big mouse movements %s (300 to 3000 px each) the camera stopped at %.1f° and never flipped over." % [HUGE_STEPS, spec[2], final]
		check(spec[1], ok, detail, {"final_pitch_deg": r3(final), "lowest_up_y": r3(lowest_up), "flipped_after": flipped_at})

	# Diagonal movements: no roll.
	var worst_roll := 0.0
	for m in [Vector2(300, -200), Vector2(-150, 400), Vector2(500, 100), Vector2(-700, -350), Vector2(250, 50), Vector2(-90, -600), Vector2(400, 400)]:
		await look(m)
		worst_roll = maxf(worst_roll, absf(cam.global_transform.basis.x.y))
	var roll_deg := rad_to_deg(asin(clampf(worst_roll, 0.0, 1.0)))
	check("no_roll", worst_roll <= MAX_ROLL,
		("Diagonal mouse movements never rolled the camera (worst tilt of its right axis %.2f°)." % roll_deg) if worst_roll <= MAX_ROLL else
		"Diagonal mouse movements rolled the camera by up to %.1f° (its horizon tilts). Turn around the world's Y axis on the body or Pivot and tilt only the camera around its own X axis." % roll_deg,
		{"worst_roll_deg": r3(roll_deg)})

	check("body_stays_upright", lowest_body_up >= 0.999,
		"The Player body stayed upright." if lowest_body_up >= 0.999 else
		"The Player body itself was tilted (its up axis dropped to y = %.2f). Only turn the body around Y; tilt the camera (or Pivot) to look up and down." % lowest_body_up,
		{"lowest_body_up_y": r3(lowest_body_up)})


## The i-th big movement, in pixels: 300 to 3000, never a fixed step.
func big(i: int) -> float:
	return 300.0 + float((i * 977 + 131) % 2701)


func look(rel: Vector2) -> void:
	mouse_motion(rel)
	await frames(2)
	lowest_body_up = minf(lowest_body_up, body.global_transform.basis.y.y)
