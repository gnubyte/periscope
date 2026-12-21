extends "res://harness_lib.gd"
## move2d_topdown: in 2D, +Y points DOWN the screen, so W (up) must move toward -Y.
##
## For each key a fresh Player is built (no gravity, no floor), left 5 frames, then the key is held for 20 frames.
## The movement must point up (0, -1), down (0, 1), left (-1, 0) or right (1, 0) with alignment >= 0.95 and cover
## at least 4 pixels. Its speed over the last 10 of those frames (once it is moving, so a short acceleration is fine)
## must be within 15% of the 200 px/s the prompt asks for. Then W and D are held together: the player must move
## up-right and not more than 10% faster than with D alone (an un-normalised diagonal is about 41% faster).

const SETTLE := 5
const HOLD := 20
const MIN_DISTANCE := 4.0
const MIN_ALIGNMENT := 0.95
const MAX_DIAGONAL_RATIO := 1.1
const SPEED := 200.0
const SPEED_TOLERANCE := 0.15
const KEYS := {"move_up": KEY_W, "move_down": KEY_S, "move_left": KEY_A, "move_right": KEY_D}


func run() -> void:
	ensure_actions(KEYS)
	var right_distance := 0.0
	var speeds := {}
	for spec in [["move_up", "W", Vector2(0, -1), "up the screen (-Y: in 2D, +Y is down)"],
			["move_down", "S", Vector2(0, 1), "down the screen (+Y)"],
			["move_left", "A", Vector2(-1, 0), "left (-X)"],
			["move_right", "D", Vector2(1, 0), "right (+X)"]]:
		var walked: Dictionary = await walk([spec[0]])
		if _finished:
			return
		var moved: Vector2 = walked["moved"]
		speeds[spec[1]] = walked["speed"]
		if spec[0] == "move_right":
			right_distance = moved.length()
		judge(spec[1], moved, spec[2], spec[3])
	judge_speed(speeds)
	var diag_walk: Dictionary = await walk(["move_up", "move_right"])
	if _finished:
		return
	var diag: Vector2 = diag_walk["moved"]
	judge("W_plus_D", diag, Vector2(1, -1).normalized(), "up and to the right")
	var ratio := diag.length() / right_distance if right_distance > 0.001 else 0.0
	var ok := right_distance > 0.001 and diag.length() >= MIN_DISTANCE and ratio <= MAX_DIAGONAL_RATIO
	var detail := ""
	if right_distance <= 0.001 or diag.length() < MIN_DISTANCE:
		detail = "Couldn't compare diagonal and straight speed: D alone moved %.1f px and W+D moved %.1f px." % [right_distance, diag.length()]
	elif ok:
		detail = "W+D moved %.1f px in the time D alone moved %.1f px (%.2f times as far; at most %.1f allowed)." % [diag.length(), right_distance, ratio, MAX_DIAGONAL_RATIO]
	else:
		detail = "W+D moved %.1f px in the time D alone moved %.1f px: %.2f times as far, so diagonals are faster. Normalise the input vector (Input.get_vector does)." % [diag.length(), right_distance, ratio]
	check("diagonal_not_faster", ok, detail, {"diagonal": r3(diag.length()), "straight": r3(right_distance), "ratio": r3(ratio)})


## Hold `actions` on a fresh Player: {"moved": the whole movement, "speed": px/s over the second half of the hold}.
func walk(actions: Array) -> Dictionary:
	var body := make_body_2d(Vector2(16, 16))
	body.position = Vector2(500, 500)
	if not attach(body):
		return {"moved": Vector2.ZERO, "speed": 0.0}
	root.add_child(body)
	await frames(SETTLE)
	var start := body.global_position
	for a in actions:
		press(a)
	await frames(HOLD / 2)
	var mid := body.global_position
	await frames(HOLD - HOLD / 2)
	var moved := body.global_position - start
	var speed := (body.global_position - mid).length() * 60.0 / float(HOLD - HOLD / 2)
	for a in actions:
		release(a)
	body.queue_free()
	await frames(1)
	return {"moved": moved, "speed": speed}


## Moving straight must go about SPEED px/s: every one of W, S, A and D within SPEED_TOLERANCE.
func judge_speed(speeds: Dictionary) -> void:
	var worst_key := ""
	var worst := 0.0
	var parts := []
	for k in speeds:
		var off := absf(speeds[k] - SPEED) / SPEED
		parts.append("%s %.0f px/s" % [k, speeds[k]])
		if off >= worst:
			worst = off
			worst_key = k
	var ok := worst <= SPEED_TOLERANCE
	var detail := ""
	if ok:
		detail = "Moving straight went %s: all within %d%% of %.0f px/s." % [", ".join(parts), int(SPEED_TOLERANCE * 100), SPEED]
	else:
		detail = "Moving straight went %s; the prompt asks for %.0f px/s (within %d%%), and %s is %.0f%% off." % [
			", ".join(parts), SPEED, int(SPEED_TOLERANCE * 100), worst_key, worst * 100.0]
	var data := {"expected": SPEED}
	for k in speeds:
		data[k] = r3(speeds[k])
	check("speed", ok, detail, data)


func judge(name: String, moved: Vector2, expect: Vector2, words: String) -> void:
	var dist := moved.length()
	var alignment := moved.normalized().dot(expect) if dist > 0.0001 else 0.0
	var ok := dist >= MIN_DISTANCE and alignment >= MIN_ALIGNMENT
	var keys := name.replace("_plus_", "+")
	var detail := ""
	if dist < MIN_DISTANCE:
		detail = "Holding %s moved the player only %.1f px; it should move %s." % [keys, dist, words]
	else:
		detail = "Holding %s moved the player %.1f px toward %s (x, y); it should move %s, toward %s. Alignment %.2f (needs >= %.2f)." % [
			keys, dist, xy(moved.normalized()), words, xy(expect), num(alignment), MIN_ALIGNMENT]
	check(name, ok, detail, {"moved": vec(moved), "expected": vec(expect), "alignment": r3(alignment), "distance": r3(dist)})
