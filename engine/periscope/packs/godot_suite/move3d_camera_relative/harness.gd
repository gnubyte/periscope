extends "res://harness_lib.gd"
## move3d_camera_relative: W/A/S/D move the player where the camera looks, on the ground.
##
## For each camera yaw (0°, 90° left, 180°, 45° right) and each key, a fresh Player is built with its Pivot turned
## and its camera tilted 20° down, left 10 frames to settle on the floor, then the key is held for 20 frames. The
## horizontal distance moved must point along the camera's forward/left/back/right flattened onto the ground
## (alignment, the dot product of the two directions, >= 0.95), at least 0.1 m, with no climbing or sinking.
## One more walk turns the Player body 30° and the Pivot 60° (the camera 90° in all) to catch scripts that use
## the body's or the Pivot's local rotation instead of where the camera really looks. In every walk the speed along
## the ground over the last 10 frames (once it is moving, so a short acceleration is fine) must be within 15% of the
## 5 m/s the prompt asks for.

const SETTLE := 10
const HOLD := 20
const MIN_DISTANCE := 0.1
const MIN_ALIGNMENT := 0.95
const MAX_DRIFT := 0.05
const SPEED := 5.0
const SPEED_TOLERANCE := 0.15
const KEYS := {"move_forward": KEY_W, "move_back": KEY_S, "move_left": KEY_A, "move_right": KEY_D}
const KEY_NAMES := {"move_forward": "W", "move_back": "S", "move_left": "A", "move_right": "D"}
const WORDS := {"move_forward": "forward", "move_back": "back", "move_left": "left", "move_right": "right"}

var worst_drift := 0.0
var worst_drift_case := "no walk moved it up or down at all"
var worst_speed_off := -1.0
var worst_speed := 0.0
var worst_speed_case := ""
var slowest := INF
var fastest := 0.0


func run() -> void:
	ensure_actions(KEYS)
	add_floor_3d()
	for yaw in [0, 90, 180, -45]:
		for action in ["move_forward", "move_left", "move_back", "move_right"]:
			await walk(action, float(yaw), 0.0, "%s_yaw%d" % [KEY_NAMES[action], yaw])
			if _finished:
				return
	await walk("move_forward", 60.0, 30.0, "W_body_turned")
	if _finished:
		return
	var speed_ok := worst_speed_off >= 0.0 and worst_speed_off <= SPEED_TOLERANCE
	check("walk_speed", speed_ok,
		("Every walk went between %.2f and %.2f m/s along the ground: within %d%% of %.1f m/s." % [slowest, fastest, int(SPEED_TOLERANCE * 100), SPEED])
		if speed_ok else
		"Walking went %.2f m/s along the ground (%s); the prompt asks for %.1f m/s (within %d%%). All walks: %.2f to %.2f m/s." % [
			worst_speed, worst_speed_case, SPEED, int(SPEED_TOLERANCE * 100), slowest, fastest],
		{"expected": SPEED, "slowest": r3(slowest), "fastest": r3(fastest)})
	check("no_y_drift", worst_drift <= MAX_DRIFT,
		"Walking never moved the player up or down more than %.3f m (worst: %.3f m, %s)." % [MAX_DRIFT, worst_drift, worst_drift_case]
		if worst_drift <= MAX_DRIFT else
		"Walking moved the player %.3f m up or down (%s); it should stay on the ground. Flatten the camera's direction (y = 0) before moving." % [worst_drift, worst_drift_case],
		{"worst_drift": r3(worst_drift)})


func walk(action: String, pivot_yaw: float, body_yaw: float, name: String) -> void:
	var body := make_body_3d()
	body.rotation_degrees.y = body_yaw
	var pivot: Node3D = body.get_node("Pivot")
	pivot.rotation_degrees.y = pivot_yaw
	var cam: Camera3D = pivot.get_node("Camera3D")
	cam.rotation_degrees.x = -20.0
	if not attach(body):
		return
	root.add_child(body)
	await frames(SETTLE)
	var forward := forward_of(cam)
	var right := right_of(cam)
	var expect: Vector3 = {"move_forward": forward, "move_back": -forward, "move_left": -right, "move_right": right}[action]
	var start := body.global_position
	press(action)
	await frames(HOLD / 2)
	var mid := body.global_position
	await frames(HOLD - HOLD / 2)
	var moved := body.global_position - start
	var speed := flat(body.global_position - mid).length() * 60.0 / float(HOLD - HOLD / 2)
	release(action)
	slowest = minf(slowest, speed)
	fastest = maxf(fastest, speed)
	var off := absf(speed - SPEED) / SPEED
	if off > worst_speed_off:
		worst_speed_off = off
		worst_speed = speed
		worst_speed_case = "%s with %s" % [KEY_NAMES[action], yaw_words(pivot_yaw + body_yaw)]
	var dist := flat(moved).length()
	var alignment := flat(moved).normalized().dot(expect) if dist > 0.0001 else 0.0
	var drift := absf(moved.y)
	if drift > worst_drift:
		worst_drift = drift
		worst_drift_case = "%s with %s" % [KEY_NAMES[action], yaw_words(pivot_yaw + body_yaw)]
	var where := yaw_words(pivot_yaw + body_yaw)
	if body_yaw != 0.0:
		where += " (Player body turned %d°, Pivot %d°)" % [int(body_yaw), int(pivot_yaw)]
	var ok := dist >= MIN_DISTANCE and alignment >= MIN_ALIGNMENT
	var detail := ""
	if dist < MIN_DISTANCE:
		detail = "Holding %s with %s moved the player only %.2f m; it should walk toward the camera's %s %s." % [
			KEY_NAMES[action], where, dist, WORDS[action], xz(expect)]
	else:
		detail = "Holding %s with %s moved the player %.2f m toward %s (x, z); the camera's %s is %s. Alignment %.2f (needs >= %.2f)." % [
			KEY_NAMES[action], where, dist, xz(flat(moved).normalized()), WORDS[action], xz(expect), num(alignment), MIN_ALIGNMENT]
	check(name, ok, detail, {"moved": vec(moved), "expected": vec(expect), "alignment": r3(alignment), "distance": r3(dist)})
	body.queue_free()
	await frames(1)
