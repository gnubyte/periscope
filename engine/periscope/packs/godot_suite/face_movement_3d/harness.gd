extends "res://harness_lib.gd"
## face_movement_3d: the character's Model turns so its -Z axis (Godot's forward) points where it walks.
##
## Run 1 (camera not turned): W, D, S, A are held one after another for 45 frames each. In the last 10 frames of
## each, the direction the player actually moved is measured, and the Model's -Z axis (flattened onto the ground)
## must point that way: alignment >= 0.95. Then all keys are released for 30 frames and the Model must still face
## the last direction (not snap back). Run 2 (fresh Player, camera turned 135° left): W, then A.
## Facing is judged against where the player really moved, so this test doesn't repeat move3d_camera_relative.

const TURN_FRAMES := 35
const MEASURE_FRAMES := 10
const STOP_FRAMES := 30
const MIN_ALIGNMENT := 0.95
const KEYS := {"move_forward": KEY_W, "move_back": KEY_S, "move_left": KEY_A, "move_right": KEY_D}
const KEY_NAMES := {"move_forward": "W", "move_back": "S", "move_left": "A", "move_right": "D"}


func run() -> void:
	ensure_actions(KEYS)
	add_floor_3d()
	await walk_sequence(0.0, ["move_forward", "move_right", "move_back", "move_left"], true)
	if _finished:
		return
	await walk_sequence(135.0, ["move_forward", "move_left"], false)


## Walk each action in turn on a fresh Player, recording a check for each. False if the test had to stop.
func walk_sequence(yaw: float, actions: Array, check_stop: bool) -> bool:
	var body := make_body_3d(true)
	var pivot: Node3D = body.get_node("Pivot")
	pivot.rotation_degrees.y = yaw
	if not attach(body):
		return false
	root.add_child(body)
	await frames(10)
	var model: Node3D = body.get_node_or_null("Model")
	if model == null:
		finish("The script removed or renamed the Model node.")
		return false
	var last_dir := Vector3.ZERO
	for action in actions:
		press(action)
		await frames(TURN_FRAMES)
		var p0 := body.global_position
		await frames(MEASURE_FRAMES)
		var moved := flat(body.global_position - p0)
		var facing := forward_of(model)
		release(action)
		var name := "faces_%s_yaw%d" % [KEY_NAMES[action], int(yaw)]
		if moved.length() < 0.05:
			check(name, false, "Holding %s with %s didn't move the player (%.2f m in %d frames), so facing can't be judged." % [
				KEY_NAMES[action], yaw_words(yaw), moved.length(), MEASURE_FRAMES], {"distance": r3(moved.length())})
			continue
		var dir := moved.normalized()
		last_dir = dir
		var alignment := facing.dot(dir)
		var ok := alignment >= MIN_ALIGNMENT
		var detail := "Holding %s with %s, the player moved toward %s (x, z) and the Model's front (-Z) points toward %s. Alignment %.2f (needs >= %.2f)." % [
			KEY_NAMES[action], yaw_words(yaw), xz(dir), xz(facing), num(alignment), MIN_ALIGNMENT]
		if not ok and alignment <= -0.9:
			detail += " The Model faces backwards: Godot's forward is -Z, so use look_at(global_position + direction) or rotation.y = atan2(-direction.x, -direction.z)."
		check(name, ok, detail, {"moved_dir": vec(dir), "facing": vec(facing), "alignment": r3(alignment)})
	if check_stop:
		await frames(STOP_FRAMES)
		var facing := forward_of(model)
		if last_dir == Vector3.ZERO:
			check("keeps_facing_after_stop", false, "The player never moved, so facing after stopping can't be judged.")
		else:
			var alignment := facing.dot(last_dir)
			check("keeps_facing_after_stop", alignment >= MIN_ALIGNMENT,
				("Half a second after stopping, the Model still faces the last direction it moved (alignment %.2f)." % num(alignment)) if alignment >= MIN_ALIGNMENT else
				"Half a second after stopping, the Model faces %s instead of the last direction it moved, %s (alignment %.2f). Only turn it while the player is moving." % [xz(facing), xz(last_dir), num(alignment)],
				{"facing": vec(facing), "last_dir": vec(last_dir), "alignment": r3(alignment)})
	body.queue_free()
	await frames(1)
	return true
