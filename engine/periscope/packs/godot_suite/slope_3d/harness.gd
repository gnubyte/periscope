extends "res://harness_lib.gd"
## slope_3d: a CharacterBody3D on ramps: walk up a 30° ramp, stand on it without sliding, walk down it without
## bouncing, and be stopped by a 60° ramp (steeper than the 45° floor angle limit the prompt states).
##
## The harness builds a flat floor (top at y = 0) and two ramps, each a StaticBody3D box tilted about the X axis so
## its top surface meets the floor along z = 0 and rises toward -Z: a 30° ramp in the lane x = 0 and a 60° ramp in
## the lane x = 12. The surface height of a ramp at depth z (z < 0) is -z * tan(angle). Every run uses a fresh
## Player (the shared capsule body, origin at its feet), not turned, with its camera looking along -Z.
##
##   lands_on_ramp      dropped from 1 m above the 30° ramp, it must land (is_on_floor()) within 1 s.
##   stands_still_on_30 put on the 30° ramp and left 0.5 s to settle, it must move less than 2 cm in the next 1 s
##                      with nothing pressed, and be on the floor throughout.
##   walks_up_30        from the flat floor 2.5 m in front of the 30° ramp, holding W for 1.25 s must climb it: at
##                      least 1 m higher, on the floor at the end.
##   blocked_by_60      from 2 m in front of the 60° ramp, holding W for 1.5 s must reach the ramp's foot (move at
##                      least 1 m) but never climb more than 0.3 m: a 60° slope is a wall under a 45° limit.
##   walks_down_30      from 6 m up the 30° ramp, holding S for 0.75 s must walk down it (at least 1.5 m toward +Z,
##                      0.8 m lower) with is_on_floor() true in at least 90% of the frames.
##
## All numbers are generous for the prompt's 5 m/s walk; the checks judge what the body does, not which properties
## the script set.

const KEYS := {"move_forward": KEY_W, "move_back": KEY_S, "move_left": KEY_A, "move_right": KEY_D}
const GENTLE := 30.0
const STEEP := 60.0
const GENTLE_X := 0.0
const STEEP_X := 12.0
const RADIUS := 0.4                 # make_body_3d's capsule radius
const MAX_SLIDE := 0.02             # metres allowed while standing still for 1 s
const MIN_CLIMB := 1.0              # metres gained walking up the 30° ramp
const MAX_STEEP_RISE := 0.3         # metres the 60° ramp may be climbed at most
const MIN_FLOOR_SHARE := 0.9        # share of frames on the floor walking down
const CLIMBED_SOME := 0.05          # metres: more than this up the 30° ramp means it got onto the ramp
const AT_THE_FOOT := 2.2            # metres from the 2.5 m start: a body stopped by the ramp stops about 2.39 m on
const FLOOR_ANGLE_SLACK := 0.01     # radians Godot adds to floor_max_angle when it sorts floors from walls


func run() -> void:
	ensure_actions(KEYS)
	add_floor_3d()
	add_ramp(GENTLE_X, GENTLE)
	add_ramp(STEEP_X, STEEP)
	for step in [lands_on_ramp, stands_still_on_30, walks_up_30, blocked_by_60, walks_down_30]:
		await step.call()
		if _finished:
			return


# ------------------------------------------------------------------------------------------------ the level

## A ramp: a 6 x 1 x 14 m box tilted `angle_deg` about X, its top surface crossing y = 0 at z = 0 and rising
## toward -Z (it runs from 1 m below the floor to 13 m up the slope).
func add_ramp(x: float, angle_deg: float) -> StaticBody3D:
	var a := deg_to_rad(angle_deg)
	var ramp := StaticBody3D.new()
	ramp.name = "Ramp%d" % int(angle_deg)
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(6, 1, 14)
	cs.shape = box
	ramp.add_child(cs)
	var normal := Vector3(0, cos(a), sin(a))
	var top_centre := Vector3(x, 6.0 * sin(a), -6.0 * cos(a))
	ramp.position = top_centre - normal * 0.5
	ramp.rotation.x = a
	root.add_child(ramp)
	return ramp


## Height of a ramp's surface at depth z (the flat floor in front of it is 0).
func surface_y(angle_deg: float, z: float) -> float:
	return maxf(0.0, -z * tan(deg_to_rad(angle_deg)))


## How high the capsule's origin (its feet) sits above the surface point below it when resting on the slope.
func rest_offset(angle_deg: float) -> float:
	return RADIUS / cos(deg_to_rad(angle_deg)) - RADIUS


## A fresh Player with the candidate script at `pos`. null if the script couldn't be attached.
func spawn(pos: Vector3) -> CharacterBody3D:
	var body := make_body_3d()
	body.position = pos
	if not attach(body):
		return null
	root.add_child(body)
	return body


func done(body: Node) -> void:
	release_all()
	body.queue_free()
	await frames(2)


## Height of the body's feet above the 30° ramp's surface right below it.
func above_gentle(body: Node3D) -> float:
	return body.global_position.y - surface_y(GENTLE, body.global_position.z) - rest_offset(GENTLE)


# ------------------------------------------------------------------------------------------------ the checks

func lands_on_ramp() -> void:
	var z := -3.0
	var start := Vector3(GENTLE_X, surface_y(GENTLE, z) + rest_offset(GENTLE) + 1.0, z)
	var body := spawn(start)
	if body == null:
		return
	var landed_at := -1
	for i in 60:
		await frames(1)
		if body.is_on_floor():
			landed_at = i + 1
			break
	var height := above_gentle(body)
	var ok := landed_at > 0 and absf(height) < 0.15
	var detail := ""
	if ok:
		detail = "Dropped from 1 m above the 30° ramp, it landed on it after %d frames." % landed_at
	elif body.global_position.y > start.y + 0.01:
		detail = "Dropped from 1 m above the 30° ramp, it rose %.2f m instead of falling. In 3D, up is +Y: gravity pulls toward -Y (velocity += get_gravity() * delta)." % (body.global_position.y - start.y)
	elif landed_at < 0:
		detail = "Dropped from 1 m above the 30° ramp, after 1 s it is still %.2f m above it and not on the floor (a 1 m fall takes under 0.5 s). Gravity must build up while in the air: add get_gravity() * delta to velocity every frame, and don't overwrite velocity.y each frame." % height
	else:
		detail = "Dropped from 1 m above the 30° ramp, is_on_floor() turned true but its feet are %.2f m from the ramp's surface." % height
	check("lands_on_ramp", ok, detail, {"frames": landed_at, "height": r3(height)})
	await done(body)


func stands_still_on_30() -> void:
	var z := -3.0
	var body := spawn(Vector3(GENTLE_X, surface_y(GENTLE, z) + rest_offset(GENTLE) + 0.05, z))
	if body == null:
		return
	await frames(30)
	var on_floor_before := body.is_on_floor()
	var p0 := body.global_position
	var off_floor := 0
	for i in 60:
		await frames(1)
		if not body.is_on_floor():
			off_floor += 1
	var moved := body.global_position - p0
	var ok := on_floor_before and off_floor == 0 and moved.length() < MAX_SLIDE
	var detail := ""
	if ok:
		detail = "Standing on the 30° ramp with nothing pressed, it moved %.3f m in 1 s and stayed on the floor." % moved.length()
	elif not on_floor_before:
		detail = "Put on the 30° ramp and given 0.5 s, it was not on the floor (is_on_floor() false, feet %.2f m above the surface), so it can't stand there. Apply gravity while in the air and use move_and_slide()." % above_gentle(body)
	elif moved.length() >= MAX_SLIDE:
		var downhill := moved.z > 0.0
		detail = "Standing on the 30° ramp with nothing pressed, it slid %.3f m %s in 1 s (less than %.2f m allowed). Keep floor_stop_on_slope = true (the Godot 4 default; Godot 3's move_and_slide() had stop_on_slope = false): with it off, gravity added while standing is slid along the slope. Also add gravity only while not is_on_floor(), and stop horizontal velocity when no key is held." % [
			moved.length(), "downhill" if downhill else "(x, y, z) = %s" % str(vec(moved)), MAX_SLIDE]
	else:
		detail = "Standing on the 30° ramp, is_on_floor() was false in %d of 60 frames: it should rest on the slope." % off_floor
	check("stands_still_on_30", ok, detail, {"moved": vec(moved), "slid": r3(moved.length()), "frames_off_floor": off_floor})
	await done(body)


func walks_up_30() -> void:
	var body := spawn(Vector3(GENTLE_X, 0.05, 2.5))
	if body == null:
		return
	await frames(15)
	var p0 := body.global_position
	press("move_forward")
	await frames(75)
	var p1 := body.global_position
	var on_floor := body.is_on_floor()
	release("move_forward")
	var rise := p1.y - p0.y
	var ahead := p0.z - p1.z
	var limit: float = body.floor_max_angle
	var ok := rise >= MIN_CLIMB and on_floor
	var detail := ""
	if ok:
		detail = "Holding W toward the 30° ramp for 1.25 s, it walked %.2f m toward -Z and climbed %.2f m up the ramp." % [ahead, rise]
	elif rise >= MIN_CLIMB:
		detail = "Holding W it climbed %.2f m up the 30° ramp but is not on the floor at the end (is_on_floor() false)." % rise
	elif rise > CLIMBED_SOME:
		# It got onto the ramp and went up some way, so the slope is floor: it is simply too slow.
		detail = "Holding W toward the 30° ramp for 1.25 s, it walked onto the ramp but climbed only %.2f m (needs at least %.1f m): it covered just %.2f m toward -Z, about %.1f m/s on average. The ramp is walkable; the player is too slow: walk at 5.0 m/s (velocity.x and velocity.z = the input direction * 5.0)." % [
			rise, MIN_CLIMB, ahead, ahead / 1.25]
	elif ahead < AT_THE_FOOT:
		detail = "Holding W for 1.25 s moved it only %.2f m toward -Z, so it never reached the 30° ramp 2.5 m ahead: it should walk toward -Z at 5.0 m/s." % ahead
	elif limit + FLOOR_ANGLE_SLACK < deg_to_rad(GENTLE):
		detail = "Holding W toward the 30° ramp, it stopped at the ramp's foot (moved %.2f m, climbed %.2f m): floor_max_angle = %.3f radians, which is %s, so a 30° slope counts as a wall. Slopes up to 45° must be floor: set floor_max_angle = deg_to_rad(45) (0.785; the property is in radians)." % [
			ahead, rise, limit, degrees_words(limit)]
	else:
		detail = "Holding W toward the 30° ramp, it stopped at the ramp's foot (moved %.2f m, climbed %.2f m), although floor_max_angle = %.3f (%s) makes a 30° slope floor. Keep setting velocity.x and velocity.z from the input while on a slope and let move_and_slide() carry the body up it." % [
			ahead, rise, limit, degrees_words(limit)]
	check("walks_up_30", ok, detail, {"rise": r3(rise), "ahead": r3(ahead), "floor_max_angle": r3(limit)})
	await done(body)


## "45°" for an angle given in radians (0.785).
func degrees_words(radians: float) -> String:
	return "%.0f°" % rad_to_deg(radians)


## 45.0 as "45", 0.7854 as "0.785": a property value as the script most likely wrote it.
func plain(x: float) -> String:
	if is_equal_approx(x, roundf(x)):
		return "%d" % int(roundf(x))
	return "%.3f" % x


func blocked_by_60() -> void:
	var body := spawn(Vector3(STEEP_X, 0.05, 2.0))
	if body == null:
		return
	await frames(15)
	var p0 := body.global_position
	var top := p0.y
	press("move_forward")
	for i in 90:
		await frames(1)
		top = maxf(top, body.global_position.y)
	var p1 := body.global_position
	release("move_forward")
	var climbed := top - p0.y
	var ahead := p0.z - p1.z
	var limit: float = body.floor_max_angle
	var ok := ahead >= 1.0 and climbed <= MAX_STEEP_RISE
	var detail := ""
	if ok:
		detail = "Holding W into the 60° ramp for 1.5 s, it walked %.2f m to the ramp's foot and climbed only %.2f m: steeper than 45°, the ramp is a wall." % [ahead, climbed]
	elif ahead < 1.0:
		detail = "Holding W for 1.5 s moved it only %.2f m toward -Z, so it never reached the 60° ramp 2 m ahead (it should walk toward -Z at 5 m/s)." % ahead
	else:
		var climbed_words := "Holding W into the 60° ramp for 1.5 s, it climbed %.2f m up it (at most %.1f m allowed): a 60° slope is steeper than the 45° limit, so it must stay a wall." % [climbed, MAX_STEEP_RISE]
		if limit > PI:
			# More than half a turn: a number of degrees written where radians are expected.
			var n := plain(limit)
			detail = climbed_words + " The script set floor_max_angle = %s, but the property is in RADIANS, so %s means %s radians (%s) and makes every slope floor. Set floor_max_angle = deg_to_rad(45) (0.785)." % [
				n, n, n, degrees_words(limit)]
		elif limit + FLOOR_ANGLE_SLACK >= deg_to_rad(STEEP):
			detail = climbed_words + " floor_max_angle = %.3f radians, which is %s, so a 60° slope still counts as floor. The limit is 45°: set floor_max_angle = deg_to_rad(45) (0.785; the property is in RADIANS)." % [
				limit, degrees_words(limit)]
		else:
			detail = climbed_words + " floor_max_angle = %.3f (%s) already makes a 60° slope a wall, so something else lifts the player: don't push velocity.y up or move position yourself while walking, and leave up_direction = Vector3.UP." % [
				limit, degrees_words(limit)]
	check("blocked_by_60", ok, detail, {"climbed": r3(climbed), "ahead": r3(ahead), "floor_max_angle": r3(limit)})
	await done(body)


func walks_down_30() -> void:
	var z := -6.0
	var body := spawn(Vector3(GENTLE_X, surface_y(GENTLE, z) + rest_offset(GENTLE) + 0.05, z))
	if body == null:
		return
	await frames(30)
	var started_on_floor := body.is_on_floor()
	var p0 := body.global_position
	var on_floor := 0
	var hold := 45
	press("move_back")
	for i in hold:
		await frames(1)
		if body.is_on_floor():
			on_floor += 1
	var p1 := body.global_position
	release("move_back")
	var share := float(on_floor) / hold
	var down := p0.y - p1.y
	var along := p1.z - p0.z
	var ok := started_on_floor and share >= MIN_FLOOR_SHARE and along >= 1.5 and down >= 0.8
	var detail := ""
	if ok:
		detail = "Walking down the 30° ramp (S for 0.75 s), it went %.2f m toward +Z and %.2f m down, on the floor in %d of %d frames." % [along, down, on_floor, hold]
	elif not started_on_floor:
		detail = "Put 6 m up the 30° ramp and given 0.5 s, it was not standing on it (is_on_floor() false), so walking down couldn't be judged fairly."
	elif along < 1.5:
		detail = "Holding S on the 30° ramp for 0.75 s moved it only %.2f m toward +Z (it should walk toward +Z at 5 m/s)." % along
	elif share < MIN_FLOOR_SHARE:
		detail = "Walking down the 30° ramp, is_on_floor() was true in only %d of %d frames: it launched off the slope and came down in hops instead of following it. Keep floor snapping on: floor_snap_length (0.1 m by default; the prompt asks for 0.1 to 0.5 m) pulls the body back onto the slope each frame. Don't set it to 0, and don't push velocity.y upward while grounded." % [on_floor, hold]
	else:
		detail = "Walking down the 30° ramp for 0.75 s it dropped only %.2f m (needs 0.8 m) while moving %.2f m toward +Z: it should follow the slope down." % [down, along]
	check("walks_down_30", ok, detail, {"on_floor_frames": on_floor, "frames": hold, "down": r3(down), "along": r3(along)})
	await done(body)
