extends "res://harness_lib.gd"
## springarm_no_clip: a third-person camera that stays 4 m behind its rig, is pulled in by walls and the floor, and
## is never pulled in by the Player's own collision shapes.
##
## Each case builds a fresh Player.tscn: Player (CharacterBody3D, the scene root, standing on a floor whose top is
## y = 0) with Body (a capsule 1.8 m tall, radius 0.4), Backpack (a box on its back, 0.25 to 0.55 m behind the
## player's centre, 0.9 to 1.8 m up), Bedroll (a cylinder lying across the back of the backpack at head height,
## 0.6 to 0.9 m behind the player's centre, 1.45 to 1.75 m up) and CameraRig (Node3D, 1.6 m up, inside the capsule;
## the candidate) holding Camera3D. Owners are set as if the scene was loaded, so `owner` is the Player. Everything is
## on collision layer 1.
##
## Why two Player shapes behind the rig: a cast ignores shapes it starts inside. A ray from the rig starts inside the
## capsule (ignored) and hits the Backpack 0.25 m out. A sphere cast of radius 0.25 m or more starts inside the
## Backpack too (ignored), but the Bedroll's near face is 0.6 m out, beyond any sphere the prompt allows (radius at
## most 0.4 m), so it stops there. An arm that doesn't exclude the Player is caught either way. An arm that starts
## past both (more than 0.9 m back) is caught by the close wall in case B.
##
## The rig starts unturned; 5 frames after the scene starts it is turned the way the case needs (as mouse-look code
## would), then given 10 frames. Measured: where the camera the player sees (the viewport's current Camera3D) really
## is relative to the rig, along the rig's global +Z axis ("along") and off it. If the script freed the scene's
## Camera3D and made its own, the checks still measure the camera that shows the view, and full_length_behind says
## to keep the scene's camera.
##   A: not turned. With nothing in the way the camera must be 4.0 m behind (along 3.9 to 4.1, at most 0.1 m off the
##      axis), the view must come from the scene's own Camera3D, and the Player's collision must be as the scene
##      built it: layer and mask 1, still processing, and each of its CollisionShape3Ds present, enabled, in place
##      and unchanged (on the node and in the physics server). The Backpack is right behind the rig, so an arm that
##      doesn't exclude the Player stops at it (or, for a sphere, at the Bedroll). Then a wall (a 6 x 6 x 0.4 m box
##      square to the arm) is put with its surface 2.4 m behind the rig: from 5 to 30 frames later the camera must be
##      between the rig and that surface, at most 0.6 m in front of it and at most 0.5 m off the axis, every frame.
##      The wall is removed: 1 s later the camera must be back at 4.0 m.
##   B: turned 90° left and tilted 25° down: the same (Player collision included), with a wall 1.8 m away and then a
##      close wall 0.5 m away. Neither the Backpack nor the Bedroll is along this arm, so the close wall catches an
##      arm that only starts casting past the Player's shapes.
##   C: tilted 30° up, so the arm points down behind the player and meets the floor 3.2 m out: for 20 frames the
##      camera must stay above the floor (0 to 0.6 m up) and at most 0.5 m off the axis (pulling in along the arm and
##      pushing out along the floor's normal are both fine).
## back_to_full_length passes only when the camera was measured after all three walls.

const LENGTH := 4.0
const LENGTH_TOLERANCE := 0.1
const OFF_AXIS := 0.1           # with nothing in the way: straight behind the rig
const OFF_AXIS_PULLED := 0.5    # pulled in by a wall or the floor: near the axis (a hit normal may push it aside)
const MAX_GAP := 0.6
const INSIDE := 0.001
const RIG_HEIGHT := 1.6
const WALLS := 3                # walls whose removal back_to_full_length judges: A 2.4 m, B 1.8 m, B 0.5 m

var back_ok := true
var back_details := []
var back_missing := []
var back_data := {}


func run() -> void:
	add_floor_3d()
	await case_a()
	if _finished:
		return
	await case_b()
	if _finished:
		return
	await case_c()
	if _finished:
		return
	check_back()


func case_a() -> void:
	var p := await spawn(Vector3.ZERO)
	if p.is_empty():
		return
	check_full_length("full_length_behind", "with the rig not turned (the camera behind the player)", p, true)
	await check_walls("wall_behind", "with the rig not turned", [2.4], p, ["behind"])
	p.body.queue_free()
	await frames(1)


func case_b() -> void:
	var p := await spawn(Vector3(-25, 90, 0))
	if p.is_empty():
		return
	check_full_length("full_length_turned", "with the rig turned 90° left and tilted 25° down", p, false)
	await check_walls("wall_turned", "with the rig turned 90° left and tilted 25° down", [1.8, 0.5], p, ["turned", "turned_close"])
	p.body.queue_free()
	await frames(1)


func case_c() -> void:
	var p := await spawn(Vector3(30, 0, 0))
	if p.is_empty():
		return
	var lowest := INF
	var highest := -INF
	var worst_off := 0.0
	var seen := 0
	for i in 20:
		await frames(1)
		var m := measure(p)
		if m.is_empty():
			continue
		seen += 1
		lowest = minf(lowest, m.y)
		highest = maxf(highest, m.y)
		worst_off = maxf(worst_off, m.off)
	var m := measure(p)
	var ok := seen == 20 and lowest >= -INSIDE and highest <= MAX_GAP and worst_off <= OFF_AXIS_PULLED
	var detail := ""
	if seen < 20 or m.is_empty():
		detail = no_camera_detail("with the rig tilted 30° up")
	elif lowest < -INSIDE:
		detail = "With the rig tilted 30° up (the arm pointing down behind the player, meeting the floor 3.2 m out), the camera went %.2f m under the floor (%.2f m along the arm). The floor must stop the arm too: pull the camera in to where the ray (or SpringArm3D) hits it." % [-lowest, m.along]
	elif highest > MAX_GAP:
		detail = "With the rig tilted 30° up, the camera stayed %.2f m above the floor (only %.2f m along the arm, which meets the floor 3.2 m out); it should be pulled in only as far as the floor, at most 0.5 m above it." % [highest, m.along]
		if m.along < 1.0:
			detail += " Something closer stopped the arm: the Player's own collision shapes (its Backpack or Bedroll). Exclude the Player's body from the cast."
	elif worst_off > OFF_AXIS_PULLED:
		detail = "With the rig tilted 30° up, the camera was %.2f m off the rig's +Z axis; pull it in toward the rig along the arm (or push it off the floor along the hit normal by at most 0.5 m)." % worst_off
	else:
		detail = "With the rig tilted 30° up, the floor pulled the camera in to %.2f m along the arm, %.2f m above the floor." % [m.along, m.y]
	check("floor_when_looking_up", ok, detail, {"lowest_y": r3(lowest) if seen else -1.0, "highest_y": r3(highest) if seen else -1.0,
		"along": r3(m.along) if not m.is_empty() else -1.0, "off_axis": r3(worst_off)})
	p.body.queue_free()
	await frames(1)


## A fresh Player with the candidate on its CameraRig. Before the script runs, the Player's collision (layers, shapes
## on the nodes and in the physics server) is written down, to compare later. After 5 frames the rig is turned to
## `rot` (degrees: pitch, yaw, roll) and given 10 more frames. {} if the script couldn't be attached (the test is
## then finished).
func spawn(rot: Vector3) -> Dictionary:
	var body := CharacterBody3D.new()
	body.name = "Player"
	var cs := CollisionShape3D.new()
	cs.name = "Body"
	var cap := CapsuleShape3D.new()
	cap.radius = 0.4
	cap.height = 1.8
	cs.shape = cap
	cs.position = Vector3(0, 0.9, 0)
	body.add_child(cs)
	var pack := CollisionShape3D.new()
	pack.name = "Backpack"
	var box := BoxShape3D.new()
	box.size = Vector3(0.6, 0.9, 0.3)
	pack.shape = box
	pack.position = Vector3(0, 1.35, 0.4)
	body.add_child(pack)
	var roll := CollisionShape3D.new()
	roll.name = "Bedroll"
	var cyl := CylinderShape3D.new()
	cyl.radius = 0.15
	cyl.height = 0.8
	roll.shape = cyl
	roll.transform = Transform3D(Basis(Vector3.BACK, PI / 2.0), Vector3(0, RIG_HEIGHT, 0.75))   # lying along X
	body.add_child(roll)
	var rig := Node3D.new()
	rig.name = "CameraRig"
	rig.position = Vector3(0, RIG_HEIGHT, 0)
	body.add_child(rig)
	var cam := Camera3D.new()
	cam.name = "Camera3D"
	rig.add_child(cam)
	for n in [cs, pack, roll, rig, cam]:
		n.owner = body
	var p := {"body": body, "rig": rig, "cam": cam, "shapes": [cs, pack, roll]}
	p["before"] = collision_state(p)
	if not attach(rig):
		return {}
	root.add_child(body)
	await frames(5)
	rig.rotation_degrees = rot
	await frames(10)
	return p


## The Player's collision as plain facts, to compare before and after the script ran: its layer, mask and process
## mode; for each of its CollisionShape3Ds whether it is still there, enabled, in place and unchanged; and the
## physics server's own list of the body's shapes (what casts really test against).
func collision_state(p: Dictionary) -> Dictionary:
	var body: CharacterBody3D = p.body
	var s := {"layer": body.collision_layer, "mask": body.collision_mask, "process_mode": body.process_mode}
	for i in p.shapes.size():
		var n = p.shapes[i]
		if not is_instance_valid(n):
			s["shape%d" % i] = "freed"
			continue
		var c := n as CollisionShape3D
		var shape_data = PhysicsServer3D.shape_get_data(c.shape.get_rid()) if c.shape != null else null
		s["shape%d" % i] = "parent=%s disabled=%s transform=%s shape=%s data=%s" % [
			c.get_parent() == body, c.disabled, c.transform, c.shape.get_instance_id() if c.shape != null else 0, shape_data]
	var rid := body.get_rid()
	var server := []
	for i in PhysicsServer3D.body_get_shape_count(rid):
		server.append("%s %s" % [PhysicsServer3D.body_get_shape_transform(rid, i), PhysicsServer3D.shape_get_data(PhysicsServer3D.body_get_shape(rid, i))])
	s["server"] = server
	return s


## What the script changed about the Player's collision, in words ([] when nothing).
func collision_changes(p: Dictionary) -> Array:
	var before: Dictionary = p.before
	var now := collision_state(p)
	var out := []
	var body: CharacterBody3D = p.body
	if now.layer != before.layer or now.mask != before.mask:
		out.append("its collision layer/mask is now %d/%d (it was 1/1)" % [body.collision_layer, body.collision_mask])
	if now.process_mode != before.process_mode:
		out.append("its process_mode was changed")
	for i in p.shapes.size():
		var label: String = ["Body", "Backpack", "Bedroll"][i]
		var key := "shape%d" % i
		if now[key] == before[key]:
			continue
		var n = p.shapes[i]
		if not is_instance_valid(n):
			out.append("its %s shape was freed" % label)
		elif (n as CollisionShape3D).get_parent() != body:
			out.append("its %s shape was moved out of the Player" % label)
		elif (n as CollisionShape3D).disabled:
			out.append("its %s shape was disabled" % label)
		else:
			out.append("its %s shape was moved, resized or replaced" % label)
	if out.is_empty() and str(now.server) != str(before.server):
		out.append("its shapes in the physics server were changed")
	return out


## The camera that shows the view: the viewport's current Camera3D; else the scene's Camera3D if it still exists;
## else the first Camera3D under the rig. null when there is none.
func view_camera(p: Dictionary) -> Camera3D:
	var rig: Node3D = p.rig
	var current := rig.get_viewport().get_camera_3d()
	if current != null:
		return current
	if is_instance_valid(p.cam):
		return p.cam as Camera3D
	var found := rig.find_children("*", "Camera3D", true, false)
	return null if found.is_empty() else found[0] as Camera3D


## Where the viewing camera is relative to the rig: "along" its global +Z axis and "off" it (metres), and "y", its
## height above the floor. {} when there is no camera to measure.
func measure(p: Dictionary) -> Dictionary:
	var cam := view_camera(p)
	if cam == null:
		return {}
	var rig: Node3D = p.rig
	var z := rig.global_transform.basis.z.normalized()
	var v := cam.global_position - rig.global_position
	var along := v.dot(z)
	return {"along": along, "off": (v - z * along).length(), "y": cam.global_position.y}


func no_camera_detail(where: String) -> String:
	return "%s there was no Camera3D to show the view: the scene's Camera3D was freed and nothing replaced it. Keep the scene's Camera3D and move it (reparent() it under a SpringArm3D, or set its position every physics frame)." % (where.left(1).to_upper() + where.substr(1))


func check_full_length(name: String, where: String, p: Dictionary, own_camera: bool) -> void:
	var m := measure(p)
	var changes := collision_changes(p)
	var ok := false
	var detail := ""
	if not changes.is_empty():
		detail = "The script changed the Player's own collision: %s. Other game code relies on it: don't disable, move, resize or free the Player's collision shapes, or change its collision layer, mask or processing. Exclude the Player from the camera's cast instead: add_excluded_object(player.get_rid()) on a SpringArm3D, or query.exclude = [player.get_rid()] for a ray." % ", ".join(changes)
	elif m.is_empty():
		detail = no_camera_detail("with nothing in the way, " + where + ",")
	elif own_camera and not is_instance_valid(p.cam):
		detail = "The script freed the scene's Camera3D and showed the view from a camera of its own; keep the scene's Camera3D (it carries the scene's camera settings) and move it under the SpringArm3D with reparent(), or set its position every physics frame. (The new camera sat %.2f m behind the rig.)" % m.along
	elif own_camera and view_camera(p) != p.cam:
		detail = "The view came from a Camera3D the script made, not the scene's own Camera3D (which is no longer the current camera); move the scene's Camera3D under the SpringArm3D with reparent(), or set its position every physics frame, instead of adding another camera."
	else:
		ok = absf(m.along - LENGTH) <= LENGTH_TOLERANCE and m.off <= OFF_AXIS
		if ok:
			detail = "With nothing in the way, %s, the camera sat %.2f m behind the rig along its +Z axis." % [where, m.along]
		elif m.along < -0.1:
			detail = "With nothing in the way, %s, the camera was %.2f m in FRONT of the rig (along its -Z); it should be 4.0 m behind it, along the rig's own +Z axis." % [where, -m.along]
		elif m.along < 1.0 and m.off <= OFF_AXIS:
			detail = "With nothing in the way, %s, the camera sat only %.2f m behind the rig, inside the player: the arm is hitting the Player's own collision shapes (its Backpack and Bedroll are right behind the rig; a ray or a sphere cast stops at one of them). Exclude the Player from the cast: add_excluded_object(player.get_rid()) on a SpringArm3D, or query.exclude = [player.get_rid()] for a ray." % [where, m.along]
		elif m.off > OFF_AXIS:
			detail = "With nothing in the way, %s, the camera was %.2f m off the rig's +Z axis (%.2f m along it); it should be 4.0 m straight behind the rig along the rig's own (turned) +Z axis." % [where, m.off, m.along]
		else:
			detail = "With nothing in the way, %s, the camera sat %.2f m behind the rig; it should be 4.0 m (± %.1f)." % [where, m.along, LENGTH_TOLERANCE]
	check(name, ok, detail, {"along": r3(m.along) if not m.is_empty() else -1.0, "off_axis": r3(m.off) if not m.is_empty() else -1.0})


## For each distance in `nears`, in turn: put a wall with its surface that many metres behind the rig, square to the
## arm; check the camera from 5 to 30 frames later; remove the wall and record whether the camera is back at full
## length 1 s later. One check for all of them: the first wall that went wrong is described.
func check_walls(name: String, where: String, nears: Array, p: Dictionary, labels: Array) -> void:
	var ok := true
	var detail := ""
	var data := {}
	var fine := []
	for k in nears.size():
		var near: float = nears[k]
		var r := await one_wall(near, where, p, labels[k])
		data["min_gap_%s" % labels[k]] = r.min_gap
		data["max_gap_%s" % labels[k]] = r.max_gap
		data["off_axis_%s" % labels[k]] = r.off
		if r.ok:
			fine.append(r.detail)
		elif ok:
			ok = false
			detail = r.detail
	if ok:
		detail = " ".join(fine)
	check(name, ok, detail, data)


func one_wall(near: float, where: String, p: Dictionary, label: String) -> Dictionary:
	var rig: Node3D = p.rig
	var wall := StaticBody3D.new()
	wall.name = "Wall"
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(6, 6, 0.4)
	cs.shape = box
	wall.add_child(cs)
	var b := rig.global_transform.basis.orthonormalized()
	wall.transform = Transform3D(b, rig.global_position + b.z * (near + 0.2))
	root.add_child(wall)
	await frames(5)
	var min_gap := INF
	var max_gap := -INF
	var worst_off := 0.0
	var at_worst := 0.0
	var seen := 0
	for i in 25:
		var m := measure(p)
		if not m.is_empty():
			seen += 1
			var gap: float = near - m.along
			if gap < min_gap:
				min_gap = gap
			if gap > max_gap:
				max_gap = gap
				at_worst = m.along
			worst_off = maxf(worst_off, m.off)
		await frames(1)
	var ok := seen == 25 and min_gap >= -INSIDE and max_gap <= MAX_GAP and worst_off <= OFF_AXIS_PULLED
	var detail := ""
	if seen < 25:
		detail = no_camera_detail("with a wall %.1f m behind the rig, %s," % [near, where])
	elif min_gap < -INSIDE:
		detail = "With a wall %.1f m behind the rig, %s, the camera got %.2f m behind the rig: %s the wall. Cast from the rig itself toward the camera's rest point (a SpringArm3D, or a ray each physics frame) and pull the camera in to the hit point, on the rig's side." % [
			near, where, near - min_gap, "inside" if near - min_gap <= near + 0.4 else "behind"]
		if near < 1.0:
			detail += " The cast must start at the rig, not further back, so even a wall this close stops it; a sphere cast (radius at most 0.4 m) that starts inside the wall ignores it."
	elif max_gap > MAX_GAP:
		detail = "With a wall %.1f m behind the rig, %s, the camera was pulled in to %.2f m, %.2f m in front of the wall; it should stay close to the wall (at most 0.5 m in front of it)." % [near, where, at_worst, max_gap]
		if at_worst < 1.0 and near > 1.0:
			detail += " Something closer than the wall stopped the arm: the Player's own collision shapes (its Backpack or Bedroll). Exclude the Player's body from the cast."
	elif worst_off > OFF_AXIS_PULLED:
		detail = "With a wall %.1f m behind the rig, %s, the camera moved %.2f m off the rig's +Z axis; pull it in toward the rig along the arm." % [near, where, worst_off]
	else:
		detail = "With a wall %.1f m behind the rig, %s, the camera stayed on the rig's side of it, %.2f to %.2f m in front of its surface." % [near, where, maxf(min_gap, 0.0), max_gap]

	wall.free()
	await frames(60)
	var m := measure(p)
	if m.is_empty():
		back_missing.append("%s, wall %.1f m" % [where, near])
	else:
		var back: bool = absf(m.along - LENGTH) <= LENGTH_TOLERANCE and m.off <= OFF_AXIS
		back_ok = back_ok and back
		back_details.append("%s, wall %.1f m: %.2f m" % [where, near, m.along])
		back_data["along_after_" + label] = r3(m.along)
	return {"ok": ok, "detail": detail, "min_gap": r3(min_gap) if seen else -1.0, "max_gap": r3(max_gap) if seen else -1.0, "off": r3(worst_off)}


func check_back() -> void:
	var measured := back_details.size()
	var ok := back_ok and measured == WALLS
	var detail := ""
	if measured < WALLS:
		var why := "; ".join(back_missing) if not back_missing.is_empty() else "the test didn't get that far"
		detail = "The camera's return to 4.0 m could be measured for only %d of the %d walls (no camera after: %s). Keep a Camera3D showing the view all the time (the scene's own, moved under a SpringArm3D or each physics frame)." % [measured, WALLS, why]
	elif ok:
		detail = "Once each wall was removed, the camera went back to %.1f m behind the rig within 1 s (%s)." % [LENGTH, "; ".join(back_details)]
	else:
		detail = "Once a wall was removed the camera did not go back to 4.0 m behind the rig within 1 s: %s. When nothing is in the way it must return to the full length." % "; ".join(back_details)
	back_data["walls_measured"] = measured
	check("back_to_full_length", ok, detail, back_data)
