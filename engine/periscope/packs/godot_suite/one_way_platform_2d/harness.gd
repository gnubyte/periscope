extends "res://harness_lib.gd"
## one_way_platform_2d: a platformer player and a one-way platform. Jump up through it from below and land on top,
## stand on it, drop down through it with down + jump, and find it solid again afterwards.
##
## The level (2D: +Y is down): a solid floor on collision layer 1 with its top at y = 180, and a one-way platform
## on layer 2: a StaticBody2D whose CollisionShape2D (240 x 8 px, centred on x = 0) has one_way_collision = true,
## its top at y = 115 (65 px above the floor). The Player is 24 x 48 px (feet 24 px below its centre); the harness
## sets its collision_mask to layers 1 and 2 before the script is attached, as the scene would. A jump at the
## prompt's -400 px/s with the default gravity (980 px/s²) rises about 80 px, enough to clear the platform.
##
## Run 1, under the platform (fresh Player):
##   lands_on_floor          dropped 2 px above the floor right under the platform, it rests on the floor.
##   jumps_up_through        Space carries its feet above the platform's top: not blocked from below. (Every jump holds
##                           Space for 1/3 s, while the body is still rising, so a jump that is cut short when Space
##                           is released, a variable-height jump, still gets its full height.)
##   lands_on_platform       ...and it comes down onto the platform and stands on it, within 2 s.
## Run 2, on top of the platform (fresh Player dropped onto it):
##   stands_on_platform      with nothing pressed it stays on the platform for 1 s (moves under 1 px).
##   down_alone_stays        holding S alone for 0.5 s does not drop it.
##   jump_from_platform      Space alone jumps (rises at least 10 px) and lands back on the platform; a second Space
##                           0.5 s into the jump, while it is falling, must not jump again (jump only on the ground:
##                           the press comes well after a coyote-time window and about 0.3 s before landing, longer
##                           than a usual 0.1-0.2 s jump buffer keeps a press).
##   drops_through           holding S and pressing Space drops it through the platform onto the floor within 1.5 s,
##                           without jumping first (rises no more than 4 px), without falling through the floor, and
##                           without ever turning off layer 1 (the floor and walls) in its collision_mask: a 65 px drop
##                           is too short to reach the floor while the mask is off, so the mask is watched directly.
##   lands_on_platform_again 0.66 s after landing on the floor the platform must be solid again, both ways: put 20 px
##                           above the platform with no velocity (as if it walked off a ledge onto it), the Player lands
##                           and stands on it; then, put back on the floor under it, a jump lands on it. (If the drop
##                           didn't end on the floor, the harness puts the Player on the floor under the platform
##                           first, so this check still judges only this.)

const FLOOR_TOP := 180.0
const PLATFORM_TOP := 115.0
const PLATFORM_THICK := 8.0
const PLATFORM_WIDTH := 240.0
const SIZE := Vector2(24, 48)
const HALF := 24.0
const TOLERANCE := 3.0
const KEYS := {"move_left": KEY_A, "move_right": KEY_D, "move_down": KEY_S, "jump": KEY_SPACE}
const JUMP_HOLD := 20             # frames Space is held for a jump: past most of the rise, released before the apex
const AIR_PRESS_FRAME := 29       # the mid-air jump press in jump_from_platform: 0.5 s in, falling, still airborne
const AIR_RISE := 4.0             # px a body may rise after that press before it counts as a second jump
const ABOVE_GAP := 20.0           # px above the platform the Player is put to fall onto it in lands_on_platform_again

var platform: StaticBody2D


func run() -> void:
	ensure_actions(KEYS)
	add_floor_2d(FLOOR_TOP)
	platform = add_platform()
	await from_below()
	if _finished:
		return
	await on_top()


func add_platform() -> StaticBody2D:
	var p := StaticBody2D.new()
	p.name = "Platform"
	p.collision_layer = 2
	p.collision_mask = 0
	var cs := CollisionShape2D.new()
	cs.name = "CollisionShape2D"
	var rect := RectangleShape2D.new()
	rect.size = Vector2(PLATFORM_WIDTH, PLATFORM_THICK)
	cs.shape = rect
	cs.one_way_collision = true
	p.add_child(cs)
	p.position = Vector2(0, PLATFORM_TOP + PLATFORM_THICK / 2.0)
	root.add_child(p)
	return p


## A fresh Player with the candidate script, its centre at `pos`, mask layers 1 and 2. null if not attachable.
func spawn(pos: Vector2) -> CharacterBody2D:
	var body := make_body_2d(SIZE)
	body.position = pos
	body.collision_mask = 1 | 2
	if not attach(body):
		return null
	root.add_child(body)
	return body


func feet(body: Node2D) -> float:
	return body.global_position.y + HALF


func on_platform(body: CharacterBody2D) -> bool:
	return body.is_on_floor() and absf(feet(body) - PLATFORM_TOP) < TOLERANCE


func on_ground(body: CharacterBody2D) -> bool:
	return body.is_on_floor() and absf(feet(body) - FLOOR_TOP) < TOLERANCE


func where(body: CharacterBody2D) -> String:
	var f := feet(body)
	var place := "in the air"
	if absf(f - PLATFORM_TOP) < TOLERANCE:
		place = "at the platform's top"
	elif absf(f - FLOOR_TOP) < TOLERANCE:
		place = "at the floor"
	elif f > FLOOR_TOP + TOLERANCE:
		place = "below the floor's top: it fell through the floor"
	return "feet at y = %.1f, %s, is_on_floor() = %s" % [f, place, body.is_on_floor()]


## Press jump (held JUMP_HOLD frames) and follow the body for up to `limit` frames until it is back on something. With
## `air_press_at` >= 0, tap jump again on that frame if the body is still in the air, and measure how far it rises
## after that second press (0 when it keeps falling).
## {"top": highest feet y (smallest), "left": left the floor, "frames", "air_pressed", "air_rise"}
func jump_and_follow(body: CharacterBody2D, limit: int, air_press_at: int = -1) -> Dictionary:
	var top := feet(body)
	var left := false
	var n := 0
	var air_pressed := false
	var air_start := 0.0
	var air_top := 0.0
	press("jump")
	for i in limit:
		if i == air_press_at and left and not body.is_on_floor():
			air_pressed = true
			air_start = feet(body)
			air_top = air_start
			press("jump")
		await frames(1)
		n = i + 1
		if i == JUMP_HOLD - 1 or (air_pressed and i == air_press_at + 3):
			release("jump")
		top = minf(top, feet(body))
		if air_pressed:
			air_top = minf(air_top, feet(body))
		if not body.is_on_floor():
			left = true
		elif left and i > 3:
			break
	release("jump")
	return {"top": top, "left": left, "frames": n, "air_pressed": air_pressed,
		"air_rise": air_start - air_top if air_pressed else 0.0}


func done(body: Node) -> void:
	release_all()
	body.queue_free()
	await frames(2)


# ------------------------------------------------------------------------------------------------ run 1

func from_below() -> void:
	var body := spawn(Vector2(0, FLOOR_TOP - HALF - 2.0))
	if body == null:
		return
	await frames(30)
	var grounded := on_ground(body)
	check("lands_on_floor", grounded,
		"Dropped onto the floor under the platform, it landed (feet at y = %.1f)." % feet(body) if grounded else
		"Dropped 2 px above the floor under the platform, after 0.5 s it has %s; it should rest on the floor (feet at y = %.0f). Apply gravity (velocity += get_gravity() * delta) while not on the floor and call move_and_slide()." % [where(body), FLOOR_TOP],
		{"feet": r3(feet(body))})
	if not grounded:
		for name in ["jumps_up_through", "lands_on_platform"]:
			check(name, false, "Not judged: the player never stood on the floor under the platform to jump from.")
		await done(body)
		return
	var res: Dictionary = await jump_and_follow(body, 120)
	var top: float = res["top"]
	var cleared: bool = top < PLATFORM_TOP - 1.0
	check("jumps_up_through", cleared,
		("Jumping from under the platform, its feet rose to y = %.1f, above the platform's top (y = %.0f): it passed up through it." % [top, PLATFORM_TOP]) if cleared else
		("Space did not make it jump: its feet never left y = %.1f. Jump only from the floor, with velocity.y = -400 (up is -Y)." % top) if not res["left"] else
		"Jumping from under the platform, its feet only rose to y = %.1f, never above the platform's top (y = %.0f). A jump of velocity.y = -400 with get_gravity() rises about 80 px, which clears it; one-way platforms don't block from below." % [top, PLATFORM_TOP],
		{"top": r3(top)})
	var landed := on_platform(body)
	check("lands_on_platform", landed,
		"After jumping up through it, it landed on the platform and stands on it." if landed else
		"After jumping from under the platform it ended with %s; it should land on the platform's top (y = %.0f) and stand there (is_on_floor() true)." % [where(body), PLATFORM_TOP],
		{"feet": r3(feet(body))})
	await done(body)


# ------------------------------------------------------------------------------------------------ run 2

func on_top() -> void:
	var body := spawn(Vector2(0, PLATFORM_TOP - HALF - 10.0))
	if body == null:
		return
	await frames(30)
	if not on_platform(body):
		var why := "Dropped onto the platform from 10 px above, after 0.5 s it has %s, so it never stood on the platform. The one-way platform is on layer 2: keep layer 2 in the player's collision_mask." % where(body)
		for name in ["stands_on_platform", "down_alone_stays", "jump_from_platform", "drops_through", "lands_on_platform_again"]:
			check(name, false, "Not judged: " + why)
		await done(body)
		return

	var p0 := body.global_position
	var always := true
	for i in 60:
		await frames(1)
		always = always and body.is_on_floor()
	var moved := body.global_position - p0
	var stands := always and moved.length() < 1.0
	check("stands_on_platform", stands,
		("Standing on the platform with nothing pressed, it stayed put for 1 s (moved %.2f px)." % moved.length()) if stands else
		"Standing on the platform with nothing pressed, it moved %s px in 1 s and ended with %s; it should stay standing on it." % [xy(moved), where(body)],
		{"moved": vec(moved)})

	press("move_down")
	await frames(30)
	var stays := on_platform(body)
	release("move_down")
	check("down_alone_stays", stays,
		"Holding S alone kept it standing on the platform." if stays else
		"Holding S alone for 0.5 s left it with %s; only S together with jump should drop through the platform." % where(body),
		{"feet": r3(feet(body))})
	if not stays:
		body.global_position = p0
		body.velocity = Vector2.ZERO
		await frames(20)

	var y0 := feet(body)
	var res: Dictionary = await jump_and_follow(body, 120, AIR_PRESS_FRAME)
	var rise: float = y0 - res["top"]
	var back := on_platform(body)
	var air_rise: float = res["air_rise"]
	var air_jumped := air_rise > AIR_RISE
	var jump_ok := rise >= 10.0 and back and not air_jumped
	var jump_detail := ""
	if jump_ok:
		jump_detail = "Space alone jumped %.1f px off the platform and it landed back on it" % rise
		jump_detail += ("; Space again in mid-air did not jump again." if res["air_pressed"] else
			" (it had landed before the second, mid-air press 0.5 s in, so jumping in the air wasn't tested).")
	elif rise < 10.0:
		jump_detail = "Space alone on the platform rose only %.1f px (needs 10); jump works from a platform like from the floor." % rise
	elif air_jumped:
		jump_detail = "Space alone jumped off the platform, but pressing Space again in mid-air (0.5 s into the jump, while falling) jumped again: it rose %.1f px more (%.1f px above the platform in all). Jump only while is_on_floor() is true: the prompt says jump works only while standing on the floor or a platform." % [air_rise, rise]
	else:
		jump_detail = "Space alone jumped %.1f px but it didn't land back on the platform; it ended with %s." % [rise, where(body)]
	check("jump_from_platform", jump_ok, jump_detail,
		{"rise": r3(rise), "air_pressed": res["air_pressed"], "air_rise": r3(air_rise)})
	if not on_platform(body):
		body.global_position = p0
		body.velocity = Vector2.ZERO
		await frames(20)

	await drop(body)
	await again(body)
	await done(body)


func drop(body: CharacterBody2D) -> void:
	await frames(10)
	var y0 := feet(body)
	var mask0 := body.collision_mask
	var layer0 := body.collision_layer
	var mask_changed := false
	var layer_changed := false
	var floor_off := false        # layer 1 (floor and walls) left out of collision_mask at some frame
	var off_mask := -1
	var top := y0
	var deepest := y0
	var landed := false
	press("move_down")
	await frames(2)
	press("jump")
	for i in 90:
		await frames(1)
		if i == 3:
			release("jump")
		if i == 9:
			release("move_down")
		mask_changed = mask_changed or body.collision_mask != mask0
		layer_changed = layer_changed or body.collision_layer != layer0
		if not floor_off and (body.collision_mask & 1) == 0:
			floor_off = true
			off_mask = body.collision_mask
		top = minf(top, feet(body))
		deepest = maxf(deepest, feet(body))
		if i > 4 and on_ground(body):
			landed = true
			break
	release_all()
	var rise := y0 - top
	var ok := landed and rise <= 4.0 and deepest < FLOOR_TOP + TOLERANCE and not floor_off
	var detail := ""
	if ok:
		detail = "Holding S and pressing Space, it dropped through the platform and landed on the floor (feet at y = %.1f)." % feet(body)
	elif deepest > FLOOR_TOP + TOLERANCE:
		detail = "Holding S and pressing Space, it dropped through the platform and then through the floor too (feet reached y = %.1f; the floor's top is y = %.0f). Turn off only the platforms' layer 2 (set_collision_mask_value(2, false)), never layer 1 or the whole mask, and turn it back on soon." % [deepest, FLOOR_TOP]
	elif rise > 4.0:
		detail = "Holding S and pressing Space, it jumped %.1f px up instead of dropping through the platform. With move_down held, jump must drop through (and not jump)." % rise
	elif floor_off:
		detail = "Holding S and pressing Space, it %s, but while dropping the script turned off layer 1 in the player's collision_mask (collision_mask = %d, without layer 1). Layer 1 is the floor and walls: with it off, a drop beside a wall passes through the wall and a longer drop falls through the floor. Turn off only the platforms' layer 2 (set_collision_mask_value(2, false)), never layer 1 or the whole mask, and turn layer 2 back on after about 0.2 s." % [
			"dropped through the platform onto the floor" if landed else "ended with " + where(body), off_mask]
	elif absf(feet(body) - PLATFORM_TOP) < TOLERANCE:
		detail = "Holding S and pressing Space, it stayed on the platform (%s). Drop through by turning off the player's collision with the platforms' layer 2 for a moment: set_collision_mask_value(2, false), then true again after about 0.2 s (or add_collision_exception_with() the platform briefly)." % where(body)
		if layer_changed and not mask_changed:
			detail += " The script changed collision_layer, but what a moving body collides with is its collision_mask: collision_layer is only what others see it as."
		elif mask_changed:
			detail += " The script did change collision_mask, but turned layer 2 back on before the player had sunk into the platform, so it caught the player again: keep it off until the player has dropped clear."
	else:
		detail = "Holding S and pressing Space, it ended with %s within 1.5 s; it should drop through the platform onto the floor." % where(body)
	check("drops_through", ok, detail, {"rise": r3(rise), "deepest": r3(deepest), "feet": r3(feet(body)),
		"floor_layer_off": floor_off})


func again(body: CharacterBody2D) -> void:
	var under := Vector2(0, FLOOR_TOP - HALF - 2.0)
	var put_back := false
	if not on_ground(body):
		put_back = true
		body.global_position = under
		body.velocity = Vector2.ZERO
	await frames(40)
	if not on_ground(body):
		check("lands_on_platform_again", false,
			"Not judged: %s the player couldn't stand on the floor under the platform (%s) to jump up to it again." % [
				"Put back on the floor after the drop, " if put_back else "After the drop,", where(body)])
		return

	# From above, without a jump: as if the player walked off a ledge onto the platform. A script that only turns
	# the platforms back on when it next jumps falls straight through here.
	body.global_position = Vector2(0, PLATFORM_TOP - HALF - ABOVE_GAP)
	body.velocity = Vector2.ZERO
	await frames(40)
	var caught := on_platform(body)
	var fell_to := where(body)

	# From below: back on the floor under the platform, jump up through it and land on top.
	body.global_position = under
	body.velocity = Vector2.ZERO
	await frames(30)
	var res: Dictionary = await jump_and_follow(body, 120)
	var top: float = res["top"]
	var back := on_platform(body)
	var jump_words := ""
	if back:
		jump_words = "a jump from under the platform landed on it"
	elif top < PLATFORM_TOP - 1.0:
		jump_words = "a jump carried its feet above the platform (y = %.1f) but it fell straight back through and ended with %s" % [top, where(body)]
	elif not res["left"]:
		jump_words = "Space didn't make it jump from the floor under the platform (feet stayed at y = %.1f), so it couldn't reach the platform" % top
	else:
		jump_words = "a jump from under the platform only got its feet to y = %.1f, not above the platform (y = %.0f)" % [top, PLATFORM_TOP]
	var fix := "Turn the collision back on soon after the drop: set_collision_mask_value(2, true) after about 0.2 s, or once the player has landed below the platform, not only when it next jumps."
	var detail := ""
	if caught and back:
		detail = "After the drop, the platform was solid again: put %.0f px above it, the player fell onto it and stood there, and %s." % [ABOVE_GAP, jump_words]
	elif not caught:
		detail = "After the drop, the player was put %.0f px above the platform with no velocity (as if it walked off a ledge onto it) and ended with %s instead of standing on the platform: the platform is still ignored. %s" % [
			ABOVE_GAP, fell_to, fix]
		if back:
			detail += " (Then %s: the platform only comes back with a jump.)" % jump_words
		else:
			detail += " Then %s." % jump_words
	else:
		detail = "After the drop, falling onto the platform from above worked, but %s." % jump_words
		if top < PLATFORM_TOP - 1.0:
			detail += " The platform is still ignored coming up from below. " + fix
	if put_back:
		detail += " (The drop didn't end on the floor, so the test put the Player back on the floor first.)"
	check("lands_on_platform_again", caught and back, detail,
		{"fell_onto_platform": caught, "top": r3(top), "feet": r3(feet(body)), "put_back": put_back})
