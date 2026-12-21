extends "res://harness_lib.gd"
## collision_layers: level.gd sets collision_layer and collision_mask on a level's walls, player, enemies and
## pickups in _ready(), from a spec that numbers layers the way the Inspector does (1 to 32). The harness checks the
## bit values, then moves bodies itself to see what really collides.
##
## The pitfall: collision_layer and collision_mask are bit fields. Layer N is the bit value 1 << (N - 1), so layer 1
## is 1, layer 2 is 2, layer 3 is 4 and layer 4 is 8; "collision_layer = 3" puts an object on layers 1 AND 2, not
## on layer 3. Every new collision object starts with layer 1 and mask 1, and set_collision_layer_value(N, true) only
## turns one bit on, so layer 1 stays unless it is cleared. And the layer is what an object IS; the mask is what it
## collides with (a moving body is stopped by bodies whose layer is in its mask; an Area2D reports bodies whose layer
## is in its mask). Each failed bit check names the cause that fits the wrong value.
##
## The scene (top-down, no gravity), built before level.gd's _ready() runs:
##   Level (Node2D) <- level.gd
##   ├─ Walls: Crate (40x40 at (300, 0)), EastWall (20x1200 at (400, 0)), Pillar (40x40 at (-700, 700))
##   ├─ Player (CharacterBody2D, 32x32)
##   ├─ Enemies: Grunt, Bat, Slime (CharacterBody2D, 32x32)
##   └─ Pickups: Coin (0, 0), Gem (0, 200), Heart (400, 500, inside EastWall) (Area2D, circle r = 12)
##
## Bit checks: every wall on layer 1 only (value 1; masks not checked); the player layer value 2, mask 5 (layers 1
## and 3); every enemy layer value 4, mask 3 (layers 1 and 2); every pickup layer value 8, mask 2 (layer 2).
## Behaviour: the harness calls move_and_collide() on one body at a time, a few pixels per physics frame, in its own
## lane, and listens to every pickup's body_entered:
##   pickup_ignores_walls          Heart sits inside EastWall from the start: body_entered must never name a wall.
##   player_blocked_by_wall        Player from (-300, 0) east through Coin: stops at Crate's face (x = 264).
##   pickup_detects_player         ...and Coin's body_entered fires for the Player.
##   enemies_pass_through_each_other  Grunt from (-300, -200) east through Bat at (0, -200): ends past it.
##   enemy_blocked_by_wall         Slime from (-300, 200) east through Gem: stops at EastWall's face (x = 374).
##   pickup_ignores_enemies        ...and Gem's body_entered never fires for Slime (or any enemy).
##   enemy_blocked_by_player       Grunt from (-300, 400) east into the Player at (0, 400): stops at x = -32.
##   player_blocked_by_enemy       Player from (-300, -400) east into Bat at (0, -400): stops at x = -32.

const WORLD := 1
const PLAYER := 2
const ENEMY := 4
const PICKUP := 8
const BODY := Vector2(32, 32)
const TOLERANCE := 3.0

var level: Node2D
var player: CharacterBody2D
var walls: Array = []
var enemies: Array = []
var pickups: Array = []
var entered: Array = []          # [pickup name, body name, body group] in the order body_entered fired


func run() -> void:
	build()
	if not attach(level):
		return
	root.add_child(level)
	await frames(5)
	if not is_instance_valid(player) or player.get_parent() == null:
		finish("level.gd removed or moved the Player node; it should only set collision layers and masks.")
		return
	check_bits()
	var wall_hits := entries_for("", "wall")
	check("pickup_ignores_walls", wall_hits.is_empty(),
		"Heart sits inside EastWall and its body_entered never fired for a wall." if wall_hits.is_empty() else
		"Heart sits inside EastWall and its body_entered fired for %s: %s. A pickup's mask must hold only the player's layer 2 (collision_mask = 2), so walls on layer 1 are not detected." % [describe(wall_hits), contact_words(pickups[2], walls[1])],
		{"detected": wall_hits})
	await lane_player_wall()
	await lane_enemies_pass()
	await lane_enemy_wall()
	await lane_enemy_player()
	await lane_player_enemy()


# ------------------------------------------------------------------------------------------------ the scene

func build() -> void:
	level = Node2D.new()
	level.name = "Level"
	var walls_node := group_node("Walls")
	walls.append(static_box(walls_node, "Crate", Vector2(300, 0), Vector2(40, 40)))
	walls.append(static_box(walls_node, "EastWall", Vector2(400, 0), Vector2(20, 1200)))
	walls.append(static_box(walls_node, "Pillar", Vector2(-700, 700), Vector2(40, 40)))
	player = make_body_2d(BODY)
	player.motion_mode = CharacterBody2D.MOTION_MODE_FLOATING
	player.position = Vector2(-300, 0)
	level.add_child(player)
	var enemies_node := group_node("Enemies")
	for spec in [["Grunt", Vector2(-300, -200)], ["Bat", Vector2(0, -200)], ["Slime", Vector2(-300, 200)]]:
		var e := make_body_2d(BODY)
		e.name = spec[0]
		e.motion_mode = CharacterBody2D.MOTION_MODE_FLOATING
		e.position = spec[1]
		enemies_node.add_child(e)
		enemies.append(e)
	var pickups_node := group_node("Pickups")
	for spec in [["Coin", Vector2(0, 0)], ["Gem", Vector2(0, 200)], ["Heart", Vector2(400, 500)]]:
		var a := Area2D.new()
		a.name = spec[0]
		a.position = spec[1]
		var cs := CollisionShape2D.new()
		cs.name = "CollisionShape2D"
		var circle := CircleShape2D.new()
		circle.radius = 12.0
		cs.shape = circle
		a.add_child(cs)
		a.body_entered.connect(_on_body_entered.bind(a))
		pickups_node.add_child(a)
		pickups.append(a)
	own(level)


## Give every node the Level as its owner, as in a scene saved from the editor, so find_children() (which by default
## only returns owned nodes) sees them.
func own(n: Node) -> void:
	for c in n.get_children():
		c.owner = level
		own(c)


func group_node(name: String) -> Node2D:
	var n := Node2D.new()
	n.name = name
	level.add_child(n)
	return n


func static_box(parent: Node, name: String, pos: Vector2, size: Vector2) -> StaticBody2D:
	var b := StaticBody2D.new()
	b.name = name
	b.position = pos
	var cs := CollisionShape2D.new()
	cs.name = "CollisionShape2D"
	var rect := RectangleShape2D.new()
	rect.size = size
	cs.shape = rect
	b.add_child(cs)
	parent.add_child(b)
	return b


func _on_body_entered(body: Node, area: Area2D) -> void:
	var kind := "other"
	if body == player:
		kind = "player"
	elif body in enemies:
		kind = "enemy"
	elif body in walls:
		kind = "wall"
	entered.append([str(area.name), str(body.name), kind])


## body_entered events, optionally for one pickup ("" = any) and one kind of body ("" = any).
func entries_for(pickup: String, kind: String) -> Array:
	var out := []
	for e in entered:
		if (pickup == "" or e[0] == pickup) and (kind == "" or e[2] == kind):
			out.append(e)
	return out


func describe(events: Array) -> String:
	var parts := []
	for e in events:
		var s := "%s (detected by %s)" % [e[1], e[0]]
		if not (s in parts):
			parts.append(s)
	return ", ".join(parts)


# ------------------------------------------------------------------------------------------------ bit values

## "layers 1 and 3" for the bit value 5.
func layer_words(bits: int) -> String:
	var on := []
	for i in 32:
		if bits & (1 << i):
			on.append(str(i + 1))
	if on.is_empty():
		return "no layers"
	if on.size() == 1:
		return "layer " + on[0]
	return "layers " + ", ".join(on.slice(0, on.size() - 1)) + " and " + on[-1]


const PITFALL := " Layers are numbered from 1 in the Inspector, but collision_layer and collision_mask are bit fields: layer N is the bit value 1 << (N - 1) (layer 1 = 1, layer 2 = 2, layer 3 = 4, layer 4 = 8), so writing a layer's number (collision_layer = 3) turns on the wrong layers. Use set_collision_layer_value(N, true) / set_collision_mask_value(N, true) after clearing the defaults (collision_layer = 0, collision_mask = 0), or assign the summed bit values."


## The problems with a group of objects against the spec, objects with the same wrong values described together:
## {"text" ("" when every object is right), "why" (the explanations that fit, each once)}. Each wrong value is
## matched to a known cause: the object never set at all (still collision_layer = 1, collision_mask = 1), a value
## left at its default 1, layer and mask swapped, the default layer 1 never cleared, a body's mask holding the
## pickups' layer; anything else gets the layer-number pitfall.
func bits_problems(objects: Array, want_layer: int, want_mask: int) -> Dictionary:
	var groups := {}          # [layer, mask] -> names
	var order := []
	for o in objects:
		var layer_ok: bool = o.collision_layer == want_layer
		var mask_ok: bool = want_mask < 0 or o.collision_mask == want_mask
		if layer_ok and mask_ok:
			continue
		var key := [o.collision_layer, o.collision_mask if want_mask >= 0 else -1]
		if not groups.has(key):
			groups[key] = []
			order.append(key)
		groups[key].append(str(o.name))
	var texts := []
	var why := []
	for key in order:
		var layer: int = key[0]
		var mask: int = key[1]
		var parts := []
		var causes := []
		var swapped := want_mask >= 0 and layer == want_mask and mask == want_layer
		# Both values still 1 (walls, whose mask isn't checked, pass with the defaults anyway): never set at all.
		var untouched := layer == 1 and mask == 1
		if layer != want_layer:
			parts.append("collision_layer = %d (%s) but should be %d (%s)" % [layer, layer_words(layer), want_layer, layer_words(want_layer)])
			causes.append(UNTOUCHED if untouched else DEFAULT_ONE if layer == 1 else SWAP if swapped else
				DEFAULTS if extra_only(layer, want_layer, WORLD) else PITFALL)
		if want_mask >= 0 and mask != want_mask:
			parts.append("collision_mask = %d (%s) but should be %d (%s)" % [mask, layer_words(mask), want_mask, layer_words(want_mask)])
			var body := want_layer != PICKUP
			causes.append(UNTOUCHED if untouched else DEFAULT_ONE if mask == 1 else SWAP if swapped else
				DEFAULTS if extra_only(mask, want_mask, WORLD) else
				PICKUP_EXTRA if body and extra_only(mask, want_mask, PICKUP) else PITFALL)
		for c in causes:
			if not (c in why):
				why.append(c)
		var marker := " (layer and mask swapped)" if swapped else " (still the defaults: never set)" if untouched else ""
		texts.append("%s: %s%s." % [names_words(groups[key]), "; ".join(parts), marker])
	return {"text": " ".join(texts), "why": why}


## True when `value` is `want` plus exactly the bits in `extra`.
func extra_only(value: int, want: int, extra: int) -> bool:
	return value != want and (value & want) == want and (value & ~want) == extra


func names_words(names: Array) -> String:
	if names.size() == 1:
		return names[0]
	return ", ".join(names.slice(0, names.size() - 1)) + " and " + names[-1]


const DEFAULTS := " Every new CollisionObject2D starts with collision_layer = 1 and collision_mask = 1, and set_collision_layer_value(N, true) / set_collision_mask_value(N, true) only turn one bit ON, so layer 1 stays on unless you clear it first (collision_layer = 0, collision_mask = 0) or assign the whole value (layer N is the bit value 1 << (N - 1))."
const PICKUP_EXTRA := " A body doesn't need the pickups' layer 4 in its mask: an Area2D reports the bodies whose layer is in the AREA's mask, and areas never block bodies, so the pickup's mask (layer 2) is all it takes."
const UNTOUCHED := " Objects still at collision_layer = 1 and collision_mask = 1 have the defaults every new collision object starts with: level.gd never set them. Set both values on every object, looping over all the children of Walls, Enemies and Pickups (for child in $Enemies.get_children():), not only the first one."
const DEFAULT_ONE := " A value of 1 (layer 1 only) is also the default every new collision object starts with: if level.gd never set that value, set it on every object too (layer N is the bit value 1 << (N - 1))."
const SWAP := " collision_layer is what an object IS (the layers others find it on); collision_mask is what it collides with or, for an Area2D, detects."


func check_bits() -> void:
	var specs := [
		["wall_bits", walls, WORLD, -1, "every wall on layer 1 only (collision_layer = 1)"],
		["player_bits", [player], PLAYER, WORLD | ENEMY, "the Player on layer 2 (collision_layer = 2) with mask layers 1 and 3 (collision_mask = 5)"],
		["enemy_bits", enemies, ENEMY, WORLD | PLAYER, "every enemy on layer 3 (collision_layer = 4) with mask layers 1 and 2 (collision_mask = 3)"],
		["pickup_bits", pickups, PICKUP, PLAYER, "every pickup on layer 4 (collision_layer = 8) with mask layer 2 (collision_mask = 2)"],
	]
	for spec in specs:
		var values := {}
		for o in spec[1]:
			values[str(o.name)] = [o.collision_layer, o.collision_mask]
		var found := bits_problems(spec[1], spec[2], spec[3])
		var ok: bool = found["text"] == ""
		var detail := "Right bit values: %s." % spec[4]
		if not ok:
			detail = found["text"] + "".join(found["why"])
		check(spec[0], ok, detail, {"values": values})


# ------------------------------------------------------------------------------------------------ explaining contacts

## Why `mover` does or doesn't collide with `other` (or an area detects a body), from their actual values.
func contact_words(mover: CollisionObject2D, other: CollisionObject2D) -> String:
	var shared := mover.collision_mask & other.collision_layer
	if shared:
		return "%s's collision_mask = %d (%s) shares %s with %s's collision_layer = %d (%s)" % [
			mover.name, mover.collision_mask, layer_words(mover.collision_mask), layer_words(shared), other.name,
			other.collision_layer, layer_words(other.collision_layer)]
	return "%s's collision_mask = %d (%s) holds none of %s's layers (collision_layer = %d: %s)" % [
		mover.name, mover.collision_mask, layer_words(mover.collision_mask), other.name, other.collision_layer, layer_words(other.collision_layer)]


# ------------------------------------------------------------------------------------------------ moving bodies

## Move `body` east by `step` px per physics frame for `count` frames with move_and_collide(). Returns the first
## body it hit (or null) and its final x.
func push_east(body: CharacterBody2D, step: float, count: int) -> Dictionary:
	var first_hit = null
	for i in count:
		await frames(1)
		if not is_instance_valid(body):
			break
		var col := body.move_and_collide(Vector2(step, 0))
		if col != null and first_hit == null:
			first_hit = col.get_collider()
	return {"hit": first_hit, "x": body.global_position.x if is_instance_valid(body) else NAN}


func put(body: CharacterBody2D, pos: Vector2) -> void:
	body.global_position = pos


func hit_words(hit) -> String:
	return "nothing" if hit == null else str(hit.name)


## One "must be blocked" lane: `mover` pushed east into `obstacle`, which it must stop against at `stop`.
func judge_blocked(name: String, mover: CharacterBody2D, obstacle: CollisionObject2D, res: Dictionary, stop: float,
		fix: String) -> void:
	var x: float = res["x"]
	var ok := absf(x - stop) <= TOLERANCE
	var detail := ""
	if ok:
		detail = "Moving east, %s was stopped by %s (x = %.1f)." % [mover.name, obstacle.name, x]
	elif x > stop:
		detail = "Moving east, %s passed through %s and reached x = %.1f; it should stop at x = %.0f. %s. %s" % [
			mover.name, obstacle.name, x, stop, contact_words(mover, obstacle), fix]
	else:
		detail = "Moving east toward %s, %s stopped early at x = %.1f, blocked by %s; it should reach x = %.0f (pickups must never block)." % [
			obstacle.name, mover.name, x, hit_words(res["hit"]), stop]
	check(name, ok, detail, {"x": r3(x), "expected_x": r3(stop), "mover": [mover.collision_layer, mover.collision_mask],
		"obstacle": [obstacle.collision_layer, obstacle.collision_mask]})


func lane_player_wall() -> void:
	put(player, Vector2(-300, 0))
	await frames(2)
	var res: Dictionary = await push_east(player, 8.0, 90)
	judge_blocked("player_blocked_by_wall", player, walls[0], res, 300.0 - 20.0 - BODY.x / 2.0,
		"The player collides with the world: its mask needs layer 1 (bit value 1), and walls are on layer 1.")
	var coin: Area2D = pickups[0]
	var seen := entries_for("Coin", "player")
	var detail := "Coin's body_entered fired when the Player moved through it."
	if seen.is_empty() and coin.collision_mask & player.collision_layer:
		# The bits already match, so they are not why the area saw nothing.
		detail = "The Player moved through Coin but Coin's body_entered never fired for it, although the layers are right: %s. An Area2D only reports bodies while its monitoring is on (Coin.monitoring = %s): leave monitoring on (the default) and only set collision_layer and collision_mask; don't disconnect body_entered or change the pickups' shapes." % [
			contact_words(coin, player), coin.monitoring]
	elif seen.is_empty():
		detail = "The Player moved through Coin but Coin's body_entered never fired for it: %s. An Area2D reports bodies whose layer is in ITS collision_mask, so pickups need mask layer 2 (collision_mask = 2) and the Player must be on layer 2 (collision_layer = 2)." % contact_words(coin, player)
	check("pickup_detects_player", not seen.is_empty(), detail,
		{"events": entries_for("Coin", ""), "monitoring": coin.monitoring})


func lane_enemies_pass() -> void:
	var grunt: CharacterBody2D = enemies[0]
	var bat: CharacterBody2D = enemies[1]
	put(grunt, Vector2(-300, -200))
	put(bat, Vector2(0, -200))
	await frames(2)
	var res: Dictionary = await push_east(grunt, 6.0, 70)
	var x: float = res["x"]
	var past := bat.global_position.x + BODY.x
	var ok := x >= past
	check("enemies_pass_through_each_other", ok,
		("Grunt moved east straight through Bat (to x = %.1f): enemies don't collide with each other." % x) if ok else
		"Grunt moving east was stopped at x = %.1f by %s; enemies must pass through each other. %s. Put enemies on layer 3 only (collision_layer = 4) and give them mask layers 1 and 2 (collision_mask = 3), which leaves out their own layer." % [
			x, hit_words(res["hit"]), contact_words(grunt, bat)],
		{"x": r3(x), "needed_x": r3(past)})


func lane_enemy_wall() -> void:
	var slime: CharacterBody2D = enemies[2]
	put(slime, Vector2(-300, 200))
	await frames(2)
	var res: Dictionary = await push_east(slime, 8.0, 100)
	judge_blocked("enemy_blocked_by_wall", slime, walls[1], res, 400.0 - 10.0 - BODY.x / 2.0,
		"Enemies collide with the world: their mask needs layer 1 (bit value 1).")
	var seen := entries_for("", "enemy")
	var gem: Area2D = pickups[1]
	check("pickup_ignores_enemies", seen.is_empty(),
		"Slime moved through Gem and no pickup's body_entered fired for an enemy." if seen.is_empty() else
		"body_entered fired for %s: pickups must detect only the player. %s. Pickups need mask layer 2 only (collision_mask = 2) and enemies must be on layer 3 only (collision_layer = 4)." % [
			describe(seen), contact_words(gem, slime)],
		{"detected": seen})


func lane_enemy_player() -> void:
	var grunt: CharacterBody2D = enemies[0]
	put(player, Vector2(0, 400))
	put(grunt, Vector2(-300, 400))
	await frames(2)
	var res: Dictionary = await push_east(grunt, 6.0, 70)
	judge_blocked("enemy_blocked_by_player", grunt, player, res, player.global_position.x - BODY.x,
		"Enemies collide with the player: their mask needs layer 2 (bit value 2).")


func lane_player_enemy() -> void:
	var bat: CharacterBody2D = enemies[1]
	put(bat, Vector2(0, -400))
	put(player, Vector2(-300, -400))
	await frames(2)
	var res: Dictionary = await push_east(player, 6.0, 70)
	judge_blocked("player_blocked_by_enemy", player, bat, res, bat.global_position.x - BODY.x,
		"The player collides with enemies: its mask needs layer 3 (bit value 4).")
