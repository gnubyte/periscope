extends "res://harness_lib.gd"
## camera2d_limits: a Camera2D whose limits come from the level's tiles, so the view never shows outside the level.
##
## The window is set to 1152 x 648 px. Two levels are built, one after the other, each a fresh Level (Node2D) with
## Ground (TileMapLayer at the origin; its border cells are filled, so get_used_rect() is the whole level) and
## Player (CharacterBody2D) > CollisionShape2D, Camera2D (the candidate; zoom set before it starts, as the editor
## would). The two levels differ in tile size (16 and 32 px), where the used rect starts (negative and positive cells)
## and zoom (1 and 2), so no fixed numbers fit both.
##
## The Player is teleported to: the level's centre and two other inner spots where the whole view fits (the camera
## must be centred on the Player there), each side 300 px outside the level and 10 px inside it, and the four
## corners 300 px outside. After each move the harness waits, calls reset_smoothing() (so position smoothing is
## allowed) and reads get_screen_center_position(); the visible area is that centre ± viewport size / zoom / 2.
## For each side: at no spot may the visible area cross that side of the level (1 px tolerance), and at the spots on
## or past that side it must reach the level's edge (so the limit is not set inside the level either).

const VIEW := Vector2i(1152, 648)
const TOL := 1.0
const LEVELS := [
	{"name": "level 1", "tile": Vector2i(16, 16), "origin": Vector2i(-20, -12), "size": Vector2i(100, 50), "zoom": Vector2(1, 1)},
	{"name": "level 2", "tile": Vector2i(32, 32), "origin": Vector2i(5, -30), "size": Vector2i(60, 36), "zoom": Vector2(2, 2)},
]
const SIDES := ["left", "top", "right", "bottom"]

var follow_worst := 0.0
var follow_where := ""
var side_ok := {"left": true, "top": true, "right": true, "bottom": true}
var side_detail := {}
var side_reach := {"left": [], "top": [], "right": [], "bottom": []}


func run() -> void:
	root.size = VIEW
	await frames(1)
	for spec in LEVELS:
		await level(spec)
		if _finished:
			return
	check("follows_player", follow_worst <= TOL,
		("Where the whole view fits inside the level, the camera stayed centred on the player (at most %.1f px off)." % follow_worst) if follow_worst <= TOL else
		"Where the whole view fits inside the level (%s), the camera was %.1f px away from the player; it should stay centred on the player there (no drag margins, no fixed position) and only stop at the level's edges." % [follow_where, follow_worst],
		{"worst_off_px": r3(follow_worst)})
	for side in SIDES:
		var ok: bool = side_ok[side]
		var detail := ""
		if ok:
			detail = "With the player at or past the level's %s edge, the view stopped exactly at it, and never showed past it anywhere (%s)." % [side, "; ".join(side_reach[side])]
		else:
			detail = side_detail[side]
		check("%s_edge" % side, ok, detail)


func level(spec: Dictionary) -> void:
	var tile: Vector2i = spec.tile
	var used := Rect2i(spec.origin, spec.size)
	var px := Rect2(Vector2(used.position * tile), Vector2(used.size * tile))
	var lvl := Node2D.new()
	lvl.name = "Level"
	var ground := make_ground(tile, used)
	lvl.add_child(ground)
	var player := make_body_2d(Vector2(24, 40))
	player.position = px.get_center()
	lvl.add_child(player)
	var cam := Camera2D.new()
	cam.name = "Camera2D"
	cam.zoom = spec.zoom
	player.add_child(cam)
	if not attach(cam):
		return
	root.add_child(lvl)
	await frames(3)
	var where := "%s (tiles %d px, used cells %s to %s, so x %d to %d and y %d to %d px, zoom %s)" % [
		spec.name, tile.x, str(used.position), str(used.end - Vector2i.ONE), int(px.position.x), int(px.end.x),
		int(px.position.y), int(px.end.y), str(snappedf(cam.zoom.x, 0.01))]
	note("%s: the script set limit_left/top/right/bottom = %d, %d, %d, %d (the level is %d, %d, %d, %d px)." % [
		spec.name, cam.limit_left, cam.limit_top, cam.limit_right, cam.limit_bottom, int(px.position.x),
		int(px.position.y), int(px.end.x), int(px.end.y)])
	var half := Vector2(VIEW) / cam.zoom / 2.0
	var c := px.get_center()
	# Inner spots: the camera must be centred on the player.
	for p in [c, px.position + half + Vector2(40, 30), px.end - half - Vector2(40, 30)]:
		var vis := await view_at(player, cam, p)
		var off := vis.get_center().distance_to(p)
		if off > follow_worst:
			follow_worst = off
			follow_where = "%s, player at %s" % [spec.name, xy(p)]
	# Edge spots: [position, sides it is on or past, words].
	var spots := [
		[Vector2(px.position.x - 300, c.y), ["left"], "300 px past the left edge"],
		[Vector2(px.position.x + 10, c.y), ["left"], "10 px inside the left edge"],
		[Vector2(px.end.x + 300, c.y), ["right"], "300 px past the right edge"],
		[Vector2(px.end.x - 10, c.y), ["right"], "10 px inside the right edge"],
		[Vector2(c.x, px.position.y - 300), ["top"], "300 px past the top edge"],
		[Vector2(c.x, px.position.y + 10), ["top"], "10 px inside the top edge"],
		[Vector2(c.x, px.end.y + 300), ["bottom"], "300 px past the bottom edge"],
		[Vector2(c.x, px.end.y - 10), ["bottom"], "10 px inside the bottom edge"],
		[px.position - Vector2(300, 300), ["left", "top"], "300 px past the top-left corner"],
		[Vector2(px.end.x + 300, px.position.y - 300), ["right", "top"], "300 px past the top-right corner"],
		[Vector2(px.position.x - 300, px.end.y + 300), ["left", "bottom"], "300 px past the bottom-left corner"],
		[px.end + Vector2(300, 300), ["right", "bottom"], "300 px past the bottom-right corner"],
	]
	for s in spots:
		var p: Vector2 = s[0]
		var vis := await view_at(player, cam, p)
		var outside := {"left": px.position.x - vis.position.x, "top": px.position.y - vis.position.y,
			"right": vis.end.x - px.end.x, "bottom": vis.end.y - px.end.y}
		var edge_px := {"left": px.position.x, "top": px.position.y, "right": px.end.x, "bottom": px.end.y}
		var seen_px := {"left": vis.position.x, "top": vis.position.y, "right": vis.end.x, "bottom": vis.end.y}
		for side in SIDES:
			var crossed: float = outside[side]
			if crossed > TOL and side_ok[side]:
				side_ok[side] = false
				side_detail[side] = "In %s, with the player %s, the view showed %.0f px past the level's %s edge (the view's %s edge at %s = %.0f, the level's at %.0f): the camera shows outside the level. %s" % [
					where, s[2], crossed, side, side, "x" if side in ["left", "right"] else "y", seen_px[side], edge_px[side], advice(side, cam, used, tile, px)]
			elif side in s[1] and crossed < -TOL and side_ok[side]:
				side_ok[side] = false
				side_detail[side] = "In %s, with the player %s, the view stopped %.0f px short of the level's %s edge (the view's %s edge at %.0f, the level's at %.0f): the limit is inside the level, so part of the level can never be seen. %s" % [
					where, s[2], -crossed, side, side, seen_px[side], edge_px[side], advice(side, cam, used, tile, px)]
		for side in s[1]:
			if s[2] == "300 px past the %s edge" % side:
				side_reach[side].append("%s: at %.0f px" % [spec.name, seen_px[side]])
	lvl.queue_free()
	await frames(2)


## Teleport the player to p, let the camera catch up (reset_smoothing allows position smoothing) and return the
## visible area in world pixels.
func view_at(player: CharacterBody2D, cam: Camera2D, p: Vector2) -> Rect2:
	player.global_position = p
	await frames(2)
	cam.reset_smoothing()
	await frames(2)
	var size := cam.get_viewport_rect().size / cam.zoom
	return Rect2(cam.get_screen_center_position() - size / 2.0, size)


## What the limit for this side should be, and what it is now, in words.
func advice(side: String, cam: Camera2D, used: Rect2i, tile: Vector2i, px: Rect2) -> String:
	var want := {"left": px.position.x, "top": px.position.y, "right": px.end.x, "bottom": px.end.y}
	var tiles := {"left": used.position.x, "top": used.position.y, "right": used.end.x, "bottom": used.end.y}
	var have := {"left": cam.limit_left, "top": cam.limit_top, "right": cam.limit_right, "bottom": cam.limit_bottom}
	var text := "limit_%s should be %d (the used rect's %s edge in tiles, %d, times the tile size %d px); it is %d." % [
		side, int(want[side]), side, tiles[side], tile.x if side in ["left", "right"] else tile.y, have[side]]
	if absi(have[side]) >= 9999999:
		text += " That is Godot's default: the limit was never set."
	elif have[side] == tiles[side]:
		text += " That is the tile coordinate, not pixels: multiply by the TileSet's tile_size."
	return text


## A TileMapLayer named Ground with a one-tile atlas of this size, its border cells filled so get_used_rect() is
## exactly `used`.
func make_ground(tile: Vector2i, used: Rect2i) -> TileMapLayer:
	var ts := TileSet.new()
	ts.tile_size = tile
	var src := TileSetAtlasSource.new()
	var img := Image.create(tile.x, tile.y, false, Image.FORMAT_RGBA8)
	img.fill(Color(0.4, 0.3, 0.2))
	src.texture = ImageTexture.create_from_image(img)
	src.texture_region_size = tile
	src.create_tile(Vector2i.ZERO)
	var sid := ts.add_source(src)
	var layer := TileMapLayer.new()
	layer.name = "Ground"
	layer.tile_set = ts
	for x in range(used.position.x, used.end.x):
		layer.set_cell(Vector2i(x, used.position.y), sid, Vector2i.ZERO)
		layer.set_cell(Vector2i(x, used.end.y - 1), sid, Vector2i.ZERO)
	for y in range(used.position.y, used.end.y):
		layer.set_cell(Vector2i(used.position.x, y), sid, Vector2i.ZERO)
		layer.set_cell(Vector2i(used.end.x - 1, y), sid, Vector2i.ZERO)
	return layer
