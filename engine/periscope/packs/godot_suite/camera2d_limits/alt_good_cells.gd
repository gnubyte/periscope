extends Camera2D
## Another correct way: find the outermost used cells by hand and set the limits with set_limit(SIDE_..., pixels).

var _ground: TileMapLayer


func _ready() -> void:
	_ground = get_parent().get_parent().get_node("Ground")
	var cells := _ground.get_used_cells()
	if cells.is_empty():
		return
	var lo: Vector2i = cells[0]
	var hi: Vector2i = cells[0]
	for c in cells:
		lo = Vector2i(mini(lo.x, c.x), mini(lo.y, c.y))
		hi = Vector2i(maxi(hi.x, c.x), maxi(hi.y, c.y))
	var size: Vector2i = _ground.tile_set.tile_size
	set_limit(SIDE_LEFT, lo.x * size.x)
	set_limit(SIDE_TOP, lo.y * size.y)
	set_limit(SIDE_RIGHT, (hi.x + 1) * size.x)
	set_limit(SIDE_BOTTOM, (hi.y + 1) * size.y)
