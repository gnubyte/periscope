extends Camera2D
## Written differently: turns the corners of the used cells into world pixels with map_to_local() and to_global()
## (which would still be right if the layer were moved), and turns position smoothing on.


func _ready() -> void:
	var ground: TileMapLayer = $"../../Ground"
	var cells := ground.get_used_rect()
	var half := Vector2(ground.tile_set.tile_size) / 2.0
	var top_left := ground.to_global(ground.map_to_local(cells.position) - half)
	var bottom_right := ground.to_global(ground.map_to_local(cells.end - Vector2i.ONE) + half)
	limit_left = roundi(top_left.x)
	limit_top = roundi(top_left.y)
	limit_right = roundi(bottom_right.x)
	limit_bottom = roundi(bottom_right.y)
	position_smoothing_enabled = true
	position_smoothing_speed = 8.0
