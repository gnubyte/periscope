extends Camera2D
## Pixels, but only the used rect's size: the limits assume the level starts at (0, 0), so they are shifted whenever
## the first used cell isn't at (0, 0).


func _ready() -> void:
	var ground := get_node("../../Ground") as TileMapLayer
	var size := ground.get_used_rect().size * ground.tile_set.tile_size
	limit_left = 0
	limit_top = 0
	limit_right = size.x
	limit_bottom = size.y
