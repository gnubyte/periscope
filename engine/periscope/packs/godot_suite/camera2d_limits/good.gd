extends Camera2D
## Camera limits from the level's tiles. get_used_rect() counts cells, so multiply by the TileSet's tile_size to get
## pixels; the rect can start anywhere (even at negative cells), so use its position and end, not only its size.


func _ready() -> void:
	var ground := get_node("../../Ground") as TileMapLayer
	var used := ground.get_used_rect()
	var tile := ground.tile_set.tile_size
	limit_left = used.position.x * tile.x
	limit_top = used.position.y * tile.y
	limit_right = used.end.x * tile.x
	limit_bottom = used.end.y * tile.y
