extends Camera2D
## The usual mistake: the limits set straight from get_used_rect(), which counts cells, not pixels. The limits end up
## a tiny rectangle near the origin and the camera shows far outside the level.


func _ready() -> void:
	var ground := get_node("../../Ground") as TileMapLayer
	var used := ground.get_used_rect()
	limit_left = used.position.x
	limit_top = used.position.y
	limit_right = used.end.x
	limit_bottom = used.end.y
