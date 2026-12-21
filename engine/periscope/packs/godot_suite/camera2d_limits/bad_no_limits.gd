extends Camera2D
## The other usual mistake: a smooth follow camera with the limits left at Godot's defaults (±10000000), so at the
## level's edges it shows whatever is outside.


func _ready() -> void:
	position_smoothing_enabled = true
	position_smoothing_speed = 6.0
