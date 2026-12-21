extends Camera2D
## The other usual mistake: decaying trauma by a fixed amount per frame (0.8 / 60) instead of per second. Right at
## exactly 60 fps only: the shake lasts twice as long at 30 fps and less than half as long at 144 fps.

const MAX_OFFSET := Vector2(32, 24)
const DECAY_PER_FRAME := 0.8 / 60.0

var trauma: float = 0.0


func add_trauma(amount: float) -> void:
	trauma = minf(trauma + amount, 1.0)


func _process(_delta: float) -> void:
	trauma = maxf(trauma - DECAY_PER_FRAME, 0.0)
	var strength := trauma * trauma
	offset = Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0)) * MAX_OFFSET * strength
