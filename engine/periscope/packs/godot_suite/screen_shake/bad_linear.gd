extends Camera2D
## Shake strength proportional to trauma instead of trauma squared: small hits shake far too much (trauma 0.5 shakes
## half as much as a full hit instead of a quarter).

const MAX_OFFSET := Vector2(32, 24)
const DECAY := 0.8

var trauma: float = 0.0


func add_trauma(amount: float) -> void:
	trauma = minf(trauma + amount, 1.0)


func _process(delta: float) -> void:
	trauma = maxf(trauma - DECAY * delta, 0.0)
	offset = Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0)) * MAX_OFFSET * trauma
