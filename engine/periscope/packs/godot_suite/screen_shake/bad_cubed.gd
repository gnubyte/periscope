extends Camera2D
## Strength trauma cubed instead of trauma squared: it stays inside the trauma² limit, but small hits barely shake
## (trauma 0.5 moves the view an eighth as far as a full hit instead of a quarter).

const MAX_OFFSET := Vector2(32, 24)
const DECAY := 0.8

var trauma: float = 0.0


func add_trauma(amount: float) -> void:
	trauma = minf(trauma + amount, 1.0)


func _process(delta: float) -> void:
	trauma = maxf(trauma - DECAY * delta, 0.0)
	var strength := trauma * trauma * trauma
	offset = Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0)) * MAX_OFFSET * strength
