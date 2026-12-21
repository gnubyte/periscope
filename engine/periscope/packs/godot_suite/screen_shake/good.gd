extends Camera2D
## Trauma-based screen shake. Trauma (0..1) decays by DECAY per second using delta, so it lasts the same time at any
## frame rate; the shake strength is trauma squared; the offset is SET every frame (never added to), so it is exactly
## zero once trauma is gone and the camera's position is never touched.

const MAX_OFFSET := Vector2(32, 24)
const DECAY := 0.8

var trauma: float = 0.0


func add_trauma(amount: float) -> void:
	trauma = minf(trauma + amount, 1.0)


func _process(delta: float) -> void:
	trauma = maxf(trauma - DECAY * delta, 0.0)
	var strength := trauma * trauma
	offset = Vector2(
		MAX_OFFSET.x * strength * randf_range(-1.0, 1.0),
		MAX_OFFSET.y * strength * randf_range(-1.0, 1.0))
