extends Camera2D
## The usual mistake: adding a random step to the offset every frame. The offset wanders off further and further
## (it is not bounded by the trauma) and never comes back to zero when the shake ends.

const MAX_OFFSET := Vector2(32, 24)
const DECAY := 0.8

var trauma: float = 0.0


func add_trauma(amount: float) -> void:
	trauma = minf(trauma + amount, 1.0)


func _process(delta: float) -> void:
	trauma = maxf(trauma - DECAY * delta, 0.0)
	var strength := trauma * trauma
	offset += Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0)) * MAX_OFFSET * strength
