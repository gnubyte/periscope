extends Camera2D
## randf() gives a number from 0 to 1, not -1 to 1: the offset is never negative, so the view only ever lurches
## right and down and snaps back, instead of shaking around the player.

const MAX_OFFSET := Vector2(32, 24)
const DECAY := 0.8

var trauma: float = 0.0


func add_trauma(amount: float) -> void:
	trauma = minf(trauma + amount, 1.0)


func _process(delta: float) -> void:
	trauma = maxf(trauma - DECAY * delta, 0.0)
	var strength := trauma * trauma
	offset = Vector2(randf(), randf()) * MAX_OFFSET * strength
