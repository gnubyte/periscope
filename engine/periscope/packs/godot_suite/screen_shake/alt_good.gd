extends Camera2D
## Written differently: runs in _physics_process, seeds the random numbers itself (randomize(), so every run shakes
## differently), maps randf() onto [-1, 1] by hand, and resets the offset explicitly once trauma is gone.

const MAX_OFFSET := Vector2(32.0, 24.0)
const DECAY := 0.8

var trauma: float = 0.0


func _ready() -> void:
	randomize()


func add_trauma(amount: float) -> void:
	trauma = clampf(trauma + amount, 0.0, 1.0)


func _physics_process(delta: float) -> void:
	if trauma <= 0.0:
		offset = Vector2.ZERO
		return
	trauma = move_toward(trauma, 0.0, DECAY * delta)
	var shake := pow(trauma, 2.0)
	offset = Vector2(randf() * 2.0 - 1.0, randf() * 2.0 - 1.0) * MAX_OFFSET * shake
