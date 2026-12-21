extends Camera3D
## Smoothing done right, but the camera is never put at the offset when the game starts: it glides in from wherever
## the scene left it, so the game opens with the camera flying across the level.

const OFFSET := Vector3(0, 4, 8)
const SMOOTH_SPEED := 6.0

@onready var target: Node3D = get_node("../Player")


func _physics_process(delta: float) -> void:
	var goal := target.global_position + OFFSET
	global_position = global_position.lerp(goal, 1.0 - exp(-SMOOTH_SPEED * delta))
