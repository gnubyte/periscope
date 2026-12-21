extends Camera3D
## A follow camera with frame-rate-independent smoothing: every frame it closes the same fraction of the gap per
## second of game time, whatever the frame rate, because the lerp weight comes from exp(-speed * delta).

const OFFSET := Vector3(0, 4, 8)
const SMOOTH_SPEED := 6.0

@onready var target: Node3D = get_node("../Player")


func _ready() -> void:
	global_position = target.global_position + OFFSET


func _physics_process(delta: float) -> void:
	var goal := target.global_position + OFFSET
	var weight := 1.0 - exp(-SMOOTH_SPEED * delta)
	global_position = global_position.lerp(goal, weight)
