extends Camera3D
## The half-fix: lerp(goal, speed * delta). Closer, but still frame-rate dependent (the curve is (1 - speed * delta)
## per frame, not exp(-speed * t)), and it overshoots once speed * delta passes 1.

const OFFSET := Vector3(0, 4, 8)
const SPEED := 6.0

@onready var target: Node3D = get_node("../Player")


func _ready() -> void:
	position = target.global_position + OFFSET


func _process(delta: float) -> void:
	position = position.lerp(target.global_position + OFFSET, SPEED * delta)
