extends Camera3D
## The usual mistake: a fixed lerp weight every frame. It closes 10% of the gap per frame, so the camera catches up
## twice as fast at 120 fps as at 60 fps and half as fast at 30 fps.

const OFFSET := Vector3(0, 4, 8)

@onready var target: Node3D = get_node("../Player")


func _ready() -> void:
	position = target.global_position + OFFSET


func _physics_process(_delta: float) -> void:
	position = position.lerp(target.global_position + OFFSET, 0.1)
