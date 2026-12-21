extends Camera3D
# A camera that follows its target from behind and above, smoothing its motion
# so the view does not jitter at any frame rate.

@export var target_path: NodePath
@export var distance := 4.0
@export var height := 2.0
@export var smoothing := 8.0

@onready var _target: Node3D = get_node(target_path)


func _physics_process(delta: float) -> void:
	var back := _target.global_transform.basis.z * distance
	var wanted := _target.global_position + back + Vector3.UP * height
	global_position = global_position.lerp(wanted, 1.0 - exp(-smoothing * delta))
	look_at(_target.global_position, Vector3.UP)
