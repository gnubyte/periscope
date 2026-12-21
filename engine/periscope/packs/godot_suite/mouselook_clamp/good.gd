extends CharacterBody3D
## First-person mouse look: the body turns around Y, the camera tilts around its own X, clamped to ±89°.

const SENSITIVITY := 0.003

@onready var camera: Camera3D = $Pivot/Camera3D


func _ready() -> void:
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _unhandled_input(event: InputEvent) -> void:
	var motion := event as InputEventMouseMotion
	if motion:
		rotate_y(-motion.relative.x * SENSITIVITY)
		camera.rotation.x = clampf(camera.rotation.x - motion.relative.y * SENSITIVITY, deg_to_rad(-89.0), deg_to_rad(89.0))
