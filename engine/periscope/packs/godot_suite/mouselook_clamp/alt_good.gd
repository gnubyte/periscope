extends CharacterBody3D
## Mouse look kept as two angles: yaw turns the Pivot around the vertical axis and pitch tilts the camera. The pitch
## is limited to ±89° before either is written, so however far the mouse moves the view never passes straight up or
## down, and building each basis from its one angle means nothing ever rolls.

const MOUSE_SENSITIVITY := 0.003
const PITCH_LIMIT := deg_to_rad(89.0)

var yaw := 0.0
var pitch := 0.0

@onready var pivot: Node3D = $Pivot
@onready var camera: Camera3D = $Pivot/Camera3D


func _ready() -> void:
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _unhandled_input(event: InputEvent) -> void:
	if not event is InputEventMouseMotion:
		return
	var moved: Vector2 = (event as InputEventMouseMotion).relative
	yaw -= moved.x * MOUSE_SENSITIVITY
	pitch = clampf(pitch - moved.y * MOUSE_SENSITIVITY, -PITCH_LIMIT, PITCH_LIMIT)
	pivot.basis = Basis(Vector3.UP, yaw)
	camera.basis = Basis(Vector3.RIGHT, pitch)
