extends CharacterBody3D
## Third-person movement: walk relative to the camera and turn the Model to face where it walks.
## Godot's forward is -Z, so the yaw that points -Z along `direction` is atan2(-direction.x, -direction.z).

const SPEED := 5.0
const TURN_SPEED := 15.0

@onready var camera: Camera3D = $Pivot/Camera3D
@onready var model: Node3D = $Model


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	var cam_basis := camera.global_transform.basis
	var forward := Vector3(-cam_basis.z.x, 0.0, -cam_basis.z.z).normalized()
	var right := Vector3(cam_basis.x.x, 0.0, cam_basis.x.z).normalized()
	var direction := right * input.x - forward * input.y
	if direction.length() > 1.0:
		direction = direction.normalized()
	velocity.x = direction.x * SPEED
	velocity.z = direction.z * SPEED
	move_and_slide()
	if direction.length() > 0.01:
		var target_yaw := atan2(-direction.x, -direction.z)
		model.global_rotation.y = lerp_angle(model.global_rotation.y, target_yaw, clampf(TURN_SPEED * delta, 0.0, 1.0))
