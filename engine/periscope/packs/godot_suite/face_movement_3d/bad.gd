extends CharacterBody3D
## The usual mistake: atan2(x, z) points the Model's +Z along the movement, so the character walks backwards.

const SPEED := 5.0

@onready var camera: Camera3D = $Pivot/Camera3D
@onready var model: Node3D = $Model


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	var basis := camera.global_transform.basis
	var forward := Vector3(-basis.z.x, 0.0, -basis.z.z).normalized()
	var right := Vector3(basis.x.x, 0.0, basis.x.z).normalized()
	var direction := (right * input.x - forward * input.y).normalized()
	velocity.x = direction.x * SPEED
	velocity.z = direction.z * SPEED
	move_and_slide()
	if direction != Vector3.ZERO:
		model.rotation.y = atan2(direction.x, direction.z)
