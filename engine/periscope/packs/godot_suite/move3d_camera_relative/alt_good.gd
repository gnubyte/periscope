extends CharacterBody3D
## Camera-relative walking by angle: the input, laid flat on the ground, is turned by the camera's yaw (its global
## rotation around Y), so W goes where the camera faces however the body or the rig is turned, and a camera tilted
## up or down never pushes the player into the ground or the air.

@export var walk_speed: float = 5.0

var gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity")

@onready var camera: Camera3D = $Pivot/Camera3D


func _physics_process(delta: float) -> void:
	if is_on_floor():
		velocity.y = 0.0
	else:
		velocity.y -= gravity * delta
	var stick := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	var ground := Vector3(stick.x, 0.0, stick.y).rotated(Vector3.UP, camera.global_rotation.y)
	velocity.x = ground.x * walk_speed
	velocity.z = ground.z * walk_speed
	move_and_slide()
