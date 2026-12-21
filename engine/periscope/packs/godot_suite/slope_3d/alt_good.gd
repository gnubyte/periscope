extends CharacterBody3D
## A differently written slope walker: directions from the camera's basis, gravity from the project settings,
## acceleration instead of instant speed, constant speed on slopes and a longer snap. It must pass the same checks.

@export var walk_speed: float = 5.0
@export var acceleration: float = 40.0
@export var max_floor_degrees: float = 45.0

var gravity_strength: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)

@onready var camera: Camera3D = $Pivot/Camera3D


func _ready() -> void:
	floor_max_angle = PI * max_floor_degrees / 180.0
	floor_snap_length = 0.45
	floor_constant_speed = true


func _physics_process(delta: float) -> void:
	_fall(delta)
	_walk(delta)
	move_and_slide()


func _fall(delta: float) -> void:
	if is_on_floor():
		return
	velocity.y -= gravity_strength * delta


func _walk(delta: float) -> void:
	var forward := -camera.global_transform.basis.z
	forward.y = 0.0
	forward = forward.normalized()
	var right := camera.global_transform.basis.x
	right.y = 0.0
	right = right.normalized()
	var wish := Vector3.ZERO
	if Input.is_action_pressed("move_forward"):
		wish += forward
	if Input.is_action_pressed("move_back"):
		wish -= forward
	if Input.is_action_pressed("move_right"):
		wish += right
	if Input.is_action_pressed("move_left"):
		wish -= right
	var target := wish.normalized() * walk_speed
	var horizontal := Vector2(velocity.x, velocity.z).move_toward(Vector2(target.x, target.z), acceleration * delta)
	velocity.x = horizontal.x
	velocity.z = horizontal.y
