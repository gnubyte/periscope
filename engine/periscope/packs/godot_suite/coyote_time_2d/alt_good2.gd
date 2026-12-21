extends CharacterBody2D
## Coyote time by counting how long the player has been in the air, with a flag so a jump can't be repeated before
## landing. Gravity is read from the project settings.

@export var run_speed: float = 200.0
@export var jump_speed: float = 400.0
@export var coyote_time: float = 0.1

var gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")
var air_time: float = 0.0
var has_jumped: bool = false


func _physics_process(delta: float) -> void:
	if is_on_floor():
		air_time = 0.0
		has_jumped = false
	else:
		air_time += delta
		velocity.y += gravity * delta

	if Input.is_action_just_pressed("jump") and not has_jumped and air_time <= coyote_time:
		velocity.y = -jump_speed
		has_jumped = true

	var input_x: float = 0.0
	if Input.is_action_pressed("move_right"):
		input_x += 1.0
	if Input.is_action_pressed("move_left"):
		input_x -= 1.0
	velocity.x = input_x * run_speed
	move_and_slide()
