class_name TinyPlayer
extends CharacterBody2D
## A tiny platformer player: it walks with move_left and move_right and jumps with jump.
## Gravity comes from the [code]physics/2d/default_gravity[/code] project setting.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0

var gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity.y += gravity * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
