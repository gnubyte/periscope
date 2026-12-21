extends CharacterBody2D
## The usual mistake: treating +Y as up. Gravity is subtracted and the jump velocity is positive, so the player
## falls upward off the screen and a jump pushes it down into the floor.

const SPEED := 200.0
const JUMP_SPEED := 400.0
const GRAVITY := 980.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity.y -= GRAVITY * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = JUMP_SPEED
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
