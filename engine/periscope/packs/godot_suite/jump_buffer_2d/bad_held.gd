extends CharacterBody2D
## A buffer filled while jump is held (is_action_pressed) instead of when it is pressed: holding the key keeps the
## buffer full, so the player jumps again every time it lands.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const JUMP_BUFFER := 0.1

var buffer_left := 0.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_pressed("jump"):
		buffer_left = JUMP_BUFFER
	else:
		buffer_left -= delta
	if is_on_floor() and buffer_left > 0.0:
		velocity.y = JUMP_VELOCITY
		buffer_left = 0.0
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
