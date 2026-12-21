extends CharacterBody2D
## Jump buffering: a jump pressed up to 0.1 s before landing is remembered and happens on landing. The buffer is
## filled only when jump is just pressed, so holding the key never bunny-hops, and it runs out in game time.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const JUMP_BUFFER := 0.1

var buffer_left := 0.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		buffer_left = JUMP_BUFFER
	else:
		buffer_left = maxf(buffer_left - delta, 0.0)
	if is_on_floor() and buffer_left > 0.0:
		velocity.y = JUMP_VELOCITY
		buffer_left = 0.0
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
