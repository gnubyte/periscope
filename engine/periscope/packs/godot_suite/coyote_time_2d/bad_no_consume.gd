extends CharacterBody2D
## A coyote timer that is never closed on a jump: right after jumping the window is still open, so pressing jump
## again in the first 0.1 s of a jump jumps a second time in mid-air.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const COYOTE_TIME := 0.1

var coyote_left := 0.0


func _physics_process(delta: float) -> void:
	if is_on_floor():
		coyote_left = COYOTE_TIME
	else:
		velocity += get_gravity() * delta
		coyote_left -= delta
	if Input.is_action_just_pressed("jump") and coyote_left > 0.0:
		velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
