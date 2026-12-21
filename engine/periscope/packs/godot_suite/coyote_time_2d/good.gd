extends CharacterBody2D
## Coyote time: for 0.1 s after running off a ledge the player can still jump, as if it were on the floor.
## The window is counted down with delta (game time) and closed when the player jumps, so it is one jump per take-off.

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
		coyote_left = 0.0
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
