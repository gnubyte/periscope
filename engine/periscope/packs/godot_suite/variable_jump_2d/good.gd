extends CharacterBody2D
## A responsive jump: releasing jump while rising halves the upward speed (a tap is a short hop, a held jump goes
## high), and gravity is twice as strong while falling, so the fall is quicker than the rise.

const SPEED := 200.0
const JUMP_VELOCITY := -450.0
const FALL_GRAVITY_MULTIPLIER := 2.0
const JUMP_CUT := 0.5


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		var gravity := get_gravity()
		if velocity.y > 0.0:
			gravity *= FALL_GRAVITY_MULTIPLIER
		velocity += gravity * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = JUMP_VELOCITY
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= JUMP_CUT
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
