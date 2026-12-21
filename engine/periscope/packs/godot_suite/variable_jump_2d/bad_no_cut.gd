extends CharacterBody2D
## Falls faster than it rises, but releasing jump changes nothing: a tap jumps as high as a held jump.

const SPEED := 200.0
const JUMP_VELOCITY := -450.0
const FALL_GRAVITY_MULTIPLIER := 2.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		var gravity := get_gravity()
		if velocity.y > 0.0:
			gravity *= FALL_GRAVITY_MULTIPLIER
		velocity += gravity * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
