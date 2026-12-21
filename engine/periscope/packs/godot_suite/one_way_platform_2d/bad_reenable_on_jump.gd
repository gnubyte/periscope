extends CharacterBody2D
## Turns the platforms' layer back on only when the player next jumps. Jumping up to a platform works, but after a
## drop every one-way platform stays ignored until then, so walking off a ledge onto one falls straight through it.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		if Input.is_action_pressed("move_down"):
			set_collision_mask_value(2, false)   # drop through
		else:
			set_collision_mask_value(2, true)    # platforms come back only here
			velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
