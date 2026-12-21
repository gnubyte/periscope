extends CharacterBody2D
## The usual mistake: drop-through turns the platforms' layer off in the collision_mask and never turns it back on.
## The first drop works; after that every one-way platform is gone for good, so the player can't land on it again.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		if Input.is_action_pressed("move_down"):
			set_collision_mask_value(2, false)   # fall through the one-way platform
		else:
			velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
