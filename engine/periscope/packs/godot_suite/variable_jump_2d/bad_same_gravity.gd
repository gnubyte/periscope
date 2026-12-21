extends CharacterBody2D
## Variable jump height done right, but the same gravity going up and coming down: the fall takes as long as the
## rise, which feels floaty.

const SPEED := 200.0
const JUMP_VELOCITY := -450.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = JUMP_VELOCITY
	if Input.is_action_just_released("jump") and velocity.y < 0.0:
		velocity.y *= 0.5
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
