extends CharacterBody2D
## A platformer player that jumps up through one-way platforms and drops down through them with down + jump.
## The platforms are on collision layer 2, so dropping turns layer 2 off in the player's collision_mask for a
## quarter of a second and then back on, so the platform is solid again next time. (Turning it back on while the
## player is still inside the platform is fine: a one-way shape ignores bodies already deeper in it than its margin.)

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const PLATFORM_LAYER := 2
const DROP_TIME := 0.25

var drop_time_left := 0.0


func _physics_process(delta: float) -> void:
	if drop_time_left > 0.0:
		drop_time_left -= delta
		if drop_time_left <= 0.0:
			set_collision_mask_value(PLATFORM_LAYER, true)
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		if Input.is_action_pressed("move_down"):
			set_collision_mask_value(PLATFORM_LAYER, false)
			drop_time_left = DROP_TIME
		else:
			velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
