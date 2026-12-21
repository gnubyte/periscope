extends CharacterBody2D
## Jump without checking is_on_floor(): the drop-through is right, but jump can be pressed again in mid-air, so the
## player can climb forever with repeated jumps. Jump only while standing on the floor or a platform.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const DROP_TIME := 0.25

var drop_time_left := 0.0


func _physics_process(delta: float) -> void:
	if drop_time_left > 0.0:
		drop_time_left -= delta
		if drop_time_left <= 0.0:
			set_collision_mask_value(2, true)
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		if Input.is_action_pressed("move_down") and is_on_floor():
			set_collision_mask_value(2, false)
			drop_time_left = DROP_TIME
		else:
			velocity.y = JUMP_VELOCITY      # also in mid-air
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
