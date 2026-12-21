extends CharacterBody2D
## Layer where mask was meant: to stop colliding with layer 2 it turns off its own collision_layer bit 2. What a
## moving body collides with is its collision_mask, so nothing changes and the player stays on the platform.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0

var drop_time_left := 0.0


func _physics_process(delta: float) -> void:
	if drop_time_left > 0.0:
		drop_time_left -= delta
		if drop_time_left <= 0.0:
			set_collision_layer_value(2, true)
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		if Input.is_action_pressed("move_down"):
			set_collision_layer_value(2, false)   # meant: stop colliding with layer 2
			drop_time_left = 0.25
		else:
			velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
