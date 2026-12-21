extends CharacterBody2D
## Drop-through by switching the whole collision_mask off for a moment. It does drop, and comes back, but while the
## mask is 0 the player collides with nothing at all: next to a wall it would pass through the wall, and from a higher
## platform it would fall through the floor. Only the platforms' layer 2 should go off.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0
const DROP_TIME := 0.25

var saved_mask := 0
var drop_time_left := 0.0


func _physics_process(delta: float) -> void:
	if drop_time_left > 0.0:
		drop_time_left -= delta
		if drop_time_left <= 0.0:
			collision_mask = saved_mask
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		if Input.is_action_pressed("move_down"):
			saved_mask = collision_mask
			collision_mask = 0          # off with everything, floor and walls included
			drop_time_left = DROP_TIME
		else:
			velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
