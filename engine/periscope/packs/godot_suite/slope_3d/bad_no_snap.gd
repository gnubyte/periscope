extends CharacterBody3D
## Floor snapping turned off (like Godot 3's plain move_and_slide() without move_and_slide_with_snap()): walking
## down a slope, each step carries the body forward off the surface, so it falls, lands, and hops all the way down.

const SPEED := 5.0


func _ready() -> void:
	floor_max_angle = deg_to_rad(45.0)
	floor_snap_length = 0.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	velocity.x = input.x * SPEED
	velocity.z = input.y * SPEED
	move_and_slide()
