extends CharacterBody3D
## velocity rebuilt from the input every frame, which throws away the falling speed: gravity never builds up, so
## the player drifts down at about 0.16 m/s instead of falling.

const SPEED := 5.0


func _physics_process(delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	velocity = Vector3(input.x, 0.0, input.y) * SPEED
	if not is_on_floor():
		velocity += get_gravity() * delta
	move_and_slide()
