extends CharacterBody3D
## Leaning on Godot 4's CharacterBody3D defaults, which already suit slopes: floor_max_angle is 45° (0.785 rad),
## floor_stop_on_slope is true and floor_snap_length is 0.1 m. Gravity is added every frame; on the floor
## move_and_slide() clears the downward speed and stop-on-slope holds the body still.

const SPEED := 5.0


func _physics_process(delta: float) -> void:
	velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	velocity.x = input.x * SPEED
	velocity.z = input.y * SPEED
	move_and_slide()
