extends CharacterBody3D
## The usual mistake: floor_max_angle given in degrees. The property is in radians, so 45 means 45 radians (over
## 2500°): every surface counts as floor and the player walks straight up the 60° ramp.

const SPEED := 5.0


func _ready() -> void:
	floor_max_angle = 45.0   # meant as 45 degrees
	floor_stop_on_slope = true
	floor_snap_length = 0.3


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	var direction := Vector3(input.x, 0.0, input.y)
	velocity.x = direction.x * SPEED
	velocity.z = direction.z * SPEED
	move_and_slide()
