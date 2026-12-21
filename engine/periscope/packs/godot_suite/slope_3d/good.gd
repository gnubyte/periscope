extends CharacterBody3D
## Walking on slopes. The floor settings are spelled out even where they match Godot 4's defaults, because each one
## is a slope behaviour: floor_max_angle (in RADIANS) decides what counts as floor, floor_stop_on_slope keeps a
## standing body from sliding, and floor_snap_length keeps it on the ground walking downhill.

const SPEED := 5.0


func _ready() -> void:
	floor_max_angle = deg_to_rad(45.0)   # radians: up to 45° is floor, steeper is wall
	floor_stop_on_slope = true           # don't slide down a slope while standing still
	floor_snap_length = 0.3              # follow the slope down instead of launching off it


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	var direction := Vector3(input.x, 0.0, input.y)
	velocity.x = direction.x * SPEED
	velocity.z = direction.z * SPEED
	move_and_slide()
