extends CharacterBody3D
## Third-person walking with the Model pointed by look_at(). look_at() turns a node's -Z (Godot's front) toward the
## target, so aiming the Model at a point just ahead along the movement makes the character face where it walks,
## at once; when the player stops, nothing turns it, so it keeps facing the last way it went.

const WALK_SPEED := 5.0

@onready var camera: Camera3D = $Pivot/Camera3D
@onready var model: Node3D = $Model


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var stick := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	var heading := camera.global_basis * Vector3(stick.x, 0.0, stick.y)
	heading.y = 0.0
	heading = heading.normalized() * minf(stick.length(), 1.0)
	velocity.x = heading.x * WALK_SPEED
	velocity.z = heading.z * WALK_SPEED
	move_and_slide()
	if heading.length_squared() > 0.0001:
		model.look_at(model.global_position + heading, Vector3.UP)
