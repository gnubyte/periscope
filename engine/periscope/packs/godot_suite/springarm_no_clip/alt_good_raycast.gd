extends Node3D
## Without a SpringArm3D: every physics frame cast a ray from the rig to the camera's rest point (4 m along the
## rig's +Z), leaving out the Player's own body. Pull the camera in to just before the hit at once, and ease it back
## out when the way is clear again.

const LENGTH := 4.0
const MARGIN := 0.2
const RETURN_SPEED := 8.0

@onready var camera: Camera3D = $Camera3D
@onready var player: CharacterBody3D = get_parent() as CharacterBody3D

var _length := LENGTH


func _physics_process(delta: float) -> void:
	var back := global_transform.basis.z.normalized()
	var query := PhysicsRayQueryParameters3D.create(global_position, global_position + back * LENGTH)
	query.exclude = [player.get_rid()]
	var hit := get_world_3d().direct_space_state.intersect_ray(query)
	var wanted := LENGTH
	if hit:
		var hit_point: Vector3 = hit.position
		wanted = maxf(global_position.distance_to(hit_point) - MARGIN, 0.0)
	if wanted < _length:
		_length = wanted
	else:
		_length = lerpf(_length, wanted, 1.0 - exp(-RETURN_SPEED * delta))
	camera.position = Vector3(0.0, 0.0, _length)
