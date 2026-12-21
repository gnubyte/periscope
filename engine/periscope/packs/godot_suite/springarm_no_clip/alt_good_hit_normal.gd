extends Node3D
## Written differently: a ray from the rig each physics frame that leaves out the Player, and on a hit the camera
## goes to the hit point pushed 0.2 m out from the surface along its normal (instead of pulled in along the arm), in
## world space. It snaps straight back to 4 m when the way is clear.

const LENGTH := 4.0
const PUSH := 0.2

@onready var cam: Camera3D = $Camera3D
@onready var player := owner as CollisionObject3D


func _physics_process(_delta: float) -> void:
	var from := global_position
	var to := from + global_transform.basis.z.normalized() * LENGTH
	var query := PhysicsRayQueryParameters3D.create(from, to)
	query.exclude = [player.get_rid()]
	var hit := get_world_3d().direct_space_state.intersect_ray(query)
	if hit.is_empty():
		cam.global_position = to
	else:
		cam.global_position = hit.position + hit.normal * PUSH
