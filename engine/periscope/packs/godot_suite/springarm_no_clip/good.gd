extends Node3D
## Third-person camera rig: a SpringArm3D along the rig's +Z keeps the camera 4 m behind and pulls it in when level
## geometry gets in the way. The arm must ignore the Player's own body (capsule and backpack): it is on the same
## collision layer as the walls, so without the exclusion the arm stops at the backpack and the camera snaps into
## the player's head.

const ARM_LENGTH := 4.0

@onready var camera: Camera3D = $Camera3D


func _ready() -> void:
	var arm := SpringArm3D.new()
	arm.name = "SpringArm3D"
	arm.spring_length = ARM_LENGTH
	arm.collision_mask = 1
	add_child(arm)
	arm.add_excluded_object((get_parent() as CollisionObject3D).get_rid())
	camera.reparent(arm, false)
	camera.transform = Transform3D.IDENTITY
