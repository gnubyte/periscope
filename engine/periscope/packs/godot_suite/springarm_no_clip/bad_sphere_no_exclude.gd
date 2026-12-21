extends Node3D
## A common SpringArm3D setup that still forgets the exclusion: it casts a 0.35 m sphere. The sphere starts inside
## the Backpack, so the cast ignores that shape, but it stops at the Bedroll further back, and the camera still ends
## up inside the player. Only add_excluded_object(player.get_rid()) fixes it.

func _ready() -> void:
	var arm := SpringArm3D.new()
	var ball := SphereShape3D.new()
	ball.radius = 0.35
	arm.shape = ball
	arm.spring_length = 4.0
	add_child(arm)
	$Camera3D.reparent(arm, false)
