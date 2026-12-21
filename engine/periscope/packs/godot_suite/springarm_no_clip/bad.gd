extends Node3D
## The classic mistake: a SpringArm3D that doesn't leave out the Player. The Player is on the same collision layer
## as the walls, so the arm's cast stops at the Player's own backpack right behind the rig and the camera snaps into
## the player's head.

func _ready() -> void:
	var arm := SpringArm3D.new()
	arm.spring_length = 4.0
	add_child(arm)
	$Camera3D.reparent(arm, false)
