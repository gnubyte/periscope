extends Node3D
## The other usual mistake: the camera at a fixed offset with no collision check at all, so walls come between it
## and the player and it goes under the floor when looking up.

@onready var camera: Camera3D = $Camera3D


func _ready() -> void:
	camera.position = Vector3(0, 0, 4.0)
