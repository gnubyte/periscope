extends CharacterBody3D
## The usual mistake: no clamp on the pitch, so pulling the mouse far enough flips the view upside down.

const SENSITIVITY := 0.003

@onready var camera: Camera3D = $Pivot/Camera3D


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		rotate_y(-event.relative.x * SENSITIVITY)
		camera.rotate_x(-event.relative.y * SENSITIVITY)
