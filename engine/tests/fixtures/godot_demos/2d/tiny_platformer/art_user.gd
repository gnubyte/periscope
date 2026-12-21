extends Sprite2D
# Shows the robot picture. The picture is not in the fixture, as the demos' art is never downloaded.

const ROBOT := preload("res://art/robot.png")


func _ready() -> void:
	texture = ROBOT
