extends KinematicBody2D
## A Godot 3 character controller, kept in the fixture so Godot 3 code is never imported as Godot 4 code.

export var speed = 200
onready var sprite = $Sprite
var velocity = Vector2()


func _physics_process(_delta):
	velocity.x = Input.get_action_strength("move_right") - Input.get_action_strength("move_left")
	velocity = move_and_slide(velocity * speed, Vector2.UP)
