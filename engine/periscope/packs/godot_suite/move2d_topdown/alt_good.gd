extends CharacterBody2D
## Top-down movement built from the four actions one at a time. Screen up is -Y in 2D, so move_up subtracts from y;
## the direction is normalised, so a diagonal is no faster than a straight line.

@export var speed: float = 200.0


func _physics_process(_delta: float) -> void:
	var dir := Vector2.ZERO
	if Input.is_action_pressed("move_right"):
		dir.x += 1.0
	if Input.is_action_pressed("move_left"):
		dir.x -= 1.0
	if Input.is_action_pressed("move_down"):
		dir.y += 1.0
	if Input.is_action_pressed("move_up"):
		dir.y -= 1.0
	velocity = dir.normalized() * speed
	move_and_slide()
