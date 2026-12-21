extends CharacterBody2D
## Top-down movement. In 2D, +Y is down the screen, so "up" is negative Y; Input.get_vector already handles that
## when the negative-Y action (move_up) comes third, and it keeps diagonals at the same speed.

const SPEED := 200.0


func _physics_process(_delta: float) -> void:
	var direction := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = direction * SPEED
	move_and_slide()
