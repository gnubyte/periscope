extends CharacterBody2D
## The usual mistake: treating +Y as up, as in maths or in 3D. W moves the player DOWN the screen.

const SPEED := 200.0


func _physics_process(_delta: float) -> void:
	var direction := Vector2(Input.get_axis("move_left", "move_right"), Input.get_axis("move_down", "move_up"))
	velocity = direction.normalized() * SPEED
	move_and_slide()
