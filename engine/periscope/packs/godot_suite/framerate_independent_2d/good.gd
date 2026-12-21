extends CharacterBody2D
## Top-down movement that is the same at any physics rate: acceleration and friction are rates per second,
## multiplied by delta every physics frame.

const MAX_SPEED := 300.0
const ACCELERATION := 1200.0
const FRICTION := 1500.0


func _physics_process(delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input != Vector2.ZERO:
		velocity = velocity.move_toward(input * MAX_SPEED, ACCELERATION * delta)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, FRICTION * delta)
	move_and_slide()
