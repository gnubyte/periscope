extends CharacterBody2D
## Rates per second used as amounts per frame: 1200 px/s added in one frame reaches the 300 px/s top speed at once,
## and friction stops the player dead. No acceleration or slide at any frame rate.

const MAX_SPEED := 300.0
const ACCELERATION := 1200.0
const FRICTION := 1500.0


func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input != Vector2.ZERO:
		velocity = velocity.move_toward(input * MAX_SPEED, ACCELERATION)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, FRICTION)
	move_and_slide()
