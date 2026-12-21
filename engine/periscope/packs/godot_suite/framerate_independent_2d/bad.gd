extends CharacterBody2D
## The usual mistake: the speed changes by a fixed amount every physics frame, with no delta. Tuned at 60 frames per
## second it feels right; at 30 the player is sluggish and slides twice as long, at 144 it is twitchy.

const MAX_SPEED := 300.0
const ACCELERATION := 20.0      # px/s gained per frame: 1200 px/s² at 60 fps only
const FRICTION := 25.0          # px/s lost per frame: 1500 px/s² at 60 fps only


func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	if input != Vector2.ZERO:
		velocity += input * ACCELERATION
		velocity = velocity.limit_length(MAX_SPEED)
	else:
		velocity = velocity.move_toward(Vector2.ZERO, FRICTION)
	move_and_slide()
