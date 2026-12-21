extends CharacterBody2D
## Smoothing with a fixed lerp weight every frame: velocity moves 20% of the way to the target per physics frame, so
## at 144 Hz it speeds up and stops far quicker than at 30 Hz.

const SPEED := 300.0


func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("move_left", "move_right", "move_up", "move_down")
	velocity = velocity.lerp(input * SPEED, 0.2)
	move_and_slide()
