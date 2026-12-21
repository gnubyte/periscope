extends CharacterBody2D
## Variable jump by gravity instead of a velocity cut: rising with jump held uses normal gravity, rising with jump
## released uses 3x gravity (the hop ends sooner), and falling uses 2x gravity.

const RUN_SPEED := 200.0
const JUMP_SPEED := 450.0
const LOW_JUMP_MULTIPLIER := 3.0
const FALL_MULTIPLIER := 2.0


func _physics_process(delta: float) -> void:
	var g := get_gravity().y
	if velocity.y > 0.0:
		g *= FALL_MULTIPLIER
	elif velocity.y < 0.0 and not Input.is_action_pressed("jump"):
		g *= LOW_JUMP_MULTIPLIER
	if not is_on_floor():
		velocity.y += g * delta
	elif Input.is_action_just_pressed("jump"):
		velocity.y = -JUMP_SPEED
	velocity.x = Input.get_axis("move_left", "move_right") * RUN_SPEED
	move_and_slide()
