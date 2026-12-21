extends CharacterBody2D
## A buffer that never runs out: a press any time in the air is kept until the player lands, so a press long
## before landing still jumps.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0

var jump_queued := false


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		jump_queued = true
	if is_on_floor() and jump_queued:
		velocity.y = JUMP_VELOCITY
		jump_queued = false
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
