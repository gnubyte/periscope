extends CharacterBody2D
## Frame-rate independent movement written out by hand: each frame the velocity steps toward the target velocity by
## at most rate * delta, where the rate is the acceleration while there is input and the friction when there is none.

@export var max_speed: float = 300.0
@export var acceleration: float = 1200.0
@export var friction: float = 1500.0


func _physics_process(delta: float) -> void:
	var input := Vector2(
		Input.get_action_strength("move_right") - Input.get_action_strength("move_left"),
		Input.get_action_strength("move_down") - Input.get_action_strength("move_up"))
	if input.length() > 1.0:
		input = input.normalized()
	var target := input * max_speed
	var rate := acceleration if input != Vector2.ZERO else friction
	var change := target - velocity
	var max_change := rate * delta
	if change.length() <= max_change:
		velocity = target
	else:
		velocity += change.normalized() * max_change
	move_and_slide()
