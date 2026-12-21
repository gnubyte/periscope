extends CharacterBody2D
## Variable jump from input events: a released jump event while rising caps the upward speed at 150 px/s. Gravity
## comes from the project settings and is 2.5x while falling.

@export var run_speed: float = 200.0
@export var jump_speed: float = 450.0
@export var release_speed: float = 150.0
@export var fall_multiplier: float = 2.5

var gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")
var jump_pressed: bool = false
var jump_released: bool = false


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("jump") and not event.is_echo():
		jump_pressed = true
	elif event.is_action_released("jump"):
		jump_released = true


func _physics_process(delta: float) -> void:
	var falling: bool = velocity.y > 0.0
	if not is_on_floor():
		velocity.y += gravity * (fall_multiplier if falling else 1.0) * delta
	if jump_pressed and is_on_floor():
		velocity.y = -jump_speed
	if jump_released and velocity.y < -release_speed:
		velocity.y = -release_speed
	jump_pressed = false
	jump_released = false
	velocity.x = Input.get_axis("move_left", "move_right") * run_speed
	move_and_slide()
