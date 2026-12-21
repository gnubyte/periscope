extends CharacterBody2D
## Jump buffering by time stamps: the script keeps its own game clock (the sum of delta) and remembers when jump was
## last pressed; on the floor it jumps if that press is at most 0.1 s old, then forgets it.

@export var speed: float = 200.0
@export var jump_velocity: float = -400.0
@export var buffer_time: float = 0.1

var gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")
var clock: float = 0.0
var last_press: float = -1000.0


func _physics_process(delta: float) -> void:
	clock += delta
	if Input.is_action_just_pressed("jump"):
		last_press = clock
	if not is_on_floor():
		velocity.y += gravity * delta
	elif clock - last_press <= buffer_time:
		velocity.y = jump_velocity
		last_press = -1000.0
	var direction: float = Input.get_action_strength("move_right") - Input.get_action_strength("move_left")
	velocity.x = direction * speed
	move_and_slide()
