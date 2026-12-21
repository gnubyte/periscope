extends CharacterBody3D
## A second common mistake: no real state machine. Every frame an if/elif chain picks the state from the distance
## alone, so there is no hysteresis anywhere: it flickers at 1.5 m, and between 8 and 12 m it gives up at once
## instead of chasing.

enum State { IDLE, CHASE, ATTACK, RETURN }

signal state_changed(old_state: State, new_state: State)

const SPEED := 4.0

@export var target: Node3D

var state: State = State.IDLE
var home := Vector3.ZERO


func _ready() -> void:
	home = global_position


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var to_target := target.global_position - global_position
	to_target.y = 0.0
	var to_home := home - global_position
	to_home.y = 0.0
	var d := to_target.length()

	var new_state := state
	if d < 1.5:
		new_state = State.ATTACK
	elif d < 8.0:
		new_state = State.CHASE
	elif to_home.length() <= 0.5:
		new_state = State.IDLE
	else:
		new_state = State.RETURN
	if new_state != state:
		var old := state
		state = new_state
		state_changed.emit(old, new_state)

	var move := Vector3.ZERO
	if state == State.CHASE:
		move = to_target.normalized() * SPEED
	elif state == State.RETURN:
		move = to_home.normalized() * SPEED
	velocity.x = move.x
	velocity.z = move.z
	move_and_slide()
