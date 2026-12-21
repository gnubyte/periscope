extends CharacterBody3D
## The usual mistake: the same distance (1.5 m) to enter and to leave ATTACK, with no hysteresis. When the player
## stands near 1.5 m, the enemy flips between CHASE and ATTACK every frame or two (attack animations restart, the
## enemy jitters back and forth).

enum State { IDLE, CHASE, ATTACK, RETURN }

signal state_changed(old_state: State, new_state: State)

const SPEED := 4.0
const DETECT_RANGE := 8.0
const LOSE_RANGE := 12.0
const ATTACK_RANGE := 1.5
const HOME_RADIUS := 0.5

@export var target: Node3D

var state: State = State.IDLE
var home := Vector3.ZERO


func _ready() -> void:
	home = global_position


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var to_target := Vector3.INF
	if target:
		to_target = _flat(target.global_position - global_position)
	var d := to_target.length()
	var to_home := _flat(home - global_position)

	match state:
		State.IDLE:
			if d < DETECT_RANGE:
				_change_state(State.CHASE)
		State.CHASE:
			if d < ATTACK_RANGE:
				_change_state(State.ATTACK)
			elif d > LOSE_RANGE:
				_change_state(State.RETURN)
		State.ATTACK:
			if d >= ATTACK_RANGE:
				_change_state(State.CHASE)
		State.RETURN:
			if to_home.length() <= HOME_RADIUS:
				_change_state(State.IDLE)

	var move := Vector3.ZERO
	match state:
		State.CHASE:
			move = to_target.normalized() * SPEED
		State.RETURN:
			move = to_home.normalized() * SPEED
	velocity.x = move.x
	velocity.z = move.z
	move_and_slide()


func _change_state(new_state: State) -> void:
	if new_state == state:
		return
	var old_state := state
	state = new_state
	state_changed.emit(old_state, new_state)


func _flat(v: Vector3) -> Vector3:
	return Vector3(v.x, 0.0, v.z)
