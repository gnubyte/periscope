extends CharacterBody3D
## The same state machine written differently: `state` is a property whose setter emits state_changed, ranges are
## exported, distances are compared squared on the ground plane (Vector2 x/z), and each state's branch both decides
## the transition and picks the walking direction.

signal state_changed(old_state: State, new_state: State)

enum State { IDLE, CHASE, ATTACK, RETURN }

@export var target: Node3D
@export var move_speed := 4.0
@export var detect_range := 8.0
@export var give_up_range := 12.0
@export var attack_enter := 1.5
@export var attack_exit := 2.0
@export var home_radius := 0.5

var state := State.IDLE:
	set(value):
		if value == state:
			return
		var old := state
		state = value
		state_changed.emit(old, value)

var _home := Vector2.ZERO


func _ready() -> void:
	_home = _ground(global_position)


func _physics_process(delta: float) -> void:
	velocity.y = 0.0 if is_on_floor() else velocity.y - 9.8 * delta
	var me := _ground(global_position)
	var them := _ground(target.global_position)
	var d2 := me.distance_squared_to(them)
	var dir := Vector2.ZERO
	match state:
		State.IDLE:
			if d2 < detect_range * detect_range:
				state = State.CHASE
		State.CHASE:
			if d2 < attack_enter * attack_enter:
				state = State.ATTACK
			elif d2 > give_up_range * give_up_range:
				state = State.RETURN
			else:
				dir = me.direction_to(them)
		State.ATTACK:
			if d2 > attack_exit * attack_exit:
				state = State.CHASE
		State.RETURN:
			if me.distance_to(_home) <= home_radius:
				state = State.IDLE
			else:
				dir = me.direction_to(_home)
	velocity.x = dir.x * move_speed
	velocity.z = dir.y * move_speed
	move_and_slide()


func _ground(p: Vector3) -> Vector2:
	return Vector2(p.x, p.z)
