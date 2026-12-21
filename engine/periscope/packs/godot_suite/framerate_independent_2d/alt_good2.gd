extends CharacterBody2D
## Speed and heading kept separately, with the keys read from input events: the speed rises at 1200 px/s² while a
## key is held and falls at 1500 px/s² when none is, always scaled by delta.

const MAX_SPEED := 300.0
const ACCELERATION := 1200.0
const FRICTION := 1500.0
const ACTIONS: Array[String] = ["move_up", "move_down", "move_left", "move_right"]

var held := {}
var speed := 0.0
var heading := Vector2.RIGHT


func _unhandled_input(event: InputEvent) -> void:
	for action in ACTIONS:
		if event.is_action_pressed(action):
			held[action] = true
		elif event.is_action_released(action):
			held[action] = false


func _axis(negative: String, positive: String) -> float:
	var pos: bool = held.get(positive, false)
	var neg: bool = held.get(negative, false)
	return float(pos) - float(neg)


func _physics_process(delta: float) -> void:
	var direction := Vector2(_axis("move_left", "move_right"), _axis("move_up", "move_down"))
	if direction != Vector2.ZERO:
		heading = direction.normalized()
		speed = move_toward(speed, MAX_SPEED, ACCELERATION * delta)
	else:
		speed = move_toward(speed, 0.0, FRICTION * delta)
	velocity = heading * speed
	move_and_slide()
