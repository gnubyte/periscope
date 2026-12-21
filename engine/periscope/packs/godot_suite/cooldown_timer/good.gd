extends Node
## An ability with a cooldown measured in game seconds: a countdown reduced by delta in _process. It doesn't depend
## on the frame rate (delta is the frame's game time), follows Engine.time_scale (delta is scaled) and stops while
## the game is paused (a paused node's _process isn't called).

signal fired

@export var cooldown: float = 0.5

var _time_left := 0.0


func _process(delta: float) -> void:
	if _time_left > 0.0:
		_time_left = maxf(_time_left - delta, 0.0)


func try_fire() -> bool:
	if _time_left > 0.0:
		return false
	_time_left = cooldown
	fired.emit()
	return true
