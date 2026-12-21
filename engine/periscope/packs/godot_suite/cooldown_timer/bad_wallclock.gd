extends Node
## A third common mistake: wall-clock time. Time.get_ticks_msec() keeps running while the game is paused and ignores
## Engine.time_scale, so the cooldown isn't measured in game time (and in a test that runs faster than real time it
## barely moves at all).

signal fired

@export var cooldown: float = 0.5

var _last_shot_msec := -1000000


func try_fire() -> bool:
	var now := Time.get_ticks_msec()
	if now - _last_shot_msec < int(cooldown * 1000.0):
		return false
	_last_shot_msec = now
	fired.emit()
	return true
