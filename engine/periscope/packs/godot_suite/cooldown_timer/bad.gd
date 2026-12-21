extends Node
## The usual mistake: the cooldown counted in frames, assuming 60 frames per second. Right at 60 Hz, but at 30 Hz it
## lasts 1 s, at 144 Hz 0.21 s, and in slow motion it ignores Engine.time_scale.

signal fired

@export var cooldown: float = 0.5

var _frames_left := 0


func _physics_process(_delta: float) -> void:
	if _frames_left > 0:
		_frames_left -= 1


func try_fire() -> bool:
	if _frames_left > 0:
		return false
	_frames_left = int(cooldown * 60.0)   # 60 frames per second
	fired.emit()
	return true
