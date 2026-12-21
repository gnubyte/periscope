extends Node
## The same with a one-shot Timer child: the ability is ready while the timer is stopped. A Timer counts game time,
## follows Engine.time_scale and pauses with the tree.

signal fired

@export var cooldown: float = 0.5

var _timer: Timer


func _ready() -> void:
	_timer = Timer.new()
	_timer.one_shot = true
	_timer.wait_time = cooldown
	add_child(_timer)


func try_fire() -> bool:
	if not _timer.is_stopped():
		return false
	_timer.start()
	fired.emit()
	return true
