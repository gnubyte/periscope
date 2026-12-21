extends Node
## A third correct way: one SceneTreeTimer per shot, created with process_always = false so it stops while the game
## is paused, and counted in physics frames. try_fire() itself never awaits; the timer's timeout signal re-arms it.

signal fired

@export var cooldown: float = 0.5

var _ready_to_fire := true


func try_fire() -> bool:
	if not _ready_to_fire:
		return false
	_ready_to_fire = false
	fired.emit()
	get_tree().create_timer(cooldown, false, true).timeout.connect(_on_cooldown_done)
	return true


func _on_cooldown_done() -> void:
	_ready_to_fire = true
