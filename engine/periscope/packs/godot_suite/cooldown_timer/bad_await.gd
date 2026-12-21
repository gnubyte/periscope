extends Node
## A second common mistake: awaiting a timer inside _process. Every frame while cooling down starts another
## coroutine, so once the first one finishes, a coroutine ends on almost every frame and re-arms the ability: after
## the first 0.5 s it fires nearly every frame.

signal fired

@export var cooldown: float = 0.5

var can_fire := true


func _process(_delta: float) -> void:
	if not can_fire:
		await get_tree().create_timer(cooldown).timeout
		can_fire = true


func try_fire() -> bool:
	if not can_fire:
		return false
	can_fire = false
	fired.emit()
	return true
