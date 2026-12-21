extends Node
## Measures game time correctly, but copies `cooldown` in a var initialiser. Initialisers run before the Inspector
## value is applied, so the copy always holds the default 0.5 and a cooldown set in the Inspector is ignored.

signal fired

@export var cooldown: float = 0.5

var _wait := cooldown       # too early: this is still the default when the node is created
var _left := 0.0


func _process(delta: float) -> void:
	_left -= delta


func try_fire() -> bool:
	if _left > 0.0:
		return false
	_left = _wait
	fired.emit()
	return true
