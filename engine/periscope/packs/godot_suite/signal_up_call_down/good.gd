extends Node
## A reusable health component. It reports changes with signals and never reaches up the tree: whoever owns it
## (a Player, an enemy, a crate) and whatever shows it (a HUD) connect to its signals ("signal up, call down").

signal health_changed(new_health: int, max_health: int)
signal died

@export var max_health: int = 100

var health: int


func _ready() -> void:
	health = max_health      # here, not in the initialiser, so a max_health set in the Inspector counts


func take_damage(amount: int) -> void:
	_set_health(health - amount)


func heal(amount: int) -> void:
	_set_health(health + amount)


func _set_health(value: int) -> void:
	var old := health
	health = clampi(value, 0, max_health)
	if health == old:
		return
	health_changed.emit(health, max_health)
	if health == 0:
		died.emit()
