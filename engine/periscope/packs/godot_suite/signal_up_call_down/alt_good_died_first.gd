extends Node
## Written another way: early returns instead of a shared setter, and died emitted before the last health_changed
## (the prompt allows either order). Damage at 0 or of 0 returns before anything changes.

signal health_changed(new_health: int, max_health: int)
signal died

@export var max_health: int = 100

var health: int


func _ready() -> void:
	health = max_health


func take_damage(amount: int) -> void:
	if health <= 0 or amount <= 0:
		return
	health = maxi(health - amount, 0)
	if health == 0:
		died.emit()
	health_changed.emit(health, max_health)


func heal(amount: int) -> void:
	var new_health: int = mini(health + amount, max_health)
	if new_health == health:
		return
	health = new_health
	health_changed.emit(health, max_health)
