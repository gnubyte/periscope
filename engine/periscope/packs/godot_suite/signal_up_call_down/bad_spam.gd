extends Node
## A second common mistake: no clamping at 0 and a signal on every call, changed or not, so died fires again on
## every hit after death and health goes negative.

signal health_changed(new_health: int, max_health: int)
signal died

@export var max_health: int = 100

var health: int


func _ready() -> void:
	health = max_health


func take_damage(amount: int) -> void:
	health -= amount
	health_changed.emit(health, max_health)
	if health <= 0:
		died.emit()


func heal(amount: int) -> void:
	health = mini(health + amount, max_health)
	health_changed.emit(health, max_health)
