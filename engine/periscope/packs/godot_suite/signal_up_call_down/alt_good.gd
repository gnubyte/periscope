extends Node
## The same component written with a property setter: every write to health is clamped, and the signals fire only
## when the value really changes.

signal health_changed(new_health: int, max_health: int)
signal died

@export var max_health: int = 100

var health: int = 0:
	set(value):
		var clamped: int = mini(maxi(value, 0), max_health)
		if clamped == health:
			return
		var was_alive := health > 0
		health = clamped
		health_changed.emit(health, max_health)
		if was_alive and health == 0:
			died.emit()


func _ready() -> void:
	health = max_health


func take_damage(amount: int) -> void:
	if amount > 0:
		health -= amount


func heal(amount: int) -> void:
	if amount > 0:
		health += amount
