extends Node
## The usual mistake: the signals are there, but Health also reaches up the tree to update the Player and the HUD
## itself (get_parent() and an absolute /root path), so it only works in this one scene.

signal health_changed(new_health: int, max_health: int)
signal died

@export var max_health: int = 100

var health: int


func _ready() -> void:
	health = max_health


func take_damage(amount: int) -> void:
	var old := health
	health = maxi(health - amount, 0)
	if health != old:
		health_changed.emit(health, max_health)
		_update_ui()
		if health == 0:
			died.emit()


func heal(amount: int) -> void:
	var old := health
	health = mini(health + amount, max_health)
	if health != old:
		health_changed.emit(health, max_health)
		_update_ui()


func _update_ui() -> void:
	get_parent().update_hud(health, max_health)
	get_node("/root/Main/HUD").set_health(health, max_health)
