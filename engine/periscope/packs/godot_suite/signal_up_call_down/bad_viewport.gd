extends Node
## A quieter version of the same mistake: no get_parent() and no calls to update_hud() or set_health(), but Health
## still reaches across the tree through the viewport (the root) to hide the HUD at low health, so it only works in a
## scene that has Main/HUD.

signal health_changed(new_health: int, max_health: int)
signal died

@export var max_health: int = 100

var health: int


func _ready() -> void:
	health = max_health


func take_damage(amount: int) -> void:
	var old := health
	health = maxi(health - amount, 0)
	if health == old:
		return
	health_changed.emit(health, max_health)
	_show_low_health_warning()
	if health == 0:
		died.emit()


func heal(amount: int) -> void:
	var old := health
	health = mini(health + amount, max_health)
	if health == old:
		return
	health_changed.emit(health, max_health)
	_show_low_health_warning()


func _show_low_health_warning() -> void:
	var hud := get_viewport().get_node("Main/HUD") as CanvasLayer
	if hud:
		hud.visible = health > 20
