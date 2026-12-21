extends CharacterBody2D
## The other correct way: treat the shared resource as read-only design data and keep the current health in the
## enemy itself.

@export var stats: EnemyStats

var health: int = 0


func _ready() -> void:
	health = stats.max_health


func take_damage(amount: int) -> void:
	health = clampi(health - amount, 0, stats.max_health)


func get_health() -> int:
	return health
