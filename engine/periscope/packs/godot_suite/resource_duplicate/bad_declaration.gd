extends CharacterBody2D
## A second common mistake: reading the exported resource in a variable initialiser. Initialisers run before the
## Inspector's values are assigned, so stats is still null there and health never gets its starting value.

@export var stats: EnemyStats

var health: int = stats.max_health


func take_damage(amount: int) -> void:
	health = maxi(health - amount, 0)


func get_health() -> int:
	return health
