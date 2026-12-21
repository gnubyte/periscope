extends CharacterBody2D
## The usual mistake: current health is kept in the stats resource, which every goblin shares, so hitting one goblin
## hurts them all, and each new goblin's _ready() heals everyone.

@export var stats: EnemyStats


func _ready() -> void:
	stats.health = stats.max_health


func take_damage(amount: int) -> void:
	stats.health = maxi(stats.health - amount, 0)


func get_health() -> int:
	return stats.health
