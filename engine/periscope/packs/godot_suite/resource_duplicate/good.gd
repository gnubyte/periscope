extends CharacterBody2D
## Every goblin is given the same goblin_stats.tres, and a Resource set in the Inspector is shared, not copied. So
## each enemy makes its own copy in _ready() before it changes anything; the shared file stays as designed.

@export var stats: EnemyStats


func _ready() -> void:
	stats = stats.duplicate()
	stats.health = stats.max_health


func take_damage(amount: int) -> void:
	stats.health = maxi(stats.health - amount, 0)


func get_health() -> int:
	return stats.health
