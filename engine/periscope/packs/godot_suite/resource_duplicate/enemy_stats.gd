class_name EnemyStats
extends Resource
## goblin_stats.tres's script: the design numbers every goblin of a kind shares. The test copies this file into its
## project (task.json "support_files"), so the enemy script can declare `@export var stats: EnemyStats`.

@export var max_health: int = 100
@export var health: int = 100
@export var speed: float = 80.0
