extends Node2D
## The same spec with the bit values written out: layer N is 1 << (N - 1), so layer 1 = 1, layer 2 = 2,
## layer 3 = 4 and layer 4 = 8. Every collision object in the level is found by type instead of by its group node.

const WORLD_BIT := 1 << 0     # layer 1
const PLAYER_BIT := 1 << 1    # layer 2
const ENEMY_BIT := 1 << 2     # layer 3
const PICKUP_BIT := 1 << 3    # layer 4


func _ready() -> void:
	for node in find_children("*", "CollisionObject2D"):
		var o := node as CollisionObject2D
		if o is Area2D:
			o.collision_layer = PICKUP_BIT
			o.collision_mask = PLAYER_BIT
		elif o is StaticBody2D:
			o.collision_layer = WORLD_BIT
		elif o.get_parent().name == &"Enemies":
			o.collision_layer = ENEMY_BIT
			o.collision_mask = WORLD_BIT | PLAYER_BIT
		elif o.name == &"Player":
			o.collision_layer = PLAYER_BIT
			o.collision_mask = WORLD_BIT | ENEMY_BIT
