extends Node2D
## The usual mistake: layer NUMBERS written as if they were bit values. collision_layer = 3 puts the enemies on
## layers 1 and 2 (bits 1 + 2), not on layer 3, so enemies block each other and pickups detect them as "players";
## collision_layer = 4 puts the pickups on layer 3; the player's mask 1 | 3 = 3 means layers 1 and 2.

func _ready() -> void:
	for wall in $Walls.get_children():
		wall.collision_layer = 1
	$Player.collision_layer = 2
	$Player.collision_mask = 1 | 3        # meant: layers 1 and 3
	for enemy in $Enemies.get_children():
		enemy.collision_layer = 3          # meant: layer 3
		enemy.collision_mask = 1 | 2       # layers 1 and 2
	for pickup in $Pickups.get_children():
		pickup.collision_layer = 4         # meant: layer 4
		pickup.collision_mask = 2          # layer 2
