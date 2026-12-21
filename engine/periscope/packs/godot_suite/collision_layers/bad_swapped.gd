extends Node2D
## Layer and mask mixed up: the bits for "what it collides with" went into collision_layer and "what it is" into
## collision_mask. The bit values themselves are right. Enemies then walk through walls and the player, and the
## pickups never see the player (their mask holds layer 4, not the player's layer 2).

func _ready() -> void:
	for wall in $Walls.get_children():
		wall.set_collision_layer_value(1, true)
	$Player.collision_layer = 2            # layer 2
	$Player.collision_mask = 1 | 4         # layers 1 and 3
	for enemy in $Enemies.get_children():
		enemy.collision_layer = 1 | 2      # meant as: collides with world and player
		enemy.collision_mask = 4           # meant as: is on layer 3
	for pickup in $Pickups.get_children():
		pickup.collision_layer = 2         # meant as: detects the player
		pickup.collision_mask = 8          # meant as: is on layer 4
