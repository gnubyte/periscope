extends Node2D
## set_collision_layer_value() and set_collision_mask_value() used as if every object started empty. They only turn
## one bit ON, and every new collision object starts on layer 1 with mask 1, so layer 1 stays on everywhere: enemies
## are still on the world layer (so they block each other through their masks) and pickups still detect layer 1
## (walls and enemies).

func _ready() -> void:
	for wall in $Walls.get_children():
		wall.set_collision_layer_value(1, true)
	$Player.set_collision_layer_value(2, true)
	$Player.set_collision_mask_value(1, true)
	$Player.set_collision_mask_value(3, true)
	for enemy in $Enemies.get_children():
		enemy.set_collision_layer_value(3, true)
		enemy.set_collision_mask_value(1, true)
		enemy.set_collision_mask_value(2, true)
	for pickup in $Pickups.get_children():
		pickup.set_collision_layer_value(4, true)
		pickup.set_collision_mask_value(2, true)
