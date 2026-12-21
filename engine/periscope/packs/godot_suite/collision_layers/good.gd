extends Node2D
## Collision layers set in code. The Inspector numbers layers 1 to 32, but collision_layer and collision_mask are
## bit fields (layer N is the bit value 1 << (N - 1)), so this sets them by layer NUMBER with
## set_collision_layer_value() and set_collision_mask_value(), which do the conversion.
## The layer is what an object is; the mask is what it collides with (or, for an Area2D, what it detects).

const WORLD := 1
const PLAYER := 2
const ENEMIES := 3
const PICKUPS := 4


func _ready() -> void:
	for wall in $Walls.get_children():
		set_layers(wall as CollisionObject2D, [WORLD])
	var player := $Player as CollisionObject2D
	set_layers(player, [PLAYER])
	set_mask(player, [WORLD, ENEMIES])
	for enemy in $Enemies.get_children():
		set_layers(enemy as CollisionObject2D, [ENEMIES])
		set_mask(enemy as CollisionObject2D, [WORLD, PLAYER])        # not ENEMIES: enemies pass through each other
	for pickup in $Pickups.get_children():
		set_layers(pickup as CollisionObject2D, [PICKUPS])
		set_mask(pickup as CollisionObject2D, [PLAYER])              # detects the player only


func set_layers(o: CollisionObject2D, layers: Array[int]) -> void:
	o.collision_layer = 0
	for layer in layers:
		o.set_collision_layer_value(layer, true)


func set_mask(o: CollisionObject2D, layers: Array[int]) -> void:
	o.collision_mask = 0
	for layer in layers:
		o.set_collision_mask_value(layer, true)
