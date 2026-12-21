extends CharacterBody3D
## A Godot 3 habit carried over: gravity added every frame, even on the floor, with stop-on-slope off (Godot 3's
## move_and_slide() had stop_on_slope = false unless you passed true). Standing on a slope, the gravity it adds is
## slid along the slope, so the player creeps downhill.

const SPEED := 5.0


func _ready() -> void:
	floor_stop_on_slope = false


func _physics_process(delta: float) -> void:
	velocity += get_gravity() * delta
	var input := Input.get_vector("move_left", "move_right", "move_forward", "move_back")
	velocity.x = input.x * SPEED
	velocity.z = input.y * SPEED
	move_and_slide()
