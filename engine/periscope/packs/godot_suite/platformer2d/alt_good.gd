extends CharacterBody2D
## A side-view platformer that reads the jump from input events: _unhandled_input() notes the press and the next
## physics frame jumps only if the player stands on the floor. 2D +Y is down, so gravity adds to velocity.y and a
## jump makes it negative.

const RUN_SPEED := 200.0
const JUMP_SPEED := 400.0

var gravity: float = ProjectSettings.get_setting("physics/2d/default_gravity")
var jump_requested := false


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("jump"):
		jump_requested = true


func _physics_process(delta: float) -> void:
	velocity.y += gravity * delta
	if jump_requested and is_on_floor():
		velocity.y = -JUMP_SPEED
	jump_requested = false
	velocity.x = Input.get_axis("move_left", "move_right") * RUN_SPEED
	move_and_slide()
