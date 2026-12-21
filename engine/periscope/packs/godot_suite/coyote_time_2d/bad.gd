extends CharacterBody2D
## The usual mistake: jump only while is_on_floor(). Running off a ledge and pressing jump a moment too late does
## nothing, which feels like the game ate the button press.

const SPEED := 200.0
const JUMP_VELOCITY := -400.0


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = JUMP_VELOCITY
	velocity.x = Input.get_axis("move_left", "move_right") * SPEED
	move_and_slide()
