extends CharacterBody2D
## Drop-through by stepping into the platform: a one-way collision shape ignores a body that is already deeper inside
## it than its one_way_collision_margin (1 px by default), so moving the player 3 px down lets gravity carry it the
## rest of the way. Nothing is switched off, so there is nothing to switch back on. Input arrives as events.

const RUN_SPEED := 200.0
const JUMP_VELOCITY := -400.0
const DROP_NUDGE := 3.0

var jump_requested := false


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("jump"):
		jump_requested = true


func _physics_process(delta: float) -> void:
	var gravity := get_gravity()
	if not is_on_floor():
		velocity += gravity * delta
	if jump_requested and is_on_floor():
		if Input.is_action_pressed("move_down"):
			position.y += DROP_NUDGE
		else:
			velocity.y = JUMP_VELOCITY
	jump_requested = false
	var direction := 0.0
	if Input.is_action_pressed("move_right"):
		direction += 1.0
	if Input.is_action_pressed("move_left"):
		direction -= 1.0
	velocity.x = direction * RUN_SPEED
	move_and_slide()
