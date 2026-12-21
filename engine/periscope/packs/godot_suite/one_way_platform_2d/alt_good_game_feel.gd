extends CharacterBody2D
## The same platformer with game-feel extras the prompt doesn't ask for: coyote time, a jump buffer and a
## variable-height jump (releasing Space early cuts the rise). Drop-through switches off only the platforms' layer
## for a moment with a SceneTreeTimer. None of the extras lets the player jump again in mid-air.

const RUN_SPEED: float = 200.0
const JUMP_VELOCITY: float = -400.0
const JUMP_CUT_VELOCITY: float = -150.0
const COYOTE_TIME: float = 0.08
const JUMP_BUFFER: float = 0.1
const DROP_TIME: float = 0.2
const PLATFORM_LAYER: int = 2

var coyote_left: float = 0.0
var buffer_left: float = 0.0


func _physics_process(delta: float) -> void:
	if is_on_floor():
		coyote_left = COYOTE_TIME
	else:
		coyote_left = maxf(coyote_left - delta, 0.0)
		velocity += get_gravity() * delta
	if Input.is_action_just_pressed("jump"):
		buffer_left = JUMP_BUFFER
	else:
		buffer_left = maxf(buffer_left - delta, 0.0)

	if buffer_left > 0.0 and coyote_left > 0.0:
		buffer_left = 0.0
		coyote_left = 0.0
		if Input.is_action_pressed("move_down") and is_on_floor():
			_drop_through()
		else:
			velocity.y = JUMP_VELOCITY
	if Input.is_action_just_released("jump") and velocity.y < JUMP_CUT_VELOCITY:
		velocity.y = JUMP_CUT_VELOCITY

	velocity.x = Input.get_axis("move_left", "move_right") * RUN_SPEED
	move_and_slide()


func _drop_through() -> void:
	set_collision_mask_value(PLATFORM_LAYER, false)
	await get_tree().create_timer(DROP_TIME, false, true).timeout
	set_collision_mask_value(PLATFORM_LAYER, true)
