extends CharacterBody2D
## Coyote time with a one-shot Timer node: it starts when the player runs off a ledge (leaves the floor without
## jumping) and the jump is allowed while it runs. Jumping stops it.

const SPEED := 200.0
const JUMP_SPEED := 400.0

var coyote_timer := Timer.new()


func _ready() -> void:
	coyote_timer.one_shot = true
	coyote_timer.wait_time = 0.1
	coyote_timer.process_callback = Timer.TIMER_PROCESS_PHYSICS
	add_child(coyote_timer)


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta
	var can_jump := is_on_floor() or not coyote_timer.is_stopped()
	if Input.is_action_just_pressed("jump") and can_jump:
		velocity.y = -JUMP_SPEED
		coyote_timer.stop()
	var direction := Input.get_axis("move_left", "move_right")
	velocity.x = direction * SPEED
	var was_on_floor := is_on_floor()
	move_and_slide()
	if was_on_floor and not is_on_floor() and velocity.y >= 0.0:
		coyote_timer.start()
