extends CharacterBody2D
## Jump buffering with a one-shot Timer, fed from input events: a pressed jump event starts the timer, and the
## player jumps when it is on the floor while the timer is still running.

const RUN_SPEED := 200.0
const JUMP_SPEED := 400.0

var buffer_timer: Timer


func _ready() -> void:
	buffer_timer = Timer.new()
	buffer_timer.one_shot = true
	buffer_timer.wait_time = 0.1
	buffer_timer.process_callback = Timer.TIMER_PROCESS_PHYSICS
	add_child(buffer_timer)


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("jump") and not event.is_echo():
		buffer_timer.start()


func _physics_process(delta: float) -> void:
	if is_on_floor():
		if not buffer_timer.is_stopped():
			buffer_timer.stop()
			velocity.y = -JUMP_SPEED
	else:
		velocity.y += get_gravity().y * delta
	var dir := Input.get_axis("move_left", "move_right")
	velocity.x = dir * RUN_SPEED
	move_and_slide()
