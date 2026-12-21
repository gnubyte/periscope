extends CharacterBody2D
## Drop-through with a collision exception instead of the mask: find the one-way platform under the player from the
## floor contact, ignore just that body, and stop ignoring it once the player has left it and landed again.

@export var run_speed: float = 200.0
@export var jump_speed: float = 400.0

var ignored_platform: PhysicsBody2D = null
var airborne_since_drop := false


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity.y += get_gravity().y * delta
	if Input.is_action_just_pressed("jump") and is_on_floor():
		var under := _one_way_platform_below()
		if Input.is_action_pressed("move_down") and under != null:
			_start_drop(under)
		else:
			velocity.y = -jump_speed
	velocity.x = Input.get_axis("move_left", "move_right") * run_speed
	move_and_slide()
	_finish_drop_when_landed()


func _one_way_platform_below() -> PhysicsBody2D:
	for i in get_slide_collision_count():
		var contact := get_slide_collision(i)
		if contact.get_normal().dot(up_direction) < 0.7:
			continue
		var body := contact.get_collider() as PhysicsBody2D
		if body != null and body.get_collision_layer_value(2):
			return body
	return null


func _start_drop(platform: PhysicsBody2D) -> void:
	ignored_platform = platform
	airborne_since_drop = false
	add_collision_exception_with(platform)


func _finish_drop_when_landed() -> void:
	if ignored_platform == null:
		return
	if not is_on_floor():
		airborne_since_drop = true
	elif airborne_since_drop:
		remove_collision_exception_with(ignored_platform)
		ignored_platform = null
