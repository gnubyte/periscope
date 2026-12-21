extends Camera2D
## Another correct way: its own RandomNumberGenerator, the shake computed from the trauma before it decays, and the
## decay written with move_toward.

@export var max_offset := Vector2(32, 24)
@export var decay_per_second := 0.8

var trauma := 0.0
var _rng := RandomNumberGenerator.new()


func add_trauma(amount: float) -> void:
	trauma = clampf(trauma + amount, 0.0, 1.0)


func _process(delta: float) -> void:
	var s := pow(trauma, 2.0)
	offset = Vector2(_rng.randf_range(-1, 1), _rng.randf_range(-1, 1)) * max_offset * s
	trauma = move_toward(trauma, 0.0, decay_per_second * delta)
