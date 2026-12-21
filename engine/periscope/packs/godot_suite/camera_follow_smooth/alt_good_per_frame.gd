extends Camera3D
## Another correct way: "close 10% of the gap per frame at 60 fps", made frame-rate independent by raising the
## per-frame keep factor to the power (delta * 60). That is a decay rate of -60 * ln(0.9) = 6.3 per second. It snaps
## to the player on its first physics frame instead of in _ready().

const OFFSET := Vector3(0, 4, 8)
const KEEP_PER_60FPS_FRAME := 0.9

var player: Node3D
var placed := false


func _ready() -> void:
	player = $"../Player"


func _physics_process(delta: float) -> void:
	var goal := player.global_position + OFFSET
	if not placed:
		position = goal
		placed = true
		return
	var t := 1.0 - pow(KEEP_PER_60FPS_FRAME, delta * 60.0)
	position = position.lerp(goal, t)
