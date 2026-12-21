extends Camera3D
## Written differently: decays the gap directly in _process, using a half-life instead of a rate. A half-life of
## ln(2) / 6 s is the same as a decay rate of 6.0 per second, so the camera moves exactly like good.gd.

const OFFSET := Vector3(0.0, 4.0, 8.0)
const HALF_LIFE := 0.1155245          # seconds for the remaining distance to halve (ln 2 / 6)

var _target: Node3D


func _ready() -> void:
	_target = get_parent().get_node("Player") as Node3D
	global_position = _target.global_position + OFFSET


func _process(delta: float) -> void:
	var goal: Vector3 = _target.global_position + OFFSET
	var gap: Vector3 = global_position - goal
	gap *= pow(0.5, delta / HALF_LIFE)
	if gap.length() < 0.0001:
		gap = Vector3.ZERO
	global_position = goal + gap
