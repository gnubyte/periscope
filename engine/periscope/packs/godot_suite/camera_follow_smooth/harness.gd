extends "res://harness_lib.gd"
## camera_follow_smooth: a follow camera that eases toward its target the same way at every frame rate.
##
## The game is run at 60, 30 and 144 frames per second, one fresh scene each: Main (Node3D) with Player (Node3D)
## and Camera3D (the candidate) as siblings. The rate is set with Engine.time_scale = 60 / rate while Godot keeps
## stepping 60 times per (fixed) second, so every _process and _physics_process call gets delta = 1 / rate and both
## run once per frame: a script may follow in either callback.
##
## The scene puts the camera somewhere else (FAR_START, 12.45 m from Player + OFFSET), as an editor scene would:
## the script must put it at Player + OFFSET when the game starts (in _ready() or on its first frame). From the
## second frame on, for 0.25 s, it must sit there. Then the Player jumps 10 m in one frame and the camera's distance to the new goal (Player + OFFSET) is
## recorded after every frame for 2.5 s. Checks: it was at the offset from the first frame and rested there; at 60 fps the remaining fraction of the distance at 1/3 s, 1/2 s and 1 s matches a decay
## rate between 4.8 and 7.5 per second (the prompt asks for 6.0); at 30 and 144 fps the remaining distance at those
## times is within 5% of the 60 fps one; it never overshoots the goal by more than 5 cm; and from 2 s on it stays
## within 5 cm of the goal.
##
## The harness sets Engine.time_scale itself; if the script changes it (or Engine.physics_ticks_per_second), the frame
## rates aren't what the test thinks, so the test stops at once and says so instead of judging the curves.

const OFFSET := Vector3(0, 4, 8)
const START := Vector3(2, 0, 3)
const FAR_START := Vector3(-5, 9, 20)    # where the scene puts the camera: 12.45 m from START + OFFSET
const STEP := Vector3(6, 0, -8)          # 10 m, diagonal so no single axis gives it away
const RATES := [60, 30, 144]
const SAMPLE_TIMES := [1.0 / 3.0, 0.5, 1.0]
const SAMPLE_NAMES := ["1/3 s", "1/2 s", "1 s"]
const SPEED := 6.0
const K_MIN := 4.8
const K_MAX := 7.5
const MATCH := 0.05                       # relative difference allowed between frame rates
const SETTLE_SECONDS := 0.25
const WATCH_SECONDS := 2.5
const SETTLED_FROM := 2.0
const REST_TOLERANCE := 0.01
const CONVERGE := 0.05
const OVERSHOOT := 0.05

var curves := {}       # rate -> [remaining distance after n frames], [0] = the moment of the jump
var first_error := {}  # rate -> distance from Player + OFFSET once the script has had its first frame
var rest_error := {}   # rate -> largest distance from Player + OFFSET from then until the jump
var overshoot := {}    # rate -> furthest it went past the goal along the jump direction (m)
var settle_worst := {} # rate -> largest distance to the goal from SETTLED_FROM on


func run() -> void:
	for rate in RATES:
		await follow(rate)
		if _finished:
			return
	Engine.time_scale = 1.0
	check_rest()
	check_speed()
	for rate in [30, 144]:
		check_same_curve(rate)
	check_overshoot()
	check_settles()


func follow(rate: int) -> void:
	Engine.time_scale = 60.0 / rate
	var main := Node3D.new()
	main.name = "Main"
	var player := Node3D.new()
	player.name = "Player"
	player.position = START
	main.add_child(player)
	var cam := Camera3D.new()
	cam.name = "Camera3D"
	cam.position = FAR_START
	cam.rotation_degrees.x = -26.0
	main.add_child(cam)
	if not attach(cam):
		return
	root.add_child(main)
	var worst_rest := 0.0
	for i in int(round(SETTLE_SECONDS * rate)):
		if not await step(rate):
			return
		if i == 0:
			continue          # the script may not have had its first physics frame yet (the very first run starts mid-frame)
		var e := cam.global_position.distance_to(player.global_position + OFFSET)
		if i == 1:
			first_error[rate] = e
		worst_rest = maxf(worst_rest, e)
	rest_error[rate] = worst_rest
	player.position = START + STEP
	var goal := player.global_position + OFFSET
	var dir := STEP.normalized()
	var d: Array = [cam.global_position.distance_to(goal)]
	var worst_over := 0.0
	var worst_late := 0.0
	var n := int(round(WATCH_SECONDS * rate))
	for i in n:
		if not await step(rate):
			return
		var p := cam.global_position
		var dist := p.distance_to(goal)
		d.append(dist)
		worst_over = maxf(worst_over, (p - goal).dot(dir))
		if float(i + 1) / rate >= SETTLED_FROM:
			worst_late = maxf(worst_late, dist)
	curves[rate] = d
	overshoot[rate] = worst_over
	settle_worst[rate] = worst_late
	main.queue_free()
	await frames(1)


## Wait one frame; false (and the test finished, saying why) if the script changed the frame rate the test set.
func step(rate: int) -> bool:
	await frames(1)
	if not is_equal_approx(Engine.time_scale, 60.0 / rate) or Engine.physics_ticks_per_second != 60:
		var what := "Engine.time_scale (now %.3f)" % Engine.time_scale if Engine.physics_ticks_per_second == 60 else "Engine.physics_ticks_per_second (now %d)" % Engine.physics_ticks_per_second
		Engine.time_scale = 1.0
		Engine.physics_ticks_per_second = 60
		finish("The script changed %s. The test sets it to run the game at 30, 60 and 144 frames per second, so it couldn't judge the camera; leave Engine.time_scale and Engine.physics_ticks_per_second alone and only change the camera's position" % what)
		return false
	return true


## Remaining fraction of the jump distance at time t for this rate (t * rate is a whole number of frames).
func fraction(rate: int, t: float) -> float:
	var d: Array = curves[rate]
	var start: float = d[0]
	if start <= 0.0001:
		return 0.0
	return d[int(round(t * rate))] / start


func check_rest() -> void:
	var worst := 0.0
	var worst_rate := 60
	for rate in rest_error:
		if rest_error[rate] > worst:
			worst = rest_error[rate]
			worst_rate = rate
	var first_worst := 0.0
	var first_rate := 60
	for rate in first_error:
		if first_error[rate] > first_worst:
			first_worst = first_error[rate]
			first_rate = rate
	var ok := worst <= REST_TOLERANCE
	var detail := ""
	if ok:
		detail = "From its first frame on, before the Player moved, the camera sat at Player + (0, 4, 8) (within %.3f m at every frame rate)." % worst
	elif first_worst > REST_TOLERANCE:
		detail = "After its first frame the camera was still %.2f m from Player + (0, 4, 8) at %d fps (the scene had put it %.2f m away). When the game starts, in _ready(), put the camera at player.global_position + OFFSET; then ease from there." % [
			first_worst, first_rate, FAR_START.distance_to(START + OFFSET)]
	else:
		detail = "Before the Player moved, the camera drifted %.2f m away from Player + (0, 4, 8) at %d fps; it should sit at exactly that offset while the Player stands still. Ease toward player.global_position + OFFSET." % [worst, worst_rate]
	check("rests_at_offset", ok, detail, {"worst_rest_error": r3(worst), "worst_first_frame_error": r3(first_worst)})


func check_speed() -> void:
	var lo := []
	var hi := []
	var got := []
	var ok := true
	for i in SAMPLE_TIMES.size():
		var t: float = SAMPLE_TIMES[i]
		var f := fraction(60, t)
		lo.append(exp(-K_MAX * t))
		hi.append(exp(-K_MIN * t))
		got.append(f)
		if f < lo[i] or f > hi[i]:
			ok = false
	var expect := []
	for t in SAMPLE_TIMES:
		expect.append(pct(exp(-SPEED * t)))
	var seen := []
	for i in got.size():
		seen.append("%s at %s" % [pct(got[i]), SAMPLE_NAMES[i]])
	var detail := ""
	if ok:
		detail = "At 60 fps the camera eased in: %s of the 10 m jump was left (a decay rate of 6.0 per second leaves %s)." % [", ".join(seen), ", ".join(expect)]
	elif got[0] < 0.001:
		detail = "At 60 fps the camera jumped straight to the Player (%s of the distance left); it should ease in, leaving about %s of the distance after 1/3 s, 1/2 s and 1 s (decay rate 6.0 per second)." % [", ".join(seen), ", ".join(expect)]
	elif got.all(func(x): return x > 0.0) and range(got.size()).all(func(i): return got[i] > hi[i]):
		detail = "At 60 fps the camera eased in too slowly: %s of the distance was left; with a decay rate of 6.0 per second it should be about %s." % [", ".join(seen), ", ".join(expect)]
	elif range(got.size()).all(func(i): return got[i] < lo[i]):
		detail = "At 60 fps the camera caught up too fast: %s of the distance was left; with a decay rate of 6.0 per second it should be about %s." % [", ".join(seen), ", ".join(expect)]
	else:
		detail = "At 60 fps the camera did not ease in exponentially at about 6.0 per second: %s of the distance was left; it should be about %s (fast when far, slow when close: lerp by weight = 1.0 - exp(-6.0 * delta) every frame)." % [", ".join(seen), ", ".join(expect)]
	check("eases_at_rate", ok, detail, {"fractions_60fps": got.map(func(x): return snappedf(x, 0.00001))})


func check_same_curve(rate: int) -> void:
	var worst := 0.0
	var first_bad := -1
	for i in SAMPLE_TIMES.size():
		var t: float = SAMPLE_TIMES[i]
		var a := fraction(60, t)
		var b := fraction(rate, t)
		var rel := absf(b - a) / maxf(a, 0.0005)
		worst = maxf(worst, rel)
		if rel > MATCH and first_bad < 0:
			first_bad = i
	var ok := first_bad < 0
	var detail := ""
	if ok:
		detail = "At %d fps the camera eased in the same way as at 60 fps (at most %.1f%% apart at 1/3 s, 1/2 s and 1 s)." % [rate, 100.0 * worst]
	else:
		var t: float = SAMPLE_TIMES[first_bad]
		var a := fraction(60, t)
		var b := fraction(rate, t)
		detail = "At %d fps the camera eased in %s than at 60 fps: after %s, %s of the distance was left instead of %s (%.0f%% apart; at most 5%% is allowed). The smoothing depends on the frame rate: a fixed lerp weight per frame (or speed * delta) changes with the frame rate. Use weight = 1.0 - exp(-speed * delta)." % [
			rate, "faster" if b < a else "slower", SAMPLE_NAMES[first_bad], pct(b), pct(a), 100.0 * absf(b - a) / maxf(a, 0.0005)]
	var data := {}
	for i in SAMPLE_TIMES.size():
		data["fraction_%d" % i] = snappedf(fraction(rate, SAMPLE_TIMES[i]), 0.00001)
	data["worst_relative_difference"] = r3(worst)
	check("same_curve_%dfps" % rate, ok, detail, data)


## A fraction as a percentage with enough digits to tell small values apart (12.2%, 4.98%, 0.248%).
func pct(x: float) -> String:
	var p := 100.0 * x
	if p >= 10.0:
		return "%.1f%%" % p
	if p >= 1.0:
		return "%.2f%%" % p
	return "%.3f%%" % p


func check_overshoot() -> void:
	var worst := 0.0
	var worst_rate := 60
	for rate in overshoot:
		if overshoot[rate] > worst:
			worst = overshoot[rate]
			worst_rate = rate
	var ok := worst <= OVERSHOOT
	check("no_overshoot", ok,
		("The camera never went past its goal (at most %.3f m, at any frame rate)." % worst) if ok else
		"At %d fps the camera went %.2f m past its goal and had to come back; easing must slow down and stop at the goal (a lerp weight between 0 and 1 every frame never overshoots)." % [worst_rate, worst],
		{"worst_overshoot": r3(worst)})


func check_settles() -> void:
	var worst := 0.0
	var worst_rate := 60
	for rate in settle_worst:
		if settle_worst[rate] > worst:
			worst = settle_worst[rate]
			worst_rate = rate
	var ok := worst <= CONVERGE
	check("settles", ok,
		("From 2 s after the jump on, the camera stayed within %.3f m of its goal at every frame rate." % worst) if ok else
		"%d fps: 2 s after the Player moved, the camera was still %.2f m from Player + (0, 4, 8); it should have settled there (within %.2f m)." % [worst_rate, worst, CONVERGE],
		{"worst_distance_after_2s": r3(worst)})
