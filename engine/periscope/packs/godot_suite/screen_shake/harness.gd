extends "res://harness_lib.gd"
## screen_shake: trauma-based shake on a Camera2D's offset that decays the same at every frame rate and comes back to
## exactly zero.
##
## Every run is a fresh Player (CharacterBody2D) with Camera2D (the candidate) at local position (0, -20). The frame
## rate is set with Engine.time_scale = 60 / rate (Godot keeps stepping 60 times per fixed second, so _process and
## _physics_process both get delta = 1 / rate, once per frame). The global random seed is fixed. Each run first waits
## 0.25 s with no trauma, then calls add_trauma() and records the camera's offset after every frame for 2 s.
##   - a full shake, add_trauma(1.0), at 60 fps (the Player moves 2 px right every frame meanwhile), 30 and 144 fps;
##   - add_trauma(0.5) and add_trauma(0.2) at 60 fps;
##   - add_trauma(3.0), and add_trauma(0.6) + add_trauma(0.7) in the same frame, at 60 fps (both must act like 1.0).
## "The shake ends" is the last frame the offset changed. Checks: no offset before any trauma; a full shake starts
## within 2 frames, reaches at least 15% of the maximum offset, goes both ways on each axis and changes size from
## frame to frame (a fresh random number each frame); more trauma shakes more (mean size over the first 0.2 s:
## 1.0 > 0.5 > 0.2, each at least 1.5 times the next); at 60 fps each axis stays within max_offset * trauma² and uses
## that range (below); a full shake ends after 1.25 s (± 2 frames + 0.04 s) at 30, 60 and 144 fps; the clamped runs
## end after 1.25 s too; after the shake the offset is exactly (0, 0) to the end of the run; and the camera's position
## never changes.
##
## The trauma behind the offset recorded after frame i (counting from 0) is somewhere between t_hi = t0 - 0.8 * i / 60
## (the script set the offset before decaying this frame) and t_lo = t0 - 0.8 * (i + 1) / 60 (after). The upper bound
## uses t_hi, the lower one t_lo, so either order passes. Lower bound: per axis, over the frames where t_lo >= 0.1,
## the mean of |offset| / (max_offset * t_lo²) must be at least 0.3 for a full shake and 0.25 for add_trauma(0.5). A
## fresh randf_range(-1, 1) averages 0.5 there; trauma cubed gives about 0.15 for 0.5; a quarter of the offset 0.125.
## These are averages over 67 and 30 frames, so a script that calls randomize() (or its own RandomNumberGenerator)
## passes as reliably as one that uses the test's fixed seed: a correct script falls short by chance less than once
## in a million runs.
##
## The harness sets Engine.time_scale itself; if the script changes it (or Engine.physics_ticks_per_second), the frame
## rates aren't what the test thinks, so the test stops at once and says so instead of judging the decay.

const MAX_OFFSET := Vector2(32, 24)
const DECAY := 0.8
const FULL_SECONDS := 1.25
const WATCH_SECONDS := 2.0
const PRE_SECONDS := 0.25
const BASE := Vector2(0, -20)
const ORDER_WINDOW := 0.2
const SLACK := 1.02
const SLACK_PX := 0.01
const LOW_TRAUMA := 0.1                    # frames judged for the lower bound and the signs: t_lo at least this
const MIN_USE := {"full_60": 0.3, "half_60": 0.25}
const MIN_VARIATION := 0.2                 # std / mean of |offset| / (max_offset * t_lo²) over a full shake, per axis

var runs := {}       # label -> result of shake_run()


func run() -> void:
	seed(20261221)
	var plan := [
		["full_60", 60, [1.0], true],
		["full_30", 30, [1.0], false],
		["full_144", 144, [1.0], false],
		["half_60", 60, [0.5], false],
		["fifth_60", 60, [0.2], false],
		["clamp_3", 60, [3.0], false],
		["clamp_sum", 60, [0.6, 0.7], false],
	]
	for p in plan:
		var r := await shake_run(p[1], p[2], p[3])
		if _finished:
			return
		runs[p[0]] = r
	Engine.time_scale = 1.0
	check_still()
	check_shakes()
	check_order()
	check_squared()
	for rate in [30, 60, 144]:
		check_decay(rate)
	check_clamp()
	check_zero()
	check_position()


## One fresh camera at `rate` fps: 0.25 s with no trauma, then add_trauma(a) for each a, then 2 s of offsets.
func shake_run(rate: int, amounts: Array, move_parent: bool) -> Dictionary:
	Engine.time_scale = 60.0 / rate
	var player := make_body_2d(Vector2(24, 40))
	player.position = Vector2(400, 300)
	var cam := Camera2D.new()
	cam.name = "Camera2D"
	cam.position = BASE
	player.add_child(cam)
	if not attach(cam):
		return {}
	root.add_child(player)
	if not cam.has_method("add_trauma"):
		finish("The script has no add_trauma(amount) function, so nothing could shake the camera.")
		return {}
	var pre := 0.0
	var pos_dev := 0.0
	for i in int(round(PRE_SECONDS * rate)):
		if not await step(rate):
			return {}
		pre = maxf(pre, cam.offset.length())
		pos_dev = maxf(pos_dev, cam.position.distance_to(BASE))
	for a in amounts:
		cam.add_trauma(a)
	var offs: Array = []
	for i in int(round(WATCH_SECONDS * rate)):
		if not await step(rate):
			return {}
		if move_parent:
			player.position.x += 2.0
		offs.append(cam.offset)
		pos_dev = maxf(pos_dev, cam.position.distance_to(BASE))
	player.queue_free()
	await frames(1)
	var t0 := 0.0
	for a in amounts:
		t0 += a
	return {"rate": rate, "offsets": offs, "pre": pre, "pos_dev": pos_dev, "trauma": t0,
		"amounts": " + ".join(amounts.map(func(a): return str(a))), "end": end_frame(offs)}


## Wait one frame; false (and the test finished, saying why) if the script changed the frame rate the test set.
func step(rate: int) -> bool:
	await frames(1)
	if not is_equal_approx(Engine.time_scale, 60.0 / rate) or Engine.physics_ticks_per_second != 60:
		var what := "Engine.time_scale (now %.3f)" % Engine.time_scale if Engine.physics_ticks_per_second == 60 else "Engine.physics_ticks_per_second (now %d)" % Engine.physics_ticks_per_second
		Engine.time_scale = 1.0
		Engine.physics_ticks_per_second = 60
		finish("The script changed %s. The test sets it to run the game at 30, 60 and 144 frames per second, so it couldn't judge the shake; leave Engine.time_scale and Engine.physics_ticks_per_second alone and only change the camera's offset" % what)
		return false
	return true


## The trauma behind offs[i] if the script decays before setting the offset (the lower estimate; see the top).
func t_lo(r: Dictionary, i: int) -> float:
	return maxf(r.trauma - DECAY * (i + 1) / float(r.rate), 0.0)


## |offset| on one axis (0 = x, 1 = y) as a fraction of max_offset * t_lo², for each frame where t_lo >= LOW_TRAUMA.
func used(r: Dictionary, axis: int) -> Array:
	var out := []
	var offs: Array = r.offsets
	for i in offs.size():
		var t := t_lo(r, i)
		if t < LOW_TRAUMA - 1e-6:
			break
		var o: Vector2 = offs[i]
		out.append(absf(o[axis]) / (MAX_OFFSET[axis] * t * t))
	return out


func mean(xs: Array) -> float:
	if xs.is_empty():
		return 0.0
	var total := 0.0
	for x in xs:
		total += x
	return total / xs.size()


## How much the values change from one to the next, whatever their size: standard deviation / mean (0 when they are
## all the same; about 0.58 for |randf_range(-1, 1)|).
func variation(xs: Array) -> float:
	var m := mean(xs)
	if xs.size() < 2 or m <= 0.0:
		return 0.0
	var total := 0.0
	for x in xs:
		total += (x - m) * (x - m)
	return sqrt(total / (xs.size() - 1)) / m


## The number of frames until the offset last changed (the shake's end); -1 when it was still changing in the last
## frame of the run.
func end_frame(offs: Array) -> int:
	var last := 0
	var prev := Vector2.ZERO
	for i in offs.size():
		if offs[i] != prev:
			last = i + 1
		prev = offs[i]
	return -1 if last == offs.size() else last


func norm(o: Vector2) -> float:
	return Vector2(o.x / MAX_OFFSET.x, o.y / MAX_OFFSET.y).length()


func describe(label: String) -> String:
	var r: Dictionary = runs[label]
	return "add_trauma(%s) at %d fps" % [r.amounts, r.rate]


func check_still() -> void:
	var worst := 0.0
	var where := ""
	for label in runs:
		if runs[label].pre > worst:
			worst = runs[label].pre
			where = "%d fps" % runs[label].rate
	var ok := worst == 0.0
	check("still_at_rest", ok,
		"With no trauma the offset stayed exactly (0, 0)." if ok else
		"With no trauma at all (%s), the offset moved up to %.2f px; the camera must not shake until add_trauma() is called (trauma 0 means offset exactly Vector2.ZERO)." % [where, worst],
		{"max_offset_before_trauma": r3(worst)})


func check_shakes() -> void:
	var offs: Array = runs["full_60"].offsets
	var first := -1
	var peak := 0.0
	for i in int(0.5 * 60):
		var o: Vector2 = offs[i]
		if first < 0 and o != Vector2.ZERO:
			first = i
		peak = maxf(peak, maxf(absf(o.x) / MAX_OFFSET.x, absf(o.y) / MAX_OFFSET.y))
	# Both ways on each axis, and a different size every frame, while trauma is still clearly above zero.
	var r: Dictionary = runs["full_60"]
	var signs := []
	var variations := []
	for axis in 2:
		var pos := 0
		var neg := 0
		for i in offs.size():
			if t_lo(r, i) < LOW_TRAUMA - 1e-6:
				break
			var v: float = offs[i][axis]
			if v > 0.0:
				pos += 1
			elif v < 0.0:
				neg += 1
		signs.append([pos, neg])
		variations.append(variation(used(r, axis)))
	var flat_axis := -1
	for axis in 2:
		if first >= 0 and variations[axis] < MIN_VARIATION:
			flat_axis = axis
			break
	var one_way := -1
	for axis in 2:
		if first >= 0 and (signs[axis][0] == 0 or signs[axis][1] == 0):
			one_way = axis
			break
	var ok := first >= 0 and first <= 1 and peak >= 0.15 and one_way < 0 and flat_axis < 0
	var detail := ""
	if first < 0:
		detail = "After add_trauma(1.0) the offset stayed (0, 0) for 0.5 s: the camera didn't shake. Every frame set offset = Vector2(32, 24) * trauma * trauma * a random number in [-1, 1] per axis."
	elif first > 1:
		detail = "After add_trauma(1.0) the camera only started shaking after %d frames; it should shake from the next frame on." % (first + 1)
	elif peak < 0.15:
		detail = "After add_trauma(1.0) the shake was tiny: at most %.0f%% of the maximum offset (32, 24) px in 0.5 s; with trauma near 1 it should reach a good part of it." % (100.0 * peak)
	elif flat_axis >= 0:
		detail = "During a full shake offset.%s kept almost the same size from frame to frame (relative to max_offset * trauma²), so it wasn't random: a shake needs a fresh random number in [-1, 1] for each axis every frame (randf_range(-1.0, 1.0)), not a fixed or slowly changing amount." % ["x", "y"][flat_axis]
	elif one_way >= 0:
		var axis_name: String = ["x", "y"][one_way]
		detail = "During a full shake offset.%s only ever went one way (%d frames %s, none %s): the camera should shake both ways on each axis. Use a random number in [-1, 1] each frame: randf_range(-1.0, 1.0) (randf() alone only gives 0 to 1)." % [
			axis_name, maxi(signs[one_way][0], signs[one_way][1]), "positive" if signs[one_way][0] > 0 else "negative", "negative" if signs[one_way][0] > 0 else "positive"]
	else:
		detail = "After add_trauma(1.0) the camera shook from the next frame on, both ways on each axis and by a different amount every frame, reaching %.0f%% of the maximum offset (32, 24) px." % (100.0 * peak)
	check("shakes", ok, detail, {"first_frame": first + 1, "peak_fraction": r3(peak),
		"signs_x": signs[0], "signs_y": signs[1], "variation_x": r3(variations[0]), "variation_y": r3(variations[1])})


func check_order() -> void:
	var means := []
	for label in ["full_60", "half_60", "fifth_60"]:
		var offs: Array = runs[label].offsets
		var n := int(round(ORDER_WINDOW * 60))
		var total := 0.0
		for i in n:
			total += norm(offs[i])
		means.append(total / n)
	var ok: bool = means[2] > 0.0 and means[0] >= 1.5 * means[1] and means[1] >= 1.5 * means[2]
	var seen := "trauma 1.0: %.3f, 0.5: %.3f, 0.2: %.3f" % means
	check("stronger_with_more_trauma", ok,
		("More trauma shook more (mean size over the first 0.2 s, as a fraction of the maximum offset: %s)." % seen) if ok else
		"More trauma should shake clearly more (strength trauma²: 1.0 shakes 4x as much as 0.5, which shakes 6x as much as 0.2), but the mean size over the first 0.2 s was %s." % seen,
		{"means": means.map(func(m): return snappedf(m, 0.0001))})


func check_squared() -> void:
	var ok := true
	var detail := ""
	var worst_ratio := 0.0
	for label in ["full_60", "half_60", "fifth_60"]:
		var r: Dictionary = runs[label]
		var offs: Array = r.offsets
		for i in offs.size():
			var t := maxf(r.trauma - DECAY * i / 60.0, 0.0)
			var lim := MAX_OFFSET * t * t
			var o: Vector2 = offs[i]
			var ratio := maxf(absf(o.x) / maxf(lim.x, 0.0001), absf(o.y) / maxf(lim.y, 0.0001))
			if absf(o.x) > lim.x * SLACK + SLACK_PX or absf(o.y) > lim.y * SLACK + SLACK_PX:
				if ok:
					detail = "After %s, %d frame(s) in, trauma was %.2f, so the offset may be at most %s px (max_offset * trauma²), but it was %s px. The shake strength is trauma * trauma, and the offset is set each frame (not added to): offset = Vector2(32, 24) * trauma * trauma * random in [-1, 1] per axis." % [
						describe(label), i + 1, t, xy(lim), xy(o)]
				ok = false
			if lim.x > 0.5:
				worst_ratio = maxf(worst_ratio, ratio)
	# Lower bound: the offset must use its range, so trauma cubed, a smaller max_offset or a timid random range fail.
	var uses := {}
	for label in MIN_USE:
		var r: Dictionary = runs[label]
		var axis_means := [mean(used(r, 0)), mean(used(r, 1))]
		uses[label] = axis_means
		for axis in 2:
			if ok and axis_means[axis] < MIN_USE[label]:
				ok = false
				detail = "After %s, offset.%s used only %.0f%% of its range on average (|offset.%s| / (%d * trauma²), over the frames with trauma above %.1f); a fresh randf_range(-1.0, 1.0) averages 50%%, so the shake is too weak. The strength is trauma * trauma (not cubed) and the maximum offset is (32, 24): offset = Vector2(32 * strength * randf_range(-1.0, 1.0), 24 * strength * randf_range(-1.0, 1.0))." % [
					describe(label), ["x", "y"][axis], 100.0 * axis_means[axis], ["x", "y"][axis], int(MAX_OFFSET[axis]), LOW_TRAUMA]
	if ok:
		detail = "At 60 fps the offset always stayed within max_offset * trauma² (at most %.0f%% of that limit) and used its range (on average %.0f%% per axis for add_trauma(1.0), %.0f%% for 0.5)." % [
			100.0 * worst_ratio, 100.0 * minf(uses.full_60[0], uses.full_60[1]), 100.0 * minf(uses.half_60[0], uses.half_60[1])]
	check("trauma_squared", ok, detail, {"worst_fraction_of_limit": r3(worst_ratio),
		"mean_use_full": [r3(uses.full_60[0]), r3(uses.full_60[1])], "mean_use_half": [r3(uses.half_60[0]), r3(uses.half_60[1])]})


func check_decay(rate: int) -> void:
	var r: Dictionary = runs["full_%d" % rate]
	var end: int = r.end
	var tol := 2.0 / rate + 0.04
	var t := float(end) / rate
	var ok := end >= 0 and absf(t - FULL_SECONDS) <= tol
	var detail := ""
	if ok:
		detail = "At %d fps a full shake (trauma 1.0) ended after %.2f s (1.25 s expected)." % [rate, t]
	elif end < 0:
		detail = "At %d fps a full shake (trauma 1.0) was still going after %.1f s; it should end after 1.25 s at any frame rate (trauma goes down 0.8 per second). Decay with delta: trauma = maxf(trauma - 0.8 * delta, 0.0)." % [rate, WATCH_SECONDS]
	else:
		detail = "At %d fps a full shake (trauma 1.0) ended after %.2f s; it should end after 1.25 s at any frame rate (trauma goes down 0.8 per second). Decay with delta, not a fixed amount per frame: trauma = maxf(trauma - 0.8 * delta, 0.0)." % [rate, t]
	check("decay_%dfps" % rate, ok, detail, {"end_seconds": r3(t) if end >= 0 else -1.0})


func check_clamp() -> void:
	var ok := true
	var parts := []
	for label in ["clamp_3", "clamp_sum"]:
		var r: Dictionary = runs[label]
		var end: int = r.end
		var t := float(end) / 60.0
		var good := end >= 0 and absf(t - FULL_SECONDS) <= 2.0 / 60.0 + 0.04
		ok = ok and good
		if end < 0:
			parts.append("add_trauma(%s) was still shaking after %.1f s" % [r.amounts, WATCH_SECONDS])
		else:
			parts.append("add_trauma(%s) shook for %.2f s" % [r.amounts, t])
	check("trauma_clamped", ok,
		("Trauma was capped at 1.0: %s (1.25 s, like trauma 1.0)." % "; ".join(parts)) if ok else
		"Trauma must be capped at 1.0, so these should shake for 1.25 s like add_trauma(1.0): %s. In add_trauma: trauma = minf(trauma + amount, 1.0)." % "; ".join(parts))


func check_zero() -> void:
	var ok := true
	var judged := 0
	var detail := ""
	for label in runs:
		var r: Dictionary = runs[label]
		var end: int = r.end
		if end < 0:
			continue
		judged += 1
		var offs: Array = r.offsets
		var final: Vector2 = offs[offs.size() - 1]
		var stayed := true
		for i in range(maxi(end - 1, 0), offs.size()):
			if offs[i] != Vector2.ZERO:
				stayed = false
				final = offs[i]
				break
		if not stayed and ok:
			ok = false
			detail = "After %s the shake stopped at %.2f s but the offset stayed at %s px instead of exactly (0, 0). When trauma reaches 0, set offset = Vector2.ZERO (set the offset every frame; never add to it)." % [
				describe(label), float(end) / r.rate, xy(final)]
	if judged == 0:
		ok = false
		detail = "The shake never stopped in any run, so the offset never came back to (0, 0)."
	elif ok:
		detail = "Every time the shake ended, the offset was exactly (0, 0) and stayed there."
	check("returns_to_zero", ok, detail, {"runs_judged": judged})


func check_position() -> void:
	var worst := 0.0
	var where := ""
	for label in runs:
		if runs[label].pos_dev > worst:
			worst = runs[label].pos_dev
			where = describe(label)
	var ok := worst <= 0.001
	check("position_untouched", ok,
		"The camera's position never changed (it kept following the Player, even while the Player moved)." if ok else
		"The camera's own position changed by up to %.2f px (%s); it must stay at its place under the Player so it keeps following it. Shake only through offset." % [worst, where],
		{"worst_position_change": r3(worst)})
