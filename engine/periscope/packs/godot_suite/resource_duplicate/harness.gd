extends "res://harness_lib.gd"
## resource_duplicate: enemies that share one stats Resource must each keep their own health.
##
## EnemyStats (max_health, health, speed) is enemy_stats.gd, a support file the runner copies into the test's
## project (task.json "support_files"), so `class_name EnemyStats` is known to the candidate's `@export var stats:
## EnemyStats`. One instance stands in for goblin_stats.tres and is shared by every goblin, exactly as assigning the
## same .tres in the Inspector shares one object. Each enemy is a CharacterBody2D with the candidate script; `stats`
## is set after the script is attached and before the node enters the tree, as the Inspector would.
##
##   EnemyA and EnemyB share stats (max_health 60): both start at 60.
##   EnemyA.take_damage(25): A is 35, B still 60.        EnemyB.take_damage(10): B is 50, A still 35.
##   The shared resource still says max_health 60, health 60, speed 80 (nobody wrote to it).
##   EnemyC spawned later with the same stats starts at 60, and A and B keep 35 and 50.
##   An Elite with its own stats (max_health 140) starts at 140, takes 40 (100), then 500 (0, never below).

const SPEED := 80.0
const FIX := "Give each enemy its own health: stats = stats.duplicate() in _ready(), or a separate `var health` set from stats.max_health in _ready(); never write to the shared resource."

var main: Node2D


func run() -> void:
	main = Node2D.new()
	main.name = "Main"
	root.add_child(main)

	var shared := make_stats(60)
	var a := await spawn("EnemyA", shared, Vector2(0, 0))
	if a == null:
		return
	var b := await spawn("EnemyB", shared, Vector2(100, 0))
	if b == null:
		return
	var ha = hp(a)
	var hb = hp(b)
	var full: bool = ha is int and hb is int and ha == 60 and hb == 60
	check("starts_full", full,
		"EnemyA and EnemyB (sharing stats with max_health 60) both started at 60." if full else
		"EnemyA started at %s and EnemyB at %s; with stats.max_health = 60 both should start at 60. Set health from stats.max_health in _ready(): exported values like stats are assigned after `var` initialisers run, so `var health = stats.max_health` reads null." % [show(ha), show(hb)],
		{"a": show(ha), "b": show(hb)})

	# Damage A: B must not change.
	var before := [hp(a), hp(b)]
	hit(a, 25)
	await frames(1)
	var after := [hp(a), hp(b)]
	var judged := positive(before[0], 25) and positive(before[1], 0)
	var ok_a := is_n(after[0], sub(before[0], 25))
	var ok_b := is_n(after[1], before[1])
	check("damage_hits_one", judged and ok_a and ok_b,
		("Not judged: before the hit EnemyA had %s and EnemyB %s health, so a hit of 25 can't show whether they are independent (see starts_full)." % [show(before[0]), show(before[1])]) if not judged else
		("EnemyA.take_damage(25) took EnemyA from %s to %s and left EnemyB at %s." % [show(before[0]), show(after[0]), show(after[1])]) if ok_a and ok_b else
		("EnemyA.take_damage(25) changed EnemyB too: EnemyB went from %s to %s (EnemyA is %s). Both goblins share one stats resource, so writing to stats.health changes every goblin. %s" % [show(before[1]), show(after[1]), show(after[0]), FIX]) if not ok_b else
		"EnemyA.take_damage(25) took EnemyA from %s to %s; it should lose 25." % [show(before[0]), show(after[0])],
		{"before": before.map(show), "after": after.map(show)})

	# Damage B: A must not change.
	before = [hp(a), hp(b)]
	hit(b, 10)
	await frames(1)
	after = [hp(a), hp(b)]
	judged = positive(before[0], 0) and positive(before[1], 10)
	ok_a = is_n(after[0], before[0])
	ok_b = is_n(after[1], sub(before[1], 10))
	check("other_enemy_independent", judged and ok_a and ok_b,
		("Not judged: before the hit EnemyA had %s and EnemyB %s health, so a hit of 10 can't show whether they are independent." % [show(before[0]), show(before[1])]) if not judged else
		"EnemyB.take_damage(10) took EnemyB from %s to %s and left EnemyA at %s." % [show(before[1]), show(after[1]), show(after[0])] if ok_a and ok_b else
		("EnemyB.take_damage(10) changed EnemyA: it went from %s to %s (EnemyB is %s). %s" % [show(before[0]), show(after[0]), show(after[1]), FIX]) if not ok_a else
		"EnemyB.take_damage(10) took EnemyB from %s to %s; it should lose 10." % [show(before[1]), show(after[1])],
		{"before": before.map(show), "after": after.map(show)})

	# The shared resource itself must be untouched.
	var untouched: bool = shared.max_health == 60 and shared.health == 60 and is_equal_approx(shared.speed, SPEED)
	check("shared_stats_untouched", untouched,
		"The shared stats resource still says max_health 60, health 60, speed 80." if untouched else
		"After the hits the shared stats resource says max_health %s, health %s, speed %s (it started at 60, 60, 80): enemy.gd wrote to the resource every goblin shares. %s" % [str(shared.max_health), str(shared.health), str(shared.speed), FIX],
		{"max_health": shared.max_health, "health": shared.health, "speed": shared.speed})

	# A later goblin with the same resource starts full and resets nobody.
	before = [hp(a), hp(b)]
	var c := await spawn("EnemyC", shared, Vector2(200, 0))
	if c == null:
		return
	after = [hp(a), hp(b)]
	var hc = hp(c)
	var c_ok := is_n(hc, 60)
	var others_ok := is_n(after[0], before[0]) and is_n(after[1], before[1])
	var detail := "EnemyC, spawned later with the same stats, started at 60; EnemyA and EnemyB kept %s and %s." % [show(after[0]), show(after[1])]
	if not c_ok:
		detail = "EnemyC, spawned later with the same stats (max_health 60), started at %s; a new goblin should start at full health. %s" % [
			show(hc), FIX if shared.health != 60 else "Set its health from stats.max_health in _ready()."]
	elif not others_ok:
		detail = "Spawning EnemyC changed the others: EnemyA went from %s to %s and EnemyB from %s to %s. Its _ready() wrote to the shared resource. %s" % [show(before[0]), show(after[0]), show(before[1]), show(after[1]), FIX]
	check("new_enemy_starts_full", c_ok and others_ok, detail, {"c": show(hc), "before": before.map(show), "after": after.map(show)})

	# One enemy with its own resource: reads max_health, clamps at 0.
	var own := make_stats(140)
	var elite := await spawn("Elite", own, Vector2(300, 0))
	if elite == null:
		return
	var h0 = hp(elite)
	check("uses_stats_max_health", is_n(h0, 140),
		"An Elite with its own stats (max_health 140) started at 140." if is_n(h0, 140) else
		"An Elite with its own stats (max_health 140) started at %s; health must come from stats.max_health (read once the node is ready), not a fixed number." % show(h0),
		{"health": show(h0)})
	if not is_n(h0, 140):
		check("clamps_at_zero", false, "Not judged: the Elite started at %s instead of 140 (see uses_stats_max_health)." % show(h0))
		return
	hit(elite, 40)
	await frames(1)
	var h1 = hp(elite)
	hit(elite, 500)
	await frames(1)
	var h2 = hp(elite)
	var clamp_ok := is_n(h1, 100) and is_n(h2, 0)
	check("clamps_at_zero", clamp_ok,
		"The Elite took 40 (140 -> 100), then 500, and stopped at 0." if clamp_ok else
		"The Elite went 140 -> %s after take_damage(40) and -> %s after take_damage(500); expected 100, then 0 (health never goes below 0: maxi(health - amount, 0))." % [show(h1), show(h2)],
		{"after_40": show(h1), "after_500": show(h2)})


## A stats resource like goblin_stats.tres: max_health and health both `max_hp`, speed 80.
func make_stats(max_hp: int) -> EnemyStats:
	var s := EnemyStats.new()
	s.max_health = max_hp
	s.health = max_hp
	s.speed = SPEED
	return s


## An enemy with the candidate script and `stats` set before it enters the tree (as the Inspector would). null if
## the test can't go on (it is then finished with the reason).
func spawn(name: String, stats: EnemyStats, pos: Vector2) -> CharacterBody2D:
	var e := make_body_2d(Vector2(24, 24))
	e.name = name
	e.position = pos
	if not attach(e):
		return null
	if not "stats" in e:
		finish("enemy.gd has no `stats` property; declare `@export var stats: EnemyStats`.")
		return null
	for m in ["take_damage", "get_health"]:
		if not e.has_method(m):
			finish("enemy.gd has no %s() function; the test calls take_damage(amount: int) and get_health() -> int." % m)
			return null
	e.set("stats", stats)
	main.add_child(e)
	await frames(2)
	return e


## get_health() through callv, so a broken or async function can't stop the test.
func hp(e: Node):
	var r = e.callv("get_health", [])
	if r is Object and r.get_class() == "GDScriptFunctionState":
		return "a coroutine (get_health() must not use await)"
	return r


func hit(e: Node, amount: int) -> void:
	var r = e.callv("take_damage", [amount])
	if r is Object and r.get_class() == "GDScriptFunctionState":
		note("take_damage() is a coroutine (it uses await); it should lower health right away.")


## v is an int above `amount` (so a hit of `amount` can be seen).
func positive(v, amount: int) -> bool:
	return v is int and v > amount


func is_n(v, n) -> bool:
	return v is int and n is int and v == n


## v - amount, never below 0; null when v isn't an int (so the comparison fails and says so).
func sub(v, amount: int):
	return maxi(v - amount, 0) if v is int else null


func show(v) -> String:
	if v == null:
		return "null"
	if v is float:
		return "%s (a float, not an int)" % str(v)
	return str(v)
