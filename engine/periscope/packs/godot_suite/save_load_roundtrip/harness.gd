extends "res://harness_lib.gd"
## save_load_roundtrip: a save file must give back exactly what was saved, types included.
##
## The candidate is an autoload-style Node (SaveGame) with save_game(data, path = <a user:// default>) -> bool and
## load_game(path = <same default>) -> Dictionary. Periscope's runner points user:// inside its throwaway project, so
## nothing lands in your home folder.
##
## A save file matters when the game starts again, so every load whose result is compared is made by a READER: a
## second SaveGame whose script is a fresh copy of the candidate's source (its own static variables, nothing in
## memory from the saves), and in steps 1 and 2 it reads a copy of the file under a new name. Only what is in the file
## can answer, so a load_game() that hands back a dictionary it kept from save_game() (while the file holds lossy JSON)
## fails like the JSON it wrote. The SaveGame that saved is asked too, only to say so in the feedback.
##   1. saves a dictionary holding String, bool, float, int, Vector2, Vector3, an Array of mixed values, an Array of
##      Vector3, a nested Dictionary and a Dictionary with int keys to user://periscope_slot_1.save, has the reader
##      load a copy and compares every value with typeof(): ints must stay int (JSON turns them into floats), vectors
##      must stay vectors (JSON turns them into strings), int keys must stay int (JSON turns them into strings);
##   2. saves a second, smaller dictionary to the same file and expects exactly that back from a copy (no leftovers);
##   3. loads a file that doesn't exist (expects {} and no errors);
##   4. loads a file of garbage and a file holding a list instead of a dictionary (expects {} each time). Godot's
##      error printing is switched off for these two calls only, because a parser may log a parse error and that is
##      fine. A script error inside load_game during them is hidden too: Godot then returns the function's default
##      ({} for -> Dictionary), which is also all the game would see;
##   5. calls save_game(data) without a path and has the reader call load_game() without one: a file must appear
##      under user:// and none under res:// (res:// is read-only in an exported game), and the data must come back.
## Every other call runs with a Logger attached, so a script error inside save_game/load_game (in either copy of the
## script) is caught and named in the check even when the function still returns its default ({} for -> Dictionary).
## The data handed to save_game() is a copy, so a script that converts values in place can't change what the test
## compares against.

const SLOT := "user://periscope_slot_1.save"
const MISSING := "user://periscope_no_such_save.save"
const CORRUPT := "user://periscope_corrupt.save"
const NOT_A_DICT := "user://periscope_list.save"
const COPY_1 := "user://periscope_copy_of_slot_1.save"
const COPY_2 := "user://periscope_copy_of_slot_1_again.save"
const READER_PATH := "res://save_game_fresh_copy.gd"     # the path the reader's script reports errors under
const GARBAGE := "PERISCOPE CORRUPT SAVE {\"level\": 7, \"player_name\": \"Ad"
const KEEP_TYPES := "Save with var_to_str()/str_to_var(), FileAccess.store_var()/get_var() or ConfigFile, which keep Godot's types (or JSON.from_native()/JSON.to_native(), or convert each value back yourself)."

var game: Node
var reader: Node             # a second SaveGame with a fresh copy of the script (see the top of this file)
var catcher := ErrorCatcher.new()
var last_errors: Array = []


## Collects the script errors raised in the candidate while a call runs.
class ErrorCatcher extends Logger:
	var errors: Array = []
	var files: Array = []
	var mutex := Mutex.new()

	func _log_error(function: String, path: String, line: int, code: String, rationale: String, editor_notify: bool,
			error_type: int, script_backtraces: Array[ScriptBacktrace]) -> void:
		if error_type != ERROR_TYPE_SCRIPT or not path in files:
			return
		mutex.lock()
		errors.append("line %d: %s" % [line, code if rationale.is_empty() else rationale])
		mutex.unlock()

	func _log_message(message: String, error: bool) -> void:
		pass


func sample() -> Dictionary:
	return {
		"player_name": "Ada",
		"level": 7,
		"gold": 1250,
		"health": 87.5,
		"speed": 4.0,
		"hardcore": false,
		"tutorial_done": true,
		"position": Vector2(128.5, -64.0),
		"checkpoint": Vector3(10.0, 0.5, -3.25),
		"waypoints": [Vector3(1.0, 0.0, 2.0), Vector3(-4.5, 0.0, 8.0)],
		"inventory": ["sword", "potion", 3, 2.5, true],
		"stats": {"strength": 12, "agility": 9, "resist": {"fire": 0.25, "ice": 0}},
		"slots": {0: "sword", 2: "bow", 5: "shield"},
	}


func run() -> void:
	game = Node.new()
	game.name = "SaveGame"
	if not attach(game):
		return
	for m in ["save_game", "load_game"]:
		if not game.has_method(m):
			finish("save_game.gd has no %s() function; the test calls save_game(data: Dictionary, path: String = ...) -> bool and load_game(path: String = ...) -> Dictionary." % m)
			return
	catcher.files = [candidate_path, READER_PATH]
	OS.add_logger(catcher)
	root.add_child(game)
	reader = _make_reader()
	if reader == null:
		return
	root.add_child(reader)
	await frames(1)
	for p in [SLOT, MISSING, CORRUPT, NOT_A_DICT, COPY_1, COPY_2]:
		if FileAccess.file_exists(p):
			DirAccess.remove_absolute(p)

	# 1. the full round trip
	var data := sample()
	var r = call_game("save_game", [data.duplicate(true), SLOT])
	var crashed := last_errors.duplicate()
	var exists := FileAccess.file_exists(SLOT)
	var saved: bool = r is bool and r == true and exists and crashed.is_empty()
	check("saves_file", saved,
		"save_game(data, \"%s\") returned true and wrote the file." % SLOT if saved else
		"save_game(data, \"%s\") returned %s and %s%s; it should write the file and return true." % [SLOT, desc(r), "the file exists" if exists else "no file was written",
			", and stopped on a script error (%s)" % crashed[0] if not crashed.is_empty() else ""],
		{"returned": desc(r), "file_exists": exists, "script_errors": crashed})

	# The file is copied first; the SaveGame that saved is asked only so the feedback can say when values came from
	# memory instead of the file.
	var copied := _copy(SLOT, COPY_1)
	var from_memory = call_game("load_game", [SLOT])
	var loaded = call_reader("load_game", [COPY_1])
	var crashed1 := last_errors.duplicate()
	var memory := ""
	if deep_equal(from_memory, data) and not deep_equal(loaded, data):
		memory = "load_game() on the SaveGame that had just saved gave everything back, but a fresh copy of save_game.gd (as after a restart) loading a copy of the file did not, so those values came from memory, not from the file: the file itself must hold them. "
	var on_crash := " (load_game stopped on a script error: %s)" % crashed1[0] if not crashed1.is_empty() else ""
	if not copied:
		var why0 := "save_game(data, \"%s\") wrote no file, so there was nothing to load back." % SLOT
		for name in ["strings_bools_floats", "ints_stay_ints", "vectors_survive", "nested_and_int_keys"]:
			check(name, false, why0)
	elif not (loaded is Dictionary):
		var why := "load_game() reading the saved file returned %s, not a Dictionary, so nothing could be compared%s." % [desc(loaded), on_crash]
		for name in ["strings_bools_floats", "ints_stay_ints", "vectors_survive", "nested_and_int_keys"]:
			check(name, false, why)
	else:
		group("strings_bools_floats", loaded, data, [["player_name"], ["hardcore"], ["tutorial_done"], ["health"], ["speed"],
			["inventory", 0], ["inventory", 3], ["inventory", 4], ["stats", "resist", "fire"]],
			"Strings, bools and floats came back exactly as saved.",
			memory + "Every value must come back exactly as saved." + on_crash)
		group("ints_stay_ints", loaded, data, [["level"], ["gold"], ["inventory", 2], ["stats", "strength"], ["stats", "agility"],
			["stats", "resist", "ice"]],
			"Ints came back as ints (level, gold, ints in arrays and nested dictionaries).",
			memory + "JSON stores every number as a float, so ints come back as floats (7 -> 7.0). " + KEEP_TYPES + on_crash)
		group("vectors_survive", loaded, data, [["position"], ["checkpoint"], ["waypoints", 0], ["waypoints", 1]],
			"Vector2 and Vector3 values came back as vectors with the same coordinates.",
			memory + "JSON has no Vector2 or Vector3: JSON.stringify writes them as strings like \"(128.5, -64.0)\". " + KEEP_TYPES + on_crash)
		var diffs: Array = []
		shape_diff(data, loaded, "loaded", diffs)
		check("nested_and_int_keys", diffs.is_empty(),
			"Arrays and nested dictionaries kept their keys and lengths, and the int keys stayed ints." if diffs.is_empty() else
			"The structure changed: %s. %sJSON object keys are always strings, so {0: \"sword\"} comes back as {\"0\": \"sword\"}. %s%s" % ["; ".join(diffs.slice(0, 3)), memory, KEEP_TYPES, on_crash],
			{"differences": diffs.slice(0, 10)})

	# 2. saving again replaces the file
	var data2 := {"player_name": "Bo", "health": 12.5, "hardcore": true}
	var r2 = call_game("save_game", [data2.duplicate(true), SLOT])
	_copy(SLOT, COPY_2)
	var loaded2 = call_reader("load_game", [COPY_2])
	var same2 := deep_equal(loaded2, data2)
	var detail2 := "Saving a second, smaller dictionary to the same file and loading it gave exactly that dictionary."
	if not same2:
		detail2 = "After save_game(%s, \"%s\") (it returned %s), loading the file gave %s; it should give exactly the second dictionary." % [
			short(data2), SLOT, desc(r2), short(loaded2)]
		if loaded2 is Dictionary and loaded2.has("gold"):
			detail2 += " Keys from the first save are still there: open the file with FileAccess.WRITE (which empties it) and write the whole dictionary; don't merge or append."
	check("second_save_replaces", same2, detail2, {"loaded": short(loaded2)})

	# 3. a file that isn't there
	var r3 = call_game("load_game", [MISSING])
	var crashed3 := last_errors.duplicate()
	var empty3: bool = r3 is Dictionary and r3.is_empty() and crashed3.is_empty()
	check("missing_file_empty", empty3,
		"load_game() for a file that doesn't exist returned {} without errors." if empty3 else
		("load_game(\"%s\") for a file that doesn't exist stopped on a script error (%s); it returned %s only because a function that stops on an error returns its default. Check FileAccess.file_exists(path) first: FileAccess.open() returns null for a missing file." % [MISSING, crashed3[0], desc(r3)]) if not crashed3.is_empty() else
		"load_game(\"%s\") for a file that doesn't exist returned %s; it should return {} without errors (check FileAccess.file_exists(path) first; FileAccess.open() returns null for a missing file)." % [MISSING, desc(r3)],
		{"returned": desc(r3), "script_errors": crashed3})

	# 4. a damaged file and a file that holds a list
	_write(CORRUPT, GARBAGE)
	_write(NOT_A_DICT, "[1, 2, 3]")
	Engine.print_error_messages = false
	var r4 = call_game("load_game", [CORRUPT])
	var r5 = call_game("load_game", [NOT_A_DICT])
	Engine.print_error_messages = true
	var ok4: bool = r4 is Dictionary and r4.is_empty()
	var ok5: bool = r5 is Dictionary and r5.is_empty()
	var detail4 := "load_game() returned {} for a damaged file and for a file holding a list instead of a dictionary."
	if not ok4:
		detail4 = "load_game() on a damaged file (it holds the text %s) returned %s; for a file that isn't a valid save, return {} (a parse that fails gives null: check the result before using it)." % [var_to_str(GARBAGE), desc(r4)]
	elif not ok5:
		detail4 = "load_game() on a file holding the list [1, 2, 3] returned %s; return {} unless what you read is a Dictionary (if data is Dictionary: ...)." % desc(r5)
	check("corrupt_file_empty", ok4 and ok5, detail4, {"damaged": desc(r4), "list": desc(r5)})

	# 5. the default path
	var data3 := {"player_name": "Cy", "music_volume": 0.75, "fullscreen": false}
	var user_before := snapshot("user://")
	var res_before := snapshot("res://")
	var r6 = call_game("save_game", [data3.duplicate(true)])
	var in_user := changed(user_before, snapshot("user://"))
	var in_res := changed(res_before, snapshot("res://"))
	var loaded3 = call_reader("load_game", [])
	var same3 := deep_equal(loaded3, data3)
	var detail6 := "save_game(data) with no path wrote %s, and load_game() with no path (in a fresh copy of the script) read the same data back." % ", ".join(in_user)
	if not in_res.is_empty():
		detail6 = "save_game(data) with no path wrote %s. res:// is read-only in an exported game; the default path must be under user:// (e.g. \"user://savegame.save\")." % ", ".join(in_res)
	elif in_user.is_empty():
		detail6 = "save_game(data) with no path argument (it returned %s) wrote no file under user://; give the path parameter a user:// default." % desc(r6)
	elif not same3:
		detail6 = "save_game(data) with no path wrote %s, but load_game() with no path (in a fresh copy of the script, as after a restart) returned %s; both must use the same default path, and the file must hold the data." % [", ".join(in_user), short(loaded3)]
	check("default_path_user", in_res.is_empty() and not in_user.is_empty() and same3, detail6,
		{"user_files": in_user, "res_files": in_res})
	OS.remove_logger(catcher)
	reader.queue_free()
	await frames(1)


## The reader: a SaveGame whose script is a fresh copy of the candidate's source, so nothing kept in memory by the
## SaveGame that saved (instance or static variables) can answer its loads. Null (test finished) if it won't build.
func _make_reader() -> Node:
	var src: String = candidate.source_code
	if src.is_empty():
		src = FileAccess.get_file_as_string(candidate_path)
	var fresh := GDScript.new()
	fresh.source_code = src
	fresh.resource_path = READER_PATH
	var err := fresh.reload()
	if err != OK or not fresh.can_instantiate():
		finish("A second copy of save_game.gd didn't compile (%s), so the test can't load the file the way a restarted game would." % error_string(err))
		return null
	var node := Node.new()
	node.name = "SaveGameAfterRestart"
	node.set_script(fresh)
	if node.get_script() != fresh:
		finish("A second copy of save_game.gd couldn't be attached to a Node.")
		return null
	return node


## Copy a file byte for byte; false when there is no file to copy.
func _copy(from: String, to: String) -> bool:
	if not FileAccess.file_exists(from):
		return false
	var f := FileAccess.open(to, FileAccess.WRITE)
	f.store_buffer(FileAccess.get_file_as_bytes(from))
	f.close()
	return true


## Call a SaveGame method with callv, so a coroutine (a function that uses await) can't stop the test.
func call_game(method: String, args: Array):
	return _call(game, method, args)


## The same on the reader (the fresh copy of the script).
func call_reader(method: String, args: Array):
	return _call(reader, method, args)


func _call(node: Node, method: String, args: Array):
	catcher.mutex.lock()
	catcher.errors.clear()
	catcher.mutex.unlock()
	var r = node.callv(method, args)
	catcher.mutex.lock()
	last_errors = catcher.errors.duplicate()
	catcher.mutex.unlock()
	if r is Object and r.get_class() == "GDScriptFunctionState":
		note("%s() is a coroutine (it uses await); it should finish and return right away." % method)
		return "a coroutine (%s() must not use await)" % method
	return r


func group(name: String, loaded: Dictionary, data: Dictionary, paths: Array, ok_text: String, fix: String) -> void:
	var bad: Array = []
	for p in paths:
		var want = at(data, p)[1]
		var got: Array = at(loaded, p)
		if not got[0]:
			bad.append(got[2])
		elif not same_value(got[1], want):
			bad.append("%s is %s, saved %s" % [got[2], desc(got[1]), desc(want)])
	check(name, bad.is_empty(), ok_text if bad.is_empty() else
		"%s%s. %s" % ["; ".join(bad.slice(0, 3)), " (and %d more)" % (bad.size() - 3) if bad.size() > 3 else "", fix],
		{"mismatches": bad.slice(0, 10)})


## [found, value, where-or-why] for a path of keys and indexes.
func at(d, path: Array) -> Array:
	var cur = d
	var where := "loaded"
	for k in path:
		if cur is Dictionary:
			if not cur.has(k):
				var also := ""
				if k is int and cur.has(str(k)):
					also = " (it has the String key \"%d\" instead)" % k
				return [false, null, "%s has no key %s%s" % [where, key(k), also]]
			cur = cur[k]
		elif cur is Array:
			if not (k is int) or k >= cur.size():
				return [false, null, "%s has only %d items" % [where, cur.size()]]
			cur = cur[k]
		else:
			return [false, null, "%s is %s, not a Dictionary or Array" % [where, desc(cur)]]
		where += "[%s]" % key(k)
	return [true, cur, where]


## Same type and same value (floats and vectors compared with is_equal_approx).
func same_value(a, b) -> bool:
	if typeof(a) != typeof(b):
		return false
	if a is float or a is Vector2 or a is Vector3:
		return a.is_equal_approx(b) if not (a is float) else is_equal_approx(a, b)
	if a is Dictionary or a is Array:
		return deep_equal(a, b)
	return a == b


func deep_equal(a, b) -> bool:
	if typeof(a) != typeof(b):
		return false
	if a is Dictionary:
		if a.size() != b.size():
			return false
		for k in a:
			if not b.has(k) or not same_value(a[k], b[k]):
				return false
		for k in b:
			if typeof(k) != typeof(_key_in(a, k)):
				return false
		return true
	if a is Array:
		if a.size() != b.size():
			return false
		for i in a.size():
			if not same_value(a[i], b[i]):
				return false
		return true
	return same_value(a, b)


func _key_in(d: Dictionary, k):
	for kk in d:
		if typeof(kk) == typeof(k) and kk == k:
			return kk
	return null


## Differences in shape (missing or extra keys, key types, array lengths, a container that became something else).
func shape_diff(want, got, where: String, out: Array) -> void:
	if want is Dictionary:
		if not (got is Dictionary):
			out.append("%s is %s, saved a Dictionary" % [where, desc(got)])
			return
		for k in want:
			if not got.has(k) or typeof(_key_in(got, k)) != typeof(k):
				var also := " (it has the String key \"%s\" instead)" % k if k is int and got.has(str(k)) else ""
				out.append("%s has no %s key %s%s" % [where, type_string(typeof(k)), key(k), also])
			else:
				shape_diff(want[k], got[k], "%s[%s]" % [where, key(k)], out)
		for k in got:
			if _key_in(want, k) == null:
				out.append("%s has an extra key %s (%s)" % [where, key(k), type_string(typeof(k))])
	elif want is Array:
		if not (got is Array):
			out.append("%s is %s, saved an Array" % [where, desc(got)])
			return
		if got.size() != want.size():
			out.append("%s has %d items, saved %d" % [where, got.size(), want.size()])
			return
		for i in want.size():
			shape_diff(want[i], got[i], "%s[%d]" % [where, i], out)


func key(k) -> String:
	return "\"%s\"" % k if k is String else str(k)


## A value and its type, for messages: 7 (int), 7.0 (float), "(128.5, -64.0)" (String).
func desc(v) -> String:
	if v == null:
		return "null"
	if v is String and v.begins_with("a coroutine"):
		return v
	var text := var_to_str(v).replace("\n", " ")
	if text.length() > 80:
		text = text.substr(0, 77) + "..."
	return "%s (%s)" % [text, type_string(typeof(v))]


func short(v) -> String:
	var text := var_to_str(v).replace("\n", " ")
	return text if text.length() <= 100 else text.substr(0, 97) + "..."


func _write(path: String, text: String) -> void:
	var f := FileAccess.open(path, FileAccess.WRITE)
	f.store_string(text)
	f.close()


## {path: md5} of the files in a folder and its subfolders (two levels; res://.godot is Godot's own and skipped).
func snapshot(base: String) -> Dictionary:
	var out := {}
	_scan(base, 0, out)
	return out


func _scan(dir_path: String, depth: int, out: Dictionary) -> void:
	var d := DirAccess.open(dir_path)
	if d == null:
		return
	for f in d.get_files():
		var p := dir_path.path_join(f)
		out[p] = FileAccess.get_md5(p)
	if depth >= 2:
		return
	for sub in d.get_directories():
		if dir_path == "res://" and sub.begins_with("."):
			continue
		_scan(dir_path.path_join(sub), depth + 1, out)


## Files that are new or different in `after`.
func changed(before: Dictionary, after: Dictionary) -> Array:
	var out: Array = []
	for p in after:
		if not before.has(p) or before[p] != after[p]:
			out.append(p)
	out.sort()
	return out
