extends Node
## Saves a dictionary as Godot's own text format (var_to_str), which keeps every Godot type: ints stay ints, a
## Vector2 stays a Vector2, int keys stay ints. Missing or damaged files give an empty dictionary.

const DEFAULT_PATH := "user://savegame.save"


func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		push_warning("Couldn't write %s: %s" % [path, error_string(FileAccess.get_open_error())])
		return false
	file.store_string(var_to_str(data))
	file.close()
	return true


func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var data: Variant = str_to_var(FileAccess.get_file_as_string(path))
	if data is Dictionary:
		return data
	return {}
