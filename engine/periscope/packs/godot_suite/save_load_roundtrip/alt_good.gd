extends Node
## The same with ConfigFile: it writes an INI-like text file and keeps Godot types (it uses var_to_str inside).

const DEFAULT_PATH := "user://savegame.cfg"
const SECTION := "save"


func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var config := ConfigFile.new()
	config.set_value(SECTION, "data", data)
	return config.save(path) == OK


func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	var config := ConfigFile.new()
	if config.load(path) != OK:
		return {}
	var data: Variant = config.get_value(SECTION, "data", {})
	return data if data is Dictionary else {}
