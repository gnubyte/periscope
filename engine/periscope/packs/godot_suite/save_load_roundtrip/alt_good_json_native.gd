extends Node
## JSON can keep Godot types too, with JSON.from_native()/JSON.to_native() (they tag each value with its type).
## Plain JSON.stringify/parse_string would turn ints into floats and vectors into strings.

const DEFAULT_PATH := "user://savegame.json"


func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return false
	file.store_string(JSON.stringify(JSON.from_native(data)))
	return true


func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var json := JSON.new()
	if json.parse(FileAccess.get_file_as_string(path)) != OK:
		return {}
	var data: Variant = JSON.to_native(json.data)
	if data is Dictionary:
		return data
	return {}
