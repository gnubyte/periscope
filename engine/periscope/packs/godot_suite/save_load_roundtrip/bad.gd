extends Node
## The usual mistake: plain JSON. JSON.stringify writes every number as a JSON number (read back as float), turns
## Vector2/Vector3 into strings like "(128.5, -64.0)" and int keys into string keys, so a reloaded save has the
## wrong types: level 7 comes back as 7.0 and position as a String.

const DEFAULT_PATH := "user://savegame.json"


func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return false
	file.store_string(JSON.stringify(data))
	return true


func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	if data is Dictionary:
		return data
	return {}
