extends Node
## Binary save with FileAccess.store_var()/get_var(), which also keep every Godot type. A typed static API: callers
## can write SaveGame.save_game(...) without an instance, and the autoload works too.

const DEFAULT_PATH := "user://savegame.bin"


static func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return false
	file.store_var(data)
	return file.get_error() == OK


static func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null or file.get_length() < 4:
		return {}
	var data: Variant = file.get_var()
	if typeof(data) != TYPE_DICTIONARY:
		return {}
	return data
