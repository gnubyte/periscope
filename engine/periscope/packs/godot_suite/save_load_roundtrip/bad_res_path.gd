extends Node
## A second common mistake: the save goes to res://, the project folder. It works in the editor, but res:// is
## read-only in an exported game, so saving fails for players. Saves belong under user://.

const DEFAULT_PATH := "res://savegame.save"


func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return false
	file.store_string(var_to_str(data))
	return true


func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var data = str_to_var(FileAccess.get_file_as_string(path))
	return data if data is Dictionary else {}
