extends Node
## A third common mistake: no check that the file exists. On the first start there is no save yet, FileAccess.open()
## returns null and the next call on it crashes load_game().

const DEFAULT_PATH := "user://savegame.save"


func save_game(data: Dictionary, path: String = DEFAULT_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	file.store_string(var_to_str(data))
	return true


func load_game(path: String = DEFAULT_PATH) -> Dictionary:
	var file := FileAccess.open(path, FileAccess.READ)
	var data = str_to_var(file.get_as_text())
	return data if data is Dictionary else {}
