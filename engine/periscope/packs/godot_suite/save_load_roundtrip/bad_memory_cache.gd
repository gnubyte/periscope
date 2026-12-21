extends Node
## The mistake behind "it works until you restart the game": load_game() hands back the dictionary save_game() kept
## in memory, so while the game runs nothing ever reads the file, and the file itself is plain JSON (ints as floats,
## vectors as strings, int keys as strings). After a restart the game loads that lossy file.

const SAVE_PATH := "user://savegame.json"

var _last_saved := {}    # path -> the dictionary last saved there


func save_game(data: Dictionary, path: String = SAVE_PATH) -> bool:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return false
	file.store_string(JSON.stringify(data))
	file.close()
	_last_saved[path] = data.duplicate(true)
	return true


func load_game(path: String = SAVE_PATH) -> Dictionary:
	if _last_saved.has(path):
		return _last_saved[path].duplicate(true)
	if not FileAccess.file_exists(path):
		return {}
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	return data if data is Dictionary else {}
