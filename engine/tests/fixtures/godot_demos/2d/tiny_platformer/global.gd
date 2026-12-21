extends Node
## Keeps the score for the whole game. It is the project's autoload named Game.

var score: int = 0


func add_point() -> void:
	score += 1
