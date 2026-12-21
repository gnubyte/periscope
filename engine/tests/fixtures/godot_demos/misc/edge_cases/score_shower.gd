@abstract
class_name ScoreShower
extends Label
## A label that shows the score the Game autoload keeps; each subclass says how to decorate it.


func _process(_delta: float) -> void:
	text = "Score: %d" % Game.score
	decorate()


@abstract func decorate() -> void
