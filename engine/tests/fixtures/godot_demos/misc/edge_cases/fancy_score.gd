extends ScoreShower
## Shows the score with stars around it.


func decorate() -> void:
	text = "* " + text + " *"
