extends Area2D
## A coin that disappears when the player touches it, and says so with its signal.

## Emitted when the player picks the coin up.
signal collected


func _on_body_entered(body: Node2D) -> void:
	var player := body as TinyPlayer
	if player:
		collected.emit()
		queue_free()
