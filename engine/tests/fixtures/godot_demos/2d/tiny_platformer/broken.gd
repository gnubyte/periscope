extends Node

# This line is Godot 3 on purpose: the test checks that Godot rejects it.
onready var label = $Label


func _ready():
	label.text = "hi"
