extends Node3D

const CRATE := preload("res://crate.tscn")


func spawn() -> void:
	var crate: Node3D = CRATE.instantiate()
	add_child(crate)
