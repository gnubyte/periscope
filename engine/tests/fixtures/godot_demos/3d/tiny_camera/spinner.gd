# Copyright (c) 2021 Example Person
# SPDX-License-Identifier: MIT
extends Node3D
## Spins the node around the Y axis at a steady rate, whatever the frame rate.

@export var degrees_per_second := 90.0


func _process(delta: float) -> void:
	rotate_y(deg_to_rad(degrees_per_second) * delta)
