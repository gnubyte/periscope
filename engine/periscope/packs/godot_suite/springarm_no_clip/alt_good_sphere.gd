extends Node3D
## A SpringArm3D that casts a small sphere and leaves the Camera3D where it is in the tree: each physics frame the
## camera is put at the arm's hit length. The Player (the scene's owner) is excluded by its RID, so its capsule and
## backpack never count as obstacles.

var arm: SpringArm3D
@onready var camera: Camera3D = $Camera3D


func _ready() -> void:
	arm = SpringArm3D.new()
	var ball := SphereShape3D.new()
	ball.radius = 0.25
	arm.shape = ball
	arm.spring_length = 4.0
	arm.margin = 0.05
	add_child(arm)
	var body := owner as CollisionObject3D
	arm.add_excluded_object(body.get_rid())


func _physics_process(_delta: float) -> void:
	camera.position = Vector3(0, 0, arm.get_hit_length())
