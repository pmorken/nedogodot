class_name NedoRig
extends Node
## Common rig behaviour: Esc returns to the rig launcher, R restarts the rig, B switches every
## NedoCloth3D between the GPU and CPU backends (the simulation carries over).

const LAUNCHER := "res://rigs/rig_launcher.tscn"


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_cancel"):
		get_tree().change_scene_to_file(LAUNCHER)
	elif event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_R:
		get_tree().reload_current_scene()
	elif event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_B:
		for node in find_children("*", "NedoCloth3D", true, false):
			var cloth := node as NedoCloth3D
			cloth.backend = (
				NedoCloth3D.BACKEND_CPU
				if cloth.backend == NedoCloth3D.BACKEND_GPU
				else NedoCloth3D.BACKEND_GPU
			)
