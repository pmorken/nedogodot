class_name NedoRig
extends Node
## Common rig behaviour: Esc returns to the rig launcher, R restarts the rig, B switches every
## NedoCloth3D / NedoSoftBody3D between the GPU and CPU backends, W between the pretrained weights (the simulation
## carries over in both cases).

const LAUNCHER := "res://rigs/rig_launcher.tscn"
## Upstream's pretrained checkpoints, converted (tools/reference/convert_weights.py).
const PRETRAINED_WEIGHTS := [
	"res://addons/nedogodot/weights/nedo_2026-12-05.nedow",
	"res://addons/nedogodot/weights/nedo_2026-12-08.nedow",
]


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_cancel"):
		get_tree().change_scene_to_file(LAUNCHER)
	elif event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_R:
		get_tree().reload_current_scene()
	elif event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_B:
		for node in find_children("*", "NedoDeformable3D", true, false):
			var body := node as NedoDeformable3D
			body.backend = (
				NedoDeformable3D.BACKEND_CPU
				if body.backend == NedoDeformable3D.BACKEND_GPU
				else NedoDeformable3D.BACKEND_GPU
			)
	elif event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_W:
		for node in find_children("*", "NedoDeformable3D", true, false):
			var body := node as NedoDeformable3D
			var next := (PRETRAINED_WEIGHTS.find(body.weights_path) + 1) % PRETRAINED_WEIGHTS.size()
			body.weights_path = PRETRAINED_WEIGHTS[next]
