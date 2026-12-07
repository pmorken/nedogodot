extends NedoRig
## Rig: a sheet dropped onto a sphere resting on the floor. The cloth, sphere and floor are
## authored in the .tscn (so the editor inspector/preview can be checked); this script only adds
## camera, light and HUD.

const HELP := "Space: pause / resume | I: toggle 4 / 12 iterations"


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_camera(self, Vector3(0, 0.2, 0), 1.8)
	NedoRigUtil.add_hud(self, HELP)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if event is InputEventKey and event.pressed and not event.echo:
		var cloth := $Cloth as NedoCloth3D
		if event.keycode == KEY_SPACE:
			cloth.simulating = not cloth.simulating
		elif event.keycode == KEY_I:
			cloth.iterations = 12 if cloth.iterations == 4 else 4
