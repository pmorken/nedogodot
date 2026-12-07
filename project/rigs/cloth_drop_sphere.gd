extends NedoRig
## Rig: a sheet dropped onto a sphere resting on the floor. The cloth, sphere and floor are
## authored in the .tscn (so the editor inspector/preview can be checked); this script only adds
## camera, light and HUD.

const HELP := "Space: pause / resume | I: cycle 4 / 6 / 12 iterations and restart the drop"
## Cycled by I. The drop restarts in place: R reloads the scene, which would restore the default.
const ITERATION_CHOICES: Array[int] = [4, 6, 12]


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
			var next := (ITERATION_CHOICES.find(cloth.iterations) + 1) % ITERATION_CHOICES.size()
			cloth.iterations = ITERATION_CHOICES[next]
			cloth.reset_simulation()
