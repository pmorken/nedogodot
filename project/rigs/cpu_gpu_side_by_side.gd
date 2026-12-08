extends NedoRig
## Phase 2 rig: the same sheet dropped onto the same sphere twice, simulated on the CPU (left) and
## on the GPU (right), to compare them by eye. They start identical and differ only by float
## rounding, which the folds amplify over a few seconds, so the shapes stay similar but not equal.
## The whole scene runs at the CPU sheet's pace.

const HELP := "Space: drop both again | B: swap the backends"
const SPACING := 0.45

var _cloths: Array[NedoCloth3D] = []


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.2, 0), 1.3)
	camera.yaw = 0.0
	camera.pitch = -0.35
	NedoRigUtil.add_hud(self, HELP)
	for side in [-1, 1]:
		var x: float = side * SPACING
		NedoRigUtil.add_sphere(self, 0.15, Vector3(x, 0.15, 0))
		var plane := PlaneMesh.new()
		plane.size = Vector2(0.5, 0.5)
		plane.subdivide_width = 19
		plane.subdivide_depth = 19
		plane.material = NedoRigUtil.cloth_material(
			Color(0.85, 0.4, 0.3) if side < 0 else Color(0.3, 0.55, 0.9)
		)
		var cloth := NedoCloth3D.new()
		cloth.name = "CPU" if side < 0 else "GPU"
		cloth.backend = NedoCloth3D.BACKEND_CPU if side < 0 else NedoCloth3D.BACKEND_GPU
		cloth.cloth_mesh = plane
		cloth.iterations = 6
		cloth.position = Vector3(x, 0.45, 0)
		add_child(cloth)
		_cloths.append(cloth)
		var label := Label3D.new()
		label.text = "CPU" if side < 0 else "GPU"
		label.position = Vector3(x, 0.55, 0)
		label.font_size = 32
		label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		add_child(label)
		cloth.set_meta("label", label)


func _process(_delta: float) -> void:
	for cloth in _cloths:
		var label: Label3D = cloth.get_meta("label")
		label.text = "GPU" if cloth.get_active_backend() == NedoCloth3D.BACKEND_GPU else "CPU"


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_SPACE:
		for cloth in _cloths:
			cloth.reset_simulation()
