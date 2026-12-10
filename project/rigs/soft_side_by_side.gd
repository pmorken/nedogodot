extends NedoRig
## Phase 3 rig: upstream's squishy-ball scene twice, simulated on the CPU (left) and on the GPU
## (right), to compare them by eye: a 30 cm, 100 kPa ball tilted by (20, 0, 35) degrees dropped
## from 0.5 m onto the floor. They start identical and differ only by float rounding, so they
## bounce and settle alike but not identically. The whole scene runs at the CPU ball's pace.

const HELP := "Space: drop both again | B: swap the backends"
const SPACING := 0.4
const RADIUS := 0.15
const DROP_HEIGHT := 0.5

var _balls: Array[NedoSoftBody3D] = []


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.3, 0), 1.8)
	camera.yaw = 0.0
	camera.pitch = -0.3
	NedoRigUtil.add_hud(self, HELP)
	for side in [-1, 1]:
		var x: float = side * SPACING
		var ball := NedoSoftBody3D.new()
		ball.name = "CPU" if side < 0 else "GPU"
		ball.backend = NedoDeformable3D.BACKEND_CPU if side < 0 else NedoDeformable3D.BACKEND_GPU
		ball.shape = NedoSoftBody3D.SHAPE_BALL
		ball.radius = RADIUS
		ball.resolution = 6
		ball.surface_material = NedoRigUtil.solid_material(
			Color(0.85, 0.4, 0.3) if side < 0 else Color(0.3, 0.55, 0.9)
		)
		# Upstream's tilt (x, then y, then z), lowest point at the drop height.
		ball.basis = (
			Basis(Vector3.BACK, deg_to_rad(35.0))
			* Basis(Vector3.UP, 0.0)
			* Basis(Vector3.RIGHT, deg_to_rad(20.0))
		)
		ball.position = Vector3(x, DROP_HEIGHT + RADIUS, 0)
		add_child(ball)
		_balls.append(ball)
		var label := Label3D.new()
		label.position = Vector3(x, DROP_HEIGHT + 2.0 * RADIUS + 0.1, 0)
		label.font_size = 32
		label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		add_child(label)
		ball.set_meta("label", label)


func _process(_delta: float) -> void:
	for ball in _balls:
		var label: Label3D = ball.get_meta("label")
		label.text = "GPU" if ball.get_active_backend() == NedoDeformable3D.BACKEND_GPU else "CPU"


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_SPACE:
		for ball in _balls:
			ball.reset_simulation()
