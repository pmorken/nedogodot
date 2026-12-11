extends NedoRig
## Phase 4 rig: grab and pull with the mouse (NedoGrabber, which every rig has). A 55 x 55 curtain
## (3025 vertices, the exit check: 60 fps while pulling it on the GPU) hangs from its top edge,
## and a gel ball and a soft rubber cube lie on the floor. K switches the curtain's pins between
## hard and compliant (pin_stiffness): compliant pins give a little when the curtain is pulled.
## The curtain keeps the cloth defaults (fast), so it does not collide with the soft bodies (the
## Output says so if they are pulled into each other); the ball and the cube share a solver.

const HELP := "Left drag: grab and pull | K: hard / compliant pins | Space: reset"
const PIN_STIFFNESS := 30.0

var _curtain: NedoCloth3D
var _bodies: Array[NedoDeformable3D] = []


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.6, 0), 2.6)
	camera.pitch = -0.25
	NedoRigUtil.add_hud(self, HELP)

	var plane := PlaneMesh.new()
	plane.orientation = PlaneMesh.FACE_Z
	plane.size = Vector2(1.0, 1.0)
	plane.subdivide_width = 53
	plane.subdivide_depth = 53
	plane.material = NedoRigUtil.cloth_material(Color(0.3, 0.55, 0.85))
	_curtain = NedoCloth3D.new()
	_curtain.name = "Curtain"
	_curtain.cloth_mesh = plane
	_curtain.iterations = 6
	_curtain.position = Vector3(-0.3, 1.2, 0)
	_curtain.pin_vertices_in_box(AABB(Vector3(-0.6, 0.49, -0.01), Vector3(1.2, 0.02, 0.02)))
	add_child(_curtain)
	_bodies.append(_curtain)

	var ball := NedoSoftBody3D.new()
	ball.name = "GelBall"
	ball.shape = NedoSoftBody3D.SHAPE_BALL
	ball.radius = 0.12
	ball.resolution = 6
	ball.material_preset = NedoSoftBody3D.PRESET_GEL
	ball.damping = 2.0
	ball.surface_material = NedoRigUtil.solid_material(Color(0.95, 0.55, 0.3))
	ball.position = Vector3(0.55, 0.121, 0.2)
	add_child(ball)
	_bodies.append(ball)

	var cube := NedoSoftBody3D.new()
	cube.name = "RubberCube"
	cube.shape = NedoSoftBody3D.SHAPE_BOX
	cube.size = Vector3(0.2, 0.2, 0.2)
	cube.resolution = 6
	cube.material_preset = NedoSoftBody3D.PRESET_SOFT_RUBBER
	# The gel's Poisson's ratio (soft rubber's is 0.4): bodies whose ratios differ cannot share a
	# solver, and sharing one with the ball costs about as much as the ball alone.
	cube.poisson_ratio = 0.45
	cube.damping = 2.0
	cube.surface_material = NedoRigUtil.solid_material(Color(0.45, 0.8, 0.4))
	cube.position = Vector3(0.95, 0.101, -0.1)
	add_child(cube)
	_bodies.append(cube)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_K:
			_curtain.pin_stiffness = PIN_STIFFNESS if _curtain.pin_stiffness == 0.0 else 0.0
		KEY_SPACE:
			for body in _bodies:
				body.reset_simulation()
