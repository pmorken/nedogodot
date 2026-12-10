extends NedoRig
## Phase 4 rig: a sheet of cloth dropped onto two soft gel balls. With matched solver settings
## (copy_solver_settings) the cloth and the balls share one solver and collide: the sheet drapes
## over the balls and dents them. M switches the sheet to the cloth defaults: the solvers differ,
## the sheet falls through the balls, and the Output shows a warning naming the settings that differ.

const HELP := "Space: drop again | M: matched / default cloth settings"
const BALL_RADIUS := 0.15

var _matched := true
var _balls: Array[NedoSoftBody3D] = []
var _cloth: NedoCloth3D


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.2, 0), 1.6)
	camera.pitch = -0.4
	NedoRigUtil.add_hud(self, HELP)
	for x in [-0.2, 0.2]:
		var ball := NedoSoftBody3D.new()
		ball.name = "Ball%s" % ("Left" if x < 0.0 else "Right")
		ball.shape = NedoSoftBody3D.SHAPE_BALL
		ball.radius = BALL_RADIUS
		ball.resolution = 6
		ball.material_preset = NedoSoftBody3D.PRESET_GEL
		ball.damping = 2.0
		# One filter ring: with two, the coarse sheet (2.7 cm cells) can fold into itself where it
		# drapes, inside the pairs the filter excludes. The sheet copies this setting.
		ball.self_contact_filter_rings = 1
		ball.surface_material = NedoRigUtil.solid_material(
			Color(0.95, 0.55, 0.3) if x < 0.0 else Color(0.45, 0.8, 0.4)
		)
		ball.position = Vector3(x, BALL_RADIUS + 0.001, 0)
		add_child(ball)
		_balls.append(ball)
	_spawn_cloth()


func _spawn_cloth() -> void:
	if _cloth != null:
		_cloth.free()
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.8, 0.8)
	plane.subdivide_width = 30
	plane.subdivide_depth = 30
	plane.material = NedoRigUtil.cloth_material(Color(0.3, 0.5, 0.9))
	_cloth = NedoCloth3D.new()
	_cloth.name = "Sheet (matched)" if _matched else "Sheet (defaults)"
	_cloth.cloth_mesh = plane
	if _matched:
		_cloth.copy_solver_settings(_balls[0])
	_cloth.position = Vector3(0, 2.0 * BALL_RADIUS + 0.15, 0)
	add_child(_cloth)
	for ball in _balls:
		ball.reset_simulation()


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_SPACE:
			_spawn_cloth()
		KEY_M:
			_matched = not _matched
			_spawn_cloth()
