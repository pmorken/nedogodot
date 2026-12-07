extends NedoRig
## Rig: a sheet hanging from its two top corners. Tests pins, pins following the node, wind
## (external acceleration) and a kinematic capsule sweeping through the cloth.

const HELP := "W: gusty wind | arrows / PgUp / PgDn: move the pins | C: swing capsule through the cloth"

var _cloth: NedoCloth3D
var _capsule: AnimatableBody3D
var _wind := false
var _swing := false
var _time := 0.0
var _swing_time := 0.0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_camera(self, Vector3(0, 0.8, 0), 2.4)
	NedoRigUtil.add_hud(self, HELP)

	var plane := PlaneMesh.new()
	plane.orientation = PlaneMesh.FACE_Z
	plane.size = Vector2(0.8, 0.8)
	plane.subdivide_width = 19
	plane.subdivide_depth = 19
	plane.material = NedoRigUtil.cloth_material(Color(0.8, 0.25, 0.3))
	_cloth = NedoCloth3D.new()
	_cloth.name = "Curtain"
	_cloth.cloth_mesh = plane
	_cloth.position = Vector3(0, 1.2, 0)
	_cloth.iterations = 6
	_cloth.pinned_vertices = _corner_indices(plane, 0.4)
	add_child(_cloth)

	_capsule = NedoRigUtil.add_capsule(self, 0.08, 0.9, Vector3(0, 1.0, -0.6))


## Render-vertex indices of the two top corners of a FACE_Z plane of half-size `half`.
func _corner_indices(plane: PlaneMesh, half: float) -> PackedInt32Array:
	var vertices: PackedVector3Array = plane.get_mesh_arrays()[Mesh.ARRAY_VERTEX]
	var result := PackedInt32Array()
	for i in vertices.size():
		var v := vertices[i]
		if absf(v.y - half) < 1e-4 and absf(absf(v.x) - half) < 1e-4:
			result.append(i)
	return result


func _physics_process(delta: float) -> void:
	_time += delta
	if _wind:
		var gust := 3.0 + 2.5 * sin(_time * 2.3) + 1.5 * sin(_time * 5.1)
		_cloth.external_acceleration = Vector3(0.6 * sin(_time * 0.7), 0, gust)
	else:
		_cloth.external_acceleration = Vector3.ZERO
	if _swing:
		_swing_time += delta
		_capsule.position.z = -0.6 * cos(_swing_time * 1.2)

	var move := Vector3.ZERO
	if Input.is_key_pressed(KEY_LEFT):
		move.x -= 1
	if Input.is_key_pressed(KEY_RIGHT):
		move.x += 1
	if Input.is_key_pressed(KEY_UP):
		move.z -= 1
	if Input.is_key_pressed(KEY_DOWN):
		move.z += 1
	if Input.is_key_pressed(KEY_PAGEUP):
		move.y += 1
	if Input.is_key_pressed(KEY_PAGEDOWN):
		move.y -= 1
	_cloth.position += move * 0.4 * delta


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_W:
			_wind = not _wind
		elif event.keycode == KEY_C:
			_swing = not _swing
