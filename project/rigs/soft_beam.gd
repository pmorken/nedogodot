extends NedoRig
## Phase 3 rig: upstream's two banded beam demos as NedoSoftBody3D nodes built from script.
## Left: beam-stiffness-ratio, a 40 cm cantilever whose bands alternate 10 kPa (yellow) and 1 MPa
## (red). Right: beam-mass-ratio, a beam hanging from its top whose bands alternate 10 and
## 1000 kg/m^3 (red is heavy). Both use upstream's settings: dt 1/120 s, 15 iterations, damping 8,
## no Lame shift, no contact. The bands are painted with NedoTetMesh.vertex_colors.

const HELP := "Space: release both again | [ / ]: band stiffness ratio / x10 (left beam)"
const CELLS := Vector3i(16, 2, 2)
const CELL := 0.025
const BANDS := 8

var _stiff_ratio := 100.0
var _cantilever: NedoSoftBody3D
var _hanging: NedoSoftBody3D


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0.15, -0.15, 0.025), 1.1)
	camera.yaw = 0.15
	camera.pitch = -0.1
	NedoRigUtil.add_hud(self, HELP)
	_cantilever = _make_beam("Cantilever", false)
	_cantilever.position = Vector3(-0.2, 0.0, 0.0)
	_hanging = _make_beam("Hanging", true)
	_hanging.position = Vector3(0.35, 0.05, 0.0)
	_add_support(Vector3(-0.2 - 0.01, 0.025, 0.025), Vector3(0.02, 0.12, 0.12))
	_add_support(Vector3(0.35 + 0.025, 0.05 + 0.01, 0.025), Vector3(0.12, 0.02, 0.12))


## A 16 x 2 x 2-cell beam along +x (vertical: along -y), pinned at its x = 0 end.
func _make_beam(beam_name: String, vertical: bool) -> NedoSoftBody3D:
	var size := Vector3(CELLS.x, CELLS.y, CELLS.z) * CELL
	var mesh := NedoTetMesh.create_box(size, CELLS.x)
	# create_box centres the box; move it so the pinned end is at x = 0 (upstream's layout).
	var vertices := mesh.vertices
	for i in vertices.size():
		vertices[i] += size * 0.5
		if vertical:
			vertices[i] = Vector3(vertices[i].y, -vertices[i].x, vertices[i].z)
	mesh.vertices = vertices
	# Band of each tet from its centre along the beam (upstream: floor(x / band length) % 2).
	var tets := mesh.tets
	var band_length := CELLS.x * CELL / BANDS
	var values := PackedFloat32Array()
	for t in range(0, tets.size(), 4):
		var along := 0.0
		for c in 4:
			var p := vertices[tets[t + c]]
			along += (-p.y if vertical else p.x) / 4.0
		var heavy := int(floor(along / band_length)) % 2 == 1
		if vertical:
			values.append(1000.0 if heavy else 10.0)
		else:
			values.append(_stiff_ratio if heavy else 1.0)
	if vertical:
		mesh.tet_density = values
	else:
		mesh.tet_stiffness_scale = values
	var colors := PackedColorArray()
	for p in vertices:
		var band := int(floor(((-p.y if vertical else p.x) + 1e-4) / band_length)) % 2
		colors.append(Color(0.8, 0.22, 0.2) if band == 1 else Color(0.95, 0.85, 0.5))
	mesh.vertex_colors = colors

	var body := NedoSoftBody3D.new()
	body.name = beam_name
	body.tet_mesh = mesh
	body.shape = NedoSoftBody3D.SHAPE_TET_MESH
	body.material_preset = NedoSoftBody3D.PRESET_CUSTOM
	body.young_modulus = 1.0e5 if vertical else 1.0e4
	body.poisson_ratio = 0.3
	body.density = 1000.0
	body.lame_shift = false
	body.time_step = 1.0 / 120.0
	body.iterations = 15
	body.damping = 8.0
	body.self_collision = false
	body.collision_mask = 0
	body.surface_material = _band_material()
	# Upstream simulates each demo on its own (a shared solver would pool the network's step size).
	body.share_solver = false
	var root_end := AABB(Vector3(-0.001, -0.06, -0.001), Vector3(0.002, 0.07, 0.06))
	if vertical:
		root_end = AABB(Vector3(-0.001, -0.001, -0.001), Vector3(0.06, 0.002, 0.06))
	add_child(body)
	body.pin_vertices_in_box(root_end)
	body.set_meta("vertical", vertical)
	return body


func _band_material() -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.vertex_color_use_as_albedo = true
	material.roughness = 0.6
	return material


func _add_support(centre: Vector3, size: Vector3) -> void:
	var visual := MeshInstance3D.new()
	var box := BoxMesh.new()
	box.size = size
	box.material = NedoRigUtil.solid_material(Color(0.35, 0.36, 0.38))
	visual.mesh = box
	visual.position = centre
	add_child(visual)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_SPACE:
			_cantilever.reset_simulation()
			_hanging.reset_simulation()
		KEY_BRACKETLEFT, KEY_BRACKETRIGHT:
			_stiff_ratio = clampf(
				_stiff_ratio * (10.0 if event.keycode == KEY_BRACKETRIGHT else 0.1), 1.0, 1000.0
			)
			var old := _cantilever
			_cantilever = _make_beam("Cantilever", false)
			_cantilever.position = old.position
			old.queue_free()
