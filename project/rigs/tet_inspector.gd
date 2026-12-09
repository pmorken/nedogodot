extends NedoRig
## Phase 3 rig: the generated tet meshes (a Kuhn-split box, a ball mapped from a cube) as the solver
## sees them. Exploding shrinks every tet towards its centre, so the inside becomes visible; tets
## are coloured by volume relative to the mean (blue small, white average, orange large). Squash
## compresses the shape vertically and reports the Stable Neo-Hookean energy it would store.

const HELP := (
	"Tab: box / ball | Up / Down: resolution | Left / Right: explode | Q / A: squash"
	+ " | M: material | Esc: back"
)
const SHAPES := ["box", "ball"]
const SIZE := 0.3
const MATERIALS := [
	{"name": "soft (gel)", "young": 3.0e4, "poisson": 0.45},
	{"name": "medium", "young": 1.0e5, "poisson": 0.4},
	{"name": "stiff (rubber)", "young": 3.0e5, "poisson": 0.4},
]
## Kept outward-facing in tet order (upstream TetModelBuilder's local faces).
const TET_FACES := [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]

var _shape := 1
var _resolution := 6
var _explode := 0.0
var _squash := 0.0
var _material := 1
var _mesh_instance := MeshInstance3D.new()
var _label := Label.new()
var _last: Dictionary = {}


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_camera(self, Vector3.ZERO, 0.55)
	var material := StandardMaterial3D.new()
	material.vertex_color_use_as_albedo = true
	material.roughness = 0.7
	_mesh_instance.material_override = material
	add_child(_mesh_instance)
	var layer := CanvasLayer.new()
	_label.position = Vector2(12, 12)
	_label.add_theme_font_size_override("font_size", 15)
	_label.add_theme_color_override("font_outline_color", Color.BLACK)
	_label.add_theme_constant_override("outline_size", 4)
	layer.add_child(_label)
	add_child(layer)
	_rebuild()


func _rebuild() -> void:
	var m: Dictionary = MATERIALS[_material]
	_last = NedoDiagnostics.make_tet_mesh(
		SHAPES[_shape], _resolution, SIZE, m["young"], m["poisson"], true, _squash
	)
	if not _last["ok"]:
		_label.text = "make_tet_mesh failed: %s\n%s" % [_last["error"], HELP]
		_mesh_instance.mesh = null
		return
	var positions: PackedVector3Array = _last["squashed"]
	if _explode <= 0.0:
		_mesh_instance.mesh = _surface_mesh(positions, _last["faces"])
	else:
		_mesh_instance.mesh = _exploded_mesh(positions, _last["vertices"], _last["tets"])
	_label.text = "\n".join(_info_lines())


func _info_lines() -> PackedStringArray:
	var r := _last
	var m: Dictionary = MATERIALS[_material]
	var tets: int = r["tets"].size() / 4
	var lines := PackedStringArray()
	lines.append(HELP)
	(
		lines
		. append(
			(
				"%s, %d cells across: %d vertices (%d on the surface), %d tets, %d surface faces, %d graph edges"
				% [
					SHAPES[_shape],
					_resolution,
					r["vertices"].size(),
					r["surface_vertices"],
					tets,
					r["faces"].size() / 3,
					r["graph_edges"],
				]
			)
		)
	)
	var exact := pow(SIZE, 3) if _shape == 0 else 4.0 / 3.0 * PI * pow(SIZE / 2.0, 3)
	(
		lines
		. append(
			(
				"volume %.5f m^3 (exact %.5f, %+.1f%%); tet volumes %.3f .. %.3f cm^3; mass %.2f kg"
				% [
					r["volume"],
					exact,
					100.0 * (r["volume"] / exact - 1.0),
					r["min_tet_volume"] * 1e6,
					r["max_tet_volume"] * 1e6,
					r["mass"],
				]
			)
		)
	)
	lines.append(
		(
			"material %s: E %.0f kPa, Poisson %.2f -> mu %.1f kPa, lambda %.1f kPa (Lame-shifted)"
			% [m["name"], m["young"] / 1000.0, m["poisson"], r["mu"] / 1000.0, r["lambda"] / 1000.0]
		)
	)
	lines.append(
		(
			"squash %d%%: elastic energy %.3f J, largest vertex force %.2f N; explode %d%%"
			% [roundi(_squash * 100.0), r["energy"], r["max_force"], roundi(_explode * 100.0)]
		)
	)
	return lines


## Boundary faces (outward, counter-clockwise seen from outside) as a lit mesh. Godot's front faces
## are clockwise, so each triangle is emitted as (a, c, b).
func _surface_mesh(positions: PackedVector3Array, faces: PackedInt32Array) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for f in range(0, faces.size(), 3):
		_triangle(
			st,
			positions[faces[f]],
			positions[faces[f + 1]],
			positions[faces[f + 2]],
			Color(0.9, 0.8, 0.5)
		)
	return st.commit()


func _exploded_mesh(
	positions: PackedVector3Array, rest: PackedVector3Array, tets: PackedInt32Array
) -> ArrayMesh:
	var count := tets.size() / 4
	var volumes := PackedFloat32Array()
	volumes.resize(count)
	var mean := 0.0
	for t in count:
		var a := rest[tets[4 * t]]
		volumes[t] = (
			(rest[tets[4 * t + 1]] - a).dot(
				(rest[tets[4 * t + 2]] - a).cross(rest[tets[4 * t + 3]] - a)
			)
			/ 6.0
		)
		mean += volumes[t] / count
	var keep := 1.0 - _explode
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for t in count:
		var corners: Array[Vector3] = []
		var centre := Vector3.ZERO
		for c in 4:
			corners.append(positions[tets[4 * t + c]])
			centre += corners[c] / 4.0
		for c in 4:
			corners[c] = centre + (corners[c] - centre) * keep
		var color := _volume_color(volumes[t] / mean)
		for f in TET_FACES:
			_triangle(st, corners[f[0]], corners[f[1]], corners[f[2]], color)
	return st.commit()


static func _volume_color(ratio: float) -> Color:
	var white := Color(0.95, 0.95, 0.95)
	if ratio < 1.0:
		return Color(0.2, 0.45, 1.0).lerp(white, clampf(ratio, 0.0, 1.0))
	return white.lerp(Color(1.0, 0.55, 0.15), clampf(ratio - 1.0, 0.0, 1.0))


static func _triangle(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, color: Color) -> void:
	var normal := (b - a).cross(c - a).normalized()
	for p in [a, c, b]:
		st.set_color(color)
		st.set_normal(normal)
		st.add_vertex(p)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed):
		return
	match event.keycode:
		KEY_TAB:
			if not event.echo:
				_shape = (_shape + 1) % SHAPES.size()
		KEY_UP:
			_resolution = mini(_resolution + (2 if _shape == 1 else 1), 24)
		KEY_DOWN:
			_resolution = maxi(_resolution - (2 if _shape == 1 else 1), 1 if _shape == 0 else 2)
		KEY_RIGHT:
			_explode = minf(_explode + 0.1, 0.8)
		KEY_LEFT:
			_explode = maxf(_explode - 0.1, 0.0)
		KEY_Q:
			_squash = minf(_squash + 0.05, 0.5)
		KEY_A:
			_squash = maxf(_squash - 0.05, 0.0)
		KEY_M:
			if not event.echo:
				_material = (_material + 1) % MATERIALS.size()
		_:
			return
	if _shape == 1:
		_resolution = maxi(_resolution + _resolution % 2, 2)  # the ball needs an even resolution
	_rebuild()
