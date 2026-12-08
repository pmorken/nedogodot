extends NedoRig
## Phase 2 chunk 4 rig: GPU contact detection and DAT on three stacked cloth layers that get a
## random jolt every frame. With DAT on, the layers may squeeze together but never pass through
## each other (intersections stay 0). D turns DAT off to show what it prevents.
## Not a physics simulation: the solver moves to the GPU in chunk 5.

const GRID := 40
const LAYERS := 3
const SPACING := 0.006
const LAYER_COLORS := [Color(0.85, 0.3, 0.3), Color(0.95, 0.8, 0.3), Color(0.3, 0.5, 0.9)]
const HELP := "D: DAT on / off | Up / Down: jolt size | Space: pause | C: clear max | R: restart"

var _demo := NedoGpuDatDemo.new()
var _mesh_instance := MeshInstance3D.new()
var _faces := PackedInt32Array()
var _colors := PackedColorArray()
var _label := Label.new()
var _use_dat := true
var _paused := false
var _amplitude := 0.002
var _max_intersections := 0
var _refreshes := 0
var _ready_ok := false


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	# Low and close to one corner, so the three layers show along the edges.
	var camera := NedoRigUtil.add_camera(self, Vector3(0.0, 0.006, 0.0), 0.15)
	camera.yaw = 3.93
	camera.pitch = -0.12
	var hud := CanvasLayer.new()
	_label.position = Vector2(12, 8)
	_label.add_theme_font_size_override("font_size", 15)
	_label.add_theme_color_override("font_outline_color", Color.BLACK)
	_label.add_theme_constant_override("outline_size", 4)
	hud.add_child(_label)
	add_child(hud)
	var material := NedoRigUtil.cloth_material(Color.WHITE)
	material.vertex_color_use_as_albedo = true
	_mesh_instance.material_override = material
	add_child(_mesh_instance)

	_ready_ok = _demo.setup(GRID, LAYERS, SPACING)
	if not _ready_ok:
		_label.text = "GPU DAT unavailable: %s" % _demo.get_last_error()
		return
	_faces = _demo.get_faces()
	var per_layer := _demo.get_vertex_count() / LAYERS
	for v in _demo.get_vertex_count():
		_colors.append(LAYER_COLORS[v / per_layer])


func _process(_delta: float) -> void:
	if not _ready_ok or _paused:
		return
	var r := _demo.step(_amplitude, _use_dat)
	if r.is_empty():
		_label.text = "step failed: %s" % _demo.get_last_error()
		_ready_ok = false
		return
	_max_intersections = max(_max_intersections, r["intersections"])
	_refreshes += 1 if r["refreshed"] else 0
	_rebuild_mesh(r["positions"], r["normals"])
	var lines := PackedStringArray()
	lines.append("FPS %d   (Esc: back to launcher)" % Engine.get_frames_per_second())
	lines.append(
		(
			"%d vertices in %d layers   DAT %s   jolt %.1f mm"
			% [_demo.get_vertex_count(), LAYERS, "ON" if _use_dat else "OFF", _amplitude * 1000.0]
		)
	)
	lines.append(
		(
			"pairs %d   truncated %d   detections %d   step %.2f ms (incl. readback)"
			% [r["pairs"], r["truncated"], _refreshes, r["step_ms"]]
		)
	)
	lines.append("intersections %d   max seen %d" % [r["intersections"], _max_intersections])
	lines.append(HELP)
	_label.text = "\n".join(lines)


func _rebuild_mesh(positions: PackedVector3Array, normals: PackedVector3Array) -> void:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = positions
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_COLOR] = _colors
	arrays[Mesh.ARRAY_INDEX] = _faces
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	_mesh_instance.mesh = mesh


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_D:
			_use_dat = not _use_dat
		KEY_UP:
			_amplitude = min(_amplitude * 1.5, 0.02)
		KEY_DOWN:
			_amplitude = max(_amplitude / 1.5, 0.0002)
		KEY_SPACE:
			_paused = not _paused
		KEY_C:
			_max_intersections = 0
