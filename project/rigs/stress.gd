extends NedoRig
## Phase 2 rig: a 1 m sheet dropped onto a sphere over the floor, at a resolution chosen with
## Up / Down (256 to 10,000 vertices). A graph shows the cloth's time per physics tick (GPU time on
## the GPU backend, CPU time on the CPU backend) and the frame time against the 60 fps budget.
## L logs one CSV row per physics tick to user:// (the path is shown while logging).

const HELP := "Up / Down: resolution | Space: drop again | L: start / stop CSV log"
## Grid sides (vertices per side); the PlaneMesh subdivisions are side - 2.
const SIDES := [16, 24, 32, 45, 55, 71, 100]
const START_SIDE := 2  # 32 x 32: light enough for the CPU backend and the headless rig test
const SHEET_SIZE := 1.0
const GRAPH_SAMPLES := 240
const GRAPH_MAX_MS := 40.0
const BUDGET_MS := 1000.0 / 60.0

var _side_index := START_SIDE
var _cloth: NedoCloth3D
var _graph: Control
var _info := Label.new()
var _cloth_ms := PackedFloat32Array()
var _frame_ms := PackedFloat32Array()
var _log: FileAccess
var _log_path := ""
var _log_start_ms := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_sphere(self, 0.25, Vector3(0, 0.25, 0))
	NedoRigUtil.add_camera(self, Vector3(0, 0.3, 0), 2.0)
	NedoRigUtil.add_hud(self, HELP)

	_cloth = NedoCloth3D.new()
	_cloth.name = "Sheet"
	_cloth.iterations = 5
	_cloth.position = Vector3(0, 0.6, 0)
	add_child(_cloth)
	_apply_resolution()

	var layer := CanvasLayer.new()
	_graph = Control.new()
	_graph.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	_graph.offset_top = -180
	_graph.offset_bottom = -12
	_graph.offset_left = 12
	_graph.offset_right = -12
	_graph.draw.connect(_draw_graph)
	layer.add_child(_graph)
	_info.position = Vector2(12, 170)
	_info.add_theme_font_size_override("font_size", 15)
	_info.add_theme_color_override("font_outline_color", Color.BLACK)
	_info.add_theme_constant_override("outline_size", 4)
	layer.add_child(_info)
	add_child(layer)


func _apply_resolution() -> void:
	var side: int = SIDES[_side_index]
	var plane := PlaneMesh.new()
	plane.size = Vector2(SHEET_SIZE, SHEET_SIZE)
	plane.subdivide_width = side - 2
	plane.subdivide_depth = side - 2
	plane.material = NedoRigUtil.cloth_material(Color(0.85, 0.75, 0.3))
	_cloth.cloth_mesh = plane
	_cloth.reset_simulation()
	_cloth_ms.clear()
	_frame_ms.clear()


func _process(delta: float) -> void:
	var stats := _cloth.get_last_step_stats()
	var gpu: bool = stats.get("backend", "CPU") == "GPU"
	var cloth_ms: float = stats.get("gpu_ms", 0.0) if gpu else stats.get("frame_ms", 0.0)
	_push(_cloth_ms, cloth_ms)
	_push(_frame_ms, delta * 1000.0)
	_graph.queue_redraw()
	var lines := PackedStringArray()
	(
		lines
		. append(
			(
				"resolution %d x %d (%d vertices), %d iterations x %d substeps"
				% [
					SIDES[_side_index],
					SIDES[_side_index],
					_cloth.get_simulated_vertex_count(),
					_cloth.iterations,
					stats.get("substeps", 0),
				]
			)
		)
	)
	lines.append(
		(
			"cloth %.2f ms per tick (%s), frame %.1f ms"
			% [cloth_ms, "GPU" if gpu else "CPU", delta * 1000.0]
		)
	)
	lines.append(
		"graph: cloth ms per tick (blue), frame ms (white), 16.7 ms budget (red), 40 ms top"
	)
	if _log != null:
		lines.append("logging to %s" % ProjectSettings.globalize_path(_log_path))
		_write_row(stats, delta)
	_info.text = "\n".join(lines)


func _push(samples: PackedFloat32Array, value: float) -> void:
	samples.append(value)
	if samples.size() > GRAPH_SAMPLES:
		samples.remove_at(0)


func _draw_graph() -> void:
	var size := _graph.size
	_graph.draw_rect(Rect2(Vector2.ZERO, size), Color(0, 0, 0, 0.45))
	var budget_y := size.y * (1.0 - BUDGET_MS / GRAPH_MAX_MS)
	_graph.draw_line(Vector2(0, budget_y), Vector2(size.x, budget_y), Color(0.9, 0.3, 0.3), 1.0)
	_draw_series(_frame_ms, Color(0.9, 0.9, 0.9, 0.8))
	_draw_series(_cloth_ms, Color(0.35, 0.65, 1.0))


func _draw_series(samples: PackedFloat32Array, color: Color) -> void:
	if samples.size() < 2:
		return
	var size := _graph.size
	var points := PackedVector2Array()
	for i in samples.size():
		var x := size.x * i / float(GRAPH_SAMPLES - 1)
		var y := size.y * (1.0 - clampf(samples[i] / GRAPH_MAX_MS, 0.0, 1.0))
		points.append(Vector2(x, y))
	_graph.draw_polyline(points, color, 2.0)


func _toggle_log() -> void:
	if _log != null:
		_log.close()
		_log = null
		print("stress log written: ", ProjectSettings.globalize_path(_log_path))
		return
	var stamp := Time.get_datetime_string_from_system().replace(":", "").replace("-", "")
	_log_path = "user://nedo_stress_%s.csv" % stamp.replace("T", "_")
	_log = FileAccess.open(_log_path, FileAccess.WRITE)
	if _log == null:
		push_warning("cannot write %s" % _log_path)
		return
	_log_start_ms = Time.get_ticks_msec()
	_log.store_line(
		(
			"time_s,backend,vertices,iterations,substeps,cloth_ms,record_ms,frame_ms,detections,"
			+ "truncated_vertices,vt_pairs,ee_pairs"
		)
	)


func _write_row(stats: Dictionary, delta: float) -> void:
	var gpu: bool = stats.get("backend", "CPU") == "GPU"
	(
		_log
		. store_line(
			(
				"%.3f,%s,%d,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d,%d"
				% [
					(Time.get_ticks_msec() - _log_start_ms) / 1000.0,
					stats.get("backend", "CPU"),
					_cloth.get_simulated_vertex_count(),
					_cloth.iterations,
					stats.get("substeps", 0),
					stats.get("gpu_ms", 0.0) if gpu else stats.get("frame_ms", 0.0),
					stats.get("frame_ms", 0.0),
					delta * 1000.0,
					stats.get("detections", 0),
					stats.get("truncated_vertices", 0),
					stats.get("vt_pairs", 0),
					stats.get("ee_pairs", 0),
				]
			)
		)
	)


func _exit_tree() -> void:
	if _log != null:
		_log.close()


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_UP:
			_side_index = mini(_side_index + 1, SIDES.size() - 1)
			_apply_resolution()
		KEY_DOWN:
			_side_index = maxi(_side_index - 1, 0)
			_apply_resolution()
		KEY_SPACE:
			_cloth.reset_simulation()
		KEY_L:
			_toggle_log()
