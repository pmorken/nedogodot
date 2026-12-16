extends NedoRig
## Phase 3 rig: soft balls (upstream's squishy-ball material, 10 cm radius) dropped into a tray, in
## layers of up to 16. Up / Down choose how many (1 to 64), Left / Right the resolution. G switches
## the bodies between one shared solver (the default: they collide with each other, and on the GPU
## the group costs about as much as one body) and a solver each (they pass through each other).
## A graph shows the bodies' time per physics tick (GPU time on the GPU backend, CPU recording /
## solving time on the CPU) and the frame time against the 60 fps budget. L logs one CSV row per
## frame to user://.

const HELP := (
	"Up / Down: bodies | Left / Right: resolution | G: shared / separate solvers | Space: drop again"
	+ " | L: CSV log"
)
const COUNTS := [1, 2, 4, 8, 16, 32, 64]
const START_COUNT := 2  # 4 bodies: light enough for the CPU backend and the headless rig test
const RESOLUTIONS := [4, 6, 8]
const START_RESOLUTION := 0
const RADIUS := 0.1
const SPACING := 0.24
const PER_ROW := 4
const TRAY := 1.1  # inner side of the tray
const GRAPH_SAMPLES := 240
const GRAPH_MAX_MS := 40.0
const BUDGET_MS := 1000.0 / 60.0
const COUNT_INTERVAL := 60  # frames between intersection / inverted-tet counts (they read back)

var _count_index := START_COUNT
var _resolution_index := START_RESOLUTION
var _shared := true
var _bodies: Array[NedoSoftBody3D] = []
var _graph: Control
var _info := Label.new()
var _body_ms := PackedFloat32Array()
var _frame_ms := PackedFloat32Array()
var _frame := 0
var _intersections := 0
var _inverted := 0
var _log: FileAccess
var _log_path := ""
var _log_start_ms := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	_add_tray()
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.25, 0), 2.2)
	camera.pitch = -0.6

	var layer := CanvasLayer.new()
	_graph = Control.new()
	_graph.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	_graph.offset_top = -180
	_graph.offset_bottom = -12
	_graph.offset_left = 12
	_graph.offset_right = -12
	_graph.draw.connect(_draw_graph)
	layer.add_child(_graph)
	_info.position = Vector2(12, 8)
	_info.add_theme_font_size_override("font_size", 15)
	_info.add_theme_color_override("font_outline_color", Color.BLACK)
	_info.add_theme_constant_override("outline_size", 4)
	layer.add_child(_info)
	add_child(layer)
	_spawn()


## Four walls around the floor, so the balls pile up instead of rolling away.
func _add_tray() -> void:
	var wall_height := 0.3
	for i in 4:
		var along_x := i < 2
		var side := -1.0 if i % 2 == 0 else 1.0
		var size := (
			Vector3(TRAY + 0.1, wall_height, 0.05)
			if along_x
			else Vector3(0.05, wall_height, TRAY + 0.1)
		)
		var centre := (
			Vector3(0, wall_height / 2, side * (TRAY / 2 + 0.025))
			if along_x
			else Vector3(side * (TRAY / 2 + 0.025), wall_height / 2, 0)
		)
		var body := StaticBody3D.new()
		body.position = centre
		var shape := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = size
		shape.shape = box
		body.add_child(shape)
		var visual := MeshInstance3D.new()
		var mesh := BoxMesh.new()
		mesh.size = size
		mesh.material = NedoRigUtil.solid_material(Color(0.35, 0.36, 0.38, 0.5))
		visual.mesh = mesh
		body.add_child(visual)
		add_child(body)


func _spawn() -> void:
	for body in _bodies:
		body.free()
	_bodies.clear()
	var count: int = COUNTS[_count_index]
	var palette := [
		Color(0.95, 0.55, 0.3),
		Color(0.35, 0.6, 0.95),
		Color(0.45, 0.8, 0.4),
		Color(0.9, 0.4, 0.6),
		Color(0.95, 0.8, 0.3),
	]
	var per_layer := PER_ROW * PER_ROW
	for i in count:
		var layer := i / per_layer
		var row := (i % per_layer) / PER_ROW
		var column := i % PER_ROW
		var body := NedoSoftBody3D.new()
		body.name = "Ball%d" % i
		body.shape = NedoSoftBody3D.SHAPE_BALL
		body.radius = RADIUS
		body.resolution = RESOLUTIONS[_resolution_index]
		body.share_solver = _shared
		# Bottom balls get crushed under the pile; at 4 cells two filter rings let them fold.
		body.self_contact_filter_rings = 1
		body.surface_material = NedoRigUtil.solid_material(palette[i % palette.size()])
		# Odd layers are offset by half a cell, so the balls land on the gaps below.
		var offset := SPACING * 0.5 if layer % 2 == 1 else 0.0
		body.position = Vector3(
			(column - (PER_ROW - 1) / 2.0) * SPACING + offset,
			0.25 + layer * (2.0 * RADIUS + 0.06),
			(row - (PER_ROW - 1) / 2.0) * SPACING + offset
		)
		add_child(body)
		_bodies.append(body)
	_body_ms.clear()
	_frame_ms.clear()
	_intersections = 0
	_inverted = 0


## Sums a value over the solvers (shared bodies report their group's numbers each; a parked body's
## are from before it was parked).
func _sum_over_groups(key: String) -> float:
	var seen := {}
	var total := 0.0
	for body in _bodies:
		var stats := body.get_last_step_stats()
		if stats.get("parked", false):
			continue
		var group: int = stats.get("group_id", body.get_instance_id())
		if seen.has(group):
			continue
		seen[group] = true
		total += float(stats.get(key, 0.0))
	return total


func _group_count() -> int:
	var seen := {}
	for body in _bodies:
		seen[body.get_last_step_stats().get("group_id", body.get_instance_id())] = true
	return seen.size()


func _process(delta: float) -> void:
	_frame += 1
	if _bodies.is_empty():
		return
	var stats := _bodies[0].get_last_step_stats()
	var parked := 0
	for body in _bodies:
		if body.get_last_step_stats().get("parked", false):
			parked += 1
		else:
			stats = body.get_last_step_stats()
	var gpu: bool = stats.get("backend", "CPU") == "GPU"
	var body_ms := _sum_over_groups("gpu_ms" if gpu else "frame_ms")
	_push(_body_ms, body_ms)
	_push(_frame_ms, delta * 1000.0)
	_graph.queue_redraw()
	if _frame % COUNT_INTERVAL == 0:
		_intersections = 0
		_inverted = 0
		for body in _bodies:
			_intersections += body.count_self_intersections()
			_inverted += body.count_inverted_tets()
	var vertices := 0
	for body in _bodies:
		vertices += body.get_simulated_vertex_count()
	var lines := PackedStringArray()
	lines.append(
		(
			"FPS %d   (Esc: back to launcher, R: restart, B: GPU / CPU, W: weights)"
			% Engine.get_frames_per_second()
		)
	)
	(
		lines
		. append(
			(
				(
					"%d bodies (%d parked) of resolution %d (%d vertices in all) in %d %s, %d"
					+ " iterations x %d substeps"
				)
				% [
					_bodies.size(),
					parked,
					RESOLUTIONS[_resolution_index],
					vertices,
					_group_count(),
					"solver" if _group_count() == 1 else "solvers",
					stats.get("iterations", 0),
					stats.get("substeps", 0),
				]
			)
		)
	)
	(
		lines
		. append(
			(
				(
					"bodies %.2f ms per tick (%s, %s), frame %.1f ms | detections %d | intersections %d,"
					+ " inverted tets %d"
				)
				% [
					body_ms,
					"GPU" if gpu else "CPU",
					"shared" if _shared else "separate",
					delta * 1000.0,
					int(_sum_over_groups("detections")),
					_intersections,
					_inverted,
				]
			)
		)
	)
	lines.append(
		"graph: bodies ms per tick (blue), frame ms (white), 16.7 ms budget (red), 40 ms top"
	)
	if _log != null:
		lines.append("logging to %s" % ProjectSettings.globalize_path(_log_path))
		_write_row(gpu, body_ms, vertices, delta)
	lines.append(HELP)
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
	_draw_series(_body_ms, Color(0.35, 0.65, 1.0))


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
		print("soft stress log written: ", ProjectSettings.globalize_path(_log_path))
		return
	var stamp := Time.get_datetime_string_from_system().replace(":", "").replace("-", "")
	_log_path = "user://nedo_soft_stress_%s.csv" % stamp.replace("T", "_")
	_log = FileAccess.open(_log_path, FileAccess.WRITE)
	if _log == null:
		push_warning("cannot write %s" % _log_path)
		return
	_log_start_ms = Time.get_ticks_msec()
	_log.store_line(
		"time_s,backend,shared,bodies,solvers,vertices,resolution,body_ms,frame_ms,detections"
	)


func _write_row(gpu: bool, body_ms: float, vertices: int, delta: float) -> void:
	(
		_log
		. store_line(
			(
				"%.3f,%s,%s,%d,%d,%d,%d,%.3f,%.3f,%d"
				% [
					(Time.get_ticks_msec() - _log_start_ms) / 1000.0,
					"GPU" if gpu else "CPU",
					"shared" if _shared else "separate",
					_bodies.size(),
					_group_count(),
					vertices,
					RESOLUTIONS[_resolution_index],
					body_ms,
					delta * 1000.0,
					int(_sum_over_groups("detections")),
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
			_count_index = mini(_count_index + 1, COUNTS.size() - 1)
			_spawn()
		KEY_DOWN:
			_count_index = maxi(_count_index - 1, 0)
			_spawn()
		KEY_RIGHT:
			_resolution_index = mini(_resolution_index + 1, RESOLUTIONS.size() - 1)
			_spawn()
		KEY_LEFT:
			_resolution_index = maxi(_resolution_index - 1, 0)
			_spawn()
		KEY_G:
			_shared = not _shared
			for body in _bodies:
				body.share_solver = _shared
		KEY_SPACE:
			_spawn()
		KEY_L:
			_toggle_log()
