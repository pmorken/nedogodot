extends SceneTree
## Phase 7 exit: the grab with real frames on the GPU backend. The dancing character (its garments'
## 1 cm grab_reach), the dress grabbed at the front of the hips and the vest at the back, each
## dragged four ways (test_character.gd's cases: 1.5 m sideways at 2 m/s, 1 m up and out in 3
## ticks, 60 cm up in 20, 50 cm back through the body in 40), held half a second, let go and left
## 1.5 s: the worst speed and GPU ms per tick from the grab to the end, the speed over the last
## half second, and the worst crossings (body, between the garments) sampled every 10 ticks;
## first the dance left alone for the same time, for comparison. Then Interactive Pull's curtain
## (the default 5 cm reach) shaken 50 cm side to side at 3 Hz for 4 s (the worst speed, GPU ms and
## edge stretch) and its gel ball lifted 0.5 m (its lowest point after 2 s).
##   godot --path project -s res://measure/grab.gd   (windowed: GPU; about a minute)

const SETTLE := 2.0  # the T-pose, the blend, into the dance
const CASES := [
	["1.5 m sideways, 2 m/s", Vector3(1.0, 0.0, 0.0), 1.5, 45],
	["1 m up and out, 3 ticks", Vector3(0.7, 0.2, 0.7), 1.0, 3],
	["60 cm up, 20 ticks", Vector3(0.0, 0.7, 0.7), 0.6, 20],
	["50 cm through, 40 ticks", Vector3(0.0, 0.0, -1.0), 0.5, 40],
]

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	var camera := Camera3D.new()
	camera.position = Vector3(0, 1.0, 2.6)
	root.add_child(camera)
	print(
		"garment  drag                      worst m/s  end m/s  GPU ms/tick (mean / max)  body  garments"
	)
	await _character_case("none", [])
	for garment in ["dress", "vest"]:
		for c in CASES:
			await _character_case(garment, c)
	await _curtain()
	await _ball()
	quit()


func _character_case(garment: String, c: Array) -> void:
	var character := NedoCharacter.new()
	root.add_child(character)
	for i in int(SETTLE * 60):
		await physics_frame
	var cloth: NedoCloth3D = character.vest if garment == "vest" else character.dress
	var ticks := 0
	var label := "(left alone)"
	if garment != "none":
		if garment == "vest":
			cloth.grab(Vector3(0.0, 1.25, -2.0), Vector3(0, 0, 1))
		else:
			cloth.grab(Vector3(0.0, 0.8, 2.0), Vector3(0, 0, -1))
		for i in 20:
			if not cloth.is_grab_pending():
				break
			await physics_frame
		if not cloth.is_grabbed():
			print("%-7s  %-24s  missed" % [garment, c[0]])
			character.queue_free()
			await physics_frame
			return
		ticks = c[3]
		label = c[0]
	var start := cloth.get_grab_point() if garment != "none" else Vector3.ZERO
	var worst := 0.0
	var end_speed := 0.0
	var gpu := 0.0
	var gpu_max := 0.0
	var samples := 0
	var crossings := [0, 0]
	var total := ticks + 30 + 90
	for i in total:
		if garment != "none" and i < ticks + 30:
			var direction: Vector3 = c[1].normalized()
			cloth.drag_to(start + direction * c[2] * minf(1.0, float(i + 1) / ticks))
		elif garment != "none" and i == ticks + 30:
			cloth.release()
		await physics_frame
		var stats := character.dress.get_last_step_stats()
		var speed: float = stats.get("max_speed", 0.0)
		worst = maxf(worst, speed)
		if i >= total - 30:
			end_speed = maxf(end_speed, speed)
		if stats.has("gpu_ms"):
			gpu += stats["gpu_ms"]
			gpu_max = maxf(gpu_max, stats["gpu_ms"])
			samples += 1
		if i % 10 == 9:
			crossings[0] = maxi(crossings[0], character.body_crossings())
			crossings[1] = maxi(crossings[1], character.garment_crossings())
	print(
		(
			"%-7s  %-24s  %9.1f  %7.1f  %11.1f / %5.1f         %4d  %8d"
			% [
				garment,
				label,
				worst,
				end_speed,
				gpu / maxi(samples, 1),
				gpu_max,
				crossings[0],
				crossings[1],
			]
		)
	)
	character.queue_free()
	await physics_frame


func _curtain() -> void:
	var plane := PlaneMesh.new()
	plane.orientation = PlaneMesh.FACE_Z
	plane.size = Vector2(1.0, 1.0)
	plane.subdivide_width = 53
	plane.subdivide_depth = 53
	var curtain := NedoCloth3D.new()
	curtain.cloth_mesh = plane
	curtain.iterations = 6
	curtain.position = Vector3(-0.3, 1.2, 0)
	curtain.pin_vertices_in_box(AABB(Vector3(-0.6, 0.49, -0.01), Vector3(1.2, 0.02, 0.02)))
	root.add_child(curtain)
	for i in 60:
		await physics_frame
	curtain.grab(Vector3(-0.3, 1.0, 2.0), Vector3(0, 0, -1))
	for i in 20:
		if not curtain.is_grab_pending():
			break
		await physics_frame
	if not curtain.is_grabbed():
		print("curtain: missed")
		curtain.queue_free()
		return
	var start := curtain.get_grab_point()
	var worst := 0.0
	var gpu := 0.0
	var gpu_max := 0.0
	var samples := 0
	var stretch := 0.0
	for i in 240:
		curtain.drag_to(start + Vector3(0.5 * sin(TAU * 3.0 * i / 60.0), 0, 0))
		await physics_frame
		var stats := curtain.get_last_step_stats()
		worst = maxf(worst, stats.get("max_speed", 0.0))
		if stats.has("gpu_ms"):
			gpu += stats["gpu_ms"]
			gpu_max = maxf(gpu_max, stats["gpu_ms"])
			samples += 1
		if i % 6 == 5:
			var positions := curtain.get_simulated_positions()
			for row in 55:
				for k in 54:
					var edge := positions[row * 55 + k + 1] - positions[row * 55 + k]
					stretch = maxf(stretch, edge.length() * 54.0)
	print(
		(
			"curtain shaken 50 cm at 3 Hz (reach %.2f m): worst %.1f m/s, GPU %.1f / %.1f ms, edges up to %.2f times"
			% [curtain.grab_reach, worst, gpu / maxi(samples, 1), gpu_max, stretch]
		)
	)
	curtain.queue_free()
	await physics_frame


func _ball() -> void:
	var floor := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	floor.add_child(shape)
	root.add_child(floor)
	var ball := NedoSoftBody3D.new()
	ball.shape = NedoSoftBody3D.SHAPE_BALL
	ball.radius = 0.12
	ball.resolution = 6
	ball.material_preset = NedoSoftBody3D.PRESET_GEL
	ball.damping = 2.0
	ball.position = Vector3(0, 0.121, 0)
	root.add_child(ball)
	for i in 30:
		await physics_frame
	ball.grab(Vector3(0, 1, 0), Vector3.DOWN)
	for i in 20:
		if not ball.is_grab_pending():
			break
		await physics_frame
	var start := ball.get_grab_point()
	for i in 120:
		ball.drag_to(start + Vector3(0, 0.5 * minf(1.0, (i + 1) / 30.0), 0))
		await physics_frame
	var lowest := INF
	for p in ball.get_simulated_positions():
		lowest = minf(lowest, p.y)
	print(
		(
			"gel ball lifted 0.5 m (reach %.2f m): lowest point %.3f m after 2 s, inverted tets %d"
			% [ball.grab_reach, lowest, ball.count_inverted_tets()]
		)
	)
	ball.queue_free()
	floor.queue_free()
