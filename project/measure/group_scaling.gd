extends SceneTree
## Phase 4 chunk 7, before per-body sleep: what would a sleeping body leaving its shared solver
## save, and what would the rebuild cost? For groups of N soft balls (343 vertices, 15 iterations,
## gate off: one moving body keeps the whole group iterating) resting apart on the floor:
##   start     wall ms from adding the N bodies to the next frame (their shared solver's build)
##   step      GPU ms per tick of the group (mean over MEASURE ticks)
##   rebuild   wall ms to rebuild the group's solver once one body leaves (the next member's
##             simulate_steps(0)), and the GPU ms of the first tick after
##   godot --path project -s res://measure/group_scaling.gd   (windowed: GPU)

const COUNTS := [1, 2, 4, 8, 16, 32, 64]
const SPACING := 0.3
const SETTLE := 120
const MEASURE := 60

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	var floor_body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	floor_body.add_child(shape)
	root.add_child(floor_body)
	var camera := Camera3D.new()
	camera.position = Vector3(1.2, 3, 4)
	root.add_child(camera)
	camera.look_at(Vector3(1.2, 0, 1.2))
	print(
		"bodies  vertices  start wall ms  step GPU ms  rebuild wall ms  first tick GPU ms  rebuilt vertices"
	)
	for count in COUNTS:
		var bodies: Array[NedoSoftBody3D] = []
		var added := Time.get_ticks_usec()
		for i in count:
			var ball := NedoSoftBody3D.new()
			ball.shape = NedoSoftBody3D.SHAPE_BALL
			ball.radius = 0.1
			ball.resolution = 6
			ball.can_sleep = false
			ball.convergence_tolerance = 0.0
			ball.position = Vector3((i % 8) * SPACING, 0.101, (i / 8) * SPACING)
			root.add_child(ball)
			bodies.append(ball)
		await process_frame
		var start_ms := (Time.get_ticks_usec() - added) / 1000.0
		for i in SETTLE:
			await physics_frame
		var step := await _mean_gpu_ms(bodies[0], MEASURE)
		var vertices: int = bodies[0].get_last_step_stats().get("group_vertices", 0)
		# One body leaves: the group rebuilds at its next use.
		var rebuild := 0.0
		var first := 0.0
		var rebuilt := 0
		if count > 1:
			var leaving: NedoSoftBody3D = bodies.pop_back()
			root.remove_child(leaving)
			leaving.free()
			var start := Time.get_ticks_usec()
			bodies[0].simulate_steps(0)
			rebuild = (Time.get_ticks_usec() - start) / 1000.0
			await physics_frame
			first = await _mean_gpu_ms(bodies[0], 3)
			rebuilt = bodies[0].get_last_step_stats().get("group_vertices", 0)
		print(
			(
				"%6d  %8d  %13.1f  %11.2f  %15.1f  %17.2f  %8d"
				% [count, vertices, start_ms, step, rebuild, first, rebuilt]
			)
		)
		for ball in bodies:
			ball.queue_free()
		await process_frame
	quit()


## Mean of the group's gpu_ms over `ticks` physics ticks (those that carry one).
func _mean_gpu_ms(body: NedoDeformable3D, ticks: int) -> float:
	var total := 0.0
	var samples := 0
	for i in ticks:
		await physics_frame
		var s := body.get_last_step_stats()
		if s.has("gpu_ms"):
			total += s["gpu_ms"]
			samples += 1
	return total / maxi(samples, 1)
