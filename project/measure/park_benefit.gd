extends SceneTree
## Phase 4 chunk 7, per-body sleep: N soft balls (343 vertices) resting apart on the floor share a
## solver; one is kept awake (its node moves a little every tick). Before per-body sleep the whole
## group stepped every tick; now the quiet balls are parked after BodyGroup::kParkAfter seconds.
##   before   GPU ms per tick while all N are in the solver (the first second)
##   after    GPU ms per tick once the quiet ones are parked
##   parked   bodies parked at the end (not those within reach of the awake one), and when the last
##            one was parked (s)
##   longest  the longest wall time of a physics frame after the first second (parking rebuilds)
##   godot --path project -s res://measure/park_benefit.gd   (windowed: GPU)

const COUNTS := [2, 4, 8, 16, 32]
const SPACING := 0.3
const TICKS := 300  # 5 s at 60 Hz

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
	print("bodies  before GPU ms  after GPU ms  parked  last parked at (s)  longest frame ms")
	for count in COUNTS:
		var bodies: Array[NedoSoftBody3D] = []
		for i in count:
			var ball := NedoSoftBody3D.new()
			ball.shape = NedoSoftBody3D.SHAPE_BALL
			ball.radius = 0.1
			ball.resolution = 6
			ball.position = Vector3((i % 8) * SPACING, 0.101, (i / 8) * SPACING)
			root.add_child(ball)
			bodies.append(ball)
		await process_frame
		var stirred := bodies[0]
		var before := 0.0
		var before_n := 0
		var after := 0.0
		var after_n := 0
		var last_parked_at := -1.0
		var parked_before := 0
		var longest := 0.0
		for tick in TICKS:
			stirred.position.z = 0.002 * sin(tick * 0.2)
			var start := Time.get_ticks_usec()
			await physics_frame
			if tick >= 60:
				longest = maxf(longest, (Time.get_ticks_usec() - start) / 1000.0)
			var s := stirred.get_last_step_stats()
			var parked: int = s.get("group_parked", 0)
			if parked > parked_before:
				last_parked_at = tick / 60.0
			parked_before = parked
			if s.has("gpu_ms"):
				if tick >= 10 and tick < 60:
					before += s["gpu_ms"]
					before_n += 1
				elif tick >= TICKS - 60:
					after += s["gpu_ms"]
					after_n += 1
		var final_parked: int = stirred.get_last_step_stats().get("group_parked", 0)
		print(
			(
				"%6d  %13.2f  %12.2f  %6d  %18.2f  %16.1f"
				% [
					count,
					before / maxi(before_n, 1),
					after / maxi(after_n, 1),
					final_parked,
					last_parked_at,
					longest
				]
			)
		)
		for ball in bodies:
			ball.queue_free()
		await process_frame
	quit()
