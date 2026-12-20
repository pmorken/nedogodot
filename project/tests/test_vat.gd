extends NedoTestCase
## NedoVatBaker (vertex animation textures) and NedoVatPlayer: the texture layout, a hanging sheet's
## run recorded and decoded back from the textures, the loop crossfade, the files written and read
## back, and the player's clock. Headless on the CPU backend; tests/gpu/test_vat_gpu.gd draws the
## baked mesh against the simulated one.

const DIR := "user://test_vat"


func _sheet() -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.4, 0.4)
	plane.subdivide_width = 8
	plane.subdivide_depth = 8
	var material := StandardMaterial3D.new()
	material.albedo_color = Color(0.2, 0.4, 0.8)
	material.roughness = 0.6
	plane.material = material
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.position = Vector3(0.1, 1.2, -0.2)
	cloth.rotation = Vector3(1.2, 0.3, 0)  # nearly upright: it swings down from its pinned edge
	add_to_tree(cloth)
	cloth.pin_vertices_in_box(AABB(Vector3(-0.21, -0.1, -0.21), Vector3(0.42, 0.2, 0.02)))
	return cloth


func _bake(cloth: NedoCloth3D, frames: int, crossfade := 0) -> NedoVatBaker:
	var baker := NedoVatBaker.new()
	baker.crossfade = crossfade
	check(baker.start(cloth, [], frames), "started: %s" % baker.error)
	var guard := 0
	while baker.step() and guard < 1000:
		guard += 1
	check(baker.error == "", baker.error)
	return baker


func test_the_layout_wraps_vertices_over_rows() -> void:
	check_eq(NedoVatBaker.layout(100), Vector2i(100, 1), "one row")
	check_eq(NedoVatBaker.layout(4096), Vector2i(4096, 1), "a full row")
	check_eq(NedoVatBaker.layout(4319), Vector2i(2160, 2), "4319 vertices: two rows of 2160")
	check_eq(NedoVatBaker.layout(10000), Vector2i(3334, 3), "three rows")
	check_eq(NedoVatBaker.texel(Vector2i(2160, 2), 3, 2161), Vector2i(1, 7), "frame 3, row 2")


func test_a_baked_run_decodes_to_the_recorded_vertices() -> void:
	var cloth := _sheet()
	var baker := _bake(cloth, 12)
	check_eq(baker.positions.size(), 12, "12 frames recorded")
	check(baker.positions[0] != baker.positions[11], "it moved")
	var baked := baker.bake()
	check(baked != null, baker.error)
	check_eq(baked.layout, Vector2i(100, 1), "100 vertices in a row")
	var positions := baked.positions.get_image()
	var normals := baked.normals.get_image()
	check_eq(positions.get_format(), Image.FORMAT_RGBAH, "half floats")
	check_eq(positions.get_size(), Vector2i(100, 12), "a row per frame")
	var worst_position := 0.0
	var worst_normal := 0.0
	for f in 12:
		for v in 100:
			var at := NedoVatBaker.texel(baked.layout, f, v)
			var p := positions.get_pixelv(at)
			var n := normals.get_pixelv(at)
			worst_position = maxf(
				worst_position, Vector3(p.r, p.g, p.b).distance_to(baker.positions[f][v])
			)
			var decoded := Vector3(n.r, n.g, n.b) * 2.0 - Vector3.ONE
			worst_normal = maxf(worst_normal, decoded.distance_to(baker.normals[f][v]))
	check(worst_position < 1e-3, "positions within half-float precision: %f" % worst_position)
	check(worst_normal < 0.01, "normals within 8 bits: %f" % worst_normal)
	check_eq(baked.mesh.get_surface_count(), 1, "one surface")
	var vertices: PackedVector3Array = baked.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	check_eq(vertices, baker.positions[0], "the mesh at the first frame")
	for f in 12:
		for p in baker.positions[f]:
			check(baked.mesh.custom_aabb.grow(1e-5).has_point(p), "bounds hold frame %d" % f)
			break
	var material := baked.mesh.surface_get_material(0) as ShaderMaterial
	check_eq(material.get_shader_parameter(&"vat_frames"), 12, "frames")
	check_eq(material.get_shader_parameter(&"vat_width"), 100, "width")
	check(
		(material.get_shader_parameter(&"albedo") as Color).is_equal_approx(Color(0.2, 0.4, 0.8)),
		"the cloth's colour"
	)
	check_eq(cloth.get_simulated_positions().size(), 100, "still running until finish()")
	baker.finish()
	check_eq(cloth.get_simulated_positions().size(), 0, "finished: back to the start")


func test_the_crossfade_leads_the_last_frame_into_the_first() -> void:
	var baker := _bake(_sheet(), 8, 3)
	check_eq(baker.positions.size(), 11, "8 frames and 3 to blend")
	var run := baker.looped()
	check_eq(run[0].size(), 8, "8 frames")
	var v := 99
	check(
		run[0][0][v].is_equal_approx(baker.positions[8][v].lerp(baker.positions[0][v], 0.25)),
		"frame 0: a quarter of the way from frame 8 back to 0"
	)
	check(
		run[0][2][v].is_equal_approx(baker.positions[10][v].lerp(baker.positions[2][v], 0.75)),
		"frame 2: three quarters"
	)
	check_eq(run[0][3][v], baker.positions[3][v], "frame 3 as recorded")
	check(baker.bake().looping, "a loop")


func test_the_bake_is_saved_and_played() -> void:
	var baker := _bake(_sheet(), 6)
	var path := NedoVatBaker.save(baker.bake(), DIR, "sheet")
	check_eq(path, DIR + "/sheet.tscn", "the scene's path")
	var player := (load(path) as PackedScene).instantiate() as NedoVatPlayer
	check(player != null, "a NedoVatPlayer")
	check(is_equal_approx(player.length, 6.0 / 30.0), "its length: %f" % player.length)
	check_eq(player.mesh.resource_path, DIR + "/sheet_mesh.res", "the mesh in its own file")
	var material := player.mesh.surface_get_material(0) as ShaderMaterial
	var texture := material.get_shader_parameter(&"vat_positions") as Texture2D
	check_eq(texture.resource_path, DIR + "/sheet_positions.res", "the textures in their files")
	check_eq(texture.get_image().get_format(), Image.FORMAT_RGBAH, "still half floats")
	player.free()
	for file in DirAccess.get_files_at(DIR):
		DirAccess.remove_absolute(DIR.path_join(file))
	DirAccess.remove_absolute(DIR)


func test_the_player_keeps_time_or_follows_an_animation() -> void:
	var player := NedoVatPlayer.new()
	player.length = 1.0
	add_to_tree(player)
	player._process(0.75)
	player._process(0.5)
	check(is_equal_approx(player.time, 0.25), "wraps at its length: %f" % player.time)
	player.playing = false
	player._process(0.5)
	check(is_equal_approx(player.time, 0.25), "paused")
	var animation := Animation.new()
	animation.length = 2.0
	var library := AnimationLibrary.new()
	library.add_animation(&"dance", animation)
	var animator := AnimationPlayer.new()
	animator.add_animation_library(&"", library)
	add_to_tree(animator)
	player.animation_player = player.get_path_to(animator)
	player.animation = &"dance"
	animator.play(&"dance")
	animator.advance(1.5)
	player._process(0.0)
	check(is_equal_approx(player.time, 1.5), "follows the animation: %f" % player.time)


## With a tick the frames run through it, tick by tick (here two of 1/60 s: the 10 solver steps a
## frame of a bake without one); the warm-up frames run first and are not recorded.
func test_a_tick_drives_the_frames_after_a_warm_up() -> void:
	var cloth := _sheet()
	var plain := _bake(cloth, 3)
	var ticks: Array[float] = []
	var baker := NedoVatBaker.new()
	baker.warm_up = 2
	baker.tick = func(delta: float) -> bool:
		ticks.append(delta)
		return cloth.simulate_steps(roundi(delta / cloth.time_step))
	check(baker.start(cloth, [], 2), baker.error)
	check(not baker.is_recording(), "warming up")
	var guard := 0
	while baker.step() and guard < 100:
		guard += 1
	check(baker.error == "", baker.error)
	check_eq(ticks.size(), 8, "two ticks a frame: 2 warm-up frames and 2 recorded")
	check(is_equal_approx(ticks[0], 1.0 / 60.0), "ticks of 1/60 s: %f" % ticks[0])
	check_eq(baker.positions.size(), 2, "only the recorded frames kept")
	# Two calls of 5 steps are not bit for bit one of 10 (each call starts its own frame).
	var third := 0.0
	var first := 0.0
	for v in plain.positions[2].size():
		third = maxf(third, plain.positions[2][v].distance_to(baker.positions[0][v]))
		first = maxf(first, plain.positions[0][v].distance_to(baker.positions[0][v]))
	check(third < 2e-3, "the first recorded frame is the third from the start: %f off" % third)
	check(first > 10.0 * third, "not the first: %f off" % first)
	baker.fps = 25.0
	check(not baker.start(cloth, [], 2), "25 fps over 60 ticks a second")
	check_eq(baker.error, "the frame rate must divide the tick rate", "says why")


## The baked material copies the user's, not the copy the GPU backend draws with.
func test_the_bake_takes_the_users_material() -> void:
	var cloth := _sheet()
	var override := StandardMaterial3D.new()
	override.albedo_color = Color(0.9, 0.8, 0.1)
	check_eq(cloth.get_source_material(0), cloth.cloth_mesh.surface_get_material(0), "the mesh's")
	cloth.material_override = override
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check_eq(cloth.get_source_material(0), override, "the override, while running too")
	var baked := _bake(cloth, 2).bake()
	var material := baked.mesh.surface_get_material(0) as ShaderMaterial
	check_eq(material.get_shader_parameter(&"albedo"), override.albedo_color, "its colour")


func test_bad_bakes_are_refused() -> void:
	var baker := NedoVatBaker.new()
	check(not baker.start(null, [], 10), "no body")
	check_eq(baker.error, "nothing to bake", "says why")
	check(not baker.start(_sheet(), [], 1), "one frame")
	check(baker.bake() == null, "nothing recorded")
