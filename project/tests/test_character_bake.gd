extends NedoTestCase
## NedoCharacterBake (the character's dress baked over one loop of its dance): the warm-up timing
## headless; on the GPU (tests/gpu/test_character_bake_gpu.gd) a whole bake, its frames at the
## dance's positions, the dress on the body throughout, its colour and its loop.

const FPS := 30.0


func _gpu() -> bool:
	return DisplayServer.get_name() != "headless"


func test_the_warm_up_ends_where_the_dance_starts_again() -> void:
	# The dance from tick 31 (1/60 s after it, tick 31's end), 2 ticks a frame, 60 a loop, a 60-tick
	# blend: the first recorded frame ends at tick 150 + 60k, where the position is 120 / 60 + k.
	check_eq(NedoCharacterBake.warm_up_frames(31, 2, 60, 60, 0), 74, "no warm-up loop")
	check_eq(NedoCharacterBake.warm_up_frames(31, 2, 60, 60, 1), 104, "one loop")
	check_eq(NedoCharacterBake.warm_up_frames(31, 2, 60, 60, 2), 134, "two loops")
	check_eq(NedoCharacterBake.warm_up_frames(10, 1, 30, 0, 0), 38, "a tick a frame")
	check_eq(NedoCharacterBake.warm_up_frames(30, 2, 60, 60, 1), -1, "no frame boundary meets it")


## One loop baked at 30 fps after the blend (no warm-up loop, to keep it short): recorded frame f
## shows the dance at f / 30 s, the dress never crosses the body, the bake carries the dress's
## colour, and the crossfaded loop's last frame leads into its first by no more than the dress
## moves between frames.
func test_the_dress_bakes_in_step_with_the_dance() -> void:
	if not _gpu():
		return  # about 220 ticks of the dress: the GPU twin runs it
	var bake := NedoCharacterBake.new()
	bake.warm_up_loops = 0
	add_to_tree(bake.character)
	check(bake.start(), bake.error)
	check_eq(bake.baker.warm_up, 74, "the T-pose, the blend, then frame 0 at the dance's start")
	var crossings := 0
	var guard := 0
	while guard < 1000:
		guard += 1
		var recording := bake.baker.is_recording()
		var more := bake.step()
		if recording:
			crossings = maxi(crossings, bake.character.body_crossings())
		if not more:
			break
		await tree.process_frame  # a frame per bake frame, as the rig: the GPU's timers drain
	check(bake.error == "", bake.error)
	check_eq(bake.progress(), Vector2i(110, 110), "74 warm-up frames, 30 and 6 to blend")
	check_eq(bake.dance_positions.size(), 36, "a position per recorded frame")
	var worst := 0.0
	for f in bake.dance_positions.size():
		var expected := fposmod(f / FPS, 1.0)
		var off := absf(bake.dance_positions[f] - expected)
		worst = maxf(worst, minf(off, 1.0 - off))
	check(worst < 1e-4, "frame f at f / 30 s of the dance: %f off" % worst)
	check_eq(crossings, 0, "the dress never crosses the body")
	var baked := bake.baker.bake()
	check(baked != null, bake.baker.error)
	check_eq(baked.frames, 30, "one loop of 1 s")
	var layout := NedoVatBaker.layout(bake.character.dress.get_rendered_positions().size())
	check_eq(
		Vector2i(baked.positions.get_size()),
		Vector2i(layout.x, layout.y * 30),
		"%d row(s) of the dress's vertices for each of 30 frames" % layout.y
	)
	var material := baked.mesh.surface_get_material(0) as ShaderMaterial
	var source := bake.character.dress.get_source_material(0) as BaseMaterial3D
	check_eq(material.get_shader_parameter(&"albedo"), source.albedo_color, "the dress's colour")
	var run := bake.baker.looped()
	var step := 0.0
	for f in range(1, 30):
		step = maxf(step, _max_move(run[0][f - 1], run[0][f]))
	var seam := _max_move(run[0][29], run[0][0])
	check(seam <= step, "the loop's seam %.3f m within a frame's motion %.3f m" % [seam, step])
	bake.baker.finish()


func _max_move(a: PackedVector3Array, b: PackedVector3Array) -> float:
	var out := 0.0
	for i in a.size():
		out = maxf(out, a[i].distance_to(b[i]))
	return out
