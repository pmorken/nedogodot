extends SceneTree
## Phase 5 chunk 6: the character rig's cost and behaviour per animation (NedoCharacter: the dress
## and the vest in one solver on the skinned mannequin), with real frames on the GPU backend: GPU
## ms per tick (mean / max), frames per second, and the worst crossings (cloth with the body,
## between the garments, within them) and body parts held back or waiting, sampled every 10 ticks
## over 5 s after the T-pose and the blend into the animation: the dance at 8 and 6 iterations and
## without the collider (what the body costs).
##   godot --path project -s res://measure/character.gd [-- <animation> [norecover]]   (windowed:
##   GPU; with an animation, that one instead, at NedoCharacter's setting for it: Idle, Walk or
##   Jog_Fwd (10 substeps, 5 iterations); norecover turns recover_crossings off, to see what its
##   checks cost)

const WAIT := 1.5  # the T-pose (0.5 s) and the blend (1 s)
const MEASURE := 5.0
const RUNS := [
	["Dance", 8, true],
	["Dance", 6, true],
	["Dance", 8, false],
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
	var runs := RUNS
	if not OS.get_cmdline_user_args().is_empty():
		var animation: String = OS.get_cmdline_user_args()[0]
		runs = [
			[animation, NedoCharacter.SOLVER.get(animation, NedoCharacter.DEFAULT_SOLVER)[1], true]
		]
	print(
		"animation  iterations  collider  vertices  GPU ms/tick (mean / max)  fps    body  garments  self  held  waiting"
	)
	for run in runs:
		var character := NedoCharacter.new()
		character.animation = run[0]
		var substeps: int = NedoCharacter.SOLVER.get(run[0], NedoCharacter.DEFAULT_SOLVER)[0]
		character.solver[run[0]] = [substeps, run[1]]
		for cloth in character.garments():
			cloth.recover_crossings = not OS.get_cmdline_user_args().has("norecover")
		character.collider.enabled = run[2]
		root.add_child(character)
		for i in int(WAIT * 60):
			await physics_frame
		var total := 0.0
		var worst := 0.0
		var samples := 0
		var fps := 0.0
		var crossings := [0, 0, 0]
		var held := 0
		var waiting := 0
		for i in int(MEASURE * 60):
			await physics_frame
			var stats := character.dress.get_last_step_stats()
			if stats.has("gpu_ms"):
				total += stats["gpu_ms"]
				worst = maxf(worst, stats["gpu_ms"])
				samples += 1
			held = maxi(held, stats.get("held_colliders", 0))
			waiting = maxi(waiting, stats.get("waiting_colliders", 0))
			fps += Engine.get_frames_per_second()
			if i % 10 == 9:
				crossings[0] = maxi(crossings[0], character.body_crossings() if run[2] else 0)
				crossings[1] = maxi(crossings[1], character.garment_crossings())
				crossings[2] = maxi(crossings[2], character.self_intersections())
		print(
			(
				"%-9s  %10d  %8s  %8d  %11.1f / %5.1f         %5.1f  %4d  %8d  %4d  %4d  %7d"
				% [
					run[0],
					run[1],
					"on" if run[2] else "off",
					character.dress.get_last_step_stats().get("group_vertices", 0),
					total / maxi(samples, 1),
					worst,
					fps / (MEASURE * 60),
					crossings[0],
					crossings[1],
					crossings[2],
					held,
					waiting,
				]
			)
		)
		character.free()
		await process_frame
	quit()
