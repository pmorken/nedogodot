extends SceneTree
## Phase 8 chunk 3: where the character's GPU time goes. With real frames on the GPU backend, after
## the T-pose and the blend, over 5 s: GPU ms a tick (with profiling off, then on), and with
## NedoGpuDiagnostics' stage profiling the GPU ms of each solver stage in one substep (a tick runs 5
## at the default time step), the contact pairs and detections a tick.
##   godot --path project -s res://measure/character_profile.gd [-- <animation> [iterations [query radius
##   [garment directory [substeps]]]]] (0, "" or - keeps the default: a 2 cm query radius,
##   the character's garments, 5 substeps a 60 Hz tick; a directory of finer garments ends in /)
##   (windowed: GPU)
## Phase 10 chunk 1: with "dispatches" among the arguments, each kernel's GPU ms in one substep
## instead of the stages (NedoGpuDiagnostics.set_dispatch_profiling: a window of dispatches timed one
## by one each frame, round the substep), with its dispatches a substep, longest first.
## Phase 10 chunk 4: the unprofiled sample also gives the worst crossings (cloth with the body,
## between the garments, within them) and body parts held back, sampled every 10 ticks as in
## measure/character.gd, so finer garments can be compared with the character's.

const WAIT := 1.5  # the T-pose (0.5 s) and the blend (1 s)
const MEASURE := 5.0

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	var by_dispatch := OS.get_cmdline_user_args().has("dispatches")
	var args := Array(OS.get_cmdline_user_args()).filter(
		func(a: String) -> bool: return a != "dispatches"
	)
	var animation: String = args[0] if args.size() > 0 else "Dance"
	var iterations := int(args[1]) if args.size() > 1 else 8
	var query := float(args[2]) if args.size() > 2 else 0.0
	var garments: String = (
		args[3] if args.size() > 3 and not args[3] in ["", "-"] else NedoCharacter.DIR
	)
	var substeps := int(args[4]) if args.size() > 4 else 0
	var camera := Camera3D.new()
	camera.position = Vector3(0, 1.0, 2.6)
	root.add_child(camera)
	var character := NedoCharacter.new(true, NedoDeformable3D.BACKEND_GPU, garments)
	character.animation = animation
	# The character sets each animation's substeps and iterations as it starts it (its `solver`).
	var setting: Array = (
		NedoCharacter.SOLVER.get(animation, NedoCharacter.DEFAULT_SOLVER).duplicate()
	)
	setting[1] = iterations
	character.solver[animation] = setting
	for cloth in character.garments():
		if query > 0.0:
			cloth.query_radius = query
		if substeps > 0:
			cloth.time_step = 1.0 / (60.0 * substeps)
	root.add_child(character)
	for i in int(WAIT * 60):
		await physics_frame
	var plain := await _sample(character, false, false, true)
	var profiled := await _sample(character, true, by_dispatch, false)
	print(
		(
			(
				"%s, %d iterations, query radius %.3f m, time step 1/%d s, %d cloth vertices: "
				+ "GPU %.1f ms a tick (profiled %.1f), fps %.1f"
			)
			% [
				animation,
				iterations,
				character.dress.query_radius,
				roundi(1.0 / character.dress.time_step),
				character.dress.get_last_step_stats().get("group_vertices", 0),
				plain["gpu_ms"],
				profiled["gpu_ms"],
				plain["fps"],
			]
		)
	)
	print(
		(
			"pairs: vertex-triangle %d, edge-edge %d; detections %.1f a tick; iterations run %.1f"
			% [plain["vt_pairs"], plain["ee_pairs"], plain["detections"], plain["iterations"]]
		)
	)
	print(
		(
			"worst crossings: body %d, garments %d, self %d; held %d"
			% [plain["body"], plain["garments"], plain["self"], plain["held"]]
		)
	)
	if by_dispatch:
		_print_dispatches(profiled)
		NedoGpuDiagnostics.set_dispatch_profiling(false)
		NedoGpuDiagnostics.set_stage_profiling(false)
		quit()
		return
	var stages: Dictionary = profiled["stages"]
	var total := 0.0
	for stage in stages:
		total += stages[stage]
	print("stage              ms a substep   share")
	for stage in stages:
		print("%-17s  %12.3f  %5.1f%%" % [stage, stages[stage], 100.0 * stages[stage] / total])
	print("%-17s  %12.3f" % ["total", total])
	NedoGpuDiagnostics.set_stage_profiling(false)
	quit()


func _print_dispatches(profiled: Dictionary) -> void:
	var kernels: Dictionary = profiled["kernels"]
	var calls: Dictionary = profiled["calls"]
	var names := kernels.keys()
	names.sort_custom(func(a: String, b: String) -> bool: return kernels[a] > kernels[b])
	var total := 0.0
	for kernel in names:
		total += kernels[kernel]
	print("%d dispatches a substep" % profiled["dispatch_count"])
	print("kernel                     ms a substep  dispatches  ms each   share")
	for kernel in names:
		print(
			(
				"%-25s  %12.3f  %10.1f  %7.4f  %5.1f%%"
				% [
					kernel,
					kernels[kernel],
					calls[kernel],
					kernels[kernel] / maxf(calls[kernel], 1.0),
					100.0 * kernels[kernel] / total
				]
			)
		)
	print("%-25s  %12.3f" % ["total", total])


func _sample(
	character: NedoCharacter, profile: bool, by_dispatch: bool, crossings: bool
) -> Dictionary:
	NedoGpuDiagnostics.set_stage_profiling(profile)
	NedoGpuDiagnostics.set_dispatch_profiling(by_dispatch)
	for i in 10:
		await physics_frame
	var out := {
		"gpu_ms": 0.0,
		"fps": 0.0,
		"vt_pairs": 0,
		"ee_pairs": 0,
		"detections": 0.0,
		"iterations": 0.0,
		"stages": {},
		"kernels": {},
		"calls": {},
		"dispatch_count": 0,
		"body": 0,
		"garments": 0,
		"self": 0,
		"held": 0,
	}
	var samples := 0
	var stage_samples := 0
	var ticks := int(MEASURE * 60)
	for i in ticks:
		await physics_frame
		var stats := character.dress.get_last_step_stats()
		if stats.has("gpu_ms"):
			out["gpu_ms"] += stats["gpu_ms"]
			samples += 1
		out["fps"] += Engine.get_frames_per_second() / ticks
		out["vt_pairs"] = maxi(out["vt_pairs"], stats.get("vt_pairs", 0))
		out["ee_pairs"] = maxi(out["ee_pairs"], stats.get("ee_pairs", 0))
		out["detections"] += float(stats.get("detections", 0)) / ticks
		out["iterations"] += float(stats.get("iterations_run", 0)) / ticks
		out["held"] = maxi(out["held"], stats.get("held_colliders", 0))
		if crossings and i % 10 == 9:
			out["body"] = maxi(out["body"], character.body_crossings())
			out["garments"] = maxi(out["garments"], character.garment_crossings())
			out["self"] = maxi(out["self"], character.self_intersections())
		if stats.has("gpu_dispatches"):  # running means over the windows: the newest is the best
			out["kernels"] = stats["gpu_dispatches"]
			out["calls"] = stats["gpu_dispatch_calls"]
			out["dispatch_count"] = stats["gpu_dispatch_count"]
		if stats.has("gpu_stages"):
			stage_samples += 1
			var stages: Dictionary = stats["gpu_stages"]
			for stage in stages:
				out["stages"][stage] = out["stages"].get(stage, 0.0) + stages[stage]
	out["gpu_ms"] /= maxi(samples, 1)
	for stage in out["stages"]:
		out["stages"][stage] /= stage_samples
	return out
