extends SceneTree
## Phase 4 chunk 7: the convergence gate on the GPU. Runs rigs as they are (the GPU backend, real
## physics ticks) with every body's convergence_tolerance (a fraction of the gravity step) set to each
## of TOLERANCES, lets them settle
## and then measures, per physics tick: GPU time summed over the rig's solvers and iterations run
## (of the last substep read back). At the end: self-intersections and how far the bodies' centroid
## ended from the ungated run's.
##   godot --path project -s res://measure/gate_benchmark.gd [-- --rig=name]   (windowed: GPU)
## Appends rows to user://nedo_gate_benchmark.csv.

const TOLERANCES := [0.0, 0.1, 0.25, 0.5]
## [rig, ticks to settle, ticks to measure]
const RIGS := [
	["soft_jelly", 600, 120],
	["soft_drop", 600, 120],
	["cloth_on_softbody", 600, 120],
	["cloth_drop_sphere", 600, 120],
	["cloth_hanging", 600, 120],
	["rotating_sphere_layers", 60, 40],
]
const CSV_PATH := "user://nedo_gate_benchmark.csv"

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _arg(name: String, default: String) -> String:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--%s=" % name):
			return arg.trim_prefix("--%s=" % name)
	return default


func _run() -> void:
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	var only := _arg("rig", "")
	var new_file := not FileAccess.file_exists(CSV_PATH)
	var csv := FileAccess.open(
		CSV_PATH, FileAccess.READ_WRITE if not new_file else FileAccess.WRITE
	)
	if new_file:
		csv.store_line(
			(
				"date,rig,tolerance,vertices,solvers,gpu_ms_mean,iterations_mean,iterations_max,"
				+ "intersections,centroid_offset_mm"
			)
		)
	else:
		csv.seek_end()
	var date := Time.get_datetime_string_from_system()
	print(
		"rig                    tolerance  verts  GPU ms/tick (n)   iterations run   intersections  centroid vs 0"
	)
	for entry in RIGS:
		var rig_name: String = entry[0]
		if only != "" and rig_name != only:
			continue
		var reference := Vector3.INF
		var full_iterations := 0
		for tolerance in TOLERANCES:
			var r: Dictionary = await _measure(rig_name, tolerance, entry[1], entry[2])
			if tolerance == 0.0:
				reference = r["centroid"]
				full_iterations = r["iterations_max"]
			var offset_mm: float = (r["centroid"] - reference).length() * 1e3
			print(
				(
					"%-22s %7.2f %7d %8.2f (%3d)   %5.2f of %2d      %5d          %6.2f mm"
					% [
						rig_name,
						tolerance,
						r["vertices"],
						r["gpu_ms"],
						r["gpu_samples"],
						r["iterations"],
						full_iterations,
						r["intersections"],
						offset_mm
					]
				)
			)
			csv.store_line(
				(
					"%s,%s,%.2f,%d,%d,%.3f,%.3f,%d,%d,%.3f"
					% [
						date,
						rig_name,
						tolerance,
						r["vertices"],
						r["solvers"],
						r["gpu_ms"],
						r["iterations"],
						r["iterations_max"],
						r["intersections"],
						offset_mm
					]
				)
			)
	csv.close()
	print("rows appended to ", ProjectSettings.globalize_path(CSV_PATH))
	quit()


func _measure(rig_name: String, tolerance: float, settle: int, ticks: int) -> Dictionary:
	var rig: Node = (load("res://rigs/%s.tscn" % rig_name) as PackedScene).instantiate()
	root.add_child(rig)
	var bodies := rig.find_children("*", "NedoDeformable3D", true, false)
	for node in bodies:
		(node as NedoDeformable3D).convergence_tolerance = tolerance
	for i in settle:
		await physics_frame
	var gpu_total := 0.0
	var gpu_samples := 0
	var iterations_total := 0.0
	var iterations_max := 0
	var samples := 0
	var vertices := 0
	var solvers := 0
	for i in ticks:
		await physics_frame
		var groups := {}
		for node in bodies:
			var s: Dictionary = (node as NedoDeformable3D).get_last_step_stats()
			if s.has("group_id"):
				groups[s["group_id"]] = s
		var tick_ms := 0.0
		var timed := 0
		vertices = 0
		for s in groups.values():
			if s.has("gpu_ms"):
				tick_ms += s["gpu_ms"]
				timed += 1
			vertices += s.get("group_vertices", 0)
			var run: int = s.get("iterations_run", s.get("iterations", 0))
			iterations_total += run
			iterations_max = maxi(iterations_max, run)
		solvers = groups.size()
		if solvers > 0:
			samples += 1
			if timed == solvers:
				gpu_total += tick_ms
				gpu_samples += 1
	var centroid := Vector3.ZERO
	var count := 0
	var intersections := 0
	for node in bodies:
		var body := node as NedoDeformable3D
		for p in body.get_simulated_positions():
			centroid += p
			count += 1
		intersections += body.count_self_intersections()
	rig.queue_free()
	await process_frame
	return {
		"gpu_ms": gpu_total / maxi(gpu_samples, 1),
		"gpu_samples": gpu_samples,
		"iterations": iterations_total / maxf(samples * maxi(solvers, 1), 1.0),
		"iterations_max": iterations_max,
		"vertices": vertices,
		"solvers": solvers,
		"intersections": intersections,
		"centroid": centroid / maxi(count, 1),
	}
