extends SceneTree
## Phase 4 chunk 7: is the convergence gate's trajectory change larger than the system's own
## sensitivity? Runs each rig (real physics ticks, windowed: GPU) from the same start as several
## variants and records how far each one drifts from the reference run (GPU, ungated) over time:
##   repeat      the reference again (is a run reproducible at all?)
##   nudge D/N   every vertex moved D um in a random direction before the first tick (seed N)
##   cpu         the CPU backend
##   gate F      convergence_tolerance F
## Drift: the centroid's offset and the RMS of per-vertex distances (mm), at each of SAMPLES; the
## CSV also has the centroid's height offset (signed: a bias shows as one sign across variants).
##   godot --path project -s res://measure/gate_drift.gd [-- --rig=name]
## Appends rows to user://nedo_gate_drift.csv.

## [label, backend, convergence_tolerance, nudge seed (0: none), nudge (m)]
const VARIANTS := [
	["reference", NedoDeformable3D.BACKEND_GPU, 0.0, 0, 0.0],
	["repeat", NedoDeformable3D.BACKEND_GPU, 0.0, 0, 0.0],
	["nudge 1/1", NedoDeformable3D.BACKEND_GPU, 0.0, 1, 1.0e-6],
	["nudge 1/2", NedoDeformable3D.BACKEND_GPU, 0.0, 2, 1.0e-6],
	["nudge 1/3", NedoDeformable3D.BACKEND_GPU, 0.0, 3, 1.0e-6],
	["nudge 30/1", NedoDeformable3D.BACKEND_GPU, 0.0, 1, 3.0e-5],
	["nudge 30/2", NedoDeformable3D.BACKEND_GPU, 0.0, 2, 3.0e-5],
	["nudge 30/3", NedoDeformable3D.BACKEND_GPU, 0.0, 3, 3.0e-5],
	["cpu", NedoDeformable3D.BACKEND_CPU, 0.0, 0, 0.0],
	["gate 0.25", NedoDeformable3D.BACKEND_GPU, 0.25, 0, 0.0],
	["gate 0.5", NedoDeformable3D.BACKEND_GPU, 0.5, 0, 0.0],
]
const RIGS := ["soft_drop", "soft_jelly", "cloth_drop_sphere", "cloth_on_softbody", "cloth_hanging"]
## Physics ticks (60 per second) at which the drift is sampled.
const SAMPLES := [30, 60, 120, 300, 600]
const CSV_PATH := "user://nedo_gate_drift.csv"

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
		csv.store_line("date,rig,variant,tick,centroid_mm,rms_mm,height_mm,iterations_mean")
	else:
		csv.seek_end()
	var date := Time.get_datetime_string_from_system()
	var header := "%-18s %-10s" % ["rig", "variant"]
	for tick in SAMPLES:
		header += "  %5.1f s (centroid/rms mm)" % (tick / 60.0)
	print(header + "  iterations")
	for rig_name in RIGS:
		if only != "" and rig_name != only:
			continue
		var reference: Array = []
		for variant in VARIANTS:
			var run: Dictionary = await _simulate(rig_name, variant)
			var snapshots: Array = run["snapshots"]
			if reference.is_empty():
				reference = snapshots
			var line := "%-18s %-10s" % [rig_name, variant[0]]
			for i in SAMPLES.size():
				var d := _drift(reference[i], snapshots[i])
				line += "  %10.2f / %-10.2f   " % [d.x, d.y]
				csv.store_line(
					(
						"%s,%s,%s,%d,%.4f,%.4f,%.4f,%.2f"
						% [date, rig_name, variant[0], SAMPLES[i], d.x, d.y, d.z, run["iterations"]]
					)
				)
			print(line + "  %.1f" % run["iterations"])
	csv.close()
	print("rows appended to ", ProjectSettings.globalize_path(CSV_PATH))
	quit()


## Runs one variant; returns every body's positions (concatenated) at each sample tick and the mean
## iterations run per tick.
func _simulate(rig_name: String, variant: Array) -> Dictionary:
	var rig: Node = (load("res://rigs/%s.tscn" % rig_name) as PackedScene).instantiate()
	root.add_child(rig)
	var bodies := rig.find_children("*", "NedoDeformable3D", true, false)
	for node in bodies:
		var body := node as NedoDeformable3D
		body.backend = variant[1]
		body.convergence_tolerance = variant[2]
	# Builds the shared solvers (no step): a body sharing one has no positions before.
	for node in bodies:
		(node as NedoDeformable3D).simulate_steps(0)
	if variant[3] != 0:
		_nudge(bodies, variant)
	var snapshots: Array = []
	var iterations := 0.0
	var counted := 0
	for tick in range(1, SAMPLES[-1] + 1):
		await physics_frame
		var groups := {}
		for node in bodies:
			var s: Dictionary = (node as NedoDeformable3D).get_last_step_stats()
			if s.has("group_id"):
				groups[s["group_id"]] = s
		for s in groups.values():
			iterations += s.get("iterations_run", s.get("iterations", 0))
			counted += 1
		if tick in SAMPLES:
			var all := PackedVector3Array()
			for node in bodies:
				all.append_array((node as NedoDeformable3D).get_simulated_positions())
			snapshots.append(all)
	rig.queue_free()
	await process_frame
	return {"snapshots": snapshots, "iterations": iterations / maxi(counted, 1)}


## (centroid offset, RMS vertex distance, centroid height offset b - a) in mm.
func _drift(a: PackedVector3Array, b: PackedVector3Array) -> Vector3:
	if a.size() != b.size() or a.is_empty():
		return Vector3(-1, -1, 0)
	var ca := Vector3()
	var cb := Vector3()
	var sq := 0.0
	for i in a.size():
		ca += a[i]
		cb += b[i]
		sq += a[i].distance_squared_to(b[i])
	return Vector3((ca - cb).length() / a.size(), sqrt(sq / a.size()), (cb - ca).y / a.size()) * 1e3


## Moves every vertex variant[4] metres in a random direction (seed variant[3]). Before the first
## tick: set_simulated_positions zeroes the velocities and the solver's history, as they are then.
func _nudge(bodies: Array[Node], variant: Array) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = variant[3]
	for node in bodies:
		var body := node as NedoDeformable3D
		var positions := body.get_simulated_positions()
		for i in positions.size():
			var direction := Vector3(rng.randfn(), rng.randfn(), rng.randfn()).normalized()
			positions[i] += direction * float(variant[4])
		if not body.set_simulated_positions(positions):
			push_error("nudge failed on %s: %s" % [body.name, body.get_last_error()])
