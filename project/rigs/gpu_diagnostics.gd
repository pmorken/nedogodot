extends NedoRig
## Phase 2 rig: shows the GPU device, runs every compute kernel and the whole solver step against
## their CPU references (max error, tolerance, time), and benchmarks the GPU solver.
## See docs/manual-tests/phase2.md.

const SIZES := [1000, 10000, 100000]
## Same grids as the Phase 0 CPU benchmark, plus a large one.
const BENCH_GRIDS := [16, 32, 55, 100, 316]
const BENCH_ITERATIONS := 50
## Real-time budget assumed by the plan: 5 iterations x 5 substeps per 60 Hz frame.
const ITERATIONS_PER_FRAME := 25
const SUBSTEPS_PER_FRAME := 5
const FRAME_MS := 1000.0 / 60.0
## Whole-frame solver benchmark: grids up to this size (two stacked layers of about grid^2 vertices).
const SOLVER_BENCH_MAX_GRID := 100
const SOLVER_BENCH_FRAMES := 20
## Untimed frames before timing: just after the drop (falling), and 2 s later (settled).
const FALLING_FRAMES := 6
const SETTLED_FRAMES := 120
## Soft-body whole frames (upstream's squishy-ball configuration): balls per run, each in one shared
## solver and in a solver of its own, just after the drop (bouncing) and resting 4 s later.
const SOFT_BENCH_BODIES := [1, 4, 16]
const SOFT_BENCH_RESOLUTION := 6
const SOFT_BENCH_ITERATIONS := 15
const SOFT_BENCH_FRAMES := 20
const SOFT_DROPPED_FRAMES := 30
const SOFT_RESTING_FRAMES := 240
const SOFT_BENCH_LOG := "user://nedo_soft_benchmarks.csv"
const SOFT_BENCH_LOG_HEADER := (
	"date,device,bodies,solvers,vertices,resolution,state,iterations,substeps,frame_ms,record_ms,"
	+ "dispatches,detections_per_frame"
)
## Phase 4 rigs, and since Phase 5 the character, run as they are (the GPU backend, their own
## settings): [scene, frames to wait, frames to measure]. The rotating sphere is measured while it
## turns, the character while it dances (after its T-pose and blend).
const SCENE_BENCH := [
	["rotating_sphere_layers", 120, 240],
	["interactive_pull", 120, 180],
	["collider_sweep", 120, 180],
	["cloth_on_softbody", 120, 180],
	["character_dress", 150, 300],
]
const SCENE_BENCH_LOG := "user://nedo_scene_benchmarks.csv"
const SCENE_BENCH_LOG_HEADER := "date,device,scene,simulated_vertices,solvers,gpu_ms_mean,gpu_ms_max,fps_mean"
## Whole-frame benchmark results accumulate here, one row per run, to compare builds over time.
const BENCH_LOG := "user://nedo_benchmarks.csv"
const BENCH_LOG_HEADER := (
	"date,device,grid,vertices,state,iterations,substeps,frame_ms,record_ms,dispatches,"
	+ "detections_per_frame,contact_pairs"
)


func _ready() -> void:
	%InfoButton.pressed.connect(_show_device)
	%RunButton.pressed.connect(_run_checks)
	%BenchButton.pressed.connect(_run_benchmark)
	%SoftBenchButton.pressed.connect(_run_soft_benchmark)
	%SceneBenchButton.pressed.connect(_run_scene_benchmark)
	%SolverButton.pressed.connect(_run_solver_checks)
	_show_device()


func _line(text: String) -> void:
	%Log.append_text(text + "\n")


## One-line progress shown above the log, replaced by each call.
func _status(text: String) -> void:
	%Status.text = text


func _show_device() -> void:
	var info := NedoGpuDiagnostics.get_device_info()
	if info["available"]:
		_line("[color=green]GPU OK[/color]: %s (%s)" % [info["device_name"], info["vendor"]])
	else:
		_line("[color=red]No GPU device[/color]: %s" % info["error"])
		%RunButton.disabled = true
		%BenchButton.disabled = true
		%SolverButton.disabled = true


func _run_checks() -> void:
	%RunButton.disabled = true
	_line(
		"\n[b]GPU vs CPU kernel checks[/b] (random inputs; time = one submit + wait, including the input upload)"
	)
	_line(
		"[code]kernel           variant        elements   max error   tolerance   sub. ms  result[/code]"
	)
	for size in SIZES:
		_status("Running kernel checks on %d elements..." % size)
		await get_tree().process_frame  # let the log redraw between runs
		await get_tree().process_frame
		var report := NedoGpuDiagnostics.check_kernels(size, size)
		if report["results"].is_empty():
			_line("[color=red]check failed[/color]: %s" % report["error"])
			break
		for row in report["results"]:
			var verdict := (
				"[color=green]pass[/color]" if row["passed"] else "[color=red]FAIL[/color]"
			)
			_line(
				(
					"[code]%-16s %-14s %10d   %9s   %9s   %6.2f   %s[/code] %s"
					% [
						row["kernel"],
						row["variant"],
						size,
						_sci(row["max_error"]),
						_sci(row["tolerance"]),
						row["gpu_ms"],
						verdict,
						row["error"]
					]
				)
			)
	_status("Kernel checks done.")
	%RunButton.disabled = false


func _run_solver_checks() -> void:
	%SolverButton.disabled = true
	_line(
		(
			"\n[b]GPU vs CPU solver steps[/b] (two cloth layers falling onto a sphere, two soft balls"
			+ " falling onto each other; each step starts from the CPU's state; tolerance = 4x the CPU's"
			+ " own change when its start state moves by 1 ulp)"
		)
	)
	var count := NedoGpuDiagnostics.get_solver_check_count()
	for check in count:
		# Each check blocks the window for a few seconds (the CPU reference steps are slow), so say
		# which one is running and let the window redraw before starting it.
		_status(
			(
				"Running solver check %d of %d (a few seconds; the window pauses meanwhile)..."
				% [check + 1, count]
			)
		)
		await get_tree().process_frame
		await get_tree().process_frame
		var report := NedoGpuDiagnostics.check_solver(2000, 1, check)
		if report["results"].is_empty():
			_line("[color=red]check failed[/color]: %s" % report["error"])
		for row in report["results"]:
			var verdict := (
				"[color=green]pass[/color]" if row["passed"] else "[color=red]FAIL[/color]"
			)
			_line(
				(
					"%s  max error %s, tolerance %s, %.2f ms per step: %s %s"
					% [
						verdict,
						_sci(row["max_error"]),
						_sci(row["tolerance"]),
						row["gpu_ms"],
						row["variant"],
						row["error"]
					]
				)
			)
	_status("Solver checks done.")
	%SolverButton.disabled = false


static func _sci(value: float) -> String:
	if value == 0.0:
		return "0"
	var exponent := floori(log(absf(value)) / log(10.0))
	return "%.1fe%d" % [value / pow(10.0, exponent), exponent]


func _run_benchmark() -> void:
	%BenchButton.disabled = true
	_line("\n[b]GPU benchmark[/b] (%d iterations per submission)" % BENCH_ITERATIONS)
	_line("[code]grid      verts   gradient ms   network ms   25 iters, no self-contact[/code]")
	for size in BENCH_GRIDS:
		_status("Benchmarking kernels on a %d x %d grid..." % [size, size])
		await get_tree().process_frame  # let the log redraw between runs
		await get_tree().process_frame
		var r := NedoGpuDiagnostics.benchmark(size, BENCH_ITERATIONS)
		if not r["ok"]:
			_line("[color=red]benchmark failed[/color]: %s" % r["error"])
			break
		var per_frame: float = ITERATIONS_PER_FRAME * (r["gradient_ms"] + r["network_ms"])
		_line(
			(
				"[code]%3dx%-3d  %6d   %11.3f   %10.3f   %s[/code]"
				% [
					size,
					size,
					r["vertices"],
					r["gradient_ms"],
					r["network_ms"],
					_budget(per_frame),
				]
			)
		)
		var stages: Dictionary = r["network_stage_ms"]
		var parts := PackedStringArray()
		for stage in stages:
			parts.append("%s %.3f" % [stage, stages[stage]])
		_line("[code]          network stages (ms): %s[/code]" % ", ".join(parts))
		if r["contact_vertices"] > 0:
			# Full iteration with self-contact, plus one detection per substep (a pessimistic rate).
			var with_contacts: float = (
				ITERATIONS_PER_FRAME * (r["contact_gradient_ms"] + r["network_ms"] + r["dat_ms"])
				+ SUBSTEPS_PER_FRAME * r["detect_ms"]
			)
			_line(
				(
					(
						"[code]          self-contact (2 layers, %d verts, %d pairs): detect %.2f ms "
						+ "(index %.2f), gradient %.3f ms, DAT %.3f ms -> 25 iters + 5 detections %s[/code]"
					)
					% [
						r["contact_vertices"],
						r["contact_pairs"],
						r["detect_ms"],
						r["incidence_ms"],
						r["contact_gradient_ms"],
						r["dat_ms"],
						_budget(with_contacts),
					]
				)
			)
	_line(
		(
			(
				"\n[b]Whole frames on the GPU solver[/b] (%d iterations x %d substeps; two stacked layers"
				+ " dropped onto a sphere over a floor; recorded, submitted and waited for each frame)."
				+ " Falling: timed right after the drop. Settled: after %d frames."
				+ " Rows are appended to %s"
			)
			% [
				ITERATIONS_PER_FRAME / SUBSTEPS_PER_FRAME,
				SUBSTEPS_PER_FRAME,
				SETTLED_FRAMES,
				ProjectSettings.globalize_path(BENCH_LOG),
			]
		)
	)
	_line(
		"[code]grid      verts   state     frame ms   record ms   dispatches   detections   pairs[/code]"
	)
	var device: String = NedoGpuDiagnostics.get_device_info()["device_name"]
	for size in BENCH_GRIDS:
		if size > SOLVER_BENCH_MAX_GRID:
			continue
		for state in ["falling", "settled"]:
			_status("Benchmarking whole frames on a %d x %d grid, %s..." % [size, size, state])
			await get_tree().process_frame
			await get_tree().process_frame
			var settle := FALLING_FRAMES if state == "falling" else SETTLED_FRAMES
			var r := NedoGpuDiagnostics.benchmark_solver(
				size,
				ITERATIONS_PER_FRAME / SUBSTEPS_PER_FRAME,
				SUBSTEPS_PER_FRAME,
				SOLVER_BENCH_FRAMES,
				settle
			)
			if not r["ok"]:
				_line("[color=red]solver benchmark failed[/color]: %s" % r["error"])
				break
			_line(
				(
					"[code]%3dx%-3d  %6d   %-7s   %s   %9.2f   %10d   %10.1f   %d[/code]"
					% [
						size,
						size,
						r["vertices"],
						state,
						_budget(r["frame_ms"]),
						r["record_ms"],
						int(r["dispatches"]),
						r["detections"],
						r["contact_pairs"],
					]
				)
			)
			_log_benchmark(device, size, state, r)
	_line("Frame budget at 60 fps: %.1f ms" % FRAME_MS)
	_status("Benchmark done.")
	%BenchButton.disabled = false


func _log_benchmark(device: String, size: int, state: String, r: Dictionary) -> void:
	var exists := FileAccess.file_exists(BENCH_LOG)
	var file := FileAccess.open(BENCH_LOG, FileAccess.READ_WRITE if exists else FileAccess.WRITE)
	if file == null:
		_line("[color=orange]cannot write %s[/color]" % BENCH_LOG)
		return
	if exists:
		file.seek_end()
	else:
		file.store_line(BENCH_LOG_HEADER)
	(
		file
		. store_line(
			(
				"%s,%s,%d,%d,%s,%d,%d,%.3f,%.3f,%d,%.2f,%d"
				% [
					Time.get_datetime_string_from_system(),
					device.replace(",", " "),
					size,
					r["vertices"],
					state,
					ITERATIONS_PER_FRAME / SUBSTEPS_PER_FRAME,
					SUBSTEPS_PER_FRAME,
					r["frame_ms"],
					r["record_ms"],
					int(r["dispatches"]),
					r["detections"],
					r["contact_pairs"],
				]
			)
		)
	)
	file.close()


func _budget(ms: float) -> String:
	return "[color=%s]%.2f ms[/color]" % ["green" if ms < FRAME_MS else "orange", ms]


func _run_soft_benchmark() -> void:
	%SoftBenchButton.disabled = true
	_line(
		(
			(
				"\n[b]Whole frames of soft bodies[/b] (upstream's squishy ball: 30 cm, 100 kPa, %d cells;"
				+ " %d iterations x %d substeps; balls dropped side by side from 0.5 m onto a floor;"
				+ " recorded, submitted and waited for each frame). Shared: one solver for all balls"
				+ " (NedoSoftBody3D.share_solver); separate: one each. Dropped: timed after %d frames"
				+ " (bouncing); resting: after %d. Rows are appended to %s"
			)
			% [
				SOFT_BENCH_RESOLUTION,
				SOFT_BENCH_ITERATIONS,
				SUBSTEPS_PER_FRAME,
				SOFT_DROPPED_FRAMES,
				SOFT_RESTING_FRAMES,
				ProjectSettings.globalize_path(SOFT_BENCH_LOG),
			]
		)
	)
	_line(
		"[code]bodies  solvers   verts   state     frame ms   record ms   dispatches   detections[/code]"
	)
	var device: String = NedoGpuDiagnostics.get_device_info()["device_name"]
	var runs := []
	for bodies in SOFT_BENCH_BODIES:
		runs.append([bodies, true, "dropped"])
		if bodies > 1:
			runs.append([bodies, false, "dropped"])
	for bodies in SOFT_BENCH_BODIES:
		runs.append([bodies, true, "resting"])
	for run in runs:
		var bodies: int = run[0]
		var shared: bool = run[1]
		var state: String = run[2]
		_status(
			(
				"Benchmarking %d %s, %s, %s..."
				% [
					bodies,
					"ball" if bodies == 1 else "balls",
					"shared" if shared else "separate",
					state
				]
			)
		)
		await get_tree().process_frame
		await get_tree().process_frame
		var r := NedoGpuDiagnostics.benchmark_soft_bodies(
			bodies,
			SOFT_BENCH_RESOLUTION,
			shared,
			SOFT_BENCH_ITERATIONS,
			SUBSTEPS_PER_FRAME,
			SOFT_BENCH_FRAMES,
			SOFT_DROPPED_FRAMES if state == "dropped" else SOFT_RESTING_FRAMES
		)
		if not r["ok"]:
			_line("[color=red]soft body benchmark failed[/color]: %s" % r["error"])
			break
		_line(
			(
				"[code]%6d   %6d  %6d   %-7s   %s   %9.2f   %10d   %10.2f[/code]"
				% [
					bodies,
					r["solvers"],
					r["vertices"],
					state,
					_budget(r["frame_ms"]),
					r["record_ms"],
					int(r["dispatches"]),
					r["detections"],
				]
			)
		)
		if bodies == SOFT_BENCH_BODIES.back() and shared:
			var stages: Dictionary = r["stage_ms"]
			var parts := PackedStringArray()
			for stage in stages:
				parts.append("%s %.2f" % [stage, stages[stage]])
			_line("[code]         GPU ms per substep: %s[/code]" % ", ".join(parts))
		_log_soft_benchmark(device, bodies, state, r)
	_line("Frame budget at 60 fps: %.1f ms" % FRAME_MS)
	_status("Soft body benchmark done.")
	%SoftBenchButton.disabled = false


func _log_soft_benchmark(device: String, bodies: int, state: String, r: Dictionary) -> void:
	var exists := FileAccess.file_exists(SOFT_BENCH_LOG)
	var file := FileAccess.open(
		SOFT_BENCH_LOG, FileAccess.READ_WRITE if exists else FileAccess.WRITE
	)
	if file == null:
		_line("[color=orange]cannot write %s[/color]" % SOFT_BENCH_LOG)
		return
	if exists:
		file.seek_end()
	else:
		file.store_line(SOFT_BENCH_LOG_HEADER)
	(
		file
		. store_line(
			(
				"%s,%s,%d,%d,%d,%d,%s,%d,%d,%.3f,%.3f,%d,%.2f"
				% [
					Time.get_datetime_string_from_system(),
					device.replace(",", " "),
					bodies,
					r["solvers"],
					r["vertices"],
					SOFT_BENCH_RESOLUTION,
					state,
					SOFT_BENCH_ITERATIONS,
					SUBSTEPS_PER_FRAME,
					r["frame_ms"],
					r["record_ms"],
					int(r["dispatches"]),
					r["detections"],
				]
			)
		)
	)
	file.close()


func _run_scene_benchmark() -> void:
	%SceneBenchButton.disabled = true
	_line(
		(
			(
				"\n[b]Phase 4 scenes[/b] (each rig as it is, on the GPU: GPU time per tick summed over its"
				+ " solvers, measured after it has run a while). Rows are appended to %s"
			)
			% ProjectSettings.globalize_path(SCENE_BENCH_LOG)
		)
	)
	_line("[code]scene                      verts  solvers   GPU ms/tick (mean / max)   fps[/code]")
	var device: String = NedoGpuDiagnostics.get_device_info()["device_name"]
	for entry in SCENE_BENCH:
		var scene_name: String = entry[0]
		_status("Running %s..." % scene_name)
		var rig: Node = load("res://rigs/%s.tscn" % scene_name).instantiate()
		add_child(rig)
		for i in int(entry[1]):
			await get_tree().process_frame
		var total := 0.0
		var worst := 0.0
		var fps := 0.0
		var samples := 0
		var vertices := 0
		var solvers := 0
		for i in int(entry[2]):
			await get_tree().process_frame
			var groups := {}
			for node in rig.find_children("*", "NedoDeformable3D", true, false):
				var s: Dictionary = (node as NedoDeformable3D).get_last_step_stats()
				if s.has("group_id") and s.has("gpu_ms"):
					groups[s["group_id"]] = [s["gpu_ms"], s.get("group_vertices", 0)]
			var tick := 0.0
			vertices = 0
			for g in groups.values():
				tick += g[0]
				vertices += g[1]
			solvers = groups.size()
			total += tick
			worst = maxf(worst, tick)
			fps += Engine.get_frames_per_second()
			samples += 1
		rig.queue_free()
		await get_tree().process_frame
		var mean := total / maxi(samples, 1)
		fps /= maxi(samples, 1)
		_line(
			(
				"[code]%-24s %7d  %7d   %8.2f / %8.2f       %5.1f[/code]"
				% [scene_name, vertices, solvers, mean, worst, fps]
			)
		)
		_log_scene_benchmark(device, scene_name, vertices, solvers, mean, worst, fps)
	_status("Phase 4 scene benchmark done.")
	%SceneBenchButton.disabled = false


func _log_scene_benchmark(
	device: String,
	scene_name: String,
	vertices: int,
	solvers: int,
	mean: float,
	worst: float,
	fps: float
) -> void:
	var exists := FileAccess.file_exists(SCENE_BENCH_LOG)
	var file := FileAccess.open(
		SCENE_BENCH_LOG, FileAccess.READ_WRITE if exists else FileAccess.WRITE
	)
	if file == null:
		_line("[color=orange]cannot write %s[/color]" % SCENE_BENCH_LOG)
		return
	if exists:
		file.seek_end()
	else:
		file.store_line(SCENE_BENCH_LOG_HEADER)
	(
		file
		. store_line(
			(
				"%s,%s,%s,%d,%d,%.3f,%.3f,%.1f"
				% [
					Time.get_datetime_string_from_system(),
					device.replace(",", " "),
					scene_name,
					vertices,
					solvers,
					mean,
					worst,
					fps,
				]
			)
		)
	)
