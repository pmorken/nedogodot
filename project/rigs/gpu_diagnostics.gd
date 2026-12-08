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


func _ready() -> void:
	%InfoButton.pressed.connect(_show_device)
	%RunButton.pressed.connect(_run_checks)
	%BenchButton.pressed.connect(_run_benchmark)
	%SolverButton.pressed.connect(_run_solver_checks)
	_show_device()


func _line(text: String) -> void:
	%Log.append_text(text + "\n")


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
		await get_tree().process_frame  # let the log redraw between runs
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
	%RunButton.disabled = false


func _run_solver_checks() -> void:
	%SolverButton.disabled = true
	_line(
		(
			"\n[b]GPU vs CPU solver steps[/b] (two layers falling onto a sphere; each step starts from"
			+ " the CPU's state; tolerance = 4x the CPU's own change when its start state moves by 1 ulp)"
		)
	)
	await get_tree().process_frame
	var report := NedoGpuDiagnostics.check_solver(2000, 1)
	if report["results"].is_empty():
		_line("[color=red]check failed[/color]: %s" % report["error"])
	for row in report["results"]:
		var verdict := "[color=green]pass[/color]" if row["passed"] else "[color=red]FAIL[/color]"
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
		await get_tree().process_frame  # let the log redraw between runs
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
				"\n[b]Whole frames on the GPU solver[/b] (%d iterations x %d substeps, cloth falling onto a"
				+ " sphere, so it re-detects often; recorded, submitted and waited for each frame)"
			)
			% [ITERATIONS_PER_FRAME / SUBSTEPS_PER_FRAME, SUBSTEPS_PER_FRAME]
		)
	)
	_line("[code]grid      verts   frame ms   record ms   dispatches   detections   pairs[/code]")
	for size in BENCH_GRIDS:
		if size > SOLVER_BENCH_MAX_GRID:
			continue
		await get_tree().process_frame
		var r := NedoGpuDiagnostics.benchmark_solver(
			size, ITERATIONS_PER_FRAME / SUBSTEPS_PER_FRAME, SUBSTEPS_PER_FRAME, SOLVER_BENCH_FRAMES
		)
		if not r["ok"]:
			_line("[color=red]solver benchmark failed[/color]: %s" % r["error"])
			break
		_line(
			(
				"[code]%3dx%-3d  %6d   %s   %9.2f   %10d   %10.1f   %d[/code]"
				% [
					size,
					size,
					r["vertices"],
					_budget(r["frame_ms"]),
					r["record_ms"],
					int(r["dispatches"]),
					r["detections"],
					r["contact_pairs"],
				]
			)
		)
	_line("Frame budget at 60 fps: %.1f ms" % FRAME_MS)
	%BenchButton.disabled = false


func _budget(ms: float) -> String:
	return "[color=%s]%.2f ms[/color]" % ["green" if ms < FRAME_MS else "orange", ms]
