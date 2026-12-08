extends NedoRig
## Phase 2 rig: shows the GPU device, runs every compute kernel against its CPU reference at
## several sizes (max error, tolerance, time), and benchmarks the GPU solver iteration.
## See docs/manual-tests/phase2.md.

const SIZES := [1000, 10000, 100000]
## Same grids as the Phase 0 CPU benchmark, plus a large one.
const BENCH_GRIDS := [16, 32, 55, 100, 316]
const BENCH_ITERATIONS := 50
## Real-time budget assumed by the plan: 5 iterations x 5 substeps per 60 Hz frame.
const ITERATIONS_PER_FRAME := 25
const FRAME_MS := 1000.0 / 60.0


func _ready() -> void:
	%InfoButton.pressed.connect(_show_device)
	%RunButton.pressed.connect(_run_checks)
	%BenchButton.pressed.connect(_run_benchmark)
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


static func _sci(value: float) -> String:
	if value == 0.0:
		return "0"
	var exponent := floori(log(absf(value)) / log(10.0))
	return "%.1fe%d" % [value / pow(10.0, exponent), exponent]


func _run_benchmark() -> void:
	%BenchButton.disabled = true
	_line(
		(
			"\n[b]GPU benchmark[/b] (%d iterations per submission; network excludes self-contact and DAT)"
			% BENCH_ITERATIONS
		)
	)
	_line("[code]grid      verts   gradient ms   network ms   est. ms/frame (25 iters)[/code]")
	for size in BENCH_GRIDS:
		await get_tree().process_frame  # let the log redraw between runs
		var r := NedoGpuDiagnostics.benchmark(size, BENCH_ITERATIONS)
		if not r["ok"]:
			_line("[color=red]benchmark failed[/color]: %s" % r["error"])
			break
		var per_frame: float = ITERATIONS_PER_FRAME * (r["gradient_ms"] + r["network_ms"])
		var color := "green" if per_frame < FRAME_MS else "orange"
		_line(
			(
				"[code]%3dx%-3d  %6d   %11.3f   %10.3f   [color=%s]%10.2f[/color][/code]"
				% [size, size, r["vertices"], r["gradient_ms"], r["network_ms"], color, per_frame]
			)
		)
		var stages: Dictionary = r["network_stage_ms"]
		var parts := PackedStringArray()
		for stage in stages:
			parts.append("%s %.3f" % [stage, stages[stage]])
		_line("[code]          network stages (ms): %s[/code]" % ", ".join(parts))
	_line("Frame budget at 60 fps: %.1f ms" % FRAME_MS)
	%BenchButton.disabled = false
