extends NedoRig
## Phase 2 rig: shows the GPU device and runs every compute kernel against its CPU reference at
## several sizes (max error, tolerance, time). See docs/manual-tests/phase2.md.

const SIZES := [1000, 100000, 1000000]


func _ready() -> void:
	%InfoButton.pressed.connect(_show_device)
	%RunButton.pressed.connect(_run_checks)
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
