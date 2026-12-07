extends NedoRig
## Phase 0 rig: checks that the extension loads, the weights parse, and measures CPU cost of
## the network and the cloth gradient at several mesh sizes. See docs/manual-tests/phase0.md.

const WEIGHTS := "res://addons/nedogodot/weights/nedo_2026-12-05.nedow"
const GRID_SIZES := [16, 32, 55, 100]
## Real-time budget assumed by the plan: 5 iterations x 5 substeps per 60 Hz frame.
const ITERATIONS_PER_FRAME := 25
const FRAME_MS := 1000.0 / 60.0

@onready var _log: RichTextLabel = %Log


func _ready() -> void:
	%LoadButton.pressed.connect(_load_weights)
	%BenchButton.pressed.connect(_run_benchmarks)
	_line(
		(
			"[b]nedogodot[/b] %s (upstream NeDO %s)"
			% [NedoDiagnostics.get_version(), NedoDiagnostics.get_upstream_commit()]
		)
	)
	_load_weights()


func _line(text: String) -> void:
	_log.append_text(text + "\n")


func _load_weights() -> void:
	var info := NedoDiagnostics.load_weights(WEIGHTS)
	if info["ok"]:
		_line(
			(
				"[color=green]Weights OK[/color]: %d parameters, width %d, depth %d"
				% [info["parameters"], info["width"], info["depth"]]
			)
		)
	else:
		_line("[color=red]Weights FAILED[/color]: %s" % info["error"])


func _run_benchmarks() -> void:
	%BenchButton.disabled = true
	_line("\n[b]CPU benchmark[/b] (single thread, debug build is slower than release)")
	_line("[code]grid      verts   network ms/iter   gradient ms   est. ms/frame (25 iters)[/code]")
	for size in GRID_SIZES:
		await get_tree().process_frame  # let the log redraw between runs
		var net := NedoDiagnostics.benchmark_network(WEIGHTS, size, 3)
		var grad := NedoDiagnostics.benchmark_cloth_gradient(size, 3)
		if not net["ok"] or not grad["ok"]:
			_line("[color=red]benchmark failed[/color]: %s %s" % [net["error"], grad["error"]])
			break
		var per_frame: float = (
			ITERATIONS_PER_FRAME * (net["ms_per_iteration"] + grad["ms_per_gradient"])
		)
		var color := "green" if per_frame < FRAME_MS else "orange"
		_line(
			(
				"[code]%3dx%-3d  %6d   %15.2f   %11.2f   [color=%s]%10.1f[/color][/code]"
				% [
					size,
					size,
					net["vertices"],
					net["ms_per_iteration"],
					grad["ms_per_gradient"],
					color,
					per_frame
				]
			)
		)
	_line("Frame budget at 60 fps: %.1f ms" % FRAME_MS)
	%BenchButton.disabled = false
