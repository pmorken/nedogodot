extends NedoTestCase
## GPU tests: need a RenderingDevice, so they run windowed:
##   godot --path project -s res://tests/run_tests.gd -- --dir=res://tests/gpu
## Every kernel is compared against its CPU reference in src/core.


func test_device_is_available() -> void:
	var info := NedoGpuDiagnostics.get_device_info()
	check(info["available"], "no GPU device: %s" % info["error"])
	check(not String(info["device_name"]).is_empty(), "device has no name")


func test_kernels_match_cpu() -> void:
	# Several sizes: one partial workgroup, an exact multiple of the group size, and a large one.
	for vertex_count in [1, 64, 1000, 100003]:
		var report := NedoGpuDiagnostics.check_kernels(vertex_count, vertex_count)
		check(
			not report["results"].is_empty(),
			"n=%d: no results (%s)" % [vertex_count, report["error"]]
		)
		for row in report["results"]:
			check(
				row["passed"],
				(
					"n=%d %s/%s: max error %s > tolerance %s %s"
					% [
						vertex_count,
						row["kernel"],
						row["variant"],
						String.num_scientific(row["max_error"]),
						String.num_scientific(row["tolerance"]),
						row["error"]
					]
				)
			)


func test_empty_input_dispatches_nothing() -> void:
	var report := NedoGpuDiagnostics.check_kernels(0, 1)
	check(report["ok"], "n=0 failed: %s" % str(report))


func test_compile_errors_are_reported() -> void:
	var good := NedoGpuDiagnostics.compile_glsl(
		"#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}\n"
	)
	check(good["ok"], "valid shader rejected: %s" % good["error"])
	var bad := NedoGpuDiagnostics.compile_glsl(
		"#version 450\nlayout(local_size_x = 1) in;\nvoid main() { undefined_call(); }\n"
	)
	check(not bad["ok"], "invalid shader accepted")
	check(String(bad["error"]).contains("undefined_call"), "error does not name the problem")


func test_benchmark_runs() -> void:
	var r := NedoGpuDiagnostics.benchmark(8, 3)
	check(r["ok"], "benchmark failed: %s" % r["error"])
	check_eq(r["vertices"], 64, "benchmark vertex count")
	check(r["network_ms"] > 0.0 and r["gradient_ms"] > 0.0, "benchmark reported no time")
	check_eq(r["network_stage_ms"].size(), 6, "network stages timed")
	var bad := NedoGpuDiagnostics.benchmark(1, 3)
	check(not bad["ok"], "benchmark accepted a 1x1 grid")
