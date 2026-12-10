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
	check(r["contact_pairs"] > 0, "self-contact benchmark found no pairs")
	check(r["detect_ms"] > 0.0 and r["dat_ms"] > 0.0, "self-contact stages not timed")
	var bad := NedoGpuDiagnostics.benchmark(1, 3)
	check(not bad["ok"], "benchmark accepted a 1x1 grid")


func test_soft_body_benchmark_runs_shared_and_separate() -> void:
	var shared := NedoGpuDiagnostics.benchmark_soft_bodies(2, 4, true, 3, 2, 2, 3)
	var separate := NedoGpuDiagnostics.benchmark_soft_bodies(2, 4, false, 3, 2, 2, 3)
	check(
		shared["ok"] and separate["ok"],
		"soft benchmark failed: %s %s" % [shared["error"], separate["error"]]
	)
	check_eq(shared["solvers"], 1, "one shared solver")
	check_eq(separate["solvers"], 2, "a solver per body")
	check_eq(shared["vertices"], separate["vertices"], "same bodies")
	check(shared["frame_ms"] > 0.0, "no frame time")
	check(not shared["stage_ms"].is_empty(), "no stage times")
	check(not NedoGpuDiagnostics.benchmark_soft_bodies(0)["ok"], "0 bodies accepted")


func test_dat_demo_keeps_layers_apart() -> void:
	var demo := NedoGpuDatDemo.new()
	check(demo.setup(16, 3, 0.006), "setup failed: %s" % demo.get_last_error())
	var refreshes := 0
	for i in 30:
		var r := demo.step(0.004, true)
		check_eq(r["intersections"], 0, "step %d with DAT" % i)
		refreshes += 1 if r["refreshed"] else 0
	check(refreshes >= 1, "GPU detection never ran")
	# Without DAT the same jolts tangle the layers: shows the intersection count can catch it.
	demo.reset()
	var crossed := false
	for i in 30:
		crossed = crossed or demo.step(0.004, false)["intersections"] > 0
	check(crossed, "layers never crossed without DAT (test has no power)")
