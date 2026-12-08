extends NedoTestCase
## Integration tests for the NedoDiagnostics binding.

const WEIGHTS := "res://addons/nedogodot/weights/nedo_2026-12-05.nedow"


func test_version_is_reported() -> void:
	check(not NedoDiagnostics.get_version().is_empty(), "version string is empty")
	check(NedoDiagnostics.get_upstream_commit().length() >= 7, "upstream commit missing")


func test_default_weights_load() -> void:
	var info := NedoDiagnostics.load_weights(WEIGHTS)
	check(info["ok"], "weights failed to load: %s" % info["error"])
	check_eq(info["parameters"], 113574, "parameter count")
	check_eq(info["width"], 96, "network width")
	check_eq(info["depth"], 1, "network depth")


func test_missing_weights_report_error() -> void:
	var info := NedoDiagnostics.load_weights("res://does/not/exist.nedow")
	check(not info["ok"], "missing file reported ok")
	check(str(info["error"]).contains("not found"), "unexpected error text: %s" % info["error"])


func test_non_archive_file_is_rejected() -> void:
	var info := NedoDiagnostics.load_weights("res://project.godot")
	check(not info["ok"], "project.godot accepted as weights")


func test_benchmarks_run_on_small_grids() -> void:
	var net := NedoDiagnostics.benchmark_network(WEIGHTS, 8, 2)
	check(net["ok"], "network benchmark failed: %s" % net.get("error", ""))
	check_eq(net["vertices"], 64, "network benchmark vertex count")
	check(net["ms_per_iteration"] > 0.0, "network timing not positive")
	var grad := NedoDiagnostics.benchmark_cloth_gradient(8, 2)
	check(grad["ok"], "gradient benchmark failed")
	check_eq(grad["faces"], 98, "gradient benchmark face count")


func test_benchmark_rejects_bad_arguments() -> void:
	check(not NedoDiagnostics.benchmark_network(WEIGHTS, 1, 1)["ok"], "grid_size 1 accepted")
	check(not NedoDiagnostics.benchmark_cloth_gradient(8, 0)["ok"], "0 iterations accepted")


func test_gpu_diagnostics_degrade_gracefully() -> void:
	# Headless runs have no RenderingDevice: the GPU entry points must explain that, not crash.
	var info := NedoGpuDiagnostics.get_device_info()
	if info["available"]:
		return  # running windowed; covered by res://tests/gpu
	check(not String(info["error"]).is_empty(), "unavailable device without an explanation")
	var report := NedoGpuDiagnostics.check_kernels(16, 1)
	check(not report["ok"], "kernel check claimed success without a device")
	check(not String(report["error"]).is_empty(), "kernel check failed without an explanation")


func test_gpu_dat_demo_degrades_gracefully() -> void:
	if NedoGpuDiagnostics.get_device_info()["available"]:
		return  # running windowed; covered by res://tests/gpu
	var demo := NedoGpuDatDemo.new()
	check(not demo.setup(8, 2, 0.006), "setup succeeded without a GPU")
	check(not demo.get_last_error().is_empty(), "no explanation")
	check(demo.step(0.001, true).is_empty(), "step ran without setup")
