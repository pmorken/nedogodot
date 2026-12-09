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


func test_tet_meshes_build() -> void:
	for shape in ["box", "ball"]:
		var r := NedoDiagnostics.make_tet_mesh(shape, 4, 0.3)
		check(r["ok"], "%s: %s" % [shape, r["error"]])
		if not r["ok"]:
			continue
		check(r["tets"].size() % 4 == 0 and r["tets"].size() > 0, "%s: tets" % shape)
		check(r["faces"].size() % 3 == 0 and r["faces"].size() > 0, "%s: faces" % shape)
		check(r["min_tet_volume"] > 0.0, "%s: positive tet volumes" % shape)
		check(absf(r["energy"]) < 1e-6, "%s: no energy at rest, got %f" % [shape, r["energy"]])
	var box := NedoDiagnostics.make_tet_mesh("box", 4, 0.3)
	check(absf(box["volume"] - 0.027) < 1e-6, "box volume %f" % box["volume"])
	check(absf(box["mass"] - 27.0) < 1e-3, "box mass %f (1000 kg/m^3)" % box["mass"])


func test_squashed_tet_mesh_stores_energy() -> void:
	var soft := NedoDiagnostics.make_tet_mesh("ball", 6, 0.3, 3.0e4, 0.4, true, 0.2)
	var stiff := NedoDiagnostics.make_tet_mesh("ball", 6, 0.3, 3.0e5, 0.4, true, 0.2)
	check(soft["energy"] > 0.0, "squashed energy should be positive")
	check(
		absf(stiff["energy"] / soft["energy"] - 10.0) < 1e-3,
		"energy scales with Young's modulus: %f" % (stiff["energy"] / soft["energy"])
	)


func test_tet_mesh_rejects_bad_arguments() -> void:
	check(not NedoDiagnostics.make_tet_mesh("cone", 4, 0.3)["ok"], "unknown shape accepted")
	check(not NedoDiagnostics.make_tet_mesh("box", 0, 0.3)["ok"], "resolution 0 accepted")
	check(not NedoDiagnostics.make_tet_mesh("ball", 4, 0.3, 1e5, 0.5)["ok"], "Poisson 0.5 accepted")


func test_tet_demo_scenes_run() -> void:
	for scene in [
		"beam_stiffness", "beam_mass", "ball_drop", "flat_recover", "jitter_recover", "hanging"
	]:
		var demo := NedoTetDemo.new()
		check(demo.setup(scene, 4), "%s: %s" % [scene, demo.get_last_error()])
		var r: Dictionary = demo.step(10)
		check(r["positions"].size() == demo.get_info()["vertices"], "%s: positions" % scene)
		check(demo.get_faces().size() % 3 == 0 and demo.get_faces().size() > 0, "%s: faces" % scene)
		check_eq(r["intersections"], 0, "%s intersections" % scene)
		for p in r["positions"]:
			if not (is_finite(p.x) and is_finite(p.y) and is_finite(p.z)):
				check(false, "%s: non-finite position" % scene)
				break
	check(not NedoTetDemo.new().setup("teapot", 4), "unknown scene accepted")


func test_tet_demo_flattened_ball_recovers() -> void:
	var demo := NedoTetDemo.new()
	demo.setup("flat_recover", 4)
	var r: Dictionary = demo.step(240)  # 2 s
	check_eq(r["inverted"], 0, "inverted tets after 2 s")
	check(r["min_volume_ratio"] > 0.9, "smallest tet volume ratio %f" % r["min_volume_ratio"])


func test_tet_demo_hanging_column_matches_theory() -> void:
	var demo := NedoTetDemo.new()
	demo.setup("hanging", 4)
	var r: Dictionary = demo.step(240)  # 2 s
	check(
		absf(r["stretch_mm"] / r["analytic_mm"] - 1.0) < 0.05,
		"stretch %f mm vs %f mm" % [r["stretch_mm"], r["analytic_mm"]]
	)
