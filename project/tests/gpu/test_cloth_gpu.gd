extends "res://tests/test_cloth.gd"
## NedoCloth3D on the GPU backend (windowed). Inherits every CPU cloth test, which here run on the
## GPU (the default backend), and adds GPU-specific checks: the backend is really active, matches
## the CPU, hands its state over, and draws through the GPU material.

const CUSTOM_SHADER := """shader_type spatial;
render_mode world_vertex_coords;
#include "res://addons/nedogodot/shaders/nedo_cloth.gdshaderinc"

void vertex() {
	VERTEX = nedo_cloth_position(VERTEX_ID);
	NORMAL = nedo_cloth_normal(VERTEX_ID);
}
"""


func test_gpu_backend_is_active() -> void:
	var cloth := _make_sheet(0.4, 8)
	add_to_tree(cloth)
	check_eq(cloth.backend, NedoCloth3D.BACKEND_GPU, "default backend")
	check(cloth.simulate_steps(3), "simulate_steps failed: %s" % cloth.get_last_error())
	check_eq(cloth.get_active_backend(), NedoCloth3D.BACKEND_GPU, "active backend")
	check_eq(cloth.get_last_step_stats().get("backend", ""), "GPU", "backend in stats")


## NedoGpuDiagnostics' stage profiling: with real frames each tick's first substep times its stages
## (gpu_stages in the stats, together about a fifth of the tick's 5 substeps); off, the stats carry
## no stages and the step records no marks.
func test_stage_profiling_times_each_stage() -> void:
	var cloth := _make_sheet(0.4, 10)
	add_to_tree(cloth)
	NedoGpuDiagnostics.set_stage_profiling(true)
	check(NedoGpuDiagnostics.get_stage_profiling(), "profiling on")
	var stages := {}
	var tick_ms := 0.0
	for i in 30:
		await tree.physics_frame
		var stats := cloth.get_last_step_stats()
		if stats.has("gpu_stages") and stats.has("gpu_ms"):
			stages = stats["gpu_stages"]
			tick_ms = stats["gpu_ms"]
	NedoGpuDiagnostics.set_stage_profiling(false)
	for stage in ["predict", "gradient", "network", "propose", "finish"]:
		check(stages.get(stage, 0.0) > 0.0, "stage %s timed: %s" % [stage, stages])
	var total := 0.0
	for stage in stages:
		total += stages[stage]
	check(
		total > 0.0 and total < tick_ms,
		"one substep %.3f ms within the tick's %.3f" % [total, tick_ms]
	)


## Dispatch profiling: a window of dispatches timed each frame until the substep is covered, then
## gpu_dispatches {kernel: ms} and gpu_dispatch_calls {kernel: count} in the stats, the calls adding
## up to gpu_dispatch_count; the kernels' times about one substep's.
func test_dispatch_profiling_times_each_kernel() -> void:
	var cloth := _make_sheet(0.4, 10)
	add_to_tree(cloth)
	NedoGpuDiagnostics.set_stage_profiling(true)
	NedoGpuDiagnostics.set_dispatch_profiling(true)
	check(NedoGpuDiagnostics.get_dispatch_profiling(), "dispatch profiling on")
	var stats := {}
	for i in 60:
		await tree.physics_frame
		stats = cloth.get_last_step_stats()
	NedoGpuDiagnostics.set_dispatch_profiling(false)
	NedoGpuDiagnostics.set_stage_profiling(false)
	check(stats.has("gpu_dispatches"), "kernels timed: %s" % [stats.keys()])
	if not stats.has("gpu_dispatches"):
		return
	var kernels: Dictionary = stats["gpu_dispatches"]
	var calls: Dictionary = stats["gpu_dispatch_calls"]
	for kernel in ["predict", "cloth_gradient", "network_block", "solver_propose", "solver_finish"]:
		check(kernels.get(kernel, 0.0) > 0.0, "kernel %s timed: %s" % [kernel, kernels])
	var total := 0.0
	var count := 0.0
	for kernel in kernels:
		total += kernels[kernel]
		count += calls[kernel]
	check_eq(roundi(count), stats["gpu_dispatch_count"], "dispatches a substep")
	check(
		total > 0.0 and total < stats.get("gpu_ms", 0.0),
		"one substep %.3f ms within the tick's %.3f" % [total, stats.get("gpu_ms", 0.0)]
	)


func test_gpu_matches_cpu_backend() -> void:
	# Free-running from rest for a few steps: the backends differ only by float rounding.
	var gpu := _make_sheet(0.4, 10)
	var cpu := _make_sheet(0.4, 10)
	cpu.backend = NedoCloth3D.BACKEND_CPU
	cpu.share_solver = false  # overlaps its GPU twin on purpose
	add_to_tree(gpu)
	add_to_tree(cpu)
	check(gpu.simulate_steps(4) and cpu.simulate_steps(4), "simulate_steps failed")
	var a := gpu.get_simulated_positions()
	var b := cpu.get_simulated_positions()
	check_eq(a.size(), b.size(), "vertex counts")
	var worst := 0.0
	var fallen := 0.0
	for i in a.size():
		worst = maxf(worst, a[i].distance_to(b[i]))
		fallen = maxf(fallen, -b[i].y)
	check(fallen > 1e-4, "the cloth did not move (%.6f m)" % fallen)
	check(worst < 1e-5, "GPU and CPU differ by %s m after 4 steps" % String.num_scientific(worst))


func test_backend_switch_keeps_state() -> void:
	var cloth := _make_sheet(0.4, 8)
	add_to_tree(cloth)
	cloth.simulate_steps(10)
	var on_gpu := cloth.get_simulated_positions()
	cloth.backend = NedoCloth3D.BACKEND_CPU
	cloth.simulate_steps(0)  # rebuilds on the new backend without stepping
	check_eq(cloth.get_active_backend(), NedoCloth3D.BACKEND_CPU, "switched to CPU")
	check_eq(cloth.get_simulated_positions(), on_gpu, "positions carried over to the CPU")
	cloth.simulate_steps(5)
	var on_cpu := cloth.get_simulated_positions()
	cloth.backend = NedoCloth3D.BACKEND_GPU
	cloth.simulate_steps(0)
	check_eq(cloth.get_active_backend(), NedoCloth3D.BACKEND_GPU, "switched back to GPU")
	check_eq(cloth.get_simulated_positions(), on_cpu, "positions carried over to the GPU")


func test_gpu_material_draws_from_textures() -> void:
	var cloth := _make_sheet(0.4, 4)
	add_to_tree(cloth)
	cloth.simulate_steps(1)
	var material := cloth.mesh.surface_get_material(0) as ShaderMaterial
	check(material != null, "the GPU mesh has no ShaderMaterial")
	if material != null:
		check(
			material.get_shader_parameter("nedo_positions") is Texture2DRD,
			"positions texture not bound"
		)
		check(
			material.get_shader_parameter("nedo_normals") is Texture2DRD,
			"normals texture not bound"
		)


func test_material_override_is_swapped_and_restored() -> void:
	var cloth := _make_sheet(0.4, 4)
	var original := StandardMaterial3D.new()
	original.albedo_color = Color(0.2, 0.4, 0.6)
	cloth.material_override = original
	add_to_tree(cloth)
	cloth.simulate_steps(1)
	var gpu_material := cloth.material_override as ShaderMaterial
	check(gpu_material != null, "material_override not replaced by its GPU version")
	if gpu_material != null:
		check_eq(
			gpu_material.get_shader_parameter("albedo"), original.albedo_color, "albedo copied"
		)
	cloth.backend = NedoCloth3D.BACKEND_CPU
	cloth.simulate_steps(1)
	check(cloth.material_override == original, "material_override not restored on the CPU backend")


func test_custom_shader_material_gets_the_textures() -> void:
	var shader := Shader.new()
	shader.code = CUSTOM_SHADER
	var custom := ShaderMaterial.new()
	custom.shader = shader
	var cloth := _make_sheet(0.4, 4)
	cloth.material_override = custom
	add_to_tree(cloth)
	cloth.simulate_steps(1)
	check(cloth.material_override == custom, "a nedo-aware ShaderMaterial was replaced")
	check(
		custom.get_shader_parameter("nedo_positions") is Texture2DRD, "positions texture not bound"
	)


func test_solver_matches_cpu() -> void:
	var report := NedoGpuDiagnostics.check_solver(500, 1)
	check(not report["results"].is_empty(), "no results: %s" % report["error"])
	for row in report["results"]:
		check(
			row["passed"],
			(
				"%s: max error %s > tolerance %s %s"
				% [
					row["variant"],
					String.num_scientific(row["max_error"]),
					String.num_scientific(row["tolerance"]),
					row["error"]
				]
			)
		)


func test_solver_check_runs_one_at_a_time() -> void:
	var count := NedoGpuDiagnostics.get_solver_check_count()
	check(count == 15, "expected 15 solver checks, got %d" % count)
	# The cheapest check (gravity, no self-contact) alone gives exactly one row.
	var report := NedoGpuDiagnostics.check_solver(200, 1, 2)
	check(report["results"].size() == 1, "check 2 alone: %d rows" % report["results"].size())
	check(report["ok"], "check 2 alone failed: %s" % str(report["results"]))
	var bad := NedoGpuDiagnostics.check_solver(200, 1, count)
	check(bad["results"].is_empty() and bad["error"] != "", "out-of-range check index accepted")


func test_solver_benchmark_runs() -> void:
	var r := NedoGpuDiagnostics.benchmark_solver(12, 3, 2, 2)
	check(r["ok"], "benchmark_solver failed: %s" % r["error"])
	check(r["frame_ms"] > 0.0 and r["dispatches"] > 0.0, "benchmark_solver reported nothing")
