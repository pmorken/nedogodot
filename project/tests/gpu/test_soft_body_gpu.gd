extends "res://tests/test_soft_body.gd"
## NedoSoftBody3D on the GPU backend (windowed). Inherits every CPU soft body test, which here run
## on the GPU (the default backend), and adds GPU-specific checks: the backend is really active,
## matches the CPU, hands its state over, and draws surfaces and embedded meshes through the GPU
## materials.


func _make_jelly(mesh: Mesh) -> NedoSoftBody3D:
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_MESH
	body.source_mesh = mesh
	body.resolution = 4
	return body


func _worst_distance(a: PackedVector3Array, b: PackedVector3Array) -> float:
	var worst := 0.0
	for i in mini(a.size(), b.size()):
		worst = maxf(worst, a[i].distance_to(b[i]))
	return worst


# Headless the GPU falls back; here it must be active.
func test_gpu_backend_falls_back_to_cpu_headless() -> void:
	var ball := _make_ball(0.1, 4, 0.5)
	add_to_tree(ball)
	check_eq(ball.backend, NedoDeformable3D.BACKEND_GPU, "default backend")
	check(ball.simulate_steps(3), ball.get_last_error())
	check_eq(ball.get_active_backend(), NedoDeformable3D.BACKEND_GPU, "active backend")
	check_eq(ball.get_last_step_stats().get("backend", ""), "GPU", "backend in stats")


func test_gpu_matches_cpu_backend() -> void:
	# A squashed ball springing back for a few steps: the backends differ only by float rounding,
	# which the 15 network iterations per step amplify. As in NedoGpuDiagnostics.check_solver, the
	# GPU may differ from the CPU by 4x the CPU's own change when its start moves by about an ulp.
	var gpu := _make_ball(0.1, 6, 0.5)
	var cpu := _make_ball(0.1, 6, 0.5)
	var nudged := _make_ball(0.1, 6, 0.5)
	cpu.backend = NedoDeformable3D.BACKEND_CPU
	cpu.share_solver = false  # overlaps its GPU twin on purpose
	nudged.backend = NedoDeformable3D.BACKEND_CPU
	nudged.share_solver = false  # overlaps its GPU twin on purpose
	for body in [gpu, cpu, nudged]:
		add_to_tree(body)
		check(body.simulate_steps(0), "build failed")
	var squashed := cpu.get_simulated_positions()
	for i in squashed.size():
		var p := squashed[i] - Vector3(0, 0.5, 0)
		squashed[i] = Vector3(1.2 * p.x, 0.7 * p.y + 0.5, 1.2 * p.z)
	var ulp := squashed.duplicate()
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	for i in ulp.size():
		ulp[i] += Vector3(rng.randf_range(-6e-8, 6e-8), rng.randf_range(-6e-8, 6e-8), 0.0)
	check(gpu.set_simulated_positions(squashed) and cpu.set_simulated_positions(squashed), "set")
	check(nudged.set_simulated_positions(ulp), "set nudged")
	for body in [gpu, cpu, nudged]:
		check(body.simulate_steps(5), "simulate_steps failed")
	var a := gpu.get_simulated_positions()
	var b := cpu.get_simulated_positions()
	check_eq(a.size(), b.size(), "vertex counts")
	check(_worst_distance(b, squashed) > 1e-3, "the ball did not spring back")
	var sensitivity := _worst_distance(nudged.get_simulated_positions(), b)
	check(
		_worst_distance(a, b) <= 4.0 * sensitivity + 1e-6,
		(
			"GPU and CPU differ by %s m after 5 steps (CPU sensitivity %s m)"
			% [String.num_scientific(_worst_distance(a, b)), String.num_scientific(sensitivity)]
		)
	)


func test_backend_switch_keeps_state() -> void:
	var body := _make_jelly(TorusMesh.new())
	body.position = Vector3(0, 1, 0)
	add_to_tree(body)
	body.simulate_steps(10)
	var on_gpu := body.get_simulated_positions()
	body.backend = NedoDeformable3D.BACKEND_CPU
	body.simulate_steps(0)
	check_eq(body.get_active_backend(), NedoDeformable3D.BACKEND_CPU, "switched to CPU")
	check_eq(body.get_simulated_positions(), on_gpu, "positions carried over to the CPU")
	body.simulate_steps(5)
	var on_cpu := body.get_simulated_positions()
	var drawn_cpu := body.get_rendered_positions()
	body.backend = NedoDeformable3D.BACKEND_GPU
	body.simulate_steps(0)
	check_eq(body.get_active_backend(), NedoDeformable3D.BACKEND_GPU, "switched back to GPU")
	check_eq(body.get_simulated_positions(), on_cpu, "positions carried over to the GPU")
	# The same state drawn by both backends: the GPU skinning matches the CPU's.
	var drawn_gpu := body.get_rendered_positions()
	check_eq(drawn_gpu.size(), drawn_cpu.size(), "render vertex counts")
	check(
		_worst_distance(drawn_gpu, drawn_cpu) < 1e-5,
		"drawn positions differ by %f" % _worst_distance(drawn_gpu, drawn_cpu)
	)


func test_gpu_draws_deformed_embedded_mesh_like_the_cpu() -> void:
	var gpu := _make_jelly(CapsuleMesh.new())
	var cpu := _make_jelly(CapsuleMesh.new())
	cpu.backend = NedoDeformable3D.BACKEND_CPU
	cpu.share_solver = false  # overlaps its GPU twin on purpose
	add_to_tree(gpu)
	add_to_tree(cpu)
	check(gpu.simulate_steps(1) and cpu.simulate_steps(1), "simulate_steps failed")
	# The same squash and shear on both (skinning is exact for any affine map).
	var moved := cpu.get_simulated_positions()
	for i in moved.size():
		var p := moved[i]
		moved[i] = Vector3(p.x + 0.5 * p.y, 0.6 * p.y, 1.2 * p.z)
	check(gpu.set_simulated_positions(moved) and cpu.set_simulated_positions(moved), "set")
	gpu.gravity_scale = 0.0
	cpu.gravity_scale = 0.0
	check(gpu.simulate_steps(1) and cpu.simulate_steps(1), "simulate_steps failed")
	var gp := gpu.get_rendered_positions()
	var cp := cpu.get_rendered_positions()
	check(_worst_distance(gp, cp) < 1e-4, "positions differ by %f" % _worst_distance(gp, cp))
	var gn := gpu.get_rendered_normals()
	var cn := cpu.get_rendered_normals()
	var worst := 0.0
	for i in mini(gn.size(), cn.size()):
		worst = maxf(worst, 1.0 - gn[i].dot(cn[i]))
	check(worst < 1e-3, "normals differ (1 - cos = %f)" % worst)


func test_gpu_surface_normals_point_out() -> void:
	var ball := _make_ball(0.1, 4, 0.0)
	ball.gravity_scale = 0.0
	add_to_tree(ball)
	check(ball.simulate_steps(1), ball.get_last_error())
	var positions := ball.get_rendered_positions()
	var normals := ball.get_rendered_normals()
	check_eq(normals.size(), positions.size(), "a normal per render vertex")
	var inward := 0
	for i in positions.size():
		inward += 1 if normals[i].dot(positions[i]) <= 0.0 else 0
	check_eq(inward, 0, "boundary normals point out of the ball")


# On the GPU every surface is drawn by its own GPU material, reading its own range of the textures.
func test_mesh_shape_keeps_surfaces_and_materials() -> void:
	var red := StandardMaterial3D.new()
	red.albedo_color = Color.RED
	var blue := StandardMaterial3D.new()
	blue.albedo_color = Color.BLUE
	var mesh := ArrayMesh.new()
	var top := BoxMesh.new()
	top.size = Vector3(0.2, 0.1, 0.2)
	var arrays := top.get_mesh_arrays()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var shifted: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	for i in shifted.size():
		shifted[i] += Vector3(0, -0.1, 0)
	arrays[Mesh.ARRAY_VERTEX] = shifted
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	mesh.surface_set_material(0, red)
	mesh.surface_set_material(1, blue)
	var body := _make_jelly(mesh)
	add_to_tree(body)
	check(body.simulate_steps(2), body.get_last_error())
	check_eq(body.mesh.get_surface_count(), 2, "both surfaces drawn")
	var first := body.mesh.surface_get_material(0) as ShaderMaterial
	var second := body.mesh.surface_get_material(1) as ShaderMaterial
	check(first != null and second != null, "GPU materials on both surfaces")
	if first == null or second == null:
		return
	check_eq(first.get_shader_parameter("albedo"), Color.RED, "surface 0 albedo")
	check_eq(second.get_shader_parameter("albedo"), Color.BLUE, "surface 1 albedo")
	check_eq(first.get_shader_parameter("nedo_vertex_offset"), 0, "surface 0 offset")
	check_eq(second.get_shader_parameter("nedo_vertex_offset"), shifted.size(), "surface 1 offset")
	# material_override applies to every surface (each with its offset) and comes back on the CPU.
	var override := StandardMaterial3D.new()
	override.albedo_color = Color.GREEN
	body.material_override = override
	body.simulate_steps(1)
	var overridden := body.mesh.surface_get_material(1) as ShaderMaterial
	check(
		overridden != null and overridden.get_shader_parameter("albedo") == Color.GREEN,
		"override drawn on surface 1"
	)
	check(body.material_override == null, "override hidden while the GPU draws per surface")
	body.backend = NedoDeformable3D.BACKEND_CPU
	body.simulate_steps(1)
	check(body.material_override == override, "override restored on the CPU backend")
