extends NedoTestCase
## Integration tests for NedoSoftBody3D and NedoTetMesh (headless: the CPU backend; the GPU backend
## runs in tests/gpu).

const ASSETS := "res://rigs/assets/tet/"


func _make_ball(radius: float, resolution: int, height: float) -> NedoSoftBody3D:
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_BALL
	body.radius = radius
	body.resolution = resolution
	body.position = Vector3(0, height, 0)
	return body


func _add_floor() -> void:
	var floor_body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	floor_body.add_child(shape)
	add_to_tree(floor_body)


func test_generated_shapes_build() -> void:
	var ball := _make_ball(0.1, 4, 0.5)
	add_to_tree(ball)
	check(ball.simulate_steps(1), "ball: %s" % ball.get_last_error())
	check_eq(ball.get_simulated_vertex_count(), 125, "4-cell ball vertices")
	check_eq(ball.get_tet_count(), 384, "4-cell ball tets")
	var box := NedoSoftBody3D.new()
	box.shape = NedoSoftBody3D.SHAPE_BOX
	box.size = Vector3(0.4, 0.1, 0.2)
	box.resolution = 8
	add_to_tree(box)
	check(box.simulate_steps(1), "box: %s" % box.get_last_error())
	check_eq(box.get_simulated_vertex_count(), 9 * 3 * 5, "8 x 2 x 4-cell box vertices")
	check(box.mesh != null and box.mesh.get_surface_count() == 1, "the box renders its surface")


func test_ball_falls_onto_the_floor_and_rests_on_it() -> void:
	_add_floor()
	var ball := _make_ball(0.1, 4, 0.2)
	add_to_tree(ball)
	for i in 6:  # 1.2 s at 1/300 s per step
		check(ball.simulate_steps(60), ball.get_last_error())
	var lowest := INF
	var highest := -INF
	for p in ball.get_simulated_positions():
		lowest = minf(lowest, p.y)
		highest = maxf(highest, p.y)
	check(lowest > -0.001, "ball sank into the floor: lowest %f" % lowest)
	check(lowest < 0.01, "ball should rest on the floor: lowest %f" % lowest)
	check(highest > 0.15, "ball collapsed: height %f" % highest)
	check_eq(ball.count_inverted_tets(), 0, "inverted tets")
	check_eq(ball.count_self_intersections(), 0, "self-intersections")


func test_pinned_vertices_hold_and_follow_the_node() -> void:
	var box := NedoSoftBody3D.new()
	box.shape = NedoSoftBody3D.SHAPE_BOX
	box.size = Vector3(0.3, 0.05, 0.05)
	box.resolution = 6
	box.self_collision = false
	add_to_tree(box)
	var pinned := box.pin_vertices_in_box(AABB(Vector3(-0.16, -0.1, -0.1), Vector3(0.02, 0.2, 0.2)))
	check_eq(pinned, 4, "the -x end face has 2 x 2 vertices")
	box.simulate_steps(60)
	var rest := box.get_generated_tet_mesh().vertices
	var positions := box.get_simulated_positions()
	for i in box.pinned_vertices:
		check(positions[i].distance_to(rest[i]) < 1e-5, "pinned vertex %d moved" % i)
	var tip_sag := 0.0
	for i in rest.size():
		if rest[i].x > 0.14:
			tip_sag = maxf(tip_sag, rest[i].y - positions[i].y)
	check(tip_sag > 0.001, "the free end should sag under gravity (%f m)" % tip_sag)
	box.position = Vector3(0, 1, 0)
	box.simulate_steps(10)
	positions = box.get_simulated_positions()
	check(
		(
			positions[box.pinned_vertices[0]].distance_to(
				rest[box.pinned_vertices[0]] + Vector3(0, 1, 0)
			)
			< 1e-4
		),
		"pins follow the node"
	)


func test_material_presets_and_live_changes() -> void:
	var ball := _make_ball(0.1, 4, 0.5)
	check_eq(ball.material_preset, NedoSoftBody3D.PRESET_SOFT_RUBBER, "default preset")
	check_eq(ball.young_modulus, 1.0e5, "soft rubber E")
	ball.material_preset = NedoSoftBody3D.PRESET_GEL
	check_eq(ball.young_modulus, 1.5e4, "gel E")
	check(is_equal_approx(ball.poisson_ratio, 0.45), "gel Poisson %f" % ball.poisson_ratio)
	ball.young_modulus = 2.0e4
	check_eq(ball.material_preset, NedoSoftBody3D.PRESET_CUSTOM, "editing E switches to Custom")
	add_to_tree(ball)
	ball.simulate_steps(30)
	var before := ball.get_simulated_positions()
	ball.young_modulus = 3.0e5
	ball.simulate_steps(0)
	check_eq(ball.get_simulated_positions(), before, "a material change keeps the simulation")


func test_gpu_backend_falls_back_to_cpu_headless() -> void:
	var ball := _make_ball(0.1, 2, 0.5)
	check_eq(ball.backend, NedoDeformable3D.BACKEND_GPU, "soft bodies default to the GPU backend")
	add_to_tree(ball)
	check(ball.simulate_steps(1), ball.get_last_error())
	check_eq(
		ball.get_active_backend(), NedoDeformable3D.BACKEND_CPU, "no RenderingDevice: the CPU runs"
	)


func test_tet_mesh_files_load() -> void:
	var msh := NedoTetMesh.load_file(ASSETS + "torus.msh")
	var tetgen := NedoTetMesh.load_file(ASSETS + "torus.node")
	var json := NedoTetMesh.load_file(ASSETS + "bracket.json")
	check(msh != null and tetgen != null and json != null, "example files load")
	if msh == null or tetgen == null or json == null:
		return
	check_eq(msh.get_tet_count(), 1920, "torus.msh tets")
	check_eq(tetgen.get_tet_count(), msh.get_tet_count(), "TetGen and Gmsh torus agree")
	check_eq(tetgen.get_vertex_count(), msh.get_vertex_count(), "TetGen and Gmsh vertices agree")
	check_eq(json.get_tet_count(), 336, "bracket.json tets")
	for mesh in [msh, tetgen, json]:
		check_eq(mesh.validate(), "", "imported meshes are valid")
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_TET_MESH
	body.tet_mesh = json
	add_to_tree(body)
	check(body.simulate_steps(3), body.get_last_error())
	check_eq(body.get_simulated_vertex_count(), json.get_vertex_count(), "body uses the tet mesh")
	# Voxel meshes are full of exactly touching (not crossing) primitives; tilted, rounding must not
	# make them count as intersections.
	var tilted := NedoSoftBody3D.new()
	tilted.shape = NedoSoftBody3D.SHAPE_TET_MESH
	tilted.tet_mesh = msh
	tilted.transform = Transform3D(Basis.from_euler(Vector3(0.35, 0.0, 0.61)), Vector3(0, 0.55, 0))
	add_to_tree(tilted)
	check(tilted.simulate_steps(0), tilted.get_last_error())
	check_eq(tilted.count_self_intersections(), 0, "tilted torus at rest")


func test_tet_mesh_errors_are_reported() -> void:
	var mesh := NedoTetMesh.new()
	mesh.read_file("res://does/not/exist.msh")
	check(mesh.get_last_error() != "", "missing file reported")
	mesh.vertices = PackedVector3Array([Vector3.ZERO, Vector3.RIGHT, Vector3.UP, Vector3.BACK])
	mesh.tets = PackedInt32Array([0, 1, 2, 7])
	check(mesh.validate() != "", "out-of-range index reported")
	mesh.tets = PackedInt32Array([0, 1, 2, 3])
	check_eq(mesh.validate(), "", "a single tet is valid")
	mesh.vertex_colors = PackedColorArray([Color.RED])
	check(mesh.validate() != "", "wrong vertex colour count reported")
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_TET_MESH
	add_to_tree(body)
	check(not body.simulate_steps(1), "a body without a tet mesh does not run")
	check(
		body.get_last_error().contains("tet_mesh"),
		"error names tet_mesh: %s" % body.get_last_error()
	)


func test_tet_mesh_generators() -> void:
	var box := NedoTetMesh.create_box(Vector3(0.4, 0.1, 0.2), 8)
	var lo := Vector3.INF
	var hi := -Vector3.INF
	for p in box.vertices:
		lo = lo.min(p)
		hi = hi.max(p)
	check(lo.is_equal_approx(Vector3(-0.2, -0.05, -0.1)), "box min %s" % lo)
	check(hi.is_equal_approx(Vector3(0.2, 0.05, 0.1)), "box max %s" % hi)
	var ball := NedoTetMesh.create_ball(0.1, 3)  # rounds up to 4
	check_eq(ball.get_vertex_count(), 125, "ball resolution rounds up to even")
	check(ball.get_surface_faces().size() == 12 * 16 * 3, "ball surface faces")


func test_mesh_shape_embeds_the_mesh_and_draws_it() -> void:
	var sphere := SphereMesh.new()
	sphere.radius = 0.1
	sphere.height = 0.2
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_MESH
	body.source_mesh = sphere
	body.resolution = 5
	body.gravity_scale = 0.0
	add_to_tree(body)
	check(body.simulate_steps(1), body.get_last_error())
	check(body.get_tet_count() > 0, "voxelised into tets")
	var source: PackedVector3Array = sphere.get_mesh_arrays()[Mesh.ARRAY_VERTEX]
	var drawn := body.get_rendered_positions()  # world space; the body is at the origin
	check_eq(drawn.size(), source.size(), "draws the source mesh's vertices")
	var worst := 0.0
	for i in mini(drawn.size(), source.size()):
		worst = maxf(worst, drawn[i].distance_to(source[i]))
	check(worst < 1e-3, "at rest the drawn mesh is the source mesh (off by %f)" % worst)
	var normals := body.get_rendered_normals()
	var source_normals: PackedVector3Array = sphere.get_mesh_arrays()[Mesh.ARRAY_NORMAL]
	check(normals[3].dot(source_normals[3]) > 0.999, "rest normals kept")
	# The fitted tets are within a fraction of a cell of the surface: few vertices extrapolate.
	check(body.get_embedding_outside_count() < source.size(), "embedding")
	body.fit_surface = false
	check(body.simulate_steps(1), body.get_last_error())
	check_eq(body.get_embedding_outside_count(), 0, "unfitted voxels enclose every vertex")


func test_mesh_shape_rests_on_the_floor() -> void:
	_add_floor()
	var torus := TorusMesh.new()
	torus.inner_radius = 0.06
	torus.outer_radius = 0.14
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_MESH
	body.source_mesh = torus
	body.position = Vector3(0, 0.15, 0)
	add_to_tree(body)
	for i in 5:  # 1 s
		check(body.simulate_steps(60), body.get_last_error())
	body.simulate_steps(0)
	var lowest := INF
	for p in body.get_rendered_positions():
		lowest = minf(lowest, p.y)
	check(
		lowest > -0.008 and lowest < 0.01, "the drawn torus rests on the floor: lowest %f" % lowest
	)
	check_eq(body.count_inverted_tets(), 0, "inverted tets")
	check_eq(body.count_self_intersections(), 0, "self-intersections")


func test_mesh_shape_keeps_surfaces_and_materials() -> void:
	var red := StandardMaterial3D.new()
	var blue := StandardMaterial3D.new()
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
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_MESH
	body.source_mesh = mesh
	body.resolution = 4
	add_to_tree(body)
	check(body.simulate_steps(2), body.get_last_error())
	check_eq(body.mesh.get_surface_count(), 2, "both surfaces drawn")
	check(body.mesh.surface_get_material(0) == red, "surface 0 keeps its material")
	check(body.mesh.surface_get_material(1) == blue, "surface 1 keeps its material")
	var override := StandardMaterial3D.new()
	body.surface_material = override
	body.simulate_steps(1)
	check(body.mesh.surface_get_material(1) == override, "surface_material overrides every surface")


func test_show_tets_and_set_positions_keep_the_simulation() -> void:
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_MESH
	body.source_mesh = CapsuleMesh.new()
	body.resolution = 4
	body.position = Vector3(0, 1, 0)
	add_to_tree(body)
	check(body.simulate_steps(20), body.get_last_error())
	var before := body.get_simulated_positions()
	var drawn_mesh := body.mesh.get_surface_count()
	body.show_tets = true
	body.simulate_steps(0)
	check_eq(body.get_simulated_positions(), before, "show_tets keeps the state")
	check(body.mesh.get_surface_count() == 1 and drawn_mesh == 1, "tets drawn as one surface")
	var moved := before.duplicate()
	for i in moved.size():
		moved[i] += Vector3(0, 0.5, 0)
	check(body.set_simulated_positions(moved), body.get_last_error())
	check_eq(body.get_simulated_positions(), moved, "set_simulated_positions")
	check(
		not body.set_simulated_positions(PackedVector3Array([Vector3.ZERO])), "wrong count rejected"
	)


func test_tet_mesh_from_mesh() -> void:
	var box := BoxMesh.new()
	box.size = Vector3(0.4, 0.2, 0.2)
	var tets := NedoTetMesh.create_from_mesh(box, 4)
	check(tets != null, "created")
	if tets == null:
		return
	check_eq(tets.get_tet_count(), 4 * 2 * 2 * 6, "4 x 2 x 2 cells")
	check_eq(tets.validate(), "", "valid")
	var sphere := SphereMesh.new()
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_MESH
	body.source_mesh = sphere
	body.resolution = 4
	add_to_tree(body)
	var extent := func() -> float:
		var hi := 0.0
		for p in body.get_generated_tet_mesh().vertices:
			hi = maxf(hi, p.x)
		return hi
	var before: float = extent.call()
	sphere.radius = 1.0  # edited in place: the body follows the mesh's changed signal
	sphere.height = 2.0
	check(
		extent.call() > before * 1.5,
		"tets follow the edited mesh (%f -> %f)" % [before, extent.call()]
	)
	var empty := NedoSoftBody3D.new()
	empty.shape = NedoSoftBody3D.SHAPE_MESH
	add_to_tree(empty)
	check(not empty.simulate_steps(1), "no source mesh")
	check(empty.get_last_error().contains("source_mesh"), empty.get_last_error())


func _lowest_y(body: NedoSoftBody3D) -> float:
	var lowest := INF
	for p in body.get_simulated_positions():
		lowest = minf(lowest, p.y)
	return lowest


func _centroid(body: NedoSoftBody3D) -> Vector3:
	var sum := Vector3.ZERO
	var positions := body.get_simulated_positions()
	for p in positions:
		sum += p
	return sum / maxi(positions.size(), 1)


func _highest_y(body: NedoSoftBody3D) -> float:
	var highest := -INF
	for p in body.get_simulated_positions():
		highest = maxf(highest, p.y)
	return highest


func test_bodies_with_the_same_settings_share_a_solver_and_collide() -> void:
	# A ball dropped from 3 cm onto another one resting on the floor lands on it.
	_add_floor()
	var lower := _make_ball(0.1, 4, 0.1)
	var upper := _make_ball(0.1, 4, 0.33)
	add_to_tree(lower)
	add_to_tree(upper)
	check(lower.simulate_steps(1), lower.get_last_error())
	check_eq(lower.get_last_step_stats().get("group_bodies", 0), 2, "bodies in the shared solver")
	check_eq(
		lower.get_last_step_stats().get("group_vertices", 0),
		lower.get_simulated_vertex_count() + upper.get_simulated_vertex_count(),
		"vertices in the shared solver"
	)
	for i in 3:  # 0.6 s
		check(upper.simulate_steps(60), upper.get_last_error())
	# Resting on it (the upper one's weight presses a dimple into the lower one's top).
	var gap := _centroid(upper).y - _centroid(lower).y
	check(
		gap > 0.18 and gap < 0.21,
		"the upper ball should rest on the lower one: centres %f apart" % gap
	)
	check_eq(lower.count_inverted_tets() + upper.count_inverted_tets(), 0, "inverted tets")


func test_stepping_a_shared_group_applies_every_members_pending_changes() -> void:
	# b is pinned after both joined the group; stepping through a must not run b's old, unpinned
	# model (b would fall).
	var a := _make_ball(0.1, 4, 0.5)
	var b := _make_ball(0.1, 4, 0.5)
	b.position.x = 0.5
	add_to_tree(a)
	add_to_tree(b)
	check(a.simulate_steps(1), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "shared")
	b.pin_vertices_in_box(AABB(Vector3(-0.2, 0.05, -0.2), Vector3(0.4, 0.1, 0.4)))
	var top := _highest_y(b)
	var a_top := _highest_y(a)
	check(a.simulate_steps(30), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "still shared")
	check(
		_highest_y(b) > top - 0.01, "b hangs from its pins: top %f, was %f" % [_highest_y(b), top]
	)
	check(_highest_y(a) < a_top - 0.02, "a falls")


func test_bodies_that_opt_out_or_overlap_are_simulated_alone() -> void:
	_add_floor()
	var lower := _make_ball(0.1, 4, 0.1)
	var upper := _make_ball(0.1, 4, 0.33)
	upper.share_solver = false
	var overlapping := _make_ball(0.1, 4, 0.15)
	overlapping.position.x = 0.05
	for body in [lower, upper, overlapping]:
		add_to_tree(body)
	for body in [lower, upper, overlapping]:
		check(body.simulate_steps(1), body.get_last_error())
		check_eq(body.get_last_step_stats().get("group_bodies", 0), 1, "alone")
	# Without a shared solver the upper ball falls through the lower one.
	for i in 3:
		upper.simulate_steps(60)
	check(_lowest_y(upper) < _highest_y(lower) - 0.05, "a body that does not share passes through")


func test_shared_bodies_regroup_when_settings_change_and_keep_their_state() -> void:
	var a := _make_ball(0.1, 4, 0.5)
	var b := _make_ball(0.1, 4, 0.5)
	b.position.x = 0.5
	add_to_tree(a)
	add_to_tree(b)
	check(a.simulate_steps(10), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "shared")
	var fallen_a := a.get_simulated_positions()
	var fallen_b := b.get_simulated_positions()
	check(fallen_a[0].y < a.position.y - 0.001, "the bodies fall")

	# Different damping: separate solvers, each carrying its positions over.
	b.damping = 5.0
	check(a.simulate_steps(0) and b.simulate_steps(0), "regroup")
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 1, "a alone")
	check_eq(b.get_last_step_stats().get("group_bodies", 0), 1, "b alone")
	check(a.get_simulated_positions()[0].is_equal_approx(fallen_a[0]), "a kept its position")
	check(b.get_simulated_positions()[0].is_equal_approx(fallen_b[0]), "b kept its position")
	check(b.simulate_steps(1), b.get_last_error())
	check(a.get_simulated_positions()[0].is_equal_approx(fallen_a[0]), "stepping b leaves a")

	# The same damping again: shared, still where they were.
	a.damping = 5.0
	check(a.simulate_steps(0), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "shared again")
	check(a.get_simulated_positions()[0].is_equal_approx(fallen_a[0]), "a kept its position again")

	# Moving one body leaves the other; freeing one leaves the other running.
	var moved := a.get_simulated_positions()
	for i in moved.size():
		moved[i] += Vector3(0, 0.1, 0)
	var b_before := b.get_simulated_positions()
	check(a.set_simulated_positions(moved), "set positions")
	check(b.get_simulated_positions()[0].is_equal_approx(b_before[0]), "b did not move")
	check(a.get_simulated_positions()[0].is_equal_approx(moved[0]), "a moved")
	b.free()
	check(a.simulate_steps(1), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 1, "alone after the other is freed")
	check(a.get_simulated_positions()[0].y < moved[0].y + 0.001, "a carries on from where it was")


## Drops `ball` (on the floor already added) for up to `ticks` ticks, one step each; returns its
## centroid's highest rise above its resting height after its deepest point, in metres, and the
## ticks until it slept (ticks + 1: awake throughout).
func _drop(ball: NedoSoftBody3D, ticks: int) -> Vector2:
	var low := INF
	var apex := -INF
	var slept := ticks + 1
	for i in ticks:
		check(ball.simulate_steps(1), ball.get_last_error())
		RenderingServer.force_draw(false)  # the GPU's speed for sleeping arrives with the frames
		var y := _centroid(ball).y
		if y < low:
			low = y
			apex = -INF
		apex = maxf(apex, y)
		if ball.is_sleeping():
			slept = i + 1
			break
	return Vector2(apex - _centroid(ball).y, slept)


func test_internal_damping_stops_the_bounce_and_sleeps_sooner() -> void:
	# A 0.1 m ball from 0.2 m above the floor: undamped it rebounds about 80 mm and is awake
	# for 2.4 s or more; at internal_damping 3 it rises under 2 mm above its resting height and
	# sleeps in under 1.4 s (either backend).
	_add_floor()
	var damped := _make_ball(0.1, 4, 0.3)
	damped.internal_damping = 3.0
	check_eq(damped.internal_damping, 3.0, "internal_damping")
	add_to_tree(damped)
	var settled := _drop(damped, 600)
	check(settled.x < 0.003, "damped ball rebounded %.1f mm" % (settled.x * 1000.0))
	check(settled.y <= 600, "the damped ball should sleep within 2 s")
	damped.free()

	var undamped := _make_ball(0.1, 4, 0.3)
	check_eq(undamped.internal_damping, 0.0, "default internal_damping")
	add_to_tree(undamped)
	var bounced := _drop(undamped, int(settled.y))
	check(bounced.x > 0.05, "undamped ball rebounded only %.1f mm" % (bounced.x * 1000.0))
	check(bounced.y > settled.y, "the undamped ball slept as soon as the damped one")

	# Damped while running (mid-air): the next landing is damped too.
	var switched := _make_ball(0.1, 4, 0.3)
	add_to_tree(switched)
	check(switched.simulate_steps(30), switched.get_last_error())
	switched.internal_damping = 3.0
	var landed := _drop(switched, 600)
	check(landed.x < 0.003, "ball damped in flight rebounded %.1f mm" % (landed.x * 1000.0))


func test_internal_damping_is_set_live_and_mixed_bodies_share_a_solver() -> void:
	# A damped ball dropped onto an undamped one resting on the floor: one solver, and it lands on
	# it. internal_damping changes on a running body keep its state and its solver.
	_add_floor()
	var lower := _make_ball(0.1, 4, 0.1)
	var upper := _make_ball(0.1, 4, 0.33)
	upper.internal_damping = 3.0
	add_to_tree(lower)
	add_to_tree(upper)
	check(lower.simulate_steps(1), lower.get_last_error())
	check_eq(lower.get_last_step_stats().get("group_bodies", 0), 2, "mixed damping shares a solver")
	for i in 3:  # 0.6 s
		check(upper.simulate_steps(60), upper.get_last_error())
	var gap := _centroid(upper).y - _centroid(lower).y
	check(
		gap > 0.18 and gap < 0.21,
		"the damped ball should rest on the undamped one: centres %f apart" % gap
	)
	check_eq(lower.count_inverted_tets() + upper.count_inverted_tets(), 0, "inverted tets")

	var before := lower.get_simulated_positions()
	lower.internal_damping = 1.0
	upper.internal_damping = -2.0
	check_eq(upper.internal_damping, 0.0, "negative damping clamps to 0")
	check(lower.simulate_steps(0), lower.get_last_error())
	check_eq(lower.get_simulated_positions(), before, "a damping change keeps the simulation")
	check(lower.simulate_steps(1), lower.get_last_error())
	check_eq(lower.get_last_step_stats().get("group_bodies", 0), 2, "still one solver")


func test_bodies_added_in_one_frame_build_their_solver_once() -> void:
	# Each body joining used to rebuild the shared solver at once (N builds for N bodies); the build
	# now waits for the end of the frame.
	var balls: Array[NedoSoftBody3D] = []
	for i in 4:
		var ball := NedoSoftBody3D.new()
		ball.shape = NedoSoftBody3D.SHAPE_BALL
		ball.radius = 0.1
		ball.resolution = 4
		ball.position = Vector3(i * 0.3, 0.5, 0)
		add_to_tree(ball)
		balls.append(ball)
	check_eq(
		balls[0].get_simulated_positions().size(),
		balls[0].get_simulated_vertex_count(),
		"start state before the build"
	)
	await tree.process_frame
	await tree.physics_frame
	await tree.physics_frame
	var stats := balls[0].get_last_step_stats()
	check_eq(stats.get("group_bodies", 0), 4, "one group")
	check_eq(stats.get("group_builds", 0), 1, "built once")
	# Resetting them all in one frame rebuilds once more.
	for ball in balls:
		ball.reset_simulation()
	await tree.process_frame
	await tree.physics_frame
	await tree.physics_frame
	check_eq(balls[0].get_last_step_stats().get("group_builds", 0), 2, "reset: built once more")
