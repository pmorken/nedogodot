extends NedoTestCase
## A body's starting shape (initial_positions: a drape kept in the editor), stop_simulation and
## simulate_bodies (the editor's drape steps every body of the edited scene this way). Headless on
## the CPU backend; tests/gpu/test_initial_positions_gpu.gd reruns them on the GPU.


func _sheet(origin := Vector3(0, 1, 0)) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.4, 0.4)
	plane.subdivide_width = 7
	plane.subdivide_depth = 7
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.position = origin
	return cloth


## The simulated vertices' node-local rest positions (one weightless step leaves them at rest).
func _rest_local(body: NedoDeformable3D) -> PackedVector3Array:
	var gravity := body.gravity_scale
	body.gravity_scale = 0.0
	check(body.simulate_steps(1), body.get_last_error())
	body.gravity_scale = gravity
	var out := PackedVector3Array()
	var to_local := body.global_transform.affine_inverse()
	for p in body.get_simulated_positions():
		out.push_back(to_local * p)
	return out


func _moved(points: PackedVector3Array, by: Transform3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	for p in points:
		out.push_back(by * p)
	return out


func _farthest(a: PackedVector3Array, b: PackedVector3Array) -> float:
	var out := 0.0
	for i in a.size():
		out = maxf(out, a[i].distance_to(b[i]))
	return out


func _width(points: PackedVector3Array) -> float:
	var low := INF
	var high := -INF
	for p in points:
		low = minf(low, p.x)
		high = maxf(high, p.x)
	return high - low


func test_a_body_starts_at_its_initial_positions() -> void:
	var cloth := _sheet()
	cloth.rotation = Vector3(0.3, 0.5, 0)
	add_to_tree(cloth)
	var rest := _rest_local(cloth)
	var start := _moved(rest, Transform3D(Basis(), Vector3(0, 0.3, 0.1)))
	cloth.initial_positions = start
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	var expected := _moved(start, cloth.global_transform)
	check(
		_farthest(cloth.get_simulated_positions(), expected) < 1e-4,
		(
			"at the initial positions (node-local, through the node's transform): %f"
			% _farthest(cloth.get_simulated_positions(), expected)
		)
	)


func test_the_rest_shape_stays_the_mesh_s() -> void:
	var cloth := _sheet()
	add_to_tree(cloth)
	var rest := _rest_local(cloth)
	cloth.initial_positions = _moved(
		rest, Transform3D(Basis().scaled(Vector3(1.2, 1, 1.2)), Vector3())
	)
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	var first := _width(cloth.get_simulated_positions())
	check(first > 0.45, "starts stretched: %f" % first)
	check(cloth.simulate_steps(120), cloth.get_last_error())
	var width := _width(cloth.get_simulated_positions())
	check(width < first - 0.02, "shrinks back towards the mesh's 0.4 m: %f" % width)


func test_reset_and_stop_return_to_the_initial_positions() -> void:
	var cloth := _sheet()
	add_to_tree(cloth)
	var start := _moved(_rest_local(cloth), Transform3D(Basis(), Vector3(0, 0.2, 0)))
	cloth.initial_positions = start
	var expected := _moved(start, cloth.global_transform)
	check(cloth.simulate_steps(20), cloth.get_last_error())
	check(_farthest(cloth.get_simulated_positions(), expected) > 0.01, "it fell")
	cloth.reset_simulation()
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(_farthest(cloth.get_simulated_positions(), expected) < 1e-4, "reset: back at the start")
	cloth.gravity_scale = 1.0
	check(cloth.simulate_steps(20), cloth.get_last_error())
	cloth.stop_simulation()
	check_eq(cloth.get_simulated_positions().size(), 0, "stopped: out of its solver")
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(
		_farthest(cloth.get_simulated_positions(), expected) < 1e-4, "stopped: starts there again"
	)
	cloth.initial_positions = PackedVector3Array()
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(
		_farthest(cloth.get_simulated_positions(), expected) > 0.19,
		"cleared while running: back at the rest shape"
	)


func test_a_mismatched_starting_shape_is_ignored_with_a_warning() -> void:
	var cloth := _sheet()
	cloth.initial_positions = PackedVector3Array([Vector3(1, 2, 3), Vector3(4, 5, 6)])
	add_to_tree(cloth)
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	var expected := _moved(_rest_local(cloth), cloth.global_transform)
	check(_farthest(cloth.get_simulated_positions(), expected) < 1e-4, "starts at its rest shape")
	cloth.initial_positions = PackedVector3Array()
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(_farthest(cloth.get_simulated_positions(), expected) < 1e-4, "cleared: at rest")


func test_the_starting_shape_is_saved_with_the_scene() -> void:
	var root := Node3D.new()
	var cloth := _sheet()
	root.add_child(cloth)
	cloth.owner = root
	add_to_tree(root)
	var start := _moved(_rest_local(cloth), Transform3D(Basis(), Vector3(0, 0.1, 0)))
	cloth.initial_positions = start
	var scene := PackedScene.new()
	check_eq(scene.pack(root), OK, "packed")
	var copy := scene.instantiate()
	check_eq((copy.get_child(0) as NedoCloth3D).initial_positions, start, "restored")
	copy.free()


func test_a_soft_body_starts_at_its_initial_positions() -> void:
	var body := NedoSoftBody3D.new()
	body.size = Vector3(0.2, 0.2, 0.2)
	body.resolution = 3
	body.position = Vector3(0, 1, 0)
	add_to_tree(body)
	var start := _moved(_rest_local(body), Transform3D(Basis(Vector3.UP, 0.7), Vector3(0.3, 0, 0)))
	body.initial_positions = start
	body.gravity_scale = 0.0
	check(body.simulate_steps(1), body.get_last_error())
	var expected := _moved(start, body.global_transform)
	check(
		_farthest(body.get_simulated_positions(), expected) < 1e-4,
		"turned and moved: %f" % _farthest(body.get_simulated_positions(), expected)
	)
	check_eq(body.count_inverted_tets(), 0, "no inverted tets")


## simulate_bodies steps each solver once: two bodies in one solver and one on its own end up as
## the same bodies stepped through simulate_steps, once per solver.
func test_simulate_bodies_steps_each_solver_once() -> void:
	var shared := [_sheet(Vector3(-1, 1, 0)), _sheet(Vector3(-1, 1.5, 0))]
	var alone := _sheet(Vector3(1, 1, 0))
	alone.share_solver = false
	var twins := [_sheet(Vector3(-1, 1, 3)), _sheet(Vector3(-1, 1.5, 3))]
	var alone_twin := _sheet(Vector3(1, 1, 3))
	alone_twin.share_solver = false
	for body in twins + [alone_twin]:
		body.collision_mask = 2  # other settings: other solvers than the first three
	for body in shared + [alone] + twins + [alone_twin]:
		add_to_tree(body)
	check(NedoDeformable3D.simulate_bodies(shared + [alone], 6), "simulate_bodies")
	check_eq(shared[0].get_last_step_stats().get("group_bodies", 0), 2, "the pair shares a solver")
	check(twins[0].simulate_steps(6), twins[0].get_last_error())
	check(alone_twin.simulate_steps(6), alone_twin.get_last_error())
	var offset := Transform3D(Basis(), Vector3(0, 0, -3))
	for pair in [[shared[0], twins[0]], [shared[1], twins[1]], [alone, alone_twin]]:
		var a: PackedVector3Array = pair[0].get_simulated_positions()
		var b := _moved(pair[1].get_simulated_positions(), offset)
		check(_farthest(a, b) < 1e-4, "stepped as its twin: %f" % _farthest(a, b))
	var other := Node3D.new()
	check(not NedoDeformable3D.simulate_bodies([other], 1), "refuses other nodes")
	other.free()


## Editing the mesh resource (here a PlaneMesh's subdivisions) rebuilds the body at its next step;
## a starting shape kept for the old mesh is then ignored.
func test_editing_the_mesh_rebuilds_the_body() -> void:
	var cloth := _sheet()
	add_to_tree(cloth)
	cloth.initial_positions = _rest_local(cloth)
	check_eq(cloth.get_simulated_vertex_count(), 81, "9 x 9 vertices")
	(cloth.cloth_mesh as PlaneMesh).subdivide_width = 3
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check_eq(cloth.get_simulated_vertex_count(), 45, "5 x 9 vertices")
	var expected := _moved(_rest_local(cloth), cloth.global_transform)
	check(_farthest(cloth.get_simulated_positions(), expected) < 1e-4, "at its new rest shape")
