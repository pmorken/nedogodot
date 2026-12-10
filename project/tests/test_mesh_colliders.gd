extends NedoTestCase
## Integration tests for triangle-mesh colliders (ConcavePolygonShape3D, ConvexPolygonShape3D).
## Headless they run on the CPU backend; tests/gpu/test_mesh_colliders_gpu.gd reruns them on the GPU.


func _add_static_shape(shape: Shape3D, origin: Vector3) -> StaticBody3D:
	var body := StaticBody3D.new()
	var collision := CollisionShape3D.new()
	collision.shape = shape
	body.add_child(collision)
	body.position = origin
	add_to_tree(body)
	return body


func _make_ball(radius: float, height: float) -> NedoSoftBody3D:
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_BALL
	body.radius = radius
	body.resolution = 4
	body.position = Vector3(0, height, 0)
	return body


func _lowest_y(body: NedoDeformable3D) -> float:
	var lowest := INF
	for p in body.get_simulated_positions():
		lowest = minf(lowest, p.y)
	return lowest


func test_cloth_drapes_over_a_trimesh_sphere() -> void:
	var sphere := SphereMesh.new()
	sphere.radius = 0.2
	sphere.height = 0.4
	_add_static_shape(sphere.create_trimesh_shape(), Vector3.ZERO)
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.6, 0.6)
	plane.subdivide_width = 14
	plane.subdivide_depth = 14
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.position = Vector3(0, 0.25, 0)
	add_to_tree(cloth)
	for i in 4:  # 0.8 s
		check(cloth.simulate_steps(60), cloth.get_last_error())
	var closest := INF
	for p in cloth.get_simulated_positions():
		closest = minf(closest, p.length())
	# The faceted sphere's flat faces lie up to about 3 mm inside the round one.
	check(closest > 0.2 - 0.006, "the cloth went into the sphere: %f from its centre" % closest)
	check(_lowest_y(cloth) < 0.1, "the cloth should drape down the sphere's sides")
	check_eq(cloth.count_self_intersections(), 0, "self-intersections")


func test_soft_ball_rests_on_trimesh_and_convex_shapes() -> void:
	for convex in [false, true]:
		var box := BoxMesh.new()
		box.size = Vector3(1.0, 0.2, 1.0)
		var shape: Shape3D = box.create_convex_shape() if convex else box.create_trimesh_shape()
		var floor_body := _add_static_shape(shape, Vector3(0, -0.1, 0))
		var ball := _make_ball(0.1, 0.15)
		add_to_tree(ball)
		for i in 4:  # 0.8 s
			check(ball.simulate_steps(60), ball.get_last_error())
		var lowest := _lowest_y(ball)
		var label := "convex" if convex else "trimesh"
		check(lowest > -0.002, "%s: the ball sank into the floor: lowest %f" % [label, lowest])
		check(lowest < 0.01, "%s: the ball should rest on the floor: lowest %f" % [label, lowest])
		check_eq(ball.count_inverted_tets(), 0, "%s inverted tets" % label)
		ball.free()
		floor_body.free()


func test_mesh_parts_and_far_colliders() -> void:
	# One concave shape of two separate boxes: two colliders, one per part.
	var mesh := ArrayMesh.new()
	var faces := PackedVector3Array()
	for x in [-0.4, 0.4]:
		var box := BoxMesh.new()
		box.size = Vector3(0.3, 0.1, 0.3)
		for p in box.get_faces():
			faces.append(p + Vector3(x, 0, 0))
	var concave := ConcavePolygonShape3D.new()
	concave.set_faces(faces)
	_add_static_shape(concave, Vector3(0, -0.05, 0))
	# A sphere far away is left out of the step.
	var far := SphereShape3D.new()
	far.radius = 0.5
	_add_static_shape(far, Vector3(20, 0, 0))
	var ball := _make_ball(0.1, 0.5)
	add_to_tree(ball)
	check(ball.simulate_steps(1), ball.get_last_error())
	check_eq(ball.get_last_step_stats().get("colliders", -1), 2, "colliders near the ball")


func _drop_sheet_on_ball(matched: bool) -> Array:
	var ball := _make_ball(0.1, 0.1)
	ball.material_preset = NedoSoftBody3D.PRESET_RUBBER
	ball.self_contact_filter_rings = 1
	add_to_tree(ball)
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.4, 0.4)
	plane.subdivide_width = 10
	plane.subdivide_depth = 10
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.position = Vector3(0, 0.25, 0)
	if matched:
		cloth.copy_solver_settings(ball)
	add_to_tree(cloth)
	return [ball, cloth]


func test_cloth_and_soft_bodies_with_matched_settings_share_a_solver_and_collide() -> void:
	var floor_body := StaticBody3D.new()
	var floor_shape := CollisionShape3D.new()
	floor_shape.shape = WorldBoundaryShape3D.new()
	floor_body.add_child(floor_shape)
	add_to_tree(floor_body)
	var pair := _drop_sheet_on_ball(true)
	var ball: NedoSoftBody3D = pair[0]
	var cloth: NedoCloth3D = pair[1]
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check_eq(cloth.get_last_step_stats().get("group_bodies", 0), 2, "cloth and ball share a solver")
	for i in 3:  # 0.6 s
		check(cloth.simulate_steps(60), cloth.get_last_error())
	# The 4-cell ball's flat faces lie up to about 1 cm inside its 10 cm sphere: a sheet resting on
	# it stays at least 8.5 cm from its centre, and one passing through would get much closer.
	var ball_centre := Vector3.ZERO
	var ball_points := ball.get_simulated_positions()
	for p in ball_points:
		ball_centre += p
	ball_centre /= ball_points.size()
	var closest := INF
	var above := INF
	for p in cloth.get_simulated_positions():
		closest = minf(closest, p.distance_to(ball_centre))
		if Vector2(p.x - ball_centre.x, p.z - ball_centre.z).length() < 0.02:
			above = minf(above, p.y - ball_centre.y)
	check(closest > 0.085, "the sheet went into the ball: %f from its centre" % closest)
	check(above < 0.12, "the sheet should rest on the ball: %f above its centre" % above)
	check_eq(cloth.count_self_intersections(), 0, "cloth self-intersections")
	check_eq(ball.count_inverted_tets(), 0, "inverted tets")


func test_cloth_with_default_settings_does_not_share_with_a_soft_body() -> void:
	var pair := _drop_sheet_on_ball(false)
	var cloth: NedoCloth3D = pair[1]
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check_eq(cloth.get_last_step_stats().get("group_bodies", 0), 1, "cloth alone (settings differ)")
