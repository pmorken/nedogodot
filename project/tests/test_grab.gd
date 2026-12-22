extends NedoTestCase
## Integration tests for attachment springs: compliant pins (pin_stiffness), grabbing
## (grab / drag_to / release, the pull capped by grab_reach, 5 cm by default) and NedoGrabber.
## Headless they run on the CPU backend; tests/gpu/test_grab_gpu.gd reruns them on the GPU, where a
## grab's hit arrives a frame or two late (read back asynchronously).

var _grabbed := 0
var _missed := 0


func _floor() -> void:
	var body := StaticBody3D.new()
	var collision := CollisionShape3D.new()
	collision.shape = WorldBoundaryShape3D.new()
	body.add_child(collision)
	add_to_tree(body)


func _sheet(size: float, cells: int, height: float) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(size, size)
	plane.subdivide_width = cells - 1
	plane.subdivide_depth = cells - 1
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.position = Vector3(0, height, 0)
	cloth.grabbed.connect(func(_point: Vector3, _distance: float) -> void: _grabbed += 1)
	cloth.grab_missed.connect(func() -> void: _missed += 1)
	return cloth


## Steps until the body's grab has its hit (on the GPU the readback needs frames).
func _resolve_grab(body: NedoDeformable3D) -> void:
	for i in 20:
		if not body.is_grab_pending():
			return
		check(body.simulate_steps(1), body.get_last_error())
		RenderingServer.force_draw(false)
	check(not body.is_grab_pending(), "the grab's hit never arrived")


func _mean(positions: PackedVector3Array, indices: PackedInt32Array) -> Vector3:
	var sum := Vector3.ZERO
	for i in indices:
		sum += positions[i]
	return sum / maxi(indices.size(), 1)


func _max_pin_error(cloth: NedoCloth3D, rest: PackedVector3Array) -> float:
	var positions := cloth.get_simulated_positions()
	var worst := 0.0
	for i in cloth.pinned_vertices:
		worst = maxf(worst, positions[i].distance_to(rest[i]))
	return worst


func test_compliant_pins_give_and_hard_pins_hold() -> void:
	# A 30 cm sheet hangs from its -z edge; with pin_stiffness the edge sags a little under it.
	for stiffness in [0.0, 20.0]:
		var cloth := _sheet(0.3, 11, 0.5)
		cloth.pin_vertices_in_box(AABB(Vector3(-0.2, -0.01, -0.16), Vector3(0.4, 0.02, 0.02)))
		cloth.pin_stiffness = stiffness
		add_to_tree(cloth)
		var rest := cloth.get_simulated_positions()
		check(cloth.simulate_steps(150), cloth.get_last_error())
		var error := _max_pin_error(cloth, rest)
		if stiffness == 0.0:
			check(error < 1e-5, "hard pins moved by %f m" % error)
		else:
			check(
				error > 1e-4 and error < 0.03,
				"compliant pins sagged %f m (expected 0.1 mm-3 cm)" % error
			)
		check_eq(
			cloth.count_self_intersections(), 0, "self-intersections (stiffness %s)" % stiffness
		)
		# Switching between hard and compliant pins keeps the motion.
		var before := cloth.get_simulated_positions()
		cloth.pin_stiffness = 20.0 if stiffness == 0.0 else 0.0
		check(cloth.simulate_steps(1), cloth.get_last_error())
		var after := cloth.get_simulated_positions()
		var jump := 0.0
		for i in before.size():
			jump = maxf(jump, before[i].distance_to(after[i]))
		check(jump < 0.02, "switching pin_stiffness reset the sheet (a vertex moved %f m)" % jump)
		cloth.free()


func test_grab_lifts_a_sheet_and_lets_go() -> void:
	_floor()
	var cloth := _sheet(0.4, 13, 0.02)
	add_to_tree(cloth)
	check(cloth.simulate_steps(60), cloth.get_last_error())

	# A ray past the sheet misses.
	cloth.grab(Vector3(1.0, 1.0, 0.0), Vector3.DOWN)
	_resolve_grab(cloth)
	check(not cloth.is_grabbed(), "a ray past the sheet grabbed it")
	check_eq(_missed, 1, "grab_missed signals")

	cloth.grab(Vector3(0.01, 1.0, 0.02), Vector3.DOWN)
	_resolve_grab(cloth)
	check(cloth.is_grabbed(), "the ray through the sheet did not grab it")
	check_eq(_grabbed, 1, "grabbed signals")
	var point := cloth.get_grab_point()
	check(absf(point.y) < 0.01, "grab point %s should lie on the sheet on the floor" % point)
	check(absf(cloth.get_grab_distance() - (1.0 - point.y)) < 1e-4, "grab distance")
	var held := cloth.get_grabbed_vertices()
	check(held.size() >= 3, "held %d vertices" % held.size())

	var target := point + Vector3(0, 0.25, 0)
	cloth.drag_to(target)
	check(cloth.simulate_steps(240), cloth.get_last_error())
	var lifted := _mean(cloth.get_simulated_positions(), held)
	check(lifted.distance_to(target) < 0.04, "held vertices at %s, target %s" % [lifted, target])
	check_eq(cloth.count_self_intersections(), 0, "self-intersections while lifted")

	cloth.release()
	check(not cloth.is_grabbed(), "still grabbed after release()")
	check(cloth.simulate_steps(150), cloth.get_last_error())
	# It falls into a heap (a coarse sheet's folds can stand about 15 cm tall).
	var dropped := _mean(cloth.get_simulated_positions(), held)
	check(
		dropped.y < lifted.y - 0.05,
		"the sheet did not fall after release (%s, lifted %s)" % [dropped, lifted]
	)


## A weightless 30 cm sheet pinned along one edge, grabbed near the other and dragged 1.5 m away at
## once: without a reach (0) the grab stretches it to about three times its size and it whips back
## and forth at over 10 m/s; with the default 5 cm reach the pull is capped and it gives a little.
func test_a_far_drag_pulls_no_harder_than_the_reach() -> void:
	for reach in [0.0, 0.05]:
		var cloth := _sheet(0.3, 11, 0.5)
		cloth.gravity_scale = 0.0
		cloth.can_sleep = false
		cloth.pin_vertices_in_box(AABB(Vector3(-0.2, -0.01, -0.16), Vector3(0.4, 0.02, 0.02)))
		if reach != 0.0:
			check(is_equal_approx(cloth.grab_reach, reach), "5 cm by default")
		cloth.grab_reach = reach
		add_to_tree(cloth)
		check(cloth.simulate_steps(10), cloth.get_last_error())
		cloth.grab(Vector3(0.0, 1.5, 0.12), Vector3.DOWN)
		_resolve_grab(cloth)
		check(cloth.is_grabbed(), "the ray from above did not grab the sheet")
		var held := cloth.get_grabbed_vertices()
		var start := _mean(cloth.get_simulated_positions(), held)
		cloth.drag_to(cloth.get_grab_point() + Vector3(0, 0, 1.5))
		var moved := 0.0
		var speed := 0.0
		for i in 120:
			check(cloth.simulate_steps(1), cloth.get_last_error())
			speed = maxf(speed, cloth.get_last_step_stats().get("max_speed", 0.0))
			moved = maxf(moved, _mean(cloth.get_simulated_positions(), held).distance_to(start))
		if reach == 0.0:
			check(moved > 0.3, "unlimited, the grab stretches the sheet (%.3f m)" % moved)
		else:
			check(moved < 0.03, "the capped pull stretched the sheet %.3f m" % moved)
			check(speed < 3.0, "capped, the sheet moved at up to %.1f m/s" % speed)
		check_eq(cloth.count_self_intersections(), 0, "self-intersections (reach %s)" % reach)
		cloth.free()


## A 60 cm curtain hanging from its top edge, grabbed in the middle and shaken 40 cm side to side
## twice a second. Unlimited (0), the grabbed vertices race ahead of the rest faster than the solver
## passes the tension on and the grabbed patch tears out (edges over 3.5 times their length; on the
## GPU, Interactive Pull's curtain to over 10); the default 5 cm reach keeps it whole (about 1.4).
func test_shaking_a_grabbed_curtain_keeps_it_whole() -> void:
	for reach in [0.0, 0.05]:
		var plane := PlaneMesh.new()
		plane.orientation = PlaneMesh.FACE_Z
		plane.size = Vector2(0.6, 0.6)
		plane.subdivide_width = 29
		plane.subdivide_depth = 29
		var cloth := NedoCloth3D.new()
		cloth.cloth_mesh = plane
		cloth.iterations = 6
		cloth.position = Vector3(0, 1.0, 0)
		cloth.pin_vertices_in_box(AABB(Vector3(-0.6, 0.29, -0.01), Vector3(1.2, 0.02, 0.02)))
		cloth.grab_reach = reach
		add_to_tree(cloth)
		check(cloth.simulate_steps(30), cloth.get_last_error())
		cloth.grab(Vector3(0.0, 1.0, 2.0), Vector3.FORWARD)
		_resolve_grab(cloth)
		check(cloth.is_grabbed(), "the ray did not grab the curtain")
		var point := cloth.get_grab_point()
		var stretch := 0.0
		for i in 120:
			cloth.drag_to(point + Vector3(0.4 * sin(TAU * 2.0 * i / 60.0), 0, 0))
			check(cloth.simulate_steps(1), cloth.get_last_error())
			RenderingServer.force_draw(false)
			var positions := cloth.get_simulated_positions()
			for row in 31:  # 31 x 31 vertices, 2 cm apart
				for k in 30:
					var edge := positions[row * 31 + k + 1] - positions[row * 31 + k]
					stretch = maxf(stretch, edge.length() / 0.02)
		if reach == 0.0:
			check(
				stretch > 2.5, "unlimited, the shake should tear the patch (stretch %.2f)" % stretch
			)
		else:
			check(stretch < 2.0, "the capped grab stretched edges to %.2f times" % stretch)
		cloth.free()


func test_grab_lifts_a_soft_ball() -> void:
	_floor()
	var ball := NedoSoftBody3D.new()
	ball.shape = NedoSoftBody3D.SHAPE_BALL
	ball.radius = 0.1
	ball.resolution = 6
	ball.material_preset = NedoSoftBody3D.PRESET_SOFT_RUBBER
	ball.grab_radius = 0.05
	ball.position = Vector3(0, 0.101, 0)
	add_to_tree(ball)
	check(ball.simulate_steps(30), ball.get_last_error())
	ball.grab(Vector3(0.0, 1.0, 0.0), Vector3.DOWN)
	_resolve_grab(ball)
	check(ball.is_grabbed(), "the ray from above did not grab the ball")
	var point := ball.get_grab_point()
	check(absf(point.y - 0.2) < 0.02, "grab point %s should be the ball's top" % point)
	ball.drag_to(point + Vector3(0, 0.3, 0))
	check(ball.simulate_steps(240), ball.get_last_error())
	var lowest := INF
	for p in ball.get_simulated_positions():
		lowest = minf(lowest, p.y)
	check(lowest > 0.1, "the ball was not lifted off the floor (lowest point %f m)" % lowest)
	check_eq(ball.count_inverted_tets(), 0, "inverted tets")


func test_grabber_takes_the_nearest_body() -> void:
	var camera := Camera3D.new()
	camera.position = Vector3(0, 1.5, 0)
	camera.rotation = Vector3(-PI / 2, 0, 0)
	add_to_tree(camera)
	camera.make_current()
	var upper := _sheet(0.3, 9, 0.6)
	var lower := _sheet(0.3, 9, 0.2)
	upper.gravity_scale = 0.0
	lower.gravity_scale = 0.0
	add_to_tree(upper)
	add_to_tree(lower)
	var grabber := NedoGrabber.new()
	add_to_tree(grabber)
	var centre := camera.get_viewport().get_visible_rect().size / 2
	grabber.grab_at(centre)
	for i in 20:
		if not (upper.is_grab_pending() or lower.is_grab_pending()):
			break
		upper.simulate_steps(1)
		lower.simulate_steps(1)
		RenderingServer.force_draw(false)
	grabber.update_grab()
	check(grabber.get_grabbed_body() == upper, "the grabber should hold the upper sheet")
	check(upper.is_grabbed() and not lower.is_grabbed(), "only the nearest sheet stays grabbed")
	grabber.release()
	check(not upper.is_grabbed(), "release() let go")


func test_script_attachments_hold_a_shape_until_cleared() -> void:
	var ball := NedoSoftBody3D.new()
	ball.shape = NedoSoftBody3D.SHAPE_BALL
	ball.radius = 0.1
	ball.resolution = 5
	ball.gravity_scale = 0.0
	add_to_tree(ball)
	var rest := ball.get_simulated_positions()
	var squashed := PackedVector3Array()
	var vertices := PackedInt32Array()
	for i in rest.size():
		squashed.append(Vector3(rest[i].x * 1.4, rest[i].y * 0.5, rest[i].z * 1.4))
		vertices.append(i)
	check(
		not ball.set_attachments(vertices, PackedVector3Array(), 100.0), "mismatched sizes accepted"
	)
	check(ball.set_attachments(vertices, squashed, 2000.0), "set_attachments failed")
	check_eq(ball.get_attachment_count(), rest.size(), "attachment count")
	check(ball.simulate_steps(120), ball.get_last_error())
	var height := _height(ball.get_simulated_positions())
	check(height < 0.13, "the springs should hold the ball squashed (height %f m)" % height)
	ball.clear_attachments()
	check(ball.simulate_steps(150), ball.get_last_error())
	height = _height(ball.get_simulated_positions())
	check(
		absf(height - 0.2) < 0.02,
		"released, the ball should recover its 0.2 m height (%f m)" % height
	)
	check_eq(ball.count_inverted_tets(), 0, "inverted tets")


func _height(positions: PackedVector3Array) -> float:
	var lo := INF
	var hi := -INF
	for p in positions:
		lo = minf(lo, p.y)
		hi = maxf(hi, p.y)
	return hi - lo
