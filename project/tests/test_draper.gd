extends NedoTestCase
## NedoDraper (the editor's Drape tool without the editor): a cloth dropped on a box drapes until
## it rests, keep() stores where it ended as its starting shape and revert() does not. Headless on
## the CPU backend; tests/gpu/test_draper_gpu.gd reruns them on the GPU.

const TICK := 1.0 / 60.0


func _scene() -> NedoCloth3D:
	var box := BoxShape3D.new()
	box.size = Vector3(0.3, 0.3, 0.3)
	var table := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = box
	table.add_child(shape)
	add_to_tree(table)
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.6, 0.6)
	plane.subdivide_width = 11
	plane.subdivide_depth = 11
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.position = Vector3(0, 0.2, 0)
	cloth.simulating = false  # only the drape steps it (as in the editor)
	add_to_tree(cloth)
	return cloth


func _lowest(cloth: NedoCloth3D) -> float:
	var out := INF
	for p in cloth.get_simulated_positions():
		out = minf(out, p.y)
	return out


## Steps the drape once a frame, as the editor does (the GPU's speeds, which decide sleep, arrive
## a frame or two late).
func _drape(draper: NedoDraper, seconds: float) -> void:
	for i in int(seconds / TICK):
		if not draper.step(TICK):
			return
		await tree.process_frame


func test_a_drape_runs_until_the_cloth_rests_and_keep_stores_it() -> void:
	var cloth := _scene()
	var draper := NedoDraper.new()
	draper.max_time = 30.0
	var other := Node3D.new()
	check(draper.start([cloth, other]), "started")
	other.free()
	check_eq(draper.bodies.size(), 1, "only deformables are draped")
	await _drape(draper, 30.0)
	check(not draper.running, "ended")
	check(draper.resting, "at rest: %.1f s" % draper.elapsed)
	check(_lowest(cloth) < 0.1, "the corners hang over the box: %f" % _lowest(cloth))
	var shape: PackedVector3Array = draper.current_shapes()[0]
	check_eq(cloth.get_extra_damping(), draper.damping, "damped while draping")
	check_eq(cloth.damping, 0.0, "its own damping untouched")
	draper.keep()
	check_eq(cloth.get_extra_damping(), 0.0, "kept: the extra damping off")
	check_eq(cloth.initial_positions, shape, "kept: the starting shape")
	check_eq(cloth.get_simulated_positions().size(), 0, "the drape ended")
	cloth.gravity_scale = 0.0
	check(cloth.simulate_steps(1), cloth.get_last_error())
	var to_local := cloth.global_transform.affine_inverse()
	var farthest := 0.0
	var now := cloth.get_simulated_positions()
	for i in now.size():
		farthest = maxf(farthest, (to_local * now[i]).distance_to(shape[i]))
	check(farthest < 1e-3, "the cloth starts draped: %f" % farthest)


func test_revert_keeps_the_old_starting_shape() -> void:
	var cloth := _scene()
	var draper := NedoDraper.new()
	check(draper.start([cloth]), "started")
	await _drape(draper, 0.5)
	check(draper.running, "still falling")
	draper.revert()
	check(not draper.running, "reverted: ended")
	check_eq(cloth.get_extra_damping(), 0.0, "reverted: the extra damping off")
	check_eq(cloth.initial_positions.size(), 0, "no starting shape kept")
	check_eq(cloth.get_simulated_positions().size(), 0, "out of its solver")


func test_a_drape_stops_at_its_time_limit_or_by_hand() -> void:
	var cloth := _scene()
	var draper := NedoDraper.new()
	draper.max_time = 0.25
	check(draper.start([cloth]), "started")
	await _drape(draper, 2.0)
	check(not draper.running and not draper.resting, "stopped by the limit, not at rest")
	check(absf(draper.elapsed - 0.25) < 0.02, "after 0.25 s: %f" % draper.elapsed)
	draper.max_time = 10.0
	check(draper.start([cloth]), "started again")
	check(draper.step(0.1), "running")
	draper.stop()
	check(not draper.step(0.1), "stopped by hand")
	check(cloth.get_simulated_positions().size() > 0, "stays where it stopped")
	check(not draper.start([]), "nothing to drape")
	check_eq(draper.error, "nothing to drape", "says why")
