extends NedoTestCase
## Integration tests for NedoCloth3D, run with simulate_steps(). Headless they run on the CPU
## backend (the GPU backend falls back); tests/gpu/test_cloth_gpu.gd reruns them on the GPU.


func _make_sheet(size: float, subdivisions: int) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(size, size)
	plane.subdivide_width = subdivisions
	plane.subdivide_depth = subdivisions
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	return cloth


func _add_static_shape(shape: Shape3D, origin: Vector3) -> StaticBody3D:
	var body := StaticBody3D.new()
	var collision := CollisionShape3D.new()
	collision.shape = shape
	body.add_child(collision)
	body.position = origin
	add_to_tree(body)
	return body


func test_plane_mesh_builds_expected_topology() -> void:
	var cloth := _make_sheet(0.5, 9)
	add_to_tree(cloth)
	check(cloth.simulate_steps(1), "simulate_steps failed: %s" % cloth.get_last_error())
	check_eq(cloth.get_simulated_vertex_count(), 11 * 11, "vertex count")
	check_eq(cloth.get_simulated_face_count(), 10 * 10 * 2, "face count")


func test_box_mesh_seams_are_welded() -> void:
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = BoxMesh.new()  # 24 render vertices (split normals), 8 corners
	add_to_tree(cloth)
	check(cloth.simulate_steps(1), "simulate_steps failed: %s" % cloth.get_last_error())
	check_eq(cloth.get_simulated_vertex_count(), 8, "welded vertex count")
	check_eq(cloth.get_simulated_face_count(), 12, "face count")


func test_pinned_corner_holds_and_free_cloth_falls() -> void:
	var cloth := _make_sheet(0.4, 8)
	cloth.position = Vector3(0, 1, 0)
	add_to_tree(cloth)
	var pinned := cloth.pin_vertices_in_box(
		AABB(Vector3(-0.21, -0.1, -0.21), Vector3(0.02, 0.2, 0.02))
	)
	check_eq(pinned, 1, "pinned vertex count")
	check(cloth.simulate_steps(30), "simulate_steps failed: %s" % cloth.get_last_error())
	var positions := cloth.get_simulated_positions()
	var corner := Vector3(-0.2, 1.0, -0.2)
	var nearest := INF
	var lowest := INF
	for p in positions:
		check(is_finite(p.x) and is_finite(p.y) and is_finite(p.z), "non-finite position")
		nearest = minf(nearest, p.distance_to(corner))
		lowest = minf(lowest, p.y)
	check(nearest < 1e-4, "pinned corner moved (closest vertex %.5f m away)" % nearest)
	check(lowest < 0.995, "free cloth did not fall (lowest y %.4f)" % lowest)


func test_pins_follow_the_node() -> void:
	var cloth := _make_sheet(0.4, 4)
	add_to_tree(cloth)
	cloth.pin_vertices_in_box(AABB(Vector3(-0.21, -0.1, -0.21), Vector3(0.02, 0.2, 0.02)))
	cloth.simulate_steps(1)
	cloth.position = Vector3(0.1, 0, 0)
	cloth.simulate_steps(10)
	var found := false
	for p in cloth.get_simulated_positions():
		found = found or p.distance_to(Vector3(-0.1, 0, -0.2)) < 1e-4
	check(found, "pinned vertex did not follow the node to its new position")


## A sheet hanging from its back edge under `frame` (a Node3D in the tree), damped to settle.
func _hanging_sheet(frame: Node3D) -> NedoCloth3D:
	var cloth := _make_sheet(0.3, 6)
	cloth.damping = 3.0
	cloth.can_sleep = false
	frame.add_child(cloth)
	cloth.pin_vertices_in_box(AABB(Vector3(-0.2, -0.1, -0.16), Vector3(0.4, 0.2, 0.02)))
	cloth.simulate_steps(0)
	return cloth


## The sheet's vertices relative to its frame's origin.
func _local(cloth: NedoCloth3D, frame: Node3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	for p in cloth.get_simulated_positions():
		out.append(p - frame.global_position)
	return out


func _mean_z(points: PackedVector3Array) -> float:
	var out := 0.0
	for p in points:
		out += p.z
	return out / points.size()


## A frame k metres to the side of the others (so their sheets never meet).
func _frame(k: int) -> Node3D:
	var frame := Node3D.new()
	frame.position = Vector3(k, 0, 0)
	return add_to_tree(frame) as Node3D


## `seconds` of ticks: `move` places each sheet's frame at time t (along z, across the hanging
## sheet; each at its own x); `twin` hangs still.
func _run_frames(
	moving: Array, frames: Array, move: Callable, twin: NedoCloth3D, seconds: float
) -> void:
	for tick in roundi(seconds * 60):
		var t := (tick + 1) / 60.0
		for frame in frames:
			frame.position = move.call(t) + Vector3(frame.position.x, 0, 0)
		for cloth in moving:
			cloth.simulate_steps(5)
		twin.simulate_steps(5)


## A garment moving with a frame at a steady speed hangs as on a still one: damping acts relative to
## its motion_frame. Without one, the damping drags the sheet back like wind. (The sheets' mean
## depth is compared: single vertices of two sheets settling from flat differ by millimetres even
## both still.)
func test_a_steadily_moving_frame_drags_nothing() -> void:
	var still := _frame(0)
	var framed := _frame(1)
	var free := _frame(2)
	var twin := _hanging_sheet(still)
	var with_frame := _hanging_sheet(framed)
	with_frame.motion_frame = NodePath("..")
	var without := _hanging_sheet(free)
	var move := func(t: float) -> Vector3: return Vector3(0, 0, t)  # 1 m/s
	_run_frames([with_frame, without], [framed, free], move, twin, 5.0)
	var rest := _mean_z(_local(twin, still))
	var lag := rest - _mean_z(_local(without, free))
	check(lag > 0.01, "without one, dragged back %.4f m" % lag)
	var off := absf(_mean_z(_local(with_frame, framed)) - rest)
	check(off < 0.2 * lag, "with a frame, as on a still one: %.4f m off" % off)


## A frame accelerating at a sways the sheet as a still one under -inertia_scale x a, and not at all
## at inertia scale 0. The sways (each sheet's mean depth against one hanging still) are averaged
## over the run's second half, from 0.75 s to 1.5 s: single ticks jitter by millimetres, and past
## about 3 m/s (DAT's motion budget, 8.5 mm a substep) a sheet moved with its frame lags whatever
## the scale.
func test_an_accelerating_frame_sways_by_the_inertia_scale() -> void:
	var frames: Array[Node3D] = [_frame(0), _frame(1), _frame(2), _frame(3)]
	var sheets: Array[NedoCloth3D] = []
	for frame in frames:
		sheets.append(_hanging_sheet(frame))
	sheets[1].external_acceleration = Vector3(0, 0, -1.0)  # the twin: half of 2 m/s²
	for k in [2, 3]:
		sheets[k].motion_frame = NodePath("..")
	sheets[2].inertia_scale = 0.5
	sheets[3].inertia_scale = 0.0
	var sway := [0.0, 0.0, 0.0]  # the twin, at 0.5, at 0
	var samples := 0
	for tick in 90:
		var t := (tick + 1) / 60.0
		for k in [2, 3]:
			frames[k].position = Vector3(k, 0, t * t)  # 2 m/s²
		for cloth in sheets:
			cloth.simulate_steps(5)
		if tick >= 45:
			var rest := _mean_z(_local(sheets[0], frames[0]))
			for k in 3:
				sway[k] += rest - _mean_z(_local(sheets[k + 1], frames[k + 1]))
			samples += 1
	for k in 3:
		sway[k] /= samples
	check(sway[0] > 0.005, "the twin swayed %.4f m" % sway[0])
	check(
		absf(sway[1] - sway[0]) < 0.25 * sway[0],
		"at 0.5, as the twin: %.4f m (the twin %.4f)" % [sway[1], sway[0]]
	)
	check(
		absf(sway[2]) < 0.25 * sway[0], "at 0, no sway: %.4f m (the twin %.4f)" % [sway[2], sway[0]]
	)


func test_cloth_drapes_over_sphere_collider() -> void:
	var sphere := SphereShape3D.new()
	sphere.radius = 0.15
	_add_static_shape(sphere, Vector3.ZERO)
	var cloth := _make_sheet(0.5, 12)
	cloth.position = Vector3(0, 0.2, 0)
	add_to_tree(cloth)
	check(cloth.simulate_steps(120), "simulate_steps failed: %s" % cloth.get_last_error())
	var min_gap := INF
	for p in cloth.get_simulated_positions():
		min_gap = minf(min_gap, p.length() - sphere.radius)
	check(min_gap > -0.003, "cloth penetrated the sphere (gap %.4f m)" % min_gap)
	check(min_gap < 0.02, "cloth never reached the sphere (gap %.4f m)" % min_gap)
	check_eq(cloth.count_self_intersections(), 0, "self intersections")
	var stats := cloth.get_last_step_stats()
	check_eq(stats.get("colliders", -1), 1, "collider count in stats")


func test_collision_mask_excludes_other_layers() -> void:
	var sphere := SphereShape3D.new()
	sphere.radius = 0.15
	var body := _add_static_shape(sphere, Vector3.ZERO)
	body.collision_layer = 2
	var cloth := _make_sheet(0.5, 6)
	cloth.position = Vector3(0, 0.2, 0)
	cloth.collision_mask = 1
	add_to_tree(cloth)
	cloth.simulate_steps(5)
	check_eq(cloth.get_last_step_stats().get("colliders", -1), 0, "colliders on an unmasked layer")


## Steps one tick at a time (on the GPU the step statistics are read back asynchronously).
func _run_ticks(cloth: NedoCloth3D, ticks: int) -> void:
	for i in ticks:
		check(cloth.simulate_steps(1), cloth.get_last_error())
		RenderingServer.force_draw(false)


func test_convergence_tolerance_ends_resting_steps_early() -> void:
	# A sheet laid on a box settles; once it rests, its steps end before the last iteration. With
	# tolerance 0 every step runs them all.
	var box := BoxShape3D.new()
	box.size = Vector3(1.0, 0.1, 1.0)
	_add_static_shape(box, Vector3.ZERO)
	var cloth := _make_sheet(0.4, 8)
	cloth.position = Vector3(0, 0.056, 0)
	cloth.convergence_tolerance = 0.5
	add_to_tree(cloth)
	_run_ticks(cloth, 90)
	var run: int = cloth.get_last_step_stats().get("iterations_run", -1)
	check(
		run >= 0 and run < cloth.iterations,
		"resting: %d of %d iterations" % [run, cloth.iterations]
	)
	cloth.convergence_tolerance = 0.0
	_run_ticks(cloth, 3)
	check_eq(cloth.get_last_step_stats().get("iterations_run", -1), cloth.iterations, "tolerance 0")
	check_eq(cloth.count_self_intersections(), 0, "self-intersections")


func test_bodies_with_different_tolerances_do_not_share_a_solver() -> void:
	var capped := NedoCloth3D.new()
	check(is_equal_approx(capped.convergence_tolerance, 0.1), "default 0.1 (cloth)")
	var soft := NedoSoftBody3D.new()
	check(is_equal_approx(soft.convergence_tolerance, 0.1), "default 0.1 (soft body)")
	soft.free()
	capped.convergence_tolerance = 2.0
	check_eq(capped.convergence_tolerance, 0.5, "capped below the gravity step")
	capped.free()
	var a := _make_sheet(0.2, 4)
	var b := _make_sheet(0.2, 4)
	b.position.x = 0.5
	b.convergence_tolerance = 0.25
	add_to_tree(a)
	add_to_tree(b)
	check(a.simulate_steps(1) and b.simulate_steps(1), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 1, "a alone")
	a.convergence_tolerance = 0.25
	check(a.simulate_steps(1), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "shared once equal")


func _tube(radius: float) -> NedoCloth3D:
	var mesh := CylinderMesh.new()
	mesh.top_radius = radius
	mesh.bottom_radius = radius
	mesh.height = 0.2
	mesh.radial_segments = 16
	mesh.rings = 6
	mesh.cap_top = false
	mesh.cap_bottom = false
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = mesh
	cloth.iterations = 6
	cloth.gravity_scale = 0.0
	return cloth


## Layered garments: a cloth inside another's bounds shares its solver (so they collide) unless one
## passes through the other.
func test_nested_cloths_share_a_solver_unless_they_cross() -> void:
	var outer := _tube(0.1)
	var inner := _tube(0.08)
	add_to_tree(outer)
	add_to_tree(inner)
	check(outer.simulate_steps(1), outer.get_last_error())
	check_eq(outer.get_last_step_stats().get("group_bodies", 0), 2, "nested tubes share a solver")
	var faces := inner.get_simulated_faces()
	check_eq(faces.size(), inner.get_simulated_face_count() * 3, "three indices per face")
	check(
		Array(faces).all(func(v): return v >= 0 and v < inner.get_simulated_vertex_count()),
		"indices in range"
	)
	check_eq(outer.count_collider_crossings(inner.get_simulated_positions(), faces), 0, "apart")
	var through := _tube(0.06)
	through.rotation = Vector3(0.0, 0.0, PI / 2.0)  # lying across the others, through both
	add_to_tree(through)
	check(through.simulate_steps(1), through.get_last_error())
	check_eq(through.get_last_step_stats().get("group_bodies", 0), 1, "a crossing tube stays alone")
	check_eq(outer.get_last_step_stats().get("group_bodies", 0), 2, "the nested ones still share")


func test_missing_mesh_reports_error() -> void:
	var cloth := NedoCloth3D.new()
	add_to_tree(cloth)
	check(not cloth.simulate_steps(1), "simulate_steps succeeded without a mesh")
	check(
		cloth.get_last_error().contains("cloth_mesh"),
		"unexpected error: %s" % cloth.get_last_error()
	)


func test_non_manifold_mesh_is_rejected() -> void:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = PackedVector3Array(
		[Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(0, 1, 0), Vector3(0, -1, 0)]
	)
	arrays[Mesh.ARRAY_INDEX] = PackedInt32Array([0, 1, 2, 0, 1, 3, 0, 1, 4])
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = mesh
	add_to_tree(cloth)
	check(not cloth.simulate_steps(1), "non-manifold mesh accepted")
	check(
		cloth.get_last_error().contains("non-manifold"),
		"unexpected error: %s" % cloth.get_last_error()
	)


func test_properties_round_trip() -> void:
	var cloth := NedoCloth3D.new()
	cloth.iterations = 12
	cloth.stretch_stiffness = 25.0
	cloth.self_collision = false
	cloth.contact_radius = 0.004
	cloth.external_acceleration = Vector3(1, 0, 0)
	check_eq(cloth.iterations, 12, "iterations")
	check_eq(cloth.stretch_stiffness, 25.0, "stretch_stiffness")
	check_eq(cloth.self_collision, false, "self_collision")
	check(absf(cloth.contact_radius - 0.004) < 1e-6, "contact_radius")
	check_eq(cloth.external_acceleration, Vector3(1, 0, 0), "external_acceleration")
	check_eq(cloth.backend, NedoCloth3D.BACKEND_GPU, "default backend")
	cloth.backend = NedoCloth3D.BACKEND_CPU
	check_eq(cloth.backend, NedoCloth3D.BACKEND_CPU, "backend")
	cloth.free()


func test_weights_switch_keeps_state() -> void:
	const OLD := "res://addons/nedogodot/weights/nedo_2026-12-05.nedow"
	const NEW := "res://addons/nedogodot/weights/nedo_2026-12-08.nedow"
	var a := _make_sheet(0.4, 8)
	var b := _make_sheet(0.4, 8)
	add_to_tree(a)
	add_to_tree(b)
	a.simulate_steps(10)
	b.simulate_steps(10)
	var before := b.get_simulated_positions()
	b.weights_path = NEW
	b.simulate_steps(0)  # rebuilds with the new weights without stepping
	check_eq(b.get_last_error(), "", "the 2026-12-08 weights load")
	check_eq(b.get_simulated_positions(), before, "positions carried over to the new weights")
	a.simulate_steps(5)
	b.simulate_steps(5)
	check(
		a.get_simulated_positions() != b.get_simulated_positions(),
		"different weights should move the cloth differently"
	)
	b.weights_path = OLD
	check_eq(b.weights_path, OLD, "weights path round-trips")


func test_gpu_backend_falls_back_without_rendering_device() -> void:
	var cloth := _make_sheet(0.4, 4)
	add_to_tree(cloth)
	check(cloth.simulate_steps(1), "simulate_steps failed: %s" % cloth.get_last_error())
	var has_device := RenderingServer.get_rendering_device() != null
	var expected := NedoCloth3D.BACKEND_GPU if has_device else NedoCloth3D.BACKEND_CPU
	check_eq(cloth.get_active_backend(), expected, "active backend")


func test_rendered_mesh_property_is_not_saved() -> void:
	# `mesh` is driven by the node; scenes must store only cloth_mesh.
	var cloth := _make_sheet(0.5, 4)
	for property in cloth.get_property_list():
		if property["name"] == "mesh":
			check_eq(property["usage"] & PROPERTY_USAGE_STORAGE, 0, "mesh stored in scenes")
			check_eq(property["usage"] & PROPERTY_USAGE_EDITOR, 0, "mesh shown in inspector")
	var packed := PackedScene.new()
	var root := Node3D.new()
	root.add_child(cloth)
	cloth.owner = root
	check_eq(packed.pack(root), OK, "pack scene")
	var loaded := packed.instantiate()
	var copy := loaded.get_child(0) as NedoCloth3D
	check(copy.cloth_mesh != null, "cloth_mesh survives a save/load")
	loaded.free()
	root.free()
