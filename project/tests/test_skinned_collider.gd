extends NedoTestCase
## NedoSkinnedCollider3D: its skinning against Godot's own, excluded bones, cloth on a moving skinned
## arm, sleep and reset, a fast elbow in DAT. Headless on the CPU backend;
## tests/gpu/test_skinned_collider_gpu.gd reruns them on the GPU.

const ARM_HEIGHT := 1.0


func _arm() -> NedoSkinnedArm:
	var arm := NedoSkinnedArm.new()
	arm.position = Vector3(0, ARM_HEIGHT, 0)
	add_to_tree(arm)
	return arm


## A sheet resting just above the upper arm.
func _sheet() -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.2, 0.2)
	plane.subdivide_width = 10
	plane.subdivide_depth = 10
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.sleep_speed = 0.02
	cloth.position = Vector3(0.14, ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.008, 0)
	add_to_tree(cloth)
	return cloth


## The welded vertex of each mesh vertex, in the collider's order (first vertex at a position wins).
func _welded_ids(points: PackedVector3Array) -> PackedInt32Array:
	var first := {}
	var ids := PackedInt32Array()
	for p in points:
		if not first.has(p):
			first[p] = first.size()
		ids.append(first[p])
	return ids


func test_skinning_matches_godots_own() -> void:
	var arm := _arm()
	arm.rotation = Vector3(0.3, -0.5, 0.2)
	arm.skeleton.position = Vector3(0.05, -0.02, 0.1)
	arm.mesh_instance.position = Vector3(0.0, 0.2, 0.0)  # Godot skins in the mesh instance's space
	arm.mesh_instance.rotation = Vector3(0.0, 0.0, 0.5)
	arm.set_pose(0.4, 1.2, -0.7)
	var ours := arm.collider.get_skinned_vertices()
	check_eq(arm.collider.get_error(), "", "collider error")
	var rest: PackedVector3Array = arm.mesh_instance.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	var ids := _welded_ids(rest)
	var to_world := arm.mesh_instance.global_transform
	var moved := 0.0
	for i in rest.size():
		moved = maxf(moved, ours[ids[i]].distance_to(to_world * rest[i]))
	check(moved > 0.1, "the pose should move the vertices (%f m)" % moved)
	# Godot skins on the CPU only for a skin registered with the renderer's skeleton, which the
	# headless (dummy) renderer never does: compared in the windowed (GPU) run. Its skin matrices
	# follow the pose a frame later.
	if DisplayServer.get_name() == "headless":
		return
	await tree.process_frame
	await tree.process_frame
	var baked: PackedVector3Array = (
		arm
		. mesh_instance
		. bake_mesh_from_current_skeleton_pose()
		. surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	)
	check_eq(baked.size(), rest.size(), "baked vertex count")
	var worst := 0.0
	for i in mini(baked.size(), ids.size()):
		worst = maxf(worst, ours[ids[i]].distance_to(to_world * baked[i]))
	check(worst < 2e-5, "skinned vertices differ from Godot's by up to %f m" % worst)


func test_mesh_is_welded_into_one_closed_part() -> void:
	var arm := _arm()
	var rings := int(ceil(NedoSkinnedArm.LENGTH / NedoSkinnedArm.RING_SPACING)) + 1
	var segments := NedoSkinnedArm.SEGMENTS
	check_eq(arm.collider.get_part_count(), 1, "parts")
	check_eq(arm.collider.get_skinned_vertices().size(), rings * segments + 2, "welded vertices")
	check_eq(
		arm.collider.get_triangles().size(),
		3 * (2 * segments * (rings - 1) + 2 * segments),
		"triangles"
	)


func test_excluded_bones_leave_out_the_hand() -> void:
	var arm := _arm()
	var all := arm.collider.get_triangles().size() / 3
	arm.collider.excluded_bones = PackedStringArray(["hand"])
	var triangles := arm.collider.get_triangles()
	var points := arm.collider.get_skinned_vertices()
	check(triangles.size() / 3 < all, "fewer triangles without the hand")
	var wrist := NedoSkinnedArm.UPPER + NedoSkinnedArm.FORE
	var in_hand := 0
	var near_shoulder := 0
	for t in range(0, triangles.size(), 3):
		var lowest := INF
		for k in 3:
			lowest = minf(lowest, points[triangles[t + k]].x)
		if lowest > wrist + 0.001:
			in_hand += 1
		if lowest < 0.1:
			near_shoulder += 1
	check_eq(in_hand, 0, "triangles left wholly in the hand")
	check(near_shoulder > 0, "the rest of the arm stays")


## Raises the arm by `angle` over `ticks` ticks of 10 substeps.
func _raise(arm: NedoSkinnedArm, cloth: NedoCloth3D, angle: float, ticks: int) -> void:
	for i in ticks:
		arm.set_pose(angle * (i + 1) / ticks, 0.0, 0.0)
		check(cloth.simulate_steps(10), cloth.get_last_error())


## How far the sheet's deepest vertex over the straight part of the upper arm is inside it (m).
func _depth_in_upper_arm(arm: NedoSkinnedArm, cloth: NedoCloth3D) -> float:
	var bone := arm.skeleton.global_transform * arm.skeleton.get_bone_global_pose(0)
	var axis := bone.basis.x.normalized()
	var deepest := -INF
	for p in cloth.get_simulated_positions():
		var along := (p - bone.origin).dot(axis)
		if along < 0.02 or along > NedoSkinnedArm.UPPER - NedoSkinnedArm.BLEND - 0.01:
			continue
		var off := (p - bone.origin) - axis * along
		deepest = maxf(deepest, NedoSkinnedArm.RADIUS - off.length())
	return deepest


func test_a_rising_arm_lifts_a_sheet() -> void:
	var arm := _arm()
	var cloth := _sheet()
	check(cloth.simulate_steps(60), cloth.get_last_error())  # settles on the arm
	_raise(arm, cloth, 0.35, 30)  # 1 s, the arm's top rising about 3 cm
	check_eq(cloth.get_last_step_stats().get("colliders", 0), 1, "colliders")
	var depth := _depth_in_upper_arm(arm, cloth)
	# The 24-sided tube's flat faces lie up to 0.4 mm inside its round radius.
	check(depth < 0.003, "the sheet went %f m into the arm" % depth)
	var lowest := INF
	for p in cloth.get_simulated_positions():
		lowest = minf(lowest, p.y)
	check(lowest < ARM_HEIGHT, "the sheet should drape over the arm's sides (lowest %f)" % lowest)
	check_eq(cloth.count_self_intersections(), 0, "self-intersections")


func test_a_disabled_collider_lets_the_sheet_fall() -> void:
	var arm := _arm()
	arm.collider.enabled = false
	var cloth := _sheet()
	check(cloth.simulate_steps(90), cloth.get_last_error())
	check_eq(cloth.get_last_step_stats().get("colliders", -1), 0, "colliders")
	var highest := -INF
	for p in cloth.get_simulated_positions():
		highest = maxf(highest, p.y)
	check(
		highest < ARM_HEIGHT - NedoSkinnedArm.RADIUS,
		"the sheet should fall through (highest %f)" % highest
	)


func test_a_still_arm_lets_the_sheet_sleep_and_a_moving_one_wakes_it() -> void:
	var arm := _arm()
	var cloth := _sheet()
	var asleep := false
	for i in 1800:  # 6 s at 300 Hz (draped over the round arm, its edges settle in about 5)
		check(cloth.simulate_steps(1), cloth.get_last_error())
		RenderingServer.force_draw(false)  # one tick per frame on the GPU, as in a game
		if cloth.is_sleeping():
			asleep = true
			break
	check(asleep, "the sheet should fall asleep on the still arm")
	arm.set_pose(0.01, 0.0, 0.0)
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(not cloth.is_sleeping(), "a moving skinned collider wakes it")


func _highest(cloth: NedoCloth3D) -> float:
	var highest := -INF
	for p in cloth.get_simulated_positions():
		highest = maxf(highest, p.y)
	return highest


## The arm jumps up through the sheet resting on it, to 4.5 cm above it, in one tick of 3 substeps.
## Returns how far the sheet rose.
func _jump_up_through_sheet(reset: bool) -> float:
	var arm := _arm()
	var cloth := _sheet()
	check(cloth.simulate_steps(60), cloth.get_last_error())
	var before := _highest(cloth)
	arm.position.y += 3.0 * NedoSkinnedArm.RADIUS
	if reset:
		arm.collider.reset()
	check(cloth.simulate_steps(3), cloth.get_last_error())
	check_eq(cloth.count_self_intersections(), 0, "self-intersections")
	var rose := _highest(cloth) - before
	arm.free()
	cloth.free()
	return rose


func test_reset_jumps_without_dragging_the_cloth() -> void:
	# Without reset the arm sweeps up through the sheet over the tick and carries it up; with it, the
	# arm is above the sheet from the start of the tick and the sheet keeps falling.
	var swept := _jump_up_through_sheet(false)
	var jumped := _jump_up_through_sheet(true)
	check(swept > 0.01, "without reset the sweep should lift the sheet (rose %f m)" % swept)
	check(jumped < 0.001, "with reset the sheet should not be lifted (rose %f m)" % jumped)


## A sleeve around the arm (1.2 cm wider), pinned at the shoulder.
func _sleeve(in_dat: bool) -> NedoCloth3D:
	var start := -0.01
	var length := NedoSkinnedArm.UPPER + NedoSkinnedArm.FORE - 0.02 - start
	var tube := CylinderMesh.new()
	tube.top_radius = NedoSkinnedArm.RADIUS + 0.012
	tube.bottom_radius = tube.top_radius
	tube.height = length
	tube.radial_segments = 24
	tube.rings = int(length / 0.015)
	tube.cap_top = false
	tube.cap_bottom = false
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = tube
	cloth.iterations = 8
	cloth.colliders_in_dat = in_dat
	cloth.position = Vector3(start + length * 0.5, ARM_HEIGHT, 0)
	cloth.rotation = Vector3(0, 0, -PI / 2.0)  # local +Y along world +X
	cloth.pin_vertices_in_box(AABB(Vector3(-1, -length * 0.5 - 0.005, -1), Vector3(2, 0.01, 2)))
	add_to_tree(cloth)
	return cloth


func _crossings(cloth: NedoCloth3D, arm: NedoSkinnedArm) -> int:
	return cloth.count_collider_crossings(
		arm.collider.get_skinned_vertices(), arm.collider.get_triangles()
	)


func test_a_fast_elbow_does_not_cut_through_its_sleeve() -> void:
	# The elbow folds to 120 degrees in 0.1 s (the wrist moving at about 3 m/s) and back, then holds
	# still. With the arm's triangles in DAT no cloth edge passes through the arm, nor an arm edge
	# through the cloth, after any tick on which the DAT copy caught up with the arm (the CPU's
	# stats are those of the tick; the GPU's arrive a frame or two later, so it checks the end).
	const FOLD_TICKS := 6
	var headless := DisplayServer.get_name() == "headless"
	for in_dat in [true, false]:
		var arm := _arm()
		var cloth := _sleeve(in_dat)
		check(cloth.simulate_steps(60), cloth.get_last_error())  # settles on the arm
		var worst := 0
		var held := 0
		for i in 2 * FOLD_TICKS + 20:
			var f := minf(i + 1, FOLD_TICKS) / FOLD_TICKS
			if i >= FOLD_TICKS:
				f = maxf(0.0, 1.0 - float(i + 1 - FOLD_TICKS) / FOLD_TICKS)
			arm.set_pose(0.0, deg_to_rad(120.0) * f, 0.0)
			check(cloth.simulate_steps(5), cloth.get_last_error())
			if cloth.get_last_step_stats().get("held_colliders", 0) > 0:
				held += 1
			elif headless or not in_dat:
				worst = maxi(worst, _crossings(cloth, arm))
		var stats := cloth.get_last_step_stats()
		var final := _crossings(cloth, arm)
		if in_dat:
			check_eq(stats.get("dat_colliders", 0), 1, "DAT colliders")
			check_eq(worst, 0, "crossings between sleeve and arm after a tick")
			check_eq(final, 0, "crossings between sleeve and arm at the end")
			if headless:
				check_eq(stats.get("held_colliders", -1), 0, "the copy should have caught up")
				check(held > 0, "the fold should have held the DAT copy back")
		else:
			check(
				maxi(worst, final) > 0,
				"with contact planes alone the fast elbow was expected to cut through the sleeve"
			)
		check_eq(cloth.count_self_intersections(), 0, "self-intersections (in_dat %s)" % in_dat)
		arm.free()
		cloth.free()


func test_a_broken_mesh_instance_reports_an_error() -> void:
	var collider := NedoSkinnedCollider3D.new()
	var plain := MeshInstance3D.new()
	plain.name = "Plain"
	plain.mesh = BoxMesh.new()
	collider.add_child(plain)
	collider.mesh_instance = NodePath("Plain")
	add_to_tree(collider)
	check(collider.get_error() != "", "a mesh without a skeleton is an error")
	check(collider.get_skinned_vertices().is_empty(), "no vertices")
