extends NedoTestCase
## Surface attachments (attach_to): vertices bound to a skinned collider's surface follow it.
## Headless on the CPU backend; tests/gpu/test_surface_attachments_gpu.gd reruns them on the GPU.

const ARM_HEIGHT := 1.0


func _arm() -> NedoSkinnedArm:
	var arm := NedoSkinnedArm.new()
	arm.position = Vector3(0, ARM_HEIGHT, 0)
	add_to_tree(arm)
	return arm


## A sleeve around the upper arm and forearm (1.2 cm wider), not pinned.
func _sleeve() -> NedoCloth3D:
	var start := 0.02
	var length := 0.4
	var tube := CylinderMesh.new()
	tube.top_radius = NedoSkinnedArm.RADIUS + 0.012
	tube.bottom_radius = tube.top_radius
	tube.height = length
	tube.radial_segments = 16
	tube.rings = 16
	tube.cap_top = false
	tube.cap_bottom = false
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = tube
	cloth.iterations = 6
	cloth.position = Vector3(start + length * 0.5, ARM_HEIGHT, 0)
	cloth.rotation = Vector3(0, 0, -PI / 2.0)  # local +Y along world +X
	add_to_tree(cloth)
	return cloth


## The sleeve's vertices at its shoulder end (its ring nearest x = 0).
func _shoulder_ring(cloth: NedoCloth3D) -> PackedInt32Array:
	var ring := PackedInt32Array()
	var positions := cloth.get_simulated_positions()
	for v in positions.size():
		if positions[v].x < 0.03:
			ring.append(v)
	return ring


## Moves the arm by `offset` over `ticks` ticks of 5 substeps.
func _move(arm: NedoSkinnedArm, cloth: NedoDeformable3D, offset: Vector3, ticks: int) -> void:
	var start := arm.position
	for i in ticks:
		arm.position = start + offset * float(i + 1) / ticks
		check(cloth.simulate_steps(5), cloth.get_last_error())


## How far the vertices `ids` are from where they were, shifted by `offset` (the largest, m).
func _off(
	cloth: NedoDeformable3D, ids: PackedInt32Array, before: PackedVector3Array, offset: Vector3
) -> float:
	var now := cloth.get_simulated_positions()
	var worst := 0.0
	for v in ids:
		worst = maxf(worst, now[v].distance_to(before[v] + offset))
	return worst


func test_an_attached_ring_follows_the_arm() -> void:
	# The arm slides 10 cm out along its axis and rises 5 cm: an attached ring comes along, a free
	# sleeve lags behind.
	var offset := Vector3(0.1, 0.05, 0.0)
	for attach in [true, false]:
		var arm := _arm()
		var cloth := _sleeve()
		check(cloth.simulate_steps(1), cloth.get_last_error())
		var ring := _shoulder_ring(cloth)
		check(ring.size() >= 16, "the shoulder ring (%d vertices)" % ring.size())
		if attach:
			check_eq(cloth.attach_to(arm.collider, ring), ring.size(), "vertices attached")
			check_eq(cloth.get_surface_attachment_count(), ring.size(), "attachment count")
		var before := cloth.get_simulated_positions()
		_move(arm, cloth, offset, 30)  # 11 cm in 0.5 s
		for i in 30:  # then still
			check(cloth.simulate_steps(5), cloth.get_last_error())
		var off := _off(cloth, ring, before, offset)
		if attach:
			check(off < 0.004, "the attached ring should follow the arm (off by %f m)" % off)
		else:
			# Friction carries a free sleeve partly along (it lies on the arm), but not all the way.
			check(off > 0.015, "a free sleeve was expected to be left behind (off by %f m)" % off)
		check_eq(cloth.count_self_intersections(), 0, "self-intersections")
		arm.free()
		cloth.free()


func test_vertices_with_a_green_vertex_colour_attach() -> void:
	# A sheet lying on the arm, its middle row (along the arm) painted green.
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.2, 0.1)
	plane.subdivide_width = 7
	plane.subdivide_depth = 3
	var arrays := plane.get_mesh_arrays()
	var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var colors := PackedColorArray()
	var green := 0
	for p in vertices:
		var on_top := absf(p.z) < 0.01
		colors.append(Color.GREEN if on_top else Color.BLACK)  # white would count as green too
		green += 1 if on_top else 0
	arrays[Mesh.ARRAY_COLOR] = colors
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var arm := _arm()
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = mesh
	cloth.position = Vector3(0.15, ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.005, 0)
	add_to_tree(cloth)
	check(cloth.simulate_steps(1), cloth.get_last_error())
	var attached := cloth.attach_to(arm.collider)
	check(
		attached > 0 and attached <= green, "green vertices attached: %d of %d" % [attached, green]
	)
	var ids := cloth.get_surface_attached_vertices()
	var before := cloth.get_simulated_positions()
	for v in ids:
		check(absf(before[v].z) < 0.01, "an attached vertex off the green row")
	var lift := Vector3(0, 0.1, 0)
	_move(arm, cloth, lift, 20)
	for i in 20:
		check(cloth.simulate_steps(5), cloth.get_last_error())
	var off := _off(cloth, ids, before, lift)
	check(off < 0.004, "the green row should ride on the arm (off by %f m)" % off)


func test_a_soft_pad_attached_to_the_arm_moves_with_it() -> void:
	var arm := _arm()
	var pad := NedoSoftBody3D.new()
	pad.shape = NedoSoftBody3D.SHAPE_BOX
	pad.size = Vector3(0.08, 0.03, 0.06)
	pad.resolution = 4
	pad.material_preset = NedoSoftBody3D.PRESET_SOFT_RUBBER
	pad.position = Vector3(0.14, ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.016, 0)
	add_to_tree(pad)
	check(pad.simulate_steps(1), pad.get_last_error())
	var positions := pad.get_simulated_positions()
	var bottom := PackedInt32Array()
	for v in positions.size():
		if positions[v].y < ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.002:
			bottom.append(v)
	check(bottom.size() >= 4, "the pad's bottom face (%d vertices)" % bottom.size())
	check_eq(pad.attach_to(arm.collider, bottom), bottom.size(), "vertices attached")
	var offset := Vector3(0.0, 0.12, 0.08)
	_move(arm, pad, offset, 30)
	for i in 30:
		check(pad.simulate_steps(5), pad.get_last_error())
	var off := _off(pad, bottom, positions, offset)
	check(off < 0.004, "the pad's bottom should follow the arm (off by %f m)" % off)
	var top := -INF
	for p in pad.get_simulated_positions():
		top = maxf(top, p.y)
	check(top > ARM_HEIGHT + 0.1, "the whole pad should come along (top at %f)" % top)


## The largest distance of the body's vertices from their centre (m).
func _extent(body: NedoDeformable3D) -> float:
	var positions := body.get_simulated_positions()
	var centre := Vector3()
	for p in positions:
		centre += p
	centre /= positions.size()
	var worst := 0.0
	for p in positions:
		worst = maxf(worst, p.distance_to(centre))
	return worst


func test_a_pad_survives_the_arm_jumping() -> void:
	# Animation cuts: the arm jumps 30 cm with a reset, again and again. The attachment springs'
	# pull is capped, so the pad is drawn after the arm over a few ticks instead of torn apart.
	var arm := _arm()
	var pad := NedoSoftBody3D.new()
	pad.shape = NedoSoftBody3D.SHAPE_BOX
	pad.size = Vector3(0.06, 0.025, 0.05)
	pad.resolution = 4
	pad.material_preset = NedoSoftBody3D.PRESET_GEL
	pad.colliders_in_dat = false
	pad.position = Vector3(0.14, ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.0135, 0)
	add_to_tree(pad)
	check(pad.simulate_steps(1), pad.get_last_error())
	var positions := pad.get_simulated_positions()
	var bottom := PackedInt32Array()
	for v in positions.size():
		if positions[v].y < ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.002:
			bottom.append(v)
	pad.attach_to(arm.collider, bottom)
	var rest := _extent(pad)
	var widest := 0.0
	for jump in 6:
		arm.position += Vector3(0.0, 0.3 if jump % 2 == 0 else -0.3, 0.1)
		arm.collider.reset()
		for i in 30:
			check(pad.simulate_steps(5), pad.get_last_error())
			widest = maxf(widest, _extent(pad))
	check(
		widest < rest * 1.5, "the pad should stay whole (widest %f m, at rest %f)" % [widest, rest]
	)
	check_eq(pad.count_inverted_tets(), 0, "inverted tets")
	var off := 0.0
	var now := pad.get_simulated_positions()
	var total := Vector3(0.0, 0.0, 0.6)
	for v in bottom:
		off = maxf(off, now[v].distance_to(positions[v] + total))
	check(off < 0.004, "the pad should be back on the arm (off by %f m)" % off)


func test_detach_lets_go() -> void:
	var arm := _arm()
	var cloth := _sleeve()
	check(cloth.simulate_steps(1), cloth.get_last_error())
	var ring := _shoulder_ring(cloth)
	cloth.attach_to(arm.collider, ring)
	cloth.detach_from(arm.collider)
	check_eq(cloth.get_surface_attachment_count(), 0, "attachments after detach_from(collider)")
	cloth.attach_to(arm.collider, ring)
	cloth.detach_from()
	check_eq(cloth.get_surface_attachment_count(), 0, "attachments after detach_from()")
	var before := cloth.get_simulated_positions()
	var offset := Vector3(0.1, 0.0, 0.0)  # sliding out along the arm
	_move(arm, cloth, offset, 20)
	var off := _off(cloth, ring, before, offset)
	check(off > 0.03, "a detached ring should not follow the arm (off by %f m)" % off)


func test_a_moving_attached_collider_wakes_the_body() -> void:
	# The pad rests on the arm (attached) until it sleeps; moving the arm wakes it.
	var arm := _arm()
	var cloth := _sleeve()
	cloth.sleep_speed = 0.02
	check(cloth.simulate_steps(1), cloth.get_last_error())
	cloth.attach_to(arm.collider, _shoulder_ring(cloth))
	var asleep := false
	for i in 1800:
		check(cloth.simulate_steps(1), cloth.get_last_error())
		RenderingServer.force_draw(false)  # one tick per frame on the GPU, as in a game
		if cloth.is_sleeping():
			asleep = true
			break
	check(asleep, "the attached sleeve should fall asleep on the still arm")
	arm.position.y += 0.01
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(not cloth.is_sleeping(), "a moving attached collider wakes it")


func test_attaching_before_any_step_works() -> void:
	# Neither the cloth nor the collider has stepped or been sampled yet.
	var arm := _arm()
	var cloth := _sleeve()
	var ring := PackedInt32Array()
	var positions := cloth.get_simulated_positions()
	for v in positions.size():
		if positions[v].x < 0.03:
			ring.append(v)
	check(not ring.is_empty(), "the shoulder ring")
	check_eq(cloth.attach_to(arm.collider, ring), ring.size(), "vertices attached")


func test_bad_attachments_are_reported() -> void:
	var arm := _arm()
	var cloth := _sleeve()
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check_eq(cloth.attach_to(null), 0, "no collider")
	check_eq(cloth.attach_to(arm), 0, "not a NedoSkinnedCollider3D")
	check_eq(cloth.attach_to(arm.collider, PackedInt32Array([-1])), 0, "index out of range")
	check_eq(cloth.attach_to(arm.collider), 0, "no green vertices")
	check_eq(cloth.get_surface_attachment_count(), 0, "nothing attached")
