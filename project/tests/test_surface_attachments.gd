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


func test_an_attached_ring_holds_a_hanging_sleeve_through_shaking() -> void:
	# The arm points down and shakes up and down (8 cm at 3 Hz, up to 1.5 m/s): the ring carries the
	# whole sleeve's weight and inertia and must stay on its spot (the springs' cap must not bind in
	# normal motion: one sized by each vertex's own mass let it trail by 8 mm).
	var arm := _arm()
	arm.rotation = Vector3(0, 0, -PI / 2.0)  # the arm along -Y
	var cloth := _sleeve()
	cloth.rotation = Vector3()  # the tube along Y, around the arm
	cloth.position = Vector3(0, ARM_HEIGHT - 0.22, 0)
	cloth.reset_simulation()  # built at _sleeve()'s transform: lying across the arm
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check_eq(_arm_crossings(arm, cloth), 0, "the sleeve starts around the arm, clear of it")
	var ring := PackedInt32Array()
	var positions := cloth.get_simulated_positions()
	for v in positions.size():
		if positions[v].y > ARM_HEIGHT - 0.025:
			ring.append(v)
	check(ring.size() >= 16, "the shoulder ring (%d vertices)" % ring.size())
	check_eq(cloth.attach_to(arm.collider, ring), ring.size(), "vertices attached")
	var before := cloth.get_simulated_positions()
	var start := arm.position
	var worst := 0.0
	for i in 60:  # 1 s
		var offset := Vector3(0, 0.04 * sin(TAU * 3.0 * (i + 1) / 60.0), 0)
		arm.position = start + offset
		check(cloth.simulate_steps(5), cloth.get_last_error())
		worst = maxf(worst, _off(cloth, ring, before, offset))
	check(worst < 0.006, "the ring should stay on the shaking arm (off by up to %f m)" % worst)
	var lowest := INF
	for p in cloth.get_simulated_positions():
		lowest = minf(lowest, p.y)
	check(
		lowest > ARM_HEIGHT - 0.5, "the sleeve should still hang from the arm (lowest %f)" % lowest
	)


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


func test_a_pad_survives_the_arm_teleporting() -> void:
	# The arm is moved 30 cm at once, again and again, without reset() (so the pad is not carried
	# along: to the group it is a very fast motion). The attachment springs' pull is capped, so the
	# pad is drawn after the arm over a few ticks instead of torn apart.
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
		for i in 30:
			check(pad.simulate_steps(5), pad.get_last_error())
			widest = maxf(widest, _extent(pad))
	# Whole (uncapped, it ended 3.5 m wide with 67 inverted tets). Where it comes to rest is not
	# checked: the capped springs may not pull it back around the hand (reset() after a teleport
	# carries the pad along instead; see test_a_reset_carries_attached_bodies_along).
	check(widest < 0.3, "the pad should stay whole (widest %f m, at rest %f)" % [widest, rest])
	check_eq(pad.count_inverted_tets(), 0, "inverted tets")


## A soft pad on the back of the hand, its underside attached with `stiffness`; returns the
## underside's vertices.
func _hand_pad(arm: NedoSkinnedArm, stiffness: float) -> Array:
	var pad := NedoSoftBody3D.new()
	pad.shape = NedoSoftBody3D.SHAPE_BOX
	pad.size = Vector3(0.06, 0.025, 0.05)
	pad.resolution = 4
	pad.material_preset = NedoSoftBody3D.PRESET_GEL
	pad.colliders_in_dat = false
	var x := NedoSkinnedArm.UPPER + NedoSkinnedArm.FORE + NedoSkinnedArm.HAND * 0.5
	pad.position = Vector3(x, ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.0135, 0)
	add_to_tree(pad)
	check(pad.simulate_steps(1), pad.get_last_error())
	var positions := pad.get_simulated_positions()
	var bottom := PackedInt32Array()
	for v in positions.size():
		if positions[v].y < ARM_HEIGHT + NedoSkinnedArm.RADIUS + 0.002:
			bottom.append(v)
	check_eq(pad.attach_to(arm.collider, bottom, stiffness), bottom.size(), "vertices attached")
	return [pad, bottom, positions]


func _hand(arm: NedoSkinnedArm) -> Transform3D:
	return arm.skeleton.global_transform * arm.skeleton.get_bone_global_pose(2)


func test_a_hard_attached_pad_stays_on_its_spot_through_cuts() -> void:
	# Animation cuts swing the hand between straight and bent (up to 130 degrees, twisted). Hard
	# attached, the pad's underside is on its spot after every cut; capped springs could leave it
	# resting on the far side of the hand (the contact planes outpull them).
	var arm := _arm()
	var made := _hand_pad(arm, 0.0)
	var pad: NedoSoftBody3D = made[0]
	var bottom: PackedInt32Array = made[1]
	var bound: PackedVector3Array = made[2]
	var bind := _hand(arm)
	var worst := 0.0
	for elbow in [2.3, 0.4, 2.0, 0.0, 2.27, 0.1, 1.9, 0.6]:
		arm.set_pose(0.0, elbow, 0.5 * elbow)
		arm.collider.reset()
		for i in 20:
			check(pad.simulate_steps(5), pad.get_last_error())
		var now := pad.get_simulated_positions()
		var move := _hand(arm) * bind.affine_inverse()
		for v in bottom:
			worst = maxf(worst, now[v].distance_to(move * bound[v]))
	check(
		worst < 0.001, "the hard-attached underside should stay on its spot (off by %f m)" % worst
	)
	check_eq(pad.count_inverted_tets(), 0, "inverted tets")
	var top := -INF
	for p in pad.get_simulated_positions():
		top = maxf(top, p.y)
	check(top < ARM_HEIGHT + 1.0, "the pad should stay whole (top at %f)" % top)


func test_a_reset_carries_attached_bodies_along() -> void:
	# An animation cut (the arm jumps 40 cm with a reset): the spring-attached sleeve and the hard-
	# attached pad jump with it, at once and whole.
	var arm := _arm()
	var sleeve := _sleeve()
	check(sleeve.simulate_steps(1), sleeve.get_last_error())
	var ring := _shoulder_ring(sleeve)
	sleeve.attach_to(arm.collider, ring)
	var made := _hand_pad(arm, 0.0)
	var pad: NedoSoftBody3D = made[0]
	var bottom: PackedInt32Array = made[1]
	check(sleeve.simulate_steps(5), sleeve.get_last_error())
	check(pad.simulate_steps(5), pad.get_last_error())
	var sleeve_before := sleeve.get_simulated_positions()
	var pad_before := pad.get_simulated_positions()
	var jump := Vector3(0.0, 0.3, 0.25)
	arm.position += jump
	arm.collider.reset()
	check(sleeve.simulate_steps(5), sleeve.get_last_error())
	check(pad.simulate_steps(5), pad.get_last_error())
	var sleeve_off := _off(sleeve, ring, sleeve_before, jump)
	var pad_off := _off(pad, bottom, pad_before, jump)
	check(
		sleeve_off < 0.004, "the sleeve's ring should jump with the arm (off by %f m)" % sleeve_off
	)
	check(pad_off < 0.001, "the pad should jump with the arm (off by %f m)" % pad_off)
	var all := PackedInt32Array()
	for v in pad_before.size():
		all.append(v)
	var whole := _off(pad, all, pad_before, jump)
	check(whole < 0.005, "the whole pad should come along (off by %f m)" % whole)


func test_detaching_hard_lets_go() -> void:
	var arm := _arm()
	var made := _hand_pad(arm, 0.0)
	var pad: NedoSoftBody3D = made[0]
	var bottom: PackedInt32Array = made[1]
	check(pad.simulate_steps(5), pad.get_last_error())
	pad.detach_from(arm.collider)
	check_eq(pad.get_surface_attachment_count(), 0, "attachments after detach")
	var before := pad.get_simulated_positions()
	var offset := Vector3(0.0, 0.0, 0.2)  # the arm moves sideways from under the pad
	_move(arm, pad, offset, 10)
	for i in 20:
		check(pad.simulate_steps(5), pad.get_last_error())
	var off := _off(pad, bottom, before, offset)
	check(off > 0.05, "a detached pad should be left behind (off by %f m)" % off)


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


## Crossings between the sleeve and the arm's skinned surface.
func _arm_crossings(arm: NedoSkinnedArm, cloth: NedoDeformable3D) -> int:
	return cloth.count_collider_crossings(
		arm.collider.get_skinned_vertices(), arm.collider.get_triangles()
	)


## A sleeve attached at the shoulder on an arm raised and bent (from its straight rest pose), then
## pushed 6 cm sideways into the arm, where contact holds it. With recover_crossings (on by default)
## it is re-placed once, about recover_time after it crossed, and is clear of the arm once the
## collider has blended back to the live pose; with it off, the sleeve is left in the arm.
func test_a_sleeve_pushed_into_the_arm_is_re_placed() -> void:
	for recover in [true, false]:
		var arm := _arm()
		var cloth := _sleeve()
		cloth.recover_crossings = recover
		cloth.recover_time = 0.5
		cloth.recover_blend_time = 0.5
		check(cloth.simulate_steps(1), cloth.get_last_error())
		var ring := _shoulder_ring(cloth)
		check_eq(cloth.attach_to(arm.collider, ring), ring.size(), "vertices attached")
		check_eq(cloth.get_recovery_collider(), arm.collider, "the recovery collider")
		var fired := []
		cloth.recovered.connect(func(): fired.append(1))
		for i in 30:
			arm.set_pose(0.4 * (i + 1) / 30.0, 0.6 * (i + 1) / 30.0, 0.0)
			check(cloth.simulate_steps(5), cloth.get_last_error())
		check_eq(_arm_crossings(arm, cloth), 0, "clear of the bent arm before the push")
		var pushed := cloth.get_simulated_positions()
		for v in pushed.size():
			pushed[v] += Vector3(0.0, 0.0, 0.06)
		check(cloth.set_simulated_positions(pushed), cloth.get_last_error())
		check(_arm_crossings(arm, cloth) > 0, "the push puts the sleeve through the arm")
		var fired_at := -1
		for i in 60:
			check(cloth.simulate_steps(5), cloth.get_last_error())
			if fired_at < 0 and not fired.is_empty():
				fired_at = i + 1
		var what := "recover %s: " % recover
		if recover:
			check_eq(fired.size(), 1, what + "recovered once")
			check(
				fired_at > 0 and fired_at <= 50,
				what + "within recover_time and a check (tick %d)" % fired_at
			)
			check_eq(cloth.get_recovery_count(), 1, what + "recovery count")
			check_eq(_arm_crossings(arm, cloth), 0, what + "clear of the arm after the blend")
			check_eq(
				arm.collider.get_rest_blend(), 1.0, what + "the collider back at the live pose"
			)
		else:
			check_eq(fired.size(), 0, what + "no recovery")
			check(_arm_crossings(arm, cloth) > 0, what + "left in the arm")
		check_eq(cloth.count_self_intersections(), 0, what + "self-intersections")
		arm.free()
		cloth.free()


## recover() re-places at once, to the start state at rest, and blends the collider in from its rest
## pose; without an attachment there is nothing to re-place on.
func test_recover_re_places_at_the_start_state() -> void:
	var arm := _arm()
	var cloth := _sleeve()
	cloth.recover_crossings = false
	check(cloth.simulate_steps(1), cloth.get_last_error())
	check(not cloth.recover(), "no recovery collider before attach_to")
	check(cloth.get_recovery_collider() == null, "none yet")
	var start := cloth.get_simulated_positions()
	check_eq(cloth.attach_to(arm.collider, _shoulder_ring(cloth)) > 0, true, "attached")
	for i in 20:
		arm.set_pose(0.3 * (i + 1) / 20.0, 0.0, 0.0)
		check(cloth.simulate_steps(5), cloth.get_last_error())
	var fired := []
	cloth.recovered.connect(func(): fired.append(1))
	cloth.grab(Vector3(0.2, ARM_HEIGHT + 0.5, 0.0), Vector3.DOWN)
	check(cloth.is_grab_pending(), "a grab requested")
	check(cloth.recover(), "recovered")
	check(not cloth.is_grab_pending() and not cloth.is_grabbed(), "the grab let go")
	check_eq(fired.size(), 1, "the signal")
	check_eq(cloth.get_recovery_count(), 1, "the count")
	var now := cloth.get_simulated_positions()
	var off := 0.0
	for v in now.size():
		off = maxf(off, now[v].distance_to(start[v]))
	check(off < 1e-3, "back at the start state (off by %f m)" % off)
	check_eq(arm.collider.get_rest_blend(), 0.0, "the collider at its rest pose")
	for i in int(cloth.recover_blend_time * 60.0) + 2:
		check(cloth.simulate_steps(5), cloth.get_last_error())
	check_eq(arm.collider.get_rest_blend(), 1.0, "blended back to the live pose")
	check_eq(_arm_crossings(arm, cloth), 0, "clear of the arm")
	cloth.detach_from(arm.collider)
	check(cloth.get_recovery_collider() == null, "detaching forgets the recovery collider")
