extends NedoTestCase
## Collider triangles in DAT (colliders_in_dat): a 4 mm plate pushed through the lower part of a
## hanging curtain. With its triangles in DAT the curtain folds over the plate's edge and is carried
## along, never crossing it; with contact planes alone the plate cuts through (the curtain's
## vertices lie too far from a thin plate for its contact planes to hold the edges between them).
## Crossings are counted against the plate's DAT copy: only while the copy is not held back
## (held_colliders 0), when it is where the plate is. Headless on the CPU backend;
## tests/gpu/test_collider_dat_gpu.gd reruns them on the GPU.

const PLATE_HALF := Vector3(0.15, 0.002, 0.06)
const PLATE_Y := 0.2
const STEP_Z := 0.004  # per 1/300 s step: 1.2 m/s


func _curtain(in_dat: bool) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.orientation = PlaneMesh.FACE_Z
	plane.size = Vector2(0.4, 0.4)
	plane.subdivide_width = 15
	plane.subdivide_depth = 15
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 8
	cloth.colliders_in_dat = in_dat
	cloth.position = Vector3(0, 0.3, 0)
	cloth.pin_vertices_in_box(AABB(Vector3(-0.3, 0.19, -0.01), Vector3(0.6, 0.02, 0.02)))
	return cloth


func _plate() -> AnimatableBody3D:
	var body := AnimatableBody3D.new()
	body.sync_to_physics = false
	var collision := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = PLATE_HALF * 2.0
	collision.shape = box
	body.add_child(collision)
	body.position = Vector3(0, PLATE_Y, -0.1)
	return body


## Pairs of neighbouring vertices (at rest, at most a cell diagonal apart) whose segment passes
## through the plate's footprint at its mid-plane.
func _cuts(rest: PackedVector3Array, x: PackedVector3Array, plate: Vector3) -> int:
	var reach := 0.4 / 15.0 * 1.5
	var count := 0
	for i in rest.size():
		for j in range(i + 1, rest.size()):
			if rest[i].distance_to(rest[j]) > reach:
				continue
			var a := x[i]
			var b := x[j]
			if (a.y - plate.y) * (b.y - plate.y) >= 0.0:
				continue
			var t := (plate.y - a.y) / (b.y - a.y)
			var p := a.lerp(b, t)
			if absf(p.x - plate.x) < PLATE_HALF.x and absf(p.z - plate.z) < PLATE_HALF.z:
				count += 1
	return count


func test_thin_plate_folds_the_curtain_instead_of_cutting_it() -> void:
	for in_dat in [true, false]:
		var curtain := _curtain(in_dat)
		var plate := _plate()
		add_to_tree(plate)
		add_to_tree(curtain)
		var rest := curtain.get_simulated_positions()
		check(curtain.simulate_steps(20), curtain.get_last_error())
		var cuts := 0
		var counted := 0
		for s in 60:  # 24 cm: through the curtain's plane and 14 cm on
			plate.position.z += STEP_Z
			check(curtain.simulate_steps(1), curtain.get_last_error())
			if curtain.get_last_step_stats().get("held_colliders", 0) == 0:
				counted += 1
				cuts = maxi(cuts, _cuts(rest, curtain.get_simulated_positions(), plate.position))
		var stats := curtain.get_last_step_stats()
		check(counted > 40, "the plate's copy was held back on %d of 60 steps" % (60 - counted))
		if in_dat:
			check_eq(cuts, 0, "cloth segments through the plate with its triangles in DAT")
			check_eq(stats.get("dat_colliders", 0), 1, "DAT colliders")
			var pushed := 0.0
			for p in curtain.get_simulated_positions():
				pushed = maxf(pushed, p.z)
			check(pushed > 0.1, "the plate should have pushed the curtain on (max z %f)" % pushed)
		else:
			check(cuts > 0, "with contact planes alone the thin plate was expected to cut through")
			check_eq(stats.get("dat_colliders", -1), 0, "DAT colliders with colliders_in_dat off")
		check_eq(curtain.count_self_intersections(), 0, "self-intersections (in_dat %s)" % in_dat)
		curtain.free()
		plate.free()


func test_a_collider_across_the_cloth_waits_until_clear() -> void:
	# Pushed through the curtain with colliders_in_dat off, the plate pierces it. Turned on again,
	# the plate cannot join DAT across the cloth (it would stay stuck): it waits, passing through
	# the cloth without contact, and joins once it is clear.
	var curtain := _curtain(false)
	var plate := _plate()
	add_to_tree(plate)
	add_to_tree(curtain)
	var rest := curtain.get_simulated_positions()
	check(curtain.simulate_steps(20), curtain.get_last_error())
	for s in 35:  # into the curtain: its middle now crosses the plate
		plate.position.z += STEP_Z
		check(curtain.simulate_steps(1), curtain.get_last_error())
	check(
		_cuts(rest, curtain.get_simulated_positions(), plate.position) > 0,
		"the plate should cross the cloth"
	)
	curtain.colliders_in_dat = true
	check(curtain.simulate_steps(1), curtain.get_last_error())
	check_eq(
		curtain.get_last_step_stats().get("waiting_colliders", 0),
		1,
		"waiting colliders across the cloth"
	)
	var joined := false
	for s in 90:  # back out, 36 cm
		plate.position.z -= STEP_Z
		check(curtain.simulate_steps(1), curtain.get_last_error())
		var stats := curtain.get_last_step_stats()
		if stats.get("waiting_colliders", 1) == 0:
			joined = true
		if joined and stats.get("held_colliders", 0) == 0:
			check_eq(
				_cuts(rest, curtain.get_simulated_positions(), plate.position),
				0,
				"cuts after joining"
			)
	check(joined, "the plate never joined DAT")
	check_eq(curtain.count_self_intersections(), 0, "self-intersections")
