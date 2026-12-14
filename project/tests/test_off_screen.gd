extends NedoTestCase
## when_off_screen headless: nothing is drawn, so every body counts as on screen and simulates (a
## dedicated server keeps simulating). The windowed behaviour is in tests/gpu/test_off_screen_gpu.gd.


func test_headless_bodies_count_as_on_screen() -> void:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.3, 0.3)
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.when_off_screen = NedoDeformable3D.OFF_SCREEN_FREEZE
	add_to_tree(cloth)
	check(cloth.is_on_screen(), "on screen headless")
	var start := cloth.get_simulated_positions()
	check(cloth.simulate_steps(10), cloth.get_last_error())
	check(cloth.get_simulated_positions()[0].y < start[0].y, "simulates")
	check(not cloth.get_last_step_stats().get("frozen", false), "not frozen")


## Steps every body: a body regroups (after a settings change) when it steps.
func _step(bodies: Array[NedoSoftBody3D]) -> void:
	for body in bodies:
		check(body.simulate_steps(1), body.get_last_error())


func test_bodies_with_different_off_screen_policies_do_not_share_a_solver() -> void:
	var boxes: Array[NedoSoftBody3D] = []
	for i in 2:
		var box := NedoSoftBody3D.new()
		box.shape = NedoSoftBody3D.SHAPE_BOX
		box.size = Vector3(0.1, 0.1, 0.1)
		box.resolution = 2
		box.position = Vector3(i * 0.5, 0, 0)
		boxes.append(add_to_tree(box))
	_step(boxes)
	check_eq(boxes[0].get_last_step_stats().get("group_bodies", 0), 2, "shared")
	boxes[1].when_off_screen = NedoDeformable3D.OFF_SCREEN_REDUCE
	_step(boxes)
	check_eq(boxes[0].get_last_step_stats().get("group_bodies", 0), 1, "different policies")
	boxes[0].when_off_screen = NedoDeformable3D.OFF_SCREEN_REDUCE
	boxes[1].off_screen_iterations = 1
	_step(boxes)
	check_eq(boxes[0].get_last_step_stats().get("group_bodies", 0), 1, "different iterations")
	boxes[1].off_screen_iterations = 3
	_step(boxes)
	check_eq(boxes[0].get_last_step_stats().get("group_bodies", 0), 2, "the same again")
	boxes[1].off_screen_iterations = 500
	check_eq(boxes[1].off_screen_iterations, 100, "clamped")
