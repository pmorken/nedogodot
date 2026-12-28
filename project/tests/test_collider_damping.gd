extends "res://tests/soft_body_case.gd"
## collider_damping on soft bodies (Phase 11 chunk 6; headless: the CPU backend, the GPU backend
## runs in tests/gpu).


func test_collider_damping_stops_a_stiff_ball_bouncing_off_the_contact() -> void:
	# A heavily damped Rubber ball (1 MPa, internal_damping 10) lands almost rigid and bounces off
	# the floor's penalty spring: about 27-29 mm without collider_damping, under 1 mm at 10
	# (either backend), and it does not sink into the floor.
	_add_floor()
	var plain := _make_ball(0.1, 4, 0.3)
	plain.material_preset = NedoSoftBody3D.PRESET_RUBBER
	plain.internal_damping = 10.0
	check_eq(plain.collider_damping, 0.0, "default collider_damping")
	add_to_tree(plain)
	var bounced := _drop(plain, 300)
	check(bounced.x > 0.015, "undamped contact: rebounded only %.1f mm" % (bounced.x * 1000.0))
	plain.free()

	var damped := _make_ball(0.1, 4, 0.3)
	damped.material_preset = NedoSoftBody3D.PRESET_RUBBER
	damped.internal_damping = 10.0
	damped.collider_damping = 10.0
	add_to_tree(damped)
	var landed := _drop(damped, 300)
	check(landed.x < 0.003, "damped contact: rebounded %.1f mm" % (landed.x * 1000.0))
	check(_lowest_y(damped) > -0.002, "sank into the floor: %f" % _lowest_y(damped))


func test_collider_damping_is_part_of_the_solver_match() -> void:
	# Like collider_stiffness, a solver setting: bodies with different values get solvers of their
	# own, keeping their state; the same value shares again. Negative values become 0.
	var a := _make_ball(0.1, 4, 0.5)
	var b := _make_ball(0.1, 4, 0.5)
	b.position.x = 0.5
	add_to_tree(a)
	add_to_tree(b)
	check(a.simulate_steps(5), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "shared")
	var fallen := b.get_simulated_positions()
	b.collider_damping = 3.0
	check_eq(b.collider_damping, 3.0, "collider_damping")
	check(a.simulate_steps(0) and b.simulate_steps(0), "regroup")
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 1, "a alone")
	check_eq(b.get_last_step_stats().get("group_bodies", 0), 1, "b alone")
	check(b.get_simulated_positions()[0].is_equal_approx(fallen[0]), "b kept its position")
	a.collider_damping = 3.0
	check(a.simulate_steps(0), a.get_last_error())
	check_eq(a.get_last_step_stats().get("group_bodies", 0), 2, "shared again")
	a.collider_damping = -1.0
	check_eq(a.collider_damping, 0.0, "negative collider_damping clamps to 0")
