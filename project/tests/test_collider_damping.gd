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


func test_mixed_collider_damping_shares_a_solver_and_is_set_live() -> void:
	# Per body, like internal_damping: a ball with collider_damping dropped onto an undamped one
	# resting on the floor shares its solver and lands on it. Changes on a running body keep its
	# state and its solver; negative values become 0.
	_add_floor()
	var lower := _make_ball(0.1, 4, 0.1)
	var upper := _make_ball(0.1, 4, 0.33)
	upper.collider_damping = 3.0
	check_eq(upper.collider_damping, 3.0, "collider_damping")
	add_to_tree(lower)
	add_to_tree(upper)
	check(lower.simulate_steps(1), lower.get_last_error())
	check_eq(lower.get_last_step_stats().get("group_bodies", 0), 2, "mixed values share a solver")
	for i in 3:  # 0.6 s
		check(upper.simulate_steps(60), upper.get_last_error())
	var gap := _centroid(upper).y - _centroid(lower).y
	check(
		gap > 0.18 and gap < 0.21,
		"the damped ball should rest on the undamped one: centres %f apart" % gap
	)

	var before := lower.get_simulated_positions()
	lower.collider_damping = 10.0
	upper.collider_damping = -1.0
	check_eq(upper.collider_damping, 0.0, "negative collider_damping clamps to 0")
	check(lower.simulate_steps(0), lower.get_last_error())
	check_eq(lower.get_simulated_positions(), before, "a change keeps the simulation")
	check(lower.simulate_steps(1), lower.get_last_error())
	check_eq(lower.get_last_step_stats().get("group_bodies", 0), 2, "still one solver")
