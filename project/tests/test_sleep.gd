extends NedoTestCase
## Sleeping: a body at rest stops simulating until something disturbs it. Headless on the CPU
## backend; tests/gpu/test_sleep_gpu.gd reruns them on the GPU (where the speed arrives a frame or two
## late).

const MAX_TICKS := 900  # 3 s at 300 Hz
const PARK_TICKS := 1800  # 6 s at 300 Hz

var _slept := 0
var _woke := 0


func _box(height: float) -> StaticBody3D:
	var body := StaticBody3D.new()
	var collision := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(1.0, height, 1.0)
	collision.shape = box
	body.add_child(collision)
	add_to_tree(body)
	return body


func _sheet(y: float, x := 0.0) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.3, 0.3)
	plane.subdivide_width = 6
	plane.subdivide_depth = 6
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.sleep_speed = 0.02
	cloth.position = Vector3(x, y, 0)
	cloth.went_to_sleep.connect(func() -> void: _slept += 1)
	cloth.woke_up.connect(func() -> void: _woke += 1)
	add_to_tree(cloth)
	return cloth


func _tick(cloth: NedoCloth3D) -> void:
	check(cloth.simulate_steps(1), cloth.get_last_error())
	RenderingServer.force_draw(false)


## Ticks until the body sleeps; the number of ticks it took (MAX_TICKS + 1: never).
func _until_asleep(cloth: NedoCloth3D) -> int:
	for i in MAX_TICKS:
		_tick(cloth)
		if cloth.is_sleeping():
			return i + 1
	return MAX_TICKS + 1


func test_a_resting_sheet_sleeps_until_its_collider_moves() -> void:
	var box := _box(0.1)
	var cloth := _sheet(0.056)  # 6 mm above the box
	var ticks := _until_asleep(cloth)
	check(ticks <= MAX_TICKS, "the sheet should fall asleep on the box")
	check(ticks >= 150, "not before half a second of rest (%d ticks)" % ticks)
	check_eq(_slept, 1, "went_to_sleep")
	check_eq(cloth.get_last_step_stats().get("sleeping", false), true, "sleeping in stats")
	var resting := cloth.get_simulated_positions()
	for i in 30:
		_tick(cloth)
	check(cloth.is_sleeping(), "still asleep while nothing moves")
	check_eq(cloth.get_simulated_positions(), resting, "asleep: not simulated")
	# The box drops 5 cm: the sheet wakes and falls after it.
	box.position.y -= 0.05
	_tick(cloth)
	check(not cloth.is_sleeping(), "a moved collider wakes it")
	check_eq(_woke, 1, "woke_up")
	for i in 60:
		_tick(cloth)
	check(cloth.get_simulated_positions()[0].y < resting[0].y - 0.01, "it falls after the box")
	check_eq(cloth.count_self_intersections(), 0, "self-intersections")


func test_wake_up_and_a_moving_node_wake_it() -> void:
	_box(0.1)
	var cloth := _sheet(0.056)
	check(_until_asleep(cloth) <= MAX_TICKS, "asleep")
	cloth.wake_up()
	check(not cloth.is_sleeping(), "wake_up()")
	check(_until_asleep(cloth) <= MAX_TICKS, "asleep again")
	cloth.position.x += 0.01  # its pins (none here) follow the node: a moved node is a disturbance
	_tick(cloth)
	check(not cloth.is_sleeping(), "a moved node wakes it")
	check_eq(_woke, 2, "woke_up twice")


func test_can_sleep_off_keeps_simulating() -> void:
	_box(0.1)
	var cloth := _sheet(0.056)
	cloth.can_sleep = false
	check_eq(_until_asleep(cloth), MAX_TICKS + 1, "never asleep")
	check_eq(_slept, 0, "went_to_sleep")


## Ticks `stirred` (its node moves a little every tick, which keeps it awake) until `quiet` sleeps;
## the number of ticks it took (PARK_TICKS + 1: never).
func _until_parked(quiet: NedoCloth3D, stirred: NedoCloth3D) -> int:
	for i in PARK_TICKS:
		stirred.position.z = 0.002 * sin(i * 0.1)
		_tick(stirred)
		if quiet.is_sleeping():
			return i + 1
	return PARK_TICKS + 1


func _farthest(a: PackedVector3Array, b: PackedVector3Array) -> float:
	if a.size() != b.size():
		return INF
	var farthest := 0.0
	for i in a.size():
		farthest = maxf(farthest, a[i].distance_to(b[i]))
	return farthest


func test_a_quiet_body_parks_while_another_keeps_the_group_awake() -> void:
	var floor_box := _box(0.1)
	floor_box.get_child(0).shape.size = Vector3(3.0, 0.1, 1.0)
	var quiet := _sheet(0.056, -1.0)
	var stirred := _sheet(0.056, 1.0)
	var ticks := _until_parked(quiet, stirred)
	check(ticks <= PARK_TICKS, "the quiet sheet should be parked")
	check(ticks >= 750, "not before 2.5 s of rest (%d ticks)" % ticks)
	check(not stirred.is_sleeping(), "the stirred sheet stays awake")
	check_eq(_slept, 1, "went_to_sleep (the parked sheet only)")
	_tick(stirred)  # the group rebuilds without it
	var stats := stirred.get_last_step_stats()
	check_eq(stats.get("group_bodies", 0), 1, "one sheet left in the solver")
	check_eq(stats.get("group_parked", 0), 1, "one parked")
	check_eq(quiet.get_last_step_stats().get("parked", false), true, "parked in its stats")
	var resting := quiet.get_simulated_positions()
	check_eq(
		resting.size(), quiet.get_simulated_vertex_count(), "a parked body keeps its positions"
	)
	for i in 30:
		_tick(stirred)
	check_eq(quiet.get_simulated_positions(), resting, "parked: not simulated")
	# wake_up() puts it back.
	quiet.wake_up()
	check(not quiet.is_sleeping(), "wake_up()")
	check_eq(_woke, 1, "woke_up")
	check_eq(quiet.get_simulated_positions(), resting, "back where it stopped")
	_tick(stirred)
	check_eq(stirred.get_last_step_stats().get("group_bodies", 0), 2, "back in the solver")
	check(_farthest(quiet.get_simulated_positions(), resting) < 1e-4, "and resting there")
	# Parked again, an awake body coming near puts it back before they can touch.
	check(_until_parked(quiet, stirred) <= PARK_TICKS, "parked again")
	_tick(stirred)
	var near := PackedVector3Array()
	var shift := Vector3(resting[0].x + 0.3 + 0.03 - stirred.get_simulated_positions()[0].x, 0, 0)
	for p in stirred.get_simulated_positions():
		near.append(p + shift)  # 3 cm beside the parked sheet
	check(stirred.set_simulated_positions(near), stirred.get_last_error())
	stirred.position.z = 0.0
	for i in 3:
		_tick(stirred)
	check(not quiet.is_sleeping(), "an awake body coming near puts it back")
	check_eq(stirred.get_last_step_stats().get("group_bodies", 0), 2, "both in the solver")
	check_eq(quiet.count_self_intersections(), 0, "self-intersections")


func test_parked_bodies_return_when_the_last_awake_one_leaves() -> void:
	var floor_box := _box(0.1)
	floor_box.get_child(0).shape.size = Vector3(3.0, 0.1, 1.0)
	var quiet := _sheet(0.056, -1.0)
	var stirred := _sheet(0.056, 1.0)
	check(_until_parked(quiet, stirred) <= PARK_TICKS, "parked")
	var resting := quiet.get_simulated_positions()
	stirred.free()
	_tick(quiet)
	check_eq(quiet.get_last_step_stats().get("group_bodies", 0), 1, "back in the solver")
	check_eq(quiet.get_last_step_stats().get("group_parked", -1), 0, "none parked")
	check(_farthest(quiet.get_simulated_positions(), resting) < 1e-4, "where it stopped")
	check(_until_asleep(quiet) <= MAX_TICKS, "then asleep as a group of one")
