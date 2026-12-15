extends NedoTestCase
## when_off_screen (windowed: a notifier only reports what is drawn; headless every body counts as on
## screen, see tests/test_off_screen.gd). A camera turns away from falling bodies and back; the
## bodies tick in real physics frames. Each test runs on both backends.

const BACKENDS := [NedoDeformable3D.BACKEND_CPU, NedoDeformable3D.BACKEND_GPU]
const MAX_FRAMES := 60

var _camera: Camera3D


func _look(at_body: bool) -> void:
	if _camera == null:
		_camera = add_to_tree(Camera3D.new())
		_camera.position = Vector3(0, 0, 3)
		_camera.make_current()
	_camera.rotation.y = 0.0 if at_body else PI  # the default camera looks along -Z


func _sheet(backend: int, x: float, y := 0.0, gravity := 0.2) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.3, 0.3)
	plane.subdivide_width = 4
	plane.subdivide_depth = 4
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = plane
	cloth.backend = backend
	cloth.iterations = 6
	cloth.gravity_scale = gravity  # 0.2: falls slowly, stays in view
	cloth.position = Vector3(x, y, 0)
	add_to_tree(cloth)
	return cloth


func _frames(count: int) -> void:
	for i in count:
		await tree.process_frame


## Waits until `condition` holds (true) or MAX_FRAMES pass (false).
func _until(condition: Callable) -> bool:
	for i in MAX_FRAMES:
		if condition.call():
			return true
		await tree.process_frame
	return condition.call()


func _mean(points: PackedVector3Array) -> Vector3:
	var sum := Vector3()
	for p in points:
		sum += p
	return sum / maxi(points.size(), 1)


func _cleanup_between() -> void:
	cleanup()
	_camera = null


func test_freeze_stops_off_screen_and_carries_the_body_with_its_node() -> void:
	for backend in BACKENDS:
		var label := "backend %d: " % backend
		_look(true)
		var cloth := _sheet(backend, 0.0)
		cloth.when_off_screen = NedoDeformable3D.OFF_SCREEN_FREEZE
		check(await _until(func() -> bool: return cloth.is_on_screen()), label + "on screen")
		var start := _mean(cloth.get_simulated_positions())
		await _frames(10)
		check(_mean(cloth.get_simulated_positions()).y < start.y, label + "falls on screen")
		_look(false)
		var frozen := func() -> bool: return cloth.get_last_step_stats().get("frozen", false)
		check(await _until(frozen), label + "freezes off screen")
		check(not cloth.is_on_screen(), label + "off screen")
		var held := cloth.get_simulated_positions()
		await _frames(10)
		check_eq(cloth.get_simulated_positions(), held, label + "frozen: not simulated")
		# The node moves 0.5 m while nobody looks: the sheet comes along when it is seen again.
		cloth.position.x += 0.5
		await _frames(5)
		check(frozen.call(), label + "still frozen")
		_look(true)
		check(await _until(func() -> bool: return not frozen.call()), label + "resumes on screen")
		var moved := _mean(cloth.get_simulated_positions()) - _mean(held)
		check(absf(moved.x - 0.5) < 0.02, label + "carried with its node: moved %s" % moved)
		check(absf(moved.y) < 0.05, label + "then falls on: moved %s" % moved)
		_cleanup_between()


func test_reduce_runs_fewer_iterations_off_screen() -> void:
	for backend in BACKENDS:
		var label := "backend %d: " % backend
		_look(true)
		var cloth := _sheet(backend, 0.0)
		cloth.when_off_screen = NedoDeformable3D.OFF_SCREEN_REDUCE
		cloth.off_screen_iterations = 2
		var iterations := func() -> int: return cloth.get_last_step_stats().get("iterations", 0)
		check(await _until(func() -> bool: return iterations.call() == 6), label + "6 on screen")
		_look(false)
		check(await _until(func() -> bool: return iterations.call() == 2), label + "2 off screen")
		check(not cloth.get_last_step_stats().get("frozen", false), label + "not frozen")
		var before := _mean(cloth.get_simulated_positions())
		await _frames(5)
		check(_mean(cloth.get_simulated_positions()).y < before.y, label + "still falls")
		_look(true)
		check(await _until(func() -> bool: return iterations.call() == 6), label + "6 again")
		_cleanup_between()


func test_keep_simulates_off_screen() -> void:
	for backend in BACKENDS:
		var label := "backend %d: " % backend
		_look(false)
		var cloth := _sheet(backend, 0.0)
		await _frames(10)
		check(cloth.is_on_screen(), label + "Keep watches nothing: always on screen")
		check_eq(cloth.get_child_count(true), cloth.get_child_count(), label + "no notifier")
		check_eq(cloth.get_last_step_stats().get("iterations", 0), 6, label + "iterations")
		check(not cloth.get_last_step_stats().get("frozen", false), label + "not frozen")
		_cleanup_between()


func test_a_shared_group_runs_while_any_member_is_on_screen() -> void:
	for backend in BACKENDS:
		var label := "backend %d: " % backend
		_look(true)
		var bodies: Array[NedoSoftBody3D] = []
		for x in [0.0, 30.0]:  # the second far outside the view
			var box := NedoSoftBody3D.new()
			box.shape = NedoSoftBody3D.SHAPE_BOX
			box.size = Vector3(0.2, 0.2, 0.2)
			box.resolution = 2
			box.backend = backend
			box.gravity_scale = 0.2
			box.when_off_screen = NedoDeformable3D.OFF_SCREEN_FREEZE
			box.position = Vector3(x, 0, 0)
			bodies.append(add_to_tree(box))
		var seen := func() -> bool: return bodies[0].is_on_screen() and not bodies[1].is_on_screen()
		check(await _until(seen), label + "one seen, one not")
		await _frames(10)
		check_eq(bodies[1].get_last_step_stats().get("group_bodies", 0), 2, label + "shared")
		check(not bodies[1].get_last_step_stats().get("frozen", false), label + "the group runs")
		_look(false)
		var frozen := func() -> bool: return bodies[1].get_last_step_stats().get("frozen", false)
		check(await _until(frozen), label + "frozen once neither is seen")
		_cleanup_between()


func test_a_sleeping_body_stays_asleep_off_screen() -> void:
	for backend in BACKENDS:
		var label := "backend %d: " % backend
		_look(true)
		var box := StaticBody3D.new()
		var collision := CollisionShape3D.new()
		var shape := BoxShape3D.new()
		shape.size = Vector3(1.0, 0.1, 1.0)
		collision.shape = shape
		box.add_child(collision)
		add_to_tree(box)
		var cloth := _sheet(backend, 0.0, 0.056, 1.0)  # 6 mm above the box
		cloth.when_off_screen = NedoDeformable3D.OFF_SCREEN_FREEZE
		var woke := [0]
		cloth.woke_up.connect(func() -> void: woke[0] += 1)
		for i in 5 * Engine.physics_ticks_per_second:  # up to 5 s of physics
			if cloth.is_sleeping():
				break
			await tree.physics_frame
		check(cloth.is_sleeping(), label + "falls asleep on the box")
		_look(false)
		check(await _until(func() -> bool: return not cloth.is_on_screen()), label + "off screen")
		await _frames(10)
		check(cloth.is_sleeping(), label + "still asleep off screen")
		check(not cloth.get_last_step_stats().get("frozen", false), label + "not frozen")
		_look(true)
		check(await _until(func() -> bool: return cloth.is_on_screen()), label + "on screen")
		await _frames(5)
		check(cloth.is_sleeping(), label + "asleep when seen again")
		check_eq(woke[0], 0, label + "woke_up")
		_cleanup_between()


func test_a_shadow_in_view_keeps_a_body_running() -> void:
	for backend in BACKENDS:
		var label := "backend %d: " % backend
		_look(true)
		var floor_body := StaticBody3D.new()
		var collision := CollisionShape3D.new()
		var shape := BoxShape3D.new()
		shape.size = Vector3(40.0, 0.1, 40.0)
		collision.shape = shape
		floor_body.add_child(collision)
		floor_body.position.y = -2.0
		add_to_tree(floor_body)
		# A low sun from the left: the shadow of a body 8 m left of the view falls into it.
		var sun := DirectionalLight3D.new()
		sun.shadow_enabled = true
		sun.basis = Basis.looking_at(Vector3(3, -1, 0).normalized())
		add_to_tree(sun)
		var cloth := _sheet(backend, -8.0, 0.0, 0.0)  # floats: no gravity
		cloth.can_sleep = false  # asleep, it would not freeze (nor need to)
		cloth.when_off_screen = NedoDeformable3D.OFF_SCREEN_FREEZE
		await _frames(30)
		check(cloth.is_on_screen(), label + "its shadow is in view")
		check(not cloth.get_last_step_stats().get("frozen", false), label + "not frozen")
		sun.shadow_enabled = false
		var frozen := func() -> bool: return cloth.get_last_step_stats().get("frozen", false)
		check(await _until(frozen), label + "no shadow: frozen")
		cloth.off_screen_shadows = false
		sun.shadow_enabled = true
		await _frames(30)
		check(frozen.call(), label + "off_screen_shadows off: still frozen")
		# Shadows turned on while frozen: the frozen body's box follows the light too.
		cloth.off_screen_shadows = true
		check(
			await _until(func() -> bool: return not frozen.call()), label + "shadow back: resumes"
		)
		# Just beneath the floor, looking straight up at the shadow (the body is out of view): the
		# shadow is on the floor's top, which this camera cannot see.
		var shadow_at := Vector3(-2, -2, 0)
		_camera.look_at_from_position(shadow_at + Vector3(0, -1, 0), shadow_at, Vector3(0, 0, -1))
		check(await _until(frozen), label + "seen from beneath the floor: frozen")
		# And from just above it, looking down: in view again.
		_camera.look_at_from_position(shadow_at + Vector3(0, 1, 0), shadow_at, Vector3(0, 0, -1))
		check(
			await _until(func() -> bool: return not frozen.call()),
			label + "seen from above: resumes"
		)
		_cleanup_between()
