extends NedoTestCase
## Helpers shared by the soft body tests (test_soft_body.gd, test_collider_damping.gd and their
## GPU twins).


func _make_ball(radius: float, resolution: int, height: float) -> NedoSoftBody3D:
	var body := NedoSoftBody3D.new()
	body.shape = NedoSoftBody3D.SHAPE_BALL
	body.radius = radius
	body.resolution = resolution
	body.position = Vector3(0, height, 0)
	return body


func _add_floor() -> void:
	var floor_body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	floor_body.add_child(shape)
	add_to_tree(floor_body)


func _lowest_y(body: NedoSoftBody3D) -> float:
	var lowest := INF
	for p in body.get_simulated_positions():
		lowest = minf(lowest, p.y)
	return lowest


func _centroid(body: NedoSoftBody3D) -> Vector3:
	var sum := Vector3.ZERO
	var positions := body.get_simulated_positions()
	for p in positions:
		sum += p
	return sum / maxi(positions.size(), 1)


## Drops `ball` (on the floor already added) for up to `ticks` ticks, one step each; returns its
## centroid's highest rise above its resting height after its deepest point, in metres, and the
## ticks until it slept (ticks + 1: awake throughout).
func _drop(ball: NedoSoftBody3D, ticks: int) -> Vector2:
	var low := INF
	var apex := -INF
	var slept := ticks + 1
	for i in ticks:
		check(ball.simulate_steps(1), ball.get_last_error())
		RenderingServer.force_draw(false)  # the GPU's speed for sleeping arrives with the frames
		var y := _centroid(ball).y
		if y < low:
			low = y
			apex = -INF
		apex = maxf(apex, y)
		if ball.is_sleeping():
			slept = i + 1
			break
	return Vector2(apex - _centroid(ball).y, slept)
