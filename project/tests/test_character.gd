extends NedoTestCase
## The Phase 5 character (NedoCharacter: the CC0 mannequin on a NedoSkinnedCollider3D, in a dress
## and an open vest fitted to its T-pose, both attached to the body), stepped tick by tick without
## frames. Headless on the CPU backend (a short run: about 0.9 s per tick there);
## tests/gpu/test_character_gpu.gd reruns them on the GPU, through two loops of the dance, and drags
## the dress with the grab.

const TICK := 1.0 / 60.0


func _character(with_vest := true) -> NedoCharacter:
	var character := NedoCharacter.new(with_vest)
	character.manual = true
	add_to_tree(character)
	return character


func _gpu() -> bool:
	return DisplayServer.get_name() != "headless"


func test_the_garments_start_clear_of_the_body_and_share_one_solver() -> void:
	var character := _character()
	check_eq(character.body_crossings(), 0, "crossings with the body as modelled")
	check_eq(character.garment_crossings(), 0, "crossings between the garments as modelled")
	check_eq(character.self_intersections(), 0, "self-intersections as modelled")
	check(character.dress.get_surface_attachment_count() > 0, "the dress's top band is attached")
	check(character.vest.get_surface_attachment_count() > 0, "the vest's collar is attached")
	check(character.tick(), character.dress.get_last_error())
	var stats := character.dress.get_last_step_stats()
	check_eq(stats.get("group_bodies", 0), 2, "the dress and the vest share a solver")
	check_eq(stats.get("waiting_colliders", -1), 0, "no part of the body waits (none crosses)")


## The body's collider is closed: every edge of its triangles is shared by two (welded by
## position: the proxy's 37 parts, the body's segments and a hull per hand bone, are each closed).
## Leaving the hands out (as upstream) opened it at the wrists (22 open edges); cloth passing a hand
## met the forearm's inside and the solver blew up every few seconds of dance (Phase 7 chunk 2). The
## proxy has fewer than half the mesh's triangles (5,240 of 13,744).
func test_the_body_s_collider_is_closed() -> void:
	var character := _character(false)
	check(character.collider.excluded_bones.is_empty(), "no bone is left out of contact")
	check(
		character.collider.mesh_instance == character.collider.get_path_to(character.proxy),
		"the collider follows the proxy"
	)
	check_eq(character.collider.get_part_count(), 37, "the proxy's parts")
	var vertices := character.collider.get_skinned_vertices()
	var triangles := character.collider.get_triangles()
	# 6,448: the body's 9,782 less the hands, 1,256 in the hulls, and the chest subdivided for the
	# bust (shape_character.py; the full mesh has 13,744).
	check(
		triangles.size() > 0 and triangles.size() < 3 * 7000,
		"the proxy's triangles: %d" % (triangles.size() / 3)
	)
	var welded := {}
	var ids := PackedInt32Array()
	for v in vertices:
		var key := Vector3i((v * 10000.0).round())  # 0.1 mm
		if not welded.has(key):
			welded[key] = welded.size()
		ids.append(welded[key])
	var uses := {}
	for t in triangles.size() / 3:
		for c in 3:
			var a := ids[triangles[3 * t + c]]
			var b := ids[triangles[3 * t + (c + 1) % 3]]
			var edge := Vector2i(mini(a, b), maxi(a, b))
			uses[edge] = uses.get(edge, 0) + 1
	var open := 0
	for edge in uses:
		if uses[edge] == 1:
			open += 1
	check_eq(open, 0, "open edges")


## Through the T-pose, the blend into the dance and (on the GPU) two loops of it: the garments stay
## on and clear (see _check_wears).
func test_the_dress_and_vest_stay_on_through_the_dance() -> void:
	if _gpu():
		_check_wears("Dance", 1.0, 3.5)
	else:
		_check_wears("Dance", 1.0, 0.5, 0.1, 0.3)


## The dance at double speed, two loops (GPU only). Fitted to the hips with its hem near the knees,
## the dress crossed the body under the arms at this speed.
func test_the_dress_and_vest_stay_on_through_the_dance_at_double_speed() -> void:
	if _gpu():
		_check_wears("Dance", 2.0, 2.5)


## Two loops of the idle (GPU only), its arms turned out (NedoCharacter.ARM_SPREAD): the right hand
## swings against the thigh, and without the spread the skirt between them crossed one or the other.
func test_the_dress_and_vest_stay_on_through_the_idle() -> void:
	if _gpu():
		_check_wears("Idle", 1.0, 6.5)


## Two loops of the walk (GPU only).
func test_the_dress_and_vest_stay_on_through_the_walk() -> void:
	if _gpu():
		_check_wears("Walk", 1.0, 4.2)


## The jog (GPU only), at NedoCharacter's setting for it (10 substeps, 5 iterations): its thighs rise
## faster than the cloth moves, so for a tick or two of some strides their DAT copies are held
## behind the hem and the drawn legs cross it; every such crossing is gone by the next sample, 0.25 s
## later, nothing needs re-placing, the cloth stays under 10 m/s (it was thrown at 40 before the
## body's contact planes stopped pushing cloth in; PLAN, Phase 9 chunk 2) and the garments stay on.
func test_the_dress_and_vest_stay_on_through_the_jog() -> void:
	if not _gpu():
		return
	var character := NedoCharacter.new()
	character.manual = true
	character.animation = "Jog_Fwd"
	add_to_tree(character)
	var ticks := int(5.5 / TICK)
	var worst_speed := 0.0
	var crossed_twice := 0
	var crossed_samples := 0
	var before := 0
	for i in ticks:
		check(character.tick(TICK), character.dress.get_last_error())
		if i < int(1.5 / TICK):
			continue  # the T-pose and the blend
		worst_speed = maxf(worst_speed, character.dress.get_last_step_stats().get("max_speed", 0.0))
		if i % 15 == 0:
			var now := character.body_crossings() + character.garment_crossings()
			crossed_samples += 1 if now > 0 else 0
			crossed_twice += 1 if now > 0 and before > 0 else 0
			before = now
	check_eq(character.dress.substeps, 10, "the jog's substeps")
	check_eq(character.vest.iterations, 5, "the jog's iterations")
	check_eq(crossed_twice, 0, "crossings lasting from one sample to the next (0.25 s)")
	check(crossed_samples <= 6, "samples crossed: %d of 16" % crossed_samples)
	check(worst_speed < 10.0, "the worst cloth speed: %.1f m/s" % worst_speed)
	check_eq(character.dress.get_recovery_count(), 0, "recoveries (none needed)")
	var dress := _height_range(character.dress)
	var vest := _height_range(character.vest)
	check(dress.x > 0.3 and dress.y > 1.15, "the dress stays on: %s" % dress)
	check(vest.x > 0.9 and vest.y > 1.3, "the vest stays on: %s" % vest)
	character.restart()
	check_eq(character.dress.substeps, 0, "restart: back to the default substeps")
	check_eq(character.dress.iterations, 8, "restart: back to the default iterations")


## The arms turn out in the idle only, eased in over the blend, and not in the T-pose.
func test_the_idle_turns_the_arms_out() -> void:
	for animation in ["Idle", "Dance"]:
		var character := NedoCharacter.new(false, NedoDeformable3D.BACKEND_CPU)
		character.manual = true
		character.animation = animation
		character.dress.simulating = false
		add_to_tree(character)
		var expected: float = NedoCharacter.ARM_SPREAD.get(animation, 0.0)
		var during := []
		for i in int((character.dress_time + character.blend_time + 0.2) / TICK):
			character._advance(TICK)
			during.append(character.arm_spread())
		check_eq(during[0], 0.0, "%s: none in the T-pose" % animation)
		var halfway: float = during[int((character.dress_time + character.blend_time / 2) / TICK)]
		check(
			halfway > 0.0 and halfway < expected if expected > 0.0 else halfway == 0.0,
			"%s: eased in (%.2f halfway through the blend)" % [animation, halfway]
		)
		check_eq(during[-1], expected, "%s: the spread after the blend" % animation)


## Through the T-pose, the blend into `animation` at `speed` and `seconds` in all: no cloth crosses
## the body (the collider's proxy, sampled; the drawn mesh at the end), the garments do not cross
## each other or themselves, no part of the body waits outside DAT, and both garments stay where
## they were put (the dress's top below the neck and above the waist, the vest's collar at the neck,
## neither hem fallen).
func _check_wears(
	animation: String, speed: float, seconds: float, dress_time := -1.0, blend_time := -1.0
) -> void:
	var character := NedoCharacter.new()
	character.manual = true
	character.animation = animation
	character.player.speed_scale = speed
	if dress_time >= 0.0:
		character.dress_time = dress_time
		character.blend_time = blend_time
	add_to_tree(character)
	var ticks := int(seconds / TICK)
	var worst := [0, 0, 0]
	var waiting := 0
	for i in ticks:
		check(character.tick(TICK), character.dress.get_last_error())
		waiting = maxi(waiting, character.dress.get_last_step_stats().get("waiting_colliders", 0))
		if i % (10 if _gpu() else 6) == 0 or i == ticks - 1:
			worst[0] = maxi(worst[0], character.body_crossings())
			worst[1] = maxi(worst[1], character.garment_crossings())
			worst[2] = maxi(worst[2], character.self_intersections())
	var what := "%s x%.0f: " % [animation, speed]
	check_eq(worst[0], 0, what + "worst crossings with the body")
	check_eq(character.mesh_crossings(), 0, what + "crossings with the drawn mesh at the end")
	check_eq(worst[1], 0, what + "worst crossings between the garments")
	check_eq(worst[2], 0, what + "worst self-intersections")
	check_eq(waiting, 0, what + "most body parts waiting outside DAT")
	check_eq(character.dress.get_recovery_count(), 0, what + "recoveries (none needed)")
	var neck := character.skeleton.find_bone("DEF-neck")
	var neck_y := (
		(character.skeleton.global_transform * character.skeleton.get_bone_global_pose(neck))
		. origin
		. y
	)
	var dress := _height_range(character.dress)
	var vest := _height_range(character.vest)
	check(dress.y < neck_y - 0.1 and dress.y > 1.15, "the dress's top stays up: %.3f" % dress.y)
	check(dress.x > 0.3, "the dress's hem stays above the floor: %.3f" % dress.x)
	check(
		absf(vest.y - neck_y) < 0.2,
		"the vest's collar stays at the neck: %.3f (neck %.3f)" % [vest.y, neck_y]
	)
	check(vest.x > 0.9, "the vest's hem stays up: %.3f" % vest.x)


## The dress grabbed at the front of the hips while the character dances, dragged and let go: far
## sideways and slowly (1.5 m at 2 m/s), far and at once (1 m up and out in 3 ticks), part way up
## (60 cm in 20 ticks) and back through the body (50 cm in 40 ticks). Unlimited, such drags tore the
## dress off its band and through the body, or slowed the solver to a crawl (Phase 6's known issue;
## on the collider before its proxy); with the character's grab_reach the garments stay on and
## clear of the body, and the solver settles back to the dance's speeds. GPU only (about 260 ticks a
## case).
func test_dragging_the_dress_and_letting_go_leaves_it_on() -> void:
	if not _gpu():
		return
	var cases := [
		[Vector3(1.0, 0.0, 0.0), 1.5, 45],
		[Vector3(0.7, 0.2, 0.7).normalized(), 1.0, 3],
		[Vector3(0.0, 0.7, 0.7).normalized(), 0.6, 20],
		[Vector3(0.0, 0.0, -1.0), 0.5, 40],
	]
	for c in cases:
		var character := _character()
		var dress := character.dress
		for i in 100:  # the T-pose, the blend, into the dance
			check(character.tick(TICK), dress.get_last_error())
			RenderingServer.force_draw(false)  # drains the GPU's timers
		dress.grab(Vector3(0.0, 0.8, 2.0), Vector3(0, 0, -1))
		for i in 20:
			if not dress.is_grab_pending():
				break
			check(character.tick(TICK), dress.get_last_error())
			RenderingServer.force_draw(false)  # drains the GPU's timers
		check(dress.is_grabbed(), "the ray did not grab the dress")
		check(is_equal_approx(dress.grab_reach, NedoCharacter.GRAB_REACH), "the garments' reach")
		var start := dress.get_grab_point()
		var ticks: int = c[2]
		for i in ticks + 30:
			dress.drag_to(start + c[0] * c[1] * minf(1.0, float(i + 1) / ticks))
			check(character.tick(TICK), dress.get_last_error())
			RenderingServer.force_draw(false)  # drains the GPU's timers
		dress.release()
		var speed := 0.0
		for i in 90:
			check(character.tick(TICK), dress.get_last_error())
			RenderingServer.force_draw(false)  # drains the GPU's timers
			if i >= 60:
				speed = maxf(speed, dress.get_last_step_stats().get("max_speed", 0.0))
		var label := "dragged %s m in %d ticks" % [c[1], ticks]
		check_eq(character.body_crossings(), 0, "crossings with the body, " + label)
		check_eq(character.garment_crossings(), 0, "crossings between the garments, " + label)
		check(speed < 8.0, "the dress back to the dance's speeds: %.1f m/s, %s" % [speed, label])
		var top := _height_range(dress).y
		check(top > 1.15 and top < 1.45, "the dress's top on its band: %.3f, %s" % [top, label])
		var collar := _height_range(character.vest).y
		check(collar > 1.4, "the vest's collar up: %.3f, %s" % [collar, label])
		character.free()


## Lowest and highest simulated height of `cloth` (x, y).
func _height_range(cloth: NedoCloth3D) -> Vector2:
	var out := Vector2(INF, -INF)
	for p in cloth.get_simulated_positions():
		out = Vector2(minf(out.x, p.y), maxf(out.y, p.y))
	return out


func test_restart_returns_to_the_t_pose_and_the_garments_as_modelled() -> void:
	var character := _character(false)
	character.dress_time = 0.0
	character.blend_time = 0.1
	var modelled := character.dress.get_simulated_positions()
	for i in 10:
		check(character.tick(TICK), character.dress.get_last_error())
	check(character.player.is_playing(), "the animation started")
	character.restart()
	check(not character.player.is_playing(), "the animation stopped")
	check_eq(character.dress.get_simulated_positions(), modelled, "the dress as modelled")
	check_eq(character.body_crossings(), 0, "crossings after the restart")
	check(character.tick(TICK), character.dress.get_last_error())
	check_eq(character.dress.get_last_step_stats().get("waiting_colliders", -1), 0, "nothing waits")
