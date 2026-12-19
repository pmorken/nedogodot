extends NedoTestCase
## The Phase 5 character (NedoCharacter: the CC0 mannequin on a NedoSkinnedCollider3D, in a dress
## and an open vest fitted to its T-pose, both attached to the body), stepped tick by tick without
## frames. Headless on the CPU backend (a short run: about 0.9 s per tick there);
## tests/gpu/test_character_gpu.gd reruns them on the GPU, through two loops of the dance.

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


## Through the T-pose, the blend into the dance and (on the GPU) two loops of it: no cloth crosses
## the body (hands excluded), the garments do not cross each other or themselves, no part of the
## body waits outside DAT, and both garments stay where they were put (the dress's top below the
## neck and above the waist, the vest's collar at the neck, neither hem fallen).
func test_the_dress_and_vest_stay_on_through_the_dance() -> void:
	var character := _character()
	var seconds := 3.5 if _gpu() else 0.5
	if not _gpu():
		character.dress_time = 0.1
		character.blend_time = 0.3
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
	check_eq(worst[0], 0, "worst crossings with the body")
	check_eq(worst[1], 0, "worst crossings between the garments")
	check_eq(worst[2], 0, "worst self-intersections")
	check_eq(waiting, 0, "most body parts waiting outside DAT")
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
