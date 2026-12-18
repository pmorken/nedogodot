extends NedoTestCase
## Garments (NedoCloth3D.stitches, rest_from_uv): panels sewn together by stitches, and a garment
## whose rest shape comes from its UVs (the sewing pattern). Headless on the CPU backend;
## tests/gpu/test_garments_gpu.gd reruns them on the GPU.

const WAIST_RADIUS := 0.125  # make_garments.py: the sewn waistband's radius
const HEM_RADIUS := 0.30  # and the flared hem's
const TUBE_RADIUS := 0.20  # the flared tube as modelled (clear of the dress form's hips)


func _skirt() -> NedoCloth3D:
	var panels := NedoGarment.read("skirt_panels.json")
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = NedoGarment.mesh(panels)
	cloth.stitches = NedoGarment.stitches(panels)
	cloth.iterations = 8
	return cloth


func _tube(rest_from_uv: bool) -> NedoCloth3D:
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = NedoGarment.mesh(NedoGarment.read("flared_tube.json"))
	cloth.rest_from_uv = rest_from_uv
	cloth.iterations = 8
	return cloth


## The vertices of `cloth` within 2 mm of the highest (`top`) or lowest simulated height.
func _ring(cloth: NedoCloth3D, top: bool) -> PackedInt32Array:
	var positions := cloth.get_simulated_positions()
	var extreme := -INF if top else INF
	for p in positions:
		extreme = maxf(extreme, p.y) if top else minf(extreme, p.y)
	var out := PackedInt32Array()
	for v in positions.size():
		if absf(positions[v].y - extreme) < 0.002:
			out.append(v)
	return out


## `ids` in order of angle about the vertical axis through the origin, at the cloth's positions now.
func _by_angle(cloth: NedoCloth3D, ids: PackedInt32Array) -> PackedInt32Array:
	var positions := cloth.get_simulated_positions()
	var keyed := []
	for v in ids:
		keyed.append([atan2(positions[v].z, positions[v].x), v])
	keyed.sort_custom(func(a, b): return a[0] < b[0])
	var out := PackedInt32Array()
	for k in keyed:
		out.append(k[1])
	return out


## The length of the closed loop through `loop` (vertex ids in order).
func _loop_length(cloth: NedoCloth3D, loop: PackedInt32Array) -> float:
	var positions := cloth.get_simulated_positions()
	var length := 0.0
	for i in loop.size():
		length += positions[loop[i]].distance_to(positions[loop[(i + 1) % loop.size()]])
	return length


func _mean_radius(cloth: NedoCloth3D, ids: PackedInt32Array, centre: Vector3) -> float:
	var positions := cloth.get_simulated_positions()
	var sum := 0.0
	for v in ids:
		sum += Vector2(positions[v].x - centre.x, positions[v].z - centre.z).length()
	return sum / ids.size()


## Four panels 30 cm from the mannequin's axis are sewn together in about 0.1 s; the waistband then
## rests on the hips (the form's waist is narrower), without self-intersections (a closed seam does
## not count: its stitched vertices count as one).
func test_panels_are_sewn_into_a_skirt_that_stays_on_the_mannequin() -> void:
	NedoGarment.add_mannequin(add_to_tree(Node3D.new()))
	var skirt := _skirt()
	add_to_tree(skirt)
	var waist := _ring(skirt, true)
	check(skirt.simulate_steps(1), skirt.get_last_error())
	check_eq(skirt.get_stitch_count(), 84, "stitches placed")
	check(
		skirt.get_max_stitch_gap() > 0.1,
		"the panels start apart: %.3f" % skirt.get_max_stitch_gap()
	)
	check(skirt.simulate_steps(300), skirt.get_last_error())  # 1 s
	check(
		skirt.get_max_stitch_gap() < 0.005, "sewn: widest gap %.4f m" % skirt.get_max_stitch_gap()
	)
	var radius := _mean_radius(skirt, waist, Vector3.ZERO)
	check(absf(radius - WAIST_RADIUS) < 0.02, "waistband radius %.3f" % radius)
	var y := skirt.get_simulated_positions()[waist[0]].y
	check(y > 0.9 and y < 1.1, "the waistband rests on the hips: y %.3f" % y)
	check_eq(skirt.count_self_intersections(), 0, "self-intersections")


## A straight tube whose UVs are a flared pattern: with rest_from_uv its hem takes the pattern's
## length (2 pi HEM_RADIUS), without it keeps the tube's (2 pi TUBE_RADIUS).
func test_a_tube_with_a_flared_pattern_hangs_flared() -> void:
	for rest_from_uv in [false, true]:
		var tube := _tube(rest_from_uv)
		add_to_tree(tube)
		var hem := _by_angle(tube, _ring(tube, false))  # in order along the hem (the tube is round)
		var pinned := tube.pin_vertices_in_box(AABB(Vector3(-1, 1.095, -1), Vector3(2, 0.01, 2)))
		check(pinned > 0, "the waistband is pinned")
		check(tube.simulate_steps(150), tube.get_last_error())
		var expected := TAU * (HEM_RADIUS if rest_from_uv else TUBE_RADIUS)
		var length := _loop_length(tube, hem)
		check(
			absf(length - expected) < 0.04 * expected,
			"rest_from_uv %s: hem %.3f m, expected %.3f" % [rest_from_uv, length, expected]
		)
		check_eq(tube.count_self_intersections(), 0, "self-intersections")
		tube.free()


## The tube on the dress form, not pinned: with rest_from_uv its waistband closes from the tube's
## 20 cm to the pattern's 12.5 cm and rests on the form; without, the tube slides off over the hips.
func test_a_tube_rests_on_the_form_only_with_its_pattern_rest() -> void:
	NedoGarment.add_mannequin(add_to_tree(Node3D.new()))
	for rest_from_uv in [true, false]:
		var tube := _tube(rest_from_uv)
		add_to_tree(tube)
		var waist := _ring(tube, true)
		check(tube.simulate_steps(300), tube.get_last_error())  # 1 s
		var y := tube.get_simulated_positions()[waist[0]].y
		var radius := _mean_radius(tube, waist, Vector3.ZERO)
		if rest_from_uv:
			check(y > 0.95 and y < 1.1, "the waistband rests on the form: y %.3f" % y)
			check(absf(radius - WAIST_RADIUS) < 0.02, "waistband radius %.3f" % radius)
		else:
			check(y < 0.7, "the tube slid off the form: y %.3f" % y)
		check_eq(tube.count_self_intersections(), 0, "self-intersections")
		tube.free()


## A stitched garment shares a solver with other cloth: its stitches follow its vertices.
func test_a_skirt_shares_a_solver_with_other_cloth() -> void:
	var sheet := NedoCloth3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.3, 0.3)
	plane.subdivide_width = 8
	plane.subdivide_depth = 8
	sheet.cloth_mesh = plane
	sheet.iterations = 8
	sheet.position = Vector3(1.5, 1.0, 0)
	add_to_tree(sheet)  # first: the skirt's vertices come after the sheet's in the shared solver
	var skirt := _skirt()
	add_to_tree(skirt)
	check(skirt.simulate_steps(60), skirt.get_last_error())
	check_eq(skirt.get_last_step_stats().get("group_bodies", 0), 2, "bodies in the shared solver")
	check(
		skirt.get_max_stitch_gap() < 0.005, "sewn: widest gap %.4f m" % skirt.get_max_stitch_gap()
	)
	check_eq(sheet.count_self_intersections(), 0, "sheet self-intersections")


## Stitch stiffness changes keep the simulation going; changing the stitches rebuilds it.
func test_stitch_settings_change_at_run_time() -> void:
	var skirt := _skirt()
	skirt.stitch_stiffness = 10.0
	add_to_tree(skirt)
	check(skirt.simulate_steps(15), skirt.get_last_error())
	var slow := skirt.get_max_stitch_gap()
	var before := skirt.get_simulated_positions()
	skirt.stitch_stiffness = 1000.0
	check(skirt.get_simulated_positions() == before, "the state is kept")
	check(skirt.simulate_steps(30), skirt.get_last_error())
	check(
		skirt.get_max_stitch_gap() < 0.25 * slow,
		"stiffer stitches close the gap: %.4f" % skirt.get_max_stitch_gap()
	)
	var pairs := skirt.stitches
	skirt.stitches = PackedVector3Array()
	check(skirt.simulate_steps(1), skirt.get_last_error())
	check_eq(skirt.get_stitch_count(), 0, "no stitches")
	check_eq(skirt.get_max_stitch_gap(), 0.0, "no gap without stitches")
	skirt.stitches = pairs.slice(0, 10)
	check(skirt.simulate_steps(1), skirt.get_last_error())
	check_eq(skirt.get_stitch_count(), 5, "five pairs, five stitches")


func test_rest_from_uv_needs_uvs() -> void:
	var cloth := NedoCloth3D.new()
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = PackedVector3Array(
		[Vector3.ZERO, Vector3(1, 0, 0), Vector3(0, 0, 1)]
	)
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	cloth.cloth_mesh = mesh
	cloth.rest_from_uv = true
	add_to_tree(cloth)
	check(not cloth.simulate_steps(1), "a mesh without UVs accepted")
	check(cloth.get_last_error().contains("UVs"), "unexpected error: %s" % cloth.get_last_error())
	cloth.rest_from_uv = false
	check(cloth.simulate_steps(1), cloth.get_last_error())


func test_garment_properties_round_trip() -> void:
	var cloth := NedoCloth3D.new()
	check(not cloth.rest_from_uv and cloth.uv_scale == 1.0, "defaults")
	check_eq(cloth.stitch_stiffness, 100.0, "default stitch stiffness")
	cloth.rest_from_uv = true
	cloth.uv_scale = 0.5
	cloth.stitch_stiffness = 250.0
	cloth.stitches = PackedVector3Array([Vector3.ZERO, Vector3.ONE])
	check(cloth.rest_from_uv and cloth.uv_scale == 0.5, "rest settings")
	check_eq(cloth.stitch_stiffness, 250.0, "stitch stiffness")
	check_eq(cloth.stitches.size(), 2, "stitch points")
	cloth.stitch_stiffness = -3.0
	check_eq(cloth.stitch_stiffness, 0.0, "negative stiffness clamped")
	cloth.free()
