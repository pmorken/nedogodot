extends NedoTestCase
## The seam tool's whole path without the editor, on the GPU (windowed; the CPU is too slow for
## a drape of this length): rigs/editor/sew_skirt.tscn's four panels sewn by four seams (from the
## corners of each panel's right side to the next one's left side, as a user would click them),
## draped onto the dress form until they rest (NedoDraper, a step a frame) and kept; the seams are
## closed, nothing crosses itself or the form, and the scene then starts from the drape and stays.

const TICK := 1.0 / 60.0


func _seams() -> Array:
	var written := NedoGarment.stitches(NedoGarment.read("skirt_panels.json"))
	var rows := written.size() / 8
	var out := []
	for k in 4:
		var first := 2 * rows * k
		var last := first + 2 * (rows - 1)
		out.append(
			{"a": [written[first], written[last]], "b": [written[first + 1], written[last + 1]]}
		)
	return out


func _form_crossings(skirt: NedoCloth3D) -> int:
	var data := NedoGarment.read("mannequin.json")
	var vertices := PackedVector3Array()
	for p in data["vertices"]:
		vertices.append(Vector3(p[0], p[1], p[2]))
	var triangles := PackedInt32Array()
	for t in data["triangles"]:
		triangles.append_array([int(t[0]), int(t[1]), int(t[2])])
	return skirt.count_collider_crossings(vertices, triangles)


func test_the_panels_sewn_by_seams_drape_onto_the_form() -> void:
	var scene: Node3D = load("res://rigs/editor/sew_skirt.tscn").instantiate()
	add_to_tree(scene)
	var skirt: NedoCloth3D = scene.get_node("Skirt")
	skirt.simulating = false  # only the drape steps it, as in the editor
	var list := _seams()
	skirt.set_meta(NedoSeams.META, list)
	skirt.stitches = NedoSeams.from_mesh(skirt.cloth_mesh).stitches(list)
	var draper := NedoDraper.new()
	draper.max_time = 25.0
	check(draper.start([skirt]), "started")
	while draper.step(TICK):
		await tree.process_frame
	check(draper.error == "", draper.error)
	check(draper.resting, "at rest: %.1f s" % draper.elapsed)
	check_eq(skirt.get_stitch_count(), skirt.stitches.size() / 2, "every stitch placed")
	var gap := skirt.get_max_stitch_gap()
	check(gap < 0.003, "the seams closed: widest gap %.1f mm" % (1000.0 * gap))
	check_eq(skirt.count_self_intersections(), 0, "no self-intersections")
	check_eq(_form_crossings(skirt), 0, "nothing through the form")
	var lowest := INF
	for p in skirt.get_simulated_positions():
		lowest = minf(lowest, p.y)
	check(lowest > 0.3, "on the form, not on the floor: hem at %.2f m" % lowest)
	draper.keep()
	var kept := skirt.initial_positions
	skirt.simulating = true
	for i in 60:
		await tree.physics_frame
	var to_local := skirt.global_transform.affine_inverse()
	var moved := 0.0
	var now := skirt.get_simulated_positions()
	for i in now.size():
		moved = maxf(moved, (to_local * now[i]).distance_to(kept[i]))
	check(moved < 0.01, "started from the drape and stayed: moved %.1f mm" % (1000.0 * moved))
	check_eq(skirt.count_self_intersections(), 0, "no self-intersections after the start")
