extends NedoTestCase
## NedoSeams (the editor's seam tool without the editor): border loops, border stretches, pairing
## by arc length, and the skirt's seams giving the stitches make_garments.py wrote.


## A flat panel of `columns` x `rows` vertices, `width` x `height` metres, at `origin` in the x-y
## plane (two triangles per quad), appended to `vertices` and `indices`.
func _panel(
	vertices: PackedVector3Array,
	indices: PackedInt32Array,
	origin: Vector3,
	columns: int,
	rows: int,
	width := 0.3,
	height := 0.4
) -> void:
	var base := vertices.size()
	for r in rows:
		for c in columns:
			vertices.push_back(
				origin + Vector3(width * c / (columns - 1), -height * r / (rows - 1), 0)
			)
	for r in rows - 1:
		for c in columns - 1:
			var i := base + r * columns + c
			indices.append_array([i, i + 1, i + columns, i + 1, i + columns + 1, i + columns])


func _mesh(vertices: PackedVector3Array, indices: PackedInt32Array) -> ArrayMesh:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh


## Two panels side by side, 10 cm apart: left one 4 x 5 vertices, right one `right_rows` rows.
func _two_panels(right_rows := 5) -> NedoSeams:
	var vertices := PackedVector3Array()
	var indices := PackedInt32Array()
	_panel(vertices, indices, Vector3.ZERO, 4, 5)
	_panel(vertices, indices, Vector3(0.4, 0, 0), 4, right_rows)
	return NedoSeams.from_mesh(_mesh(vertices, indices))


func test_borders_are_loops_of_single_triangle_edges() -> void:
	var seams := _two_panels()
	check_eq(seams.points.size(), 40, "welded vertices")
	check_eq(seams.loops.size(), 2, "one loop per panel")
	check_eq(seams.loops[0].size(), 14, "the border of a 4 x 5 grid")
	check(not seams.is_on_border(5), "an inner vertex is not on the border")
	check_eq(seams.border_vertex_near(Vector3(0.31, 0.01, 0)), 3, "nearest border vertex")
	check_eq(seams.border_vertex_near(Vector3(5, 5, 5), 0.1), -1, "none within the distance")


func test_vertices_split_by_a_uv_seam_are_one_vertex() -> void:
	var vertices := PackedVector3Array()
	var indices := PackedInt32Array()
	_panel(vertices, indices, Vector3.ZERO, 3, 3, 0.2, 0.2)
	_panel(vertices, indices, Vector3(0.2, 0, 0), 3, 3, 0.2, 0.2)  # shares the column x = 0.2
	var seams := NedoSeams.from_mesh(_mesh(vertices, indices))
	check_eq(seams.points.size(), 15, "the shared column welded")
	check_eq(seams.loops.size(), 1, "one border round both")
	check_eq(seams.loops[0].size(), 12, "no border along the welded column")


func test_a_border_stretch_runs_the_shorter_way() -> void:
	var seams := _two_panels()
	var right_side := seams.border_path(Vector3(0.3, 0, 0), Vector3(0.3, -0.4, 0))
	check_eq(right_side.size(), 5, "down the right side")
	check_eq(right_side[0], Vector3(0.3, 0, 0), "from the start")
	check_eq(right_side[4], Vector3(0.3, -0.4, 0), "to the end")
	for p in right_side:
		check(is_equal_approx(p.x, 0.3), "along x = 0.3: %s" % p)
	var reversed := seams.border_path(Vector3(0.3, -0.4, 0), Vector3(0.3, 0, 0))
	check_eq(reversed[0], Vector3(0.3, -0.4, 0), "either direction")
	var three_sides := seams.border_path(Vector3(0, 0, 0), Vector3(0.3, -0.1, 0))
	check_eq(three_sides.size(), 5, "across the top and one step down, not round the rest")
	check_eq(seams.border_path(Vector3(0, 0, 0), Vector3(0.4, 0, 0)).size(), 0, "two loops")
	check_eq(seams.border_path(Vector3(0, 0, 0), Vector3(0, 0, 0)).size(), 0, "one vertex")


func test_equal_stretches_pair_vertex_to_vertex() -> void:
	var seams := _two_panels()
	var seam := {
		"a": [Vector3(0.3, 0, 0), Vector3(0.3, -0.4, 0)],
		"b": [Vector3(0.4, 0, 0), Vector3(0.4, -0.4, 0)]
	}
	var stitches := seams.stitches([seam])
	check_eq(stitches.size(), 10, "five stitches")
	for k in 5:
		check_eq(stitches[2 * k], Vector3(0.3, -0.1 * k, 0), "a's vertex %d" % k)
		check(stitches[2 * k + 1].is_equal_approx(Vector3(0.4, -0.1 * k, 0)), "onto b's %d" % k)
	seam["b"] = [Vector3(0.4, -0.4, 0), Vector3(0.4, 0, 0)]  # flipped
	stitches = seams.stitches([seam])
	check(stitches[1].is_equal_approx(Vector3(0.4, -0.4, 0)), "flipped: a's start onto b's end")


func test_unequal_stretches_stitch_both_sides() -> void:
	var seams := _two_panels(4)  # the right panel's side: 4 vertices, 0.4 m
	var a := seams.border_path(Vector3(0.3, 0, 0), Vector3(0.3, -0.4, 0))
	var b := seams.border_path(Vector3(0.4, 0, 0), Vector3(0.4, -0.4, 0))
	var stitches := NedoSeams.pair(a, b)
	check_eq(stitches.size() / 2, 7, "a's 5 vertices, then b's 2 inner ones")
	check(
		stitches[3].is_equal_approx(Vector3(0.4, -0.1, 0)), "a's second vertex onto b's first edge"
	)
	check_eq(stitches[10], b[1], "b's inner vertex")
	check(stitches[11].is_equal_approx(Vector3(0.3, -0.4 / 3.0, 0)), "onto a's edge")
	var even := NedoSeams.pair(a, PackedVector3Array([b[0], (b[0] + b[3]) / 2.0, b[3]]))
	check_eq(even.size() / 2, 5, "a vertex of b landing on a vertex of a is stitched once")


func test_a_shared_corner_is_not_stitched_to_itself() -> void:
	var seams := _two_panels()
	# A dart: the left panel's top edge folded onto its left side, both from the top-left corner.
	var seam := {
		"a": [Vector3(0, 0, 0), Vector3(0.3, 0, 0)], "b": [Vector3(0, 0, 0), Vector3(0, -0.3, 0)]
	}
	var stitches := seams.stitches([seam])
	check_eq(stitches.size() / 2, 3, "the corner left out")
	for k in range(0, stitches.size(), 2):
		check(stitches[k] != Vector3.ZERO, "no stitch from the corner")


## The skirt's four seams, each from the corners of one panel's right side to the next one's
## left side, give exactly the stitches make_garments.py wrote.
func test_the_skirt_s_seams_give_its_stitches() -> void:
	var panels := NedoGarment.read("skirt_panels.json")
	var written := NedoGarment.stitches(panels)
	var seams := NedoSeams.from_mesh(NedoGarment.mesh(panels))
	var rows := written.size() / 8
	var list := []
	for k in 4:
		var first := 2 * rows * k
		var last := first + 2 * (rows - 1)
		list.append(
			{"a": [written[first], written[last]], "b": [written[first + 1], written[last + 1]]}
		)
	var made := seams.stitches(list)
	check_eq(made.size(), written.size(), "as many stitches")
	var farthest := 0.0
	for i in mini(made.size(), written.size()):
		farthest = maxf(farthest, made[i].distance_to(written[i]))
	check(farthest < 1e-5, "the same points: %f" % farthest)
