@tool
class_name NedoSeams
extends RefCounted
## Seams between panel borders, for NedoCloth3D.stitches. A mesh's border is the edges of a single
## triangle (vertices welded by position, as the cloth welds them), in loops. A seam joins two
## stretches of border, each given by its start and end point (mesh space) and running the shorter
## way round its loop from one to the other; the two stretches are paired by arc length, start to
## start and end to end, and each side's vertices are stitched onto the other side's edges (a
## vertex that lands on a vertex is stitched once). The editor plugin keeps a cloth's seams in its
## metadata (META) and sets its stitches from them; this class needs no editor.
##   var seams := NedoSeams.from_mesh(cloth.cloth_mesh)
##   cloth.stitches = seams.stitches([{"a": [a0, a1], "b": [b0, b1]}])

## Where the editor plugin keeps a cloth's seams: an Array of {"a": [start, end], "b": [start, end]}.
const META := &"nedo_seams"
## A paired point within this fraction of an edge's end is that end (it is stitched from there).
const END_FRACTION := 0.01

## Welded vertices (mesh space).
var points := PackedVector3Array()
## Border loops: vertex indices in order round each loop.
var loops: Array[PackedInt32Array] = []
## Border vertex -> Vector2i(loop, position in the loop).
var _on_border := {}


static func from_mesh(mesh: Mesh) -> NedoSeams:
	var out := NedoSeams.new()
	if mesh == null or mesh.get_surface_count() == 0:
		return out
	var arrays := mesh.surface_get_arrays(0)
	var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var indices: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
	if indices.is_empty():
		indices.resize(vertices.size())
		for i in vertices.size():
			indices[i] = i
	var welded := {}
	var remap := PackedInt32Array()
	remap.resize(vertices.size())
	for i in vertices.size():
		var p := vertices[i]
		if not welded.has(p):
			welded[p] = out.points.size()
			out.points.push_back(p)
		remap[i] = welded[p]
	var triangles := PackedInt32Array()
	for i in range(0, indices.size() - 2, 3):
		var a := remap[indices[i]]
		var b := remap[indices[i + 1]]
		var c := remap[indices[i + 2]]
		if a != b and b != c and a != c:
			triangles.append_array([a, b, c])
	out._find_loops(triangles)
	return out


## Border edges (those of one triangle) chained into loops, each in its triangles' order.
func _find_loops(triangles: PackedInt32Array) -> void:
	var count := {}
	for t in range(0, triangles.size(), 3):
		for k in 3:
			var u := triangles[t + k]
			var v := triangles[t + (k + 1) % 3]
			var key := Vector2i(mini(u, v), maxi(u, v))
			count[key] = count.get(key, 0) + 1
	var next := {}
	for t in range(0, triangles.size(), 3):
		for k in 3:
			var u := triangles[t + k]
			var v := triangles[t + (k + 1) % 3]
			if count[Vector2i(mini(u, v), maxi(u, v))] == 1 and not next.has(u):
				next[u] = v
	var seen := {}
	for start in next:
		if seen.has(start):
			continue
		var loop := PackedInt32Array()
		var v: int = start
		while not seen.has(v) and next.has(v):
			seen[v] = true
			_on_border[v] = Vector2i(loops.size(), loop.size())
			loop.push_back(v)
			v = next[v]
		loops.append(loop)


## The border vertex nearest `point`, or -1 if none is within `max_distance`.
func border_vertex_near(point: Vector3, max_distance := INF) -> int:
	var best := -1
	var best_distance := max_distance
	for v in _on_border:
		var d := points[v].distance_to(point)
		if d < best_distance:
			best = v
			best_distance = d
	return best


func is_on_border(vertex: int) -> bool:
	return _on_border.has(vertex)


## The border stretch from the vertex nearest `start` to the one nearest `end`, the shorter way
## round their loop: its points in order. Empty if they are not on one loop or are one vertex.
func border_path(start: Vector3, end: Vector3) -> PackedVector3Array:
	var a := border_vertex_near(start)
	var b := border_vertex_near(end)
	if a < 0 or b < 0 or a == b or _on_border[a].x != _on_border[b].x:
		return PackedVector3Array()
	var loop := loops[_on_border[a].x]
	var n := loop.size()
	var i: int = _on_border[a].y
	var j: int = _on_border[b].y
	var forward := PackedVector3Array()
	var k := i
	while true:
		forward.push_back(points[loop[k]])
		if k == j:
			break
		k = (k + 1) % n
	var backward := PackedVector3Array()
	k = i
	while true:
		backward.push_back(points[loop[k]])
		if k == j:
			break
		k = (k - 1 + n) % n
	return forward if _length(forward) <= _length(backward) else backward


## Stitch point pairs (NedoCloth3D.stitches) joining two border stretches by arc length: each
## vertex of `a` onto the point of `b` at the same fraction of its length, then each vertex of `b`
## inside it onto `a` unless that lands on a vertex of `a` (stitched already). Pairs of one point
## (a corner both stretches share) are left out.
static func pair(a: PackedVector3Array, b: PackedVector3Array) -> PackedVector3Array:
	var out := PackedVector3Array()
	if a.size() < 2 or b.size() < 2:
		return out
	var sa := _fractions(a)
	var sb := _fractions(b)
	for k in a.size():
		_add_pair(out, a[k], _point_at(b, sb, sa[k]).point)
	for k in range(1, b.size() - 1):
		var on_a := _point_at(a, sa, sb[k])
		if on_a.edge_fraction > END_FRACTION and on_a.edge_fraction < 1.0 - END_FRACTION:
			_add_pair(out, b[k], on_a.point)
	return out


static func _add_pair(out: PackedVector3Array, vertex: Vector3, point: Vector3) -> void:
	if vertex.distance_to(point) > 1e-6:
		out.push_back(vertex)
		out.push_back(point)


## The stitches of `seams` (each {"a": [start, end], "b": [start, end]}), in order. Seams whose
## stretches cannot be found are skipped.
func stitches(seams: Array) -> PackedVector3Array:
	var out := PackedVector3Array()
	for seam in seams:
		out.append_array(pair(side(seam, "a"), side(seam, "b")))
	return out


## The border stretch of a seam's side ("a" or "b").
func side(seam: Dictionary, key: String) -> PackedVector3Array:
	var ends: Array = seam.get(key, [])
	if ends.size() != 2:
		return PackedVector3Array()
	return border_path(ends[0], ends[1])


static func _length(path: PackedVector3Array) -> float:
	var out := 0.0
	for k in range(1, path.size()):
		out += path[k - 1].distance_to(path[k])
	return out


## Each point's fraction of the path's length (0 at its start, 1 at its end).
static func _fractions(path: PackedVector3Array) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(path.size())
	var total := maxf(_length(path), 1e-12)
	var run := 0.0
	for k in range(1, path.size()):
		run += path[k - 1].distance_to(path[k])
		out[k] = run / total
	out[path.size() - 1] = 1.0
	return out


## The point at fraction `t` of the path's length, and how far along its edge it lies.
static func _point_at(path: PackedVector3Array, fractions: PackedFloat32Array, t: float) -> Dictionary:
	for k in range(1, path.size()):
		if t <= fractions[k] or k == path.size() - 1:
			var span := fractions[k] - fractions[k - 1]
			var f := clampf((t - fractions[k - 1]) / span, 0.0, 1.0) if span > 0.0 else 0.0
			return {"point": path[k - 1].lerp(path[k], f), "edge_fraction": f}
	return {"point": path[0], "edge_fraction": 0.0}
