class_name NedoGarment
extends RefCounted
## The example garments and mannequin written by tools/examples/make_garments.py and
## make_character_garments.py (JSON: vertices, UVs as the sewing pattern in metres, triangles wound
## as Godot's front faces, stitches as pairs of points, optionally "attached": 0/1 per vertex).

const DIR := "res://rigs/assets/garments/"


static func read(file: String, dir := DIR) -> Dictionary:
	return JSON.parse_string(FileAccess.get_file_as_string(dir + file))


## The garment as a mesh for NedoCloth3D.cloth_mesh (with its UVs; attached vertices green, the
## colour attach_to takes by default).
static func mesh(data: Dictionary, material: Material = null) -> ArrayMesh:
	var vertices := PackedVector3Array()
	for p in data["vertices"]:
		vertices.append(Vector3(p[0], p[1], p[2]))
	var uvs := PackedVector2Array()
	for uv in data["uvs"]:
		uvs.append(Vector2(uv[0], uv[1]))
	var indices := PackedInt32Array()
	for t in data["triangles"]:
		indices.append_array(PackedInt32Array([t[0], t[1], t[2]]))
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = indices
	if data.has("attached"):
		var colors := PackedColorArray()
		for a in data["attached"]:
			colors.append(Color.GREEN if int(a) == 1 else Color.BLACK)
		arrays[Mesh.ARRAY_COLOR] = colors
	var out := ArrayMesh.new()
	out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	if material != null:
		out.surface_set_material(0, material)
	return out


## The garment's stitches, for NedoCloth3D.stitches.
static func stitches(data: Dictionary) -> PackedVector3Array:
	var out := PackedVector3Array()
	for p in data["stitches"]:
		out.append(Vector3(p[0], p[1], p[2]))
	return out


## The garment's triangles as a list of corners (ConcavePolygonShape3D faces).
static func faces(data: Dictionary) -> PackedVector3Array:
	var out := PackedVector3Array()
	var vertices: Array = data["vertices"]
	for t in data["triangles"]:
		for c in 3:
			var p: Array = vertices[int(t[c])]
			out.append(Vector3(p[0], p[1], p[2]))
	return out


## A static mannequin (mannequin.json: a concave mesh collider, drawn slightly inside it) at `origin`.
static func add_mannequin(parent: Node, origin := Vector3.ZERO) -> StaticBody3D:
	var data := read("mannequin.json")
	var body := StaticBody3D.new()
	body.name = "Mannequin"
	body.position = origin
	var shape := CollisionShape3D.new()
	var concave := ConcavePolygonShape3D.new()
	concave.set_faces(faces(data))
	shape.shape = concave
	body.add_child(shape)
	var tool := SurfaceTool.new()
	tool.begin(Mesh.PRIMITIVE_TRIANGLES)
	var corners := faces(data)
	for p in corners:
		tool.add_vertex(Vector3(p.x * 0.985, p.y, p.z * 0.985))
	tool.index()  # shared vertices: smooth normals
	tool.generate_normals()
	var visual := MeshInstance3D.new()
	visual.mesh = tool.commit()
	visual.material_override = NedoRigUtil.solid_material(Color(0.8, 0.78, 0.74))
	body.add_child(visual)
	parent.add_child(body)
	return body
