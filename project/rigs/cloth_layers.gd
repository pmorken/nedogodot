extends NedoRig
## Rig: three stacked sheets (one NedoCloth3D, three disconnected layers in one mesh) dropped
## onto a sphere. Layers must drape without passing through each other.

const HELP := "Layers are 2 cm apart and rotated 15 degrees from each other"
const LAYERS := 3
const GRID := 13
const SIZE := 0.6


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_sphere(self, 0.15, Vector3(0, 0.15, 0))
	NedoRigUtil.add_camera(self, Vector3(0, 0.2, 0), 1.5)
	NedoRigUtil.add_hud(self, HELP)

	var cloth := NedoCloth3D.new()
	cloth.name = "Layers"
	cloth.cloth_mesh = _layered_mesh()
	cloth.position = Vector3(0, 0.42, 0)
	cloth.iterations = 8
	add_child(cloth)


func _layered_mesh() -> ArrayMesh:
	var colors := [Color(0.85, 0.3, 0.3), Color(0.95, 0.8, 0.3), Color(0.3, 0.5, 0.9)]
	var vertices := PackedVector3Array()
	var vertex_colors := PackedColorArray()
	var uvs := PackedVector2Array()
	var indices := PackedInt32Array()
	for layer in LAYERS:
		var base := vertices.size()
		var rotation := Basis(Vector3.UP, deg_to_rad(15.0 * layer))
		for j in GRID:
			for i in GRID:
				var u := float(i) / (GRID - 1)
				var v := float(j) / (GRID - 1)
				var p := Vector3((u - 0.5) * SIZE, 0.02 * layer, (v - 0.5) * SIZE)
				vertices.append(rotation * p)
				vertex_colors.append(colors[layer])
				uvs.append(Vector2(u, v))
		for j in GRID - 1:
			for i in GRID - 1:
				var a := base + j * GRID + i
				indices.append_array([a, a + 1, a + GRID, a + 1, a + GRID + 1, a + GRID])
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_COLOR] = vertex_colors
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var material := NedoRigUtil.cloth_material(Color.WHITE)
	material.vertex_color_use_as_albedo = true
	mesh.surface_set_material(0, material)
	return mesh
