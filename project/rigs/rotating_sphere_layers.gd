extends NedoRig
## Phase 4 rig: upstream's rotating-sphere scene (examples/configs/sphere.yaml). Five 1.1 m sheets,
## 8 mm apart and each turned 18 degrees, settle for 2 s on an icosphere of radius 0.2 (a
## ConcavePolygonShape3D mesh collider, subdivision 4: 5120 triangles), which then turns once about
## its vertical axis over 2 s (smootherstep) and holds for 2 s. Friction carries the layers round;
## they must not pass through each other or the sphere. Upstream's material and 15 iterations.

const HELP := "Space: start again | Up / Down: sheet resolution"
const SIDE := 1.1
const LAYERS := 5
const LAYER_GAP := 0.008
const LAYER_TURN_DEGREES := 18.0
const SPHERE_RADIUS := 0.2
const SPHERE_SUBDIVISIONS := 4
const HEIGHT := 0.1  # above the sphere's top
const SETTLE_S := 2.0
const ROTATE_S := 2.0
const HOLD_S := 2.0
## Vertices per sheet side: upstream's 51 with a GPU; coarser on the CPU (and the headless rig test).
const RESOLUTIONS := [15, 31, 51]

var _resolution_index := 2
var _sphere: AnimatableBody3D
var _cloth: NedoCloth3D
var _time := 0.0
var _phase := Label.new()


func _ready() -> void:
	if RenderingServer.get_rendering_device() == null:
		_resolution_index = 0
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.3, 0), 1.9)
	camera.pitch = -0.45
	NedoRigUtil.add_hud(self, HELP)
	_sphere = _make_sphere()
	add_child(_sphere)
	_cloth = NedoCloth3D.new()
	_cloth.name = "Layers"
	_cloth.iterations = 15
	_cloth.density = 0.4
	_cloth.stretch_stiffness = 20.0
	_cloth.area_stiffness = 40.0
	_cloth.bending_stiffness = 0.003
	_cloth.friction = 0.6
	_cloth.self_friction = 0.6
	_cloth.position = Vector3(0, 2.0 * SPHERE_RADIUS + HEIGHT, 0)
	add_child(_cloth)
	var layer := CanvasLayer.new()
	_phase.position = Vector2(12, 300)
	_phase.add_theme_font_size_override("font_size", 18)
	_phase.add_theme_color_override("font_outline_color", Color.BLACK)
	_phase.add_theme_constant_override("outline_size", 4)
	layer.add_child(_phase)
	add_child(layer)
	_restart()


func _restart() -> void:
	_time = 0.0
	_sphere.rotation = Vector3.ZERO
	_cloth.cloth_mesh = _layers_mesh(RESOLUTIONS[_resolution_index])
	_cloth.reset_simulation()


func _physics_process(delta: float) -> void:
	_time += delta
	var fraction := clampf((_time - SETTLE_S) / ROTATE_S, 0.0, 1.0)
	var eased := fraction * fraction * fraction * (fraction * (6.0 * fraction - 15.0) + 10.0)
	_sphere.rotation = Vector3(0, TAU * eased, 0)
	var phase := "settling"
	if _time >= SETTLE_S + ROTATE_S + HOLD_S:
		phase = "done (Space: again)"
	elif _time >= SETTLE_S + ROTATE_S:
		phase = "holding"
	elif _time >= SETTLE_S:
		phase = "rotating"
	var side: int = RESOLUTIONS[_resolution_index]
	_phase.text = (
		"%s  t = %.1f s   %d layers of %d x %d (%d vertices)"
		% [phase, _time, LAYERS, side, side, LAYERS * side * side]
	)


## Five layers in one mesh (one NedoCloth3D, as upstream's single model with five components).
func _layers_mesh(side: int) -> ArrayMesh:
	var colors := [
		Color(0.85, 0.3, 0.3),
		Color(0.95, 0.65, 0.25),
		Color(0.95, 0.85, 0.35),
		Color(0.35, 0.7, 0.45),
		Color(0.3, 0.5, 0.9),
	]
	var vertices := PackedVector3Array()
	var vertex_colors := PackedColorArray()
	var indices := PackedInt32Array()
	for layer in LAYERS:
		var base := vertices.size()
		var turn := Basis(Vector3.UP, deg_to_rad(LAYER_TURN_DEGREES * layer))
		for j in side:
			for i in side:
				var p := Vector3(
					(float(i) / (side - 1) - 0.5) * SIDE,
					LAYER_GAP * layer,
					(float(j) / (side - 1) - 0.5) * SIDE
				)
				vertices.append(turn * p)
				vertex_colors.append(colors[layer])
		for j in side - 1:
			for i in side - 1:
				var a := base + j * side + i
				indices.append_array([a, a + 1, a + side, a + 1, a + side + 1, a + side])
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_COLOR] = vertex_colors
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var material := NedoRigUtil.cloth_material(Color.WHITE)
	material.vertex_color_use_as_albedo = true
	mesh.surface_set_material(0, material)
	return mesh


## The icosphere as a kinematic body: its trimesh is both what is drawn and what collides.
func _make_sphere() -> AnimatableBody3D:
	var mesh := _icosphere(SPHERE_RADIUS, SPHERE_SUBDIVISIONS)
	var body := AnimatableBody3D.new()
	body.name = "Sphere"
	body.sync_to_physics = false
	body.position = Vector3(0, SPHERE_RADIUS, 0)
	var collision := CollisionShape3D.new()
	collision.shape = mesh.create_trimesh_shape()
	body.add_child(collision)
	var visual := MeshInstance3D.new()
	visual.mesh = mesh
	body.add_child(visual)
	return body


func _icosphere(radius: float, subdivisions: int) -> ArrayMesh:
	var t := (1.0 + sqrt(5.0)) / 2.0
	var points: Array[Vector3] = [
		Vector3(-1, t, 0),
		Vector3(1, t, 0),
		Vector3(-1, -t, 0),
		Vector3(1, -t, 0),
		Vector3(0, -1, t),
		Vector3(0, 1, t),
		Vector3(0, -1, -t),
		Vector3(0, 1, -t),
		Vector3(t, 0, -1),
		Vector3(t, 0, 1),
		Vector3(-t, 0, -1),
		Vector3(-t, 0, 1),
	]
	for i in points.size():
		points[i] = points[i].normalized()
	# Counter-clockwise seen from outside.
	var faces: Array[Vector3i] = [
		Vector3i(0, 11, 5),
		Vector3i(0, 5, 1),
		Vector3i(0, 1, 7),
		Vector3i(0, 7, 10),
		Vector3i(0, 10, 11),
		Vector3i(1, 5, 9),
		Vector3i(5, 11, 4),
		Vector3i(11, 10, 2),
		Vector3i(10, 7, 6),
		Vector3i(7, 1, 8),
		Vector3i(3, 9, 4),
		Vector3i(3, 4, 2),
		Vector3i(3, 2, 6),
		Vector3i(3, 6, 8),
		Vector3i(3, 8, 9),
		Vector3i(4, 9, 5),
		Vector3i(2, 4, 11),
		Vector3i(6, 2, 10),
		Vector3i(8, 6, 7),
		Vector3i(9, 8, 1),
	]
	for level in subdivisions:
		var midpoints := {}
		var next: Array[Vector3i] = []
		for f in faces:
			var ab := _midpoint(points, midpoints, f.x, f.y)
			var bc := _midpoint(points, midpoints, f.y, f.z)
			var ca := _midpoint(points, midpoints, f.z, f.x)
			next.append_array(
				[
					Vector3i(f.x, ab, ca),
					Vector3i(f.y, bc, ab),
					Vector3i(f.z, ca, bc),
					Vector3i(ab, bc, ca)
				]
			)
		faces = next
	var vertices := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	for p in points:
		vertices.append(p * radius)
		normals.append(p)
		# Stripes by longitude, so the rotation shows.
		var stripe := int(floor((atan2(p.z, p.x) + PI) / (TAU / 12.0))) % 2
		colors.append(Color(0.75, 0.75, 0.8) if stripe == 0 else Color(0.35, 0.37, 0.42))
	var indices := PackedInt32Array()
	for f in faces:
		indices.append_array([f.x, f.z, f.y])  # Godot's front faces are clockwise
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var material := NedoRigUtil.solid_material(Color.WHITE)
	material.vertex_color_use_as_albedo = true
	mesh.surface_set_material(0, material)
	return mesh


func _midpoint(points: Array[Vector3], cache: Dictionary, a: int, b: int) -> int:
	var key := Vector2i(mini(a, b), maxi(a, b))
	if cache.has(key):
		return cache[key]
	points.append(((points[a] + points[b]) * 0.5).normalized())
	cache[key] = points.size() - 1
	return points.size() - 1


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_SPACE:
			_restart()
		KEY_UP:
			_resolution_index = mini(_resolution_index + 1, RESOLUTIONS.size() - 1)
			_restart()
		KEY_DOWN:
			_resolution_index = maxi(_resolution_index - 1, 0)
			_restart()
