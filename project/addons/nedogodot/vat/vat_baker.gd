@tool
class_name NedoVatBaker
extends RefCounted
## Bakes a body's simulation to a vertex animation texture (VAT) for playback without the solver.
## start() takes the body (and the other bodies to simulate with it) from their starting shapes;
## each step() advances them by one frame (1 / fps seconds) and records the body's rendered
## vertices and normals, node-local; when the frames are in, bake() packs them (with the run's end
## crossfaded into its start when `crossfade` > 0, for a loop) and builds the mesh and its
## nedo_vat.gdshader materials, and save() writes them with a scene to play them
## (NedoVatPlayer). The editor plugin's Bake runs one; it needs no editor.
## A scene with more to it than the bodies (a character's animation driving a skinned collider)
## sets `tick`: step() then advances the frame through it, tick by tick, instead of simulating the
## bodies itself; `warm_up` frames run before recording starts (the NedoCharacterBake rig helper
## does both to bake one loop of a dance).
##   var baker := NedoVatBaker.new()
##   baker.start(cloth, [cloth], 60)
##   while baker.step(): pass
##   NedoVatBaker.save(baker.bake(), "res://baked", "cloth")

## The textures' widest row (a frame's vertices wrap over several rows beyond it).
const MAX_WIDTH := 4096
const SHADER := preload("nedo_vat.gdshader")

var fps := 30.0
## Called with a tick's length in seconds, `tick_rate / fps` times per frame, when set: advances
## the scene (an animation, then the bodies' solver) and returns false on failure.
var tick := Callable()
var tick_rate := 60.0
## Frames run, not recorded, before the first recorded one.
var warm_up := 0
## Frames recorded beyond `frames` and blended into the first ones, so the last frame leads
## into the first (a loop); 0: none.
var crossfade := 0
var frames := 0
var body: NedoDeformable3D
var bodies: Array[NedoDeformable3D] = []
var error := ""
var positions: Array[PackedVector3Array] = []
var normals: Array[PackedVector3Array] = []
var _materials: Array[Material] = []  # the user's, per surface
var _surfaces: Array = []  # the rendered mesh's surface arrays (topology, UVs, colours)
var _warmed := 0


## Starts recording `frame_count` frames of `target`, simulated with `with` (bodies that share
## its scene; `target` is added if missing), all from their starting shapes. False with `error`.
func start(target: NedoDeformable3D, with: Array, frame_count: int) -> bool:
	error = ""
	positions.clear()
	normals.clear()
	_surfaces.clear()
	_warmed = 0
	body = target
	frames = frame_count
	bodies.clear()
	for b in with:
		if b is NedoDeformable3D and not bodies.has(b):
			bodies.append(b)
	if not bodies.has(target):
		bodies.append(target)
	if target == null or frame_count < 2:
		error = "nothing to bake" if target == null else "bake at least 2 frames"
		return false
	var ticks := tick_rate / fps
	if tick.is_valid() and (ticks < 1.0 or absf(ticks - roundf(ticks)) > 1e-4):
		error = "the frame rate must divide the tick rate"
		return false
	for b in bodies:
		b.stop_simulation()
	return true


func is_done() -> bool:
	return error != "" or positions.size() >= frames + crossfade


## Simulates one frame and records it; returns whether more frames are to come.
func step() -> bool:
	if is_done():
		return false
	if not _advance():
		error = body.get_last_error() if body.get_last_error() != "" else "the bodies could not be simulated"
		return false
	if _warmed < warm_up:
		_warmed += 1
		return true
	if _surfaces.is_empty():
		_capture_surfaces()
	var to_local := body.global_transform.affine_inverse()
	var local_positions := PackedVector3Array()
	for p in body.get_rendered_positions():
		local_positions.push_back(to_local * p)
	var basis := to_local.basis.inverse().transposed()
	var local_normals := PackedVector3Array()
	for n in body.get_rendered_normals():
		local_normals.push_back((basis * n).normalized())
	if local_positions.size() != _vertex_count() or local_normals.size() != _vertex_count():
		error = "the body's rendered vertices do not match its mesh"
		return false
	positions.append(local_positions)
	normals.append(local_normals)
	return not is_done()


## Whether the warm-up is over (the next step records).
func is_recording() -> bool:
	return _warmed >= warm_up


func _advance() -> bool:
	if not tick.is_valid():
		var count := maxi(1, roundi(1.0 / (fps * body.time_step)))
		return NedoDeformable3D.simulate_bodies(bodies, count)
	for i in roundi(tick_rate / fps):
		if not tick.call(1.0 / tick_rate):
			return false
	return true


## Ends the run: the bodies go back to their starting shapes.
func finish() -> void:
	for b in bodies:
		if is_instance_valid(b):
			b.stop_simulation()


func _capture_surfaces() -> void:
	_materials.clear()
	for s in body.mesh.get_surface_count():
		_surfaces.append(body.mesh.surface_get_arrays(s))
		_materials.append(body.get_source_material(s))


func _vertex_count() -> int:
	var out := 0
	for arrays in _surfaces:
		out += (arrays[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()
	return out


## The recorded run as `frames` frames, the extra `crossfade` frames blended into the first ones:
## frame i < crossfade is mix(recorded[frames + i], recorded[i], (i + 1) / (crossfade + 1)), so
## the last frame flows into the first. [positions, normals].
func looped() -> Array:
	var out_positions: Array[PackedVector3Array] = []
	var out_normals: Array[PackedVector3Array] = []
	for i in frames:
		if i >= crossfade:
			out_positions.append(positions[i])
			out_normals.append(normals[i])
			continue
		var w := float(i + 1) / float(crossfade + 1)
		var p := PackedVector3Array()
		var n := PackedVector3Array()
		var p_from := positions[frames + i]
		var n_from := normals[frames + i]
		p.resize(p_from.size())
		n.resize(n_from.size())
		for v in p_from.size():
			p[v] = p_from[v].lerp(positions[i][v], w)
			n[v] = n_from[v].lerp(normals[i][v], w).normalized()
		out_positions.append(p)
		out_normals.append(n)
	return [out_positions, out_normals]


## Texture layout for `vertex_count` vertices: Vector2i(width, rows per frame).
static func layout(vertex_count: int) -> Vector2i:
	var rows := maxi(1, ceili(float(vertex_count) / MAX_WIDTH))
	return Vector2i(maxi(1, ceili(float(vertex_count) / rows)), rows)


## Where vertex `vertex` of frame `frame` lies in the textures.
static func texel(size: Vector2i, frame: int, vertex: int) -> Vector2i:
	return Vector2i(vertex % size.x, frame * size.y + vertex / size.x)


## Packs the recording into textures and builds the baked mesh and materials. Null with `error`
## if nothing was recorded.
func bake() -> NedoVatBake:
	if error != "" or positions.size() < frames + crossfade or _surfaces.is_empty():
		if error == "":
			error = "the run is not recorded yet"
		return null
	var run := looped()
	var count := _vertex_count()
	var size := layout(count)
	var position_image := Image.create_empty(size.x, size.y * frames, false, Image.FORMAT_RGBAH)
	var normal_image := Image.create_empty(size.x, size.y * frames, false, Image.FORMAT_RGBA8)
	var bounds := AABB(run[0][0][0], Vector3.ZERO)
	for f in frames:
		var frame_positions: PackedVector3Array = run[0][f]
		var frame_normals: PackedVector3Array = run[1][f]
		for v in count:
			var at := texel(size, f, v)
			var p := frame_positions[v]
			# Half a step up: 8-bit channels truncate, so this rounds to the nearest.
			var n := frame_normals[v] * 0.5 + Vector3.ONE * (0.5 + 0.5 / 255.0)
			position_image.set_pixelv(at, Color(p.x, p.y, p.z, 1.0))
			normal_image.set_pixelv(at, Color(n.x, n.y, n.z, 1.0))
			bounds = bounds.expand(p)
	var out := NedoVatBake.new()
	out.frames = frames
	out.fps = fps
	out.looping = crossfade > 0
	out.layout = size
	out.positions = ImageTexture.create_from_image(position_image)
	out.normals = ImageTexture.create_from_image(normal_image)
	out.mesh = ArrayMesh.new()
	var offset := 0
	for s in _surfaces.size():
		var arrays: Array = _surfaces[s].duplicate()
		var surface_count := (arrays[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()
		arrays[Mesh.ARRAY_VERTEX] = run[0][0].slice(offset, offset + surface_count)
		arrays[Mesh.ARRAY_NORMAL] = run[1][0].slice(offset, offset + surface_count)
		arrays[Mesh.ARRAY_TANGENT] = null
		out.mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		out.mesh.surface_set_material(s, _material(out, s, offset))
		offset += surface_count
	out.mesh.custom_aabb = bounds
	return out


## A playback material for surface `surface`: the source material's colour, texture, UV transform,
## roughness and metallic (a BaseMaterial3D's; others give white).
func _material(baked: NedoVatBake, surface: int, offset: int) -> ShaderMaterial:
	var material := ShaderMaterial.new()
	material.shader = SHADER
	material.set_shader_parameter(&"vat_positions", baked.positions)
	material.set_shader_parameter(&"vat_normals", baked.normals)
	material.set_shader_parameter(&"vat_width", baked.layout.x)
	material.set_shader_parameter(&"vat_rows", baked.layout.y)
	material.set_shader_parameter(&"vat_frames", baked.frames)
	material.set_shader_parameter(&"vat_fps", baked.fps)
	material.set_shader_parameter(&"vat_loop", baked.looping)
	material.set_shader_parameter(&"vat_vertex_offset", offset)
	var source := _materials[surface] if surface < _materials.size() else null
	if source is BaseMaterial3D:
		material.set_shader_parameter(&"albedo", source.albedo_color)
		material.set_shader_parameter(&"albedo_texture", source.albedo_texture)
		material.set_shader_parameter(&"uv_scale", Vector2(source.uv1_scale.x, source.uv1_scale.y))
		material.set_shader_parameter(&"uv_offset", Vector2(source.uv1_offset.x, source.uv1_offset.y))
		material.set_shader_parameter(&"roughness", source.roughness)
		material.set_shader_parameter(&"metallic", source.metallic)
	return material


## Writes `baked` into `folder` as `<name>_positions.res`, `<name>_normals.res`, `<name>_mesh.res`
## (the mesh with its materials) and `<name>.tscn` (a NedoVatPlayer showing it). Returns the
## scene's path, or "" (the error is printed).
static func save(baked: NedoVatBake, folder: String, name: String) -> String:
	DirAccess.make_dir_recursive_absolute(folder)
	var base := folder.path_join(name)
	var paths := [base + "_positions.res", base + "_normals.res", base + "_mesh.res"]
	var resources: Array[Resource] = [baked.positions, baked.normals, baked.mesh]
	for i in 3:
		var error := ResourceSaver.save(resources[i], paths[i])
		if error != OK:
			push_error("NedoVatBaker: could not save %s: %s" % [paths[i], error_string(error)])
			return ""
		resources[i].take_over_path(paths[i])
	var player := NedoVatPlayer.new()
	player.name = name.to_pascal_case()
	player.mesh = baked.mesh
	player.length = baked.frames / baked.fps
	var scene := PackedScene.new()
	var error := scene.pack(player)
	if error == OK:
		error = ResourceSaver.save(scene, base + ".tscn")
	player.free()
	if error != OK:
		push_error("NedoVatBaker: could not save %s.tscn: %s" % [base, error_string(error)])
		return ""
	return base + ".tscn"
