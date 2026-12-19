extends "res://tests/test_vat.gd"
## The VAT tests on the GPU backend (windowed), and the shader drawn: the baked mesh played at a
## frame (and half way between two) covers the same pixels as the recorded vertices drawn as a
## plain mesh.

const VIEW := Vector2i(256, 256)


## Pixels drawn (alpha) by `instance` seen from the test camera, in a viewport of its own.
func _mask(instance: GeometryInstance3D) -> PackedByteArray:
	var viewport := SubViewport.new()
	viewport.size = VIEW
	viewport.own_world_3d = true
	viewport.transparent_bg = true
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var camera := Camera3D.new()
	camera.position = Vector3(0.1, 1.0, 1.1)
	viewport.add_child(camera)
	var light := DirectionalLight3D.new()
	light.rotation = Vector3(-0.7, 0.4, 0)
	viewport.add_child(light)
	viewport.add_child(instance)
	add_to_tree(viewport)
	camera.look_at(Vector3(0.1, 1.0, -0.1))
	for i in 3:
		await RenderingServer.frame_post_draw
	var image := viewport.get_texture().get_image()
	var out := PackedByteArray()
	out.resize(VIEW.x * VIEW.y)
	for y in VIEW.y:
		for x in VIEW.x:
			out[y * VIEW.x + x] = 1 if image.get_pixel(x, y).a > 0.5 else 0
	return out


## Pixels in one mask but not the other, over the pixels in either.
func _difference(a: PackedByteArray, b: PackedByteArray) -> float:
	var either := 0
	var one := 0
	for i in a.size():
		if a[i] == 1 or b[i] == 1:
			either += 1
			if a[i] != b[i]:
				one += 1
	return float(one) / maxf(either, 1.0)


func _plain(arrays: Array, positions: PackedVector3Array, origin: Transform3D) -> MeshInstance3D:
	var copy := arrays.duplicate()
	copy[Mesh.ARRAY_VERTEX] = positions
	copy[Mesh.ARRAY_NORMAL] = null
	copy[Mesh.ARRAY_TANGENT] = null
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, copy)
	var material := StandardMaterial3D.new()
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	instance.transform = origin
	return instance


func test_the_shader_draws_the_recorded_frames() -> void:
	var cloth := _sheet()
	var baker := _bake(cloth, 20)
	var baked := baker.bake()
	var origin := cloth.global_transform
	baker.finish()
	var arrays := baked.mesh.surface_get_arrays(0)
	for case in [[7.0, 7, 7, 0.0], [7.5, 7, 8, 0.5]]:
		var player := NedoVatPlayer.new()
		player.mesh = baked.mesh
		player.playing = false
		player.transform = origin
		player.time = case[0] / baked.fps
		var expected := PackedVector3Array()
		for v in baker.positions[case[1]].size():
			expected.push_back(
				baker.positions[case[1]][v].lerp(baker.positions[case[2]][v], case[3])
			)
		var drawn := await _mask(player)
		var reference := await _mask(_plain(arrays, expected, origin))
		var covered := drawn.count(1)
		check(covered > 500, "frame %.1f is drawn: %d pixels" % [case[0], covered])
		var difference := _difference(drawn, reference)
		check(difference < 0.03, "frame %.1f as recorded: %.3f differ" % [case[0], difference])
	var first := await _mask(_plain(arrays, baker.positions[0], origin))
	var last := await _mask(_plain(arrays, baker.positions[19], origin))
	check(_difference(first, last) > 0.05, "the run moves enough to tell frames apart")
