extends SceneTree
## Phase 5 chunk 5: what the garment rig's cloth costs per tick (5 substeps of 1/300 s, 8
## iterations), wall time of a tick including the read back that waits for the GPU, on the GPU
## and CPU backends:
##   skirt sewing    the four stitched panels around the mannequin, the first 0.15 s (sewing)
##   skirt hanging   the same, from 0.5 s to 1 s (sewn, at rest on the hips)
##   panels alone    the same panels without stitches over the same first 0.15 s (falling)
##   tube            the flared tube with rest_from_uv, pinned at the waist, 0.5-1 s
##   godot --path project -s res://measure/garments.gd   (windowed: GPU)

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _tick_ms(cloth: NedoCloth3D, ticks: int) -> float:
	var start := Time.get_ticks_usec()
	for i in ticks:
		cloth.simulate_steps(5)
		cloth.get_simulated_positions()  # waits for the GPU
	return (Time.get_ticks_usec() - start) / 1000.0 / ticks


func _skirt(stitched: bool, backend: int) -> NedoCloth3D:
	var panels := NedoGarment.read("skirt_panels.json")
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = NedoGarment.mesh(panels)
	if stitched:
		cloth.stitches = NedoGarment.stitches(panels)
	cloth.iterations = 8
	cloth.backend = backend
	return cloth


func _run() -> void:
	var scene := Node3D.new()
	root.add_child(scene)
	NedoGarment.add_mannequin(scene)
	print("backend  skirt sewing  skirt hanging  panels alone  tube  (ms per tick)")
	for backend in [NedoDeformable3D.BACKEND_GPU, NedoDeformable3D.BACKEND_CPU]:
		var skirt := _skirt(true, backend)
		scene.add_child(skirt)
		skirt.simulate_steps(1)
		var sewing := _tick_ms(skirt, 9)
		skirt.simulate_steps(5 * 21)
		var hanging := _tick_ms(skirt, 30)
		var gap := skirt.get_max_stitch_gap()
		var intersections := skirt.count_self_intersections()
		skirt.free()
		var panels := _skirt(false, backend)
		scene.add_child(panels)
		panels.simulate_steps(1)
		var alone := _tick_ms(panels, 9)
		panels.free()
		var tube := NedoCloth3D.new()
		tube.cloth_mesh = NedoGarment.mesh(NedoGarment.read("flared_tube.json"))
		tube.rest_from_uv = true
		tube.iterations = 8
		tube.backend = backend
		tube.position = Vector3(1.0, 0, 0)
		scene.add_child(tube)
		tube.pin_vertices_in_box(AABB(Vector3(-1, 1.095, -1), Vector3(2, 0.01, 2)))
		tube.simulate_steps(150)
		var tube_ms := _tick_ms(tube, 30)
		tube.free()
		print(
			(
				"%-7s  %12.2f  %13.2f  %12.2f  %4.2f  (sewn gap %.1f mm, %d intersections)"
				% [
					"GPU" if backend == NedoDeformable3D.BACKEND_GPU else "CPU",
					sewing,
					hanging,
					alone,
					tube_ms,
					1000.0 * gap,
					intersections
				]
			)
		)
	quit()
