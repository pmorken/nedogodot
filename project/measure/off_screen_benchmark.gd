extends SceneTree
## Phase 4 chunk 7: the off-screen policy on the GPU. Runs rigs (the GPU backend, real physics ticks,
## can_sleep off) under each when_off_screen mode, turns the camera away after SETTLE ticks and
## reports the GPU time per tick summed over the running solvers while off screen, and the
## iterations they ran.
##   godot --path project -s res://measure/off_screen_benchmark.gd [-- --rig=name]   (windowed: GPU)

## [rig, ticks to settle, ticks to measure]
const RIGS := [
	["soft_jelly", 300, 180],
	["soft_drop", 300, 180],
	["cloth_on_softbody", 300, 180],
	["cloth_layers", 300, 180],
]
const MODES := {
	"Keep": NedoDeformable3D.OFF_SCREEN_KEEP,
	"Reduce 3": NedoDeformable3D.OFF_SCREEN_REDUCE,
	"Freeze": NedoDeformable3D.OFF_SCREEN_FREEZE,
}

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _arg(name: String, default: String) -> String:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--%s=" % name):
			return arg.trim_prefix("--%s=" % name)
	return default


func _run() -> void:
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	var only := _arg("rig", "")
	print("rig                  mode        GPU ms/tick   iterations   frozen")
	for entry in RIGS:
		if only != "" and entry[0] != only:
			continue
		for mode in MODES:
			var r: Dictionary = await _measure(entry[0], MODES[mode], entry[1], entry[2])
			print(
				(
					"%-20s %-10s %12.2f %12.1f %7.0f%%"
					% [entry[0], mode, r["gpu_ms"], r["iterations"], r["frozen"] * 100.0]
				)
			)
	quit()


func _measure(rig_name: String, mode: int, settle: int, ticks: int) -> Dictionary:
	var rig: Node = (load("res://rigs/%s.tscn" % rig_name) as PackedScene).instantiate()
	root.add_child(rig)
	var bodies := rig.find_children("*", "NedoDeformable3D", true, false)
	for node in bodies:
		(node as NedoDeformable3D).can_sleep = false
		(node as NedoDeformable3D).off_screen_iterations = 3
		(node as NedoDeformable3D).when_off_screen = mode
	var gpu_total := 0.0
	var iterations := 0.0
	var frozen_ticks := 0
	var samples := 0
	for i in settle + ticks:
		if i == settle:
			var camera := root.get_viewport().get_camera_3d()
			camera.global_rotate(Vector3.UP, PI)  # look away (the rig's camera script may not reset it)
		await physics_frame
		if i < settle + 30:  # the notifiers report a few frames late
			continue
		samples += 1
		var groups := {}
		var all_frozen := true
		for node in bodies:
			var s: Dictionary = (node as NedoDeformable3D).get_last_step_stats()
			if not s.get("frozen", false):
				all_frozen = false
			if s.has("group_id"):
				groups[s["group_id"]] = s
		frozen_ticks += 1 if all_frozen else 0
		for s in groups.values():
			if not s.get("frozen", false):
				gpu_total += s.get("gpu_ms", 0.0)
				iterations += s.get("iterations", 0) / float(groups.size())
	rig.queue_free()
	await process_frame
	return {
		"gpu_ms": gpu_total / maxi(samples, 1),
		"iterations": iterations / maxi(samples, 1),
		"frozen": frozen_ticks / float(maxi(samples, 1)),
	}
