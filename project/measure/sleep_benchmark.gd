extends SceneTree
## Phase 4 chunk 7: sleeping groups on the GPU. Runs rigs as they are (the GPU backend, real physics
## ticks) with can_sleep off and on, and reports after SETTLE ticks: the GPU time per tick summed over
## the awake solvers (a sleeping group does no GPU work), the share of measured ticks spent asleep
## and when it first fell asleep.
##   godot --path project -s res://measure/sleep_benchmark.gd [-- --rig=name]   (windowed: GPU)

## [rig, ticks to settle, ticks to measure]
const RIGS := [
	["soft_jelly", 600, 120],
	["soft_drop", 600, 120],
	["cloth_on_softbody", 600, 120],
	["cloth_drop_sphere", 600, 120],
	["cloth_layers", 600, 120],
	["cloth_self_fold", 600, 120],
	["cloth_hanging", 600, 120],
]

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
	print("rig                  can_sleep   GPU ms/tick   asleep   first asleep   intersections")
	for entry in RIGS:
		if only != "" and entry[0] != only:
			continue
		for can_sleep in [false, true]:
			var r: Dictionary = await _measure(entry[0], can_sleep, entry[1], entry[2])
			print(
				(
					"%-22s %5s %12.2f %7.0f%%   %10s   %8d"
					% [
						entry[0],
						str(can_sleep),
						r["gpu_ms"],
						r["asleep"] * 100.0,
						"%.1f s" % r["first"] if r["first"] >= 0.0 else "never",
						r["intersections"]
					]
				)
			)
	quit()


func _measure(rig_name: String, can_sleep: bool, settle: int, ticks: int) -> Dictionary:
	var rig: Node = (load("res://rigs/%s.tscn" % rig_name) as PackedScene).instantiate()
	root.add_child(rig)
	var bodies := rig.find_children("*", "NedoDeformable3D", true, false)
	for node in bodies:
		(node as NedoDeformable3D).can_sleep = can_sleep
	var first := -1.0
	var gpu_total := 0.0
	var asleep_ticks := 0
	var samples := 0
	for i in settle + ticks:
		await physics_frame
		var all_asleep := true
		var groups := {}
		for node in bodies:
			var body := node as NedoDeformable3D
			if not body.is_sleeping():
				all_asleep = false
			var s: Dictionary = body.get_last_step_stats()
			if s.has("group_id"):
				groups[s["group_id"]] = [s.get("gpu_ms", 0.0), body.is_sleeping()]
		if all_asleep and first < 0.0:
			first = i / float(Engine.physics_ticks_per_second)
		if i >= settle:
			samples += 1
			asleep_ticks += 1 if all_asleep else 0
			for g in groups.values():
				if not g[1]:
					gpu_total += g[0]
	var intersections := 0
	for node in bodies:
		intersections += (node as NedoDeformable3D).count_self_intersections()
	rig.queue_free()
	await process_frame
	return {
		"gpu_ms": gpu_total / maxi(samples, 1),
		"asleep": asleep_ticks / float(maxi(samples, 1)),
		"first": first,
		"intersections": intersections,
	}
