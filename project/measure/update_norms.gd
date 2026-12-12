extends SceneTree
## Phase 4 chunk 7, "measure first": do the learned optimizer's updates shrink when bodies come to
## rest? Steps rigs on the CPU and prints, at checkpoints, the body's motion that step (largest and
## RMS vertex displacement) and each iteration's applied update (RMS / largest, over free vertices).
##   godot --headless --path project -s res://measure/update_norms.gd [-- --steps=600 --rig=name]
## Writes the full per-step series to user://nedo_update_norms.csv as well.

const RIGS := ["cloth_drop_sphere", "cloth_hanging", "cloth_on_softbody", "soft_drop", "soft_jelly"]
const CHECKPOINTS := [1, 10, 30, 60, 120, 240, 360, 480, 600, 900, 1200]
const CSV_PATH := "user://nedo_update_norms.csv"

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
		quit()
	return false


func _arg(name: String, default: String) -> String:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--%s=" % name):
			return arg.trim_prefix("--%s=" % name)
	return default


func _run() -> void:
	var steps := int(_arg("steps", "600"))
	var only := _arg("rig", "")
	var csv := FileAccess.open(CSV_PATH, FileAccess.WRITE)
	(
		csv
		. store_line(
			"rig,bodies,step,motion_max,motion_rms,iteration,update_rms,update_max,residual_rms,residual_max"
		)
	)
	for rig_name in RIGS:
		if only != "" and rig_name != only:
			continue
		var scene: PackedScene = load("res://rigs/%s.tscn" % rig_name)
		var rig := scene.instantiate()
		root.add_child(rig)
		var bodies: Array[NedoDeformable3D] = []
		for node in rig.find_children("*", "NedoDeformable3D", true, false):
			var body := node as NedoDeformable3D
			body.backend = NedoDeformable3D.BACKEND_CPU
			bodies.append(body)
		# Bodies sharing a solver step together: measure each group once, over all its bodies.
		var groups := {}
		for body in bodies:
			if body.get_last_step_stats().is_empty():
				body.simulate_steps(1)  # builds the group (and steps it once)
		for body in bodies:
			var group: int = body.get_last_step_stats().get("group_id", body.get_instance_id())
			if not groups.has(group):
				groups[group] = []
			groups[group].append(body)
		for group in groups:
			_measure(rig_name, groups[group], steps, csv)
		rig.free()
	csv.close()
	print("series: ", ProjectSettings.globalize_path(CSV_PATH))


func _positions(bodies: Array) -> PackedVector3Array:
	var all := PackedVector3Array()
	for body in bodies:
		all.append_array((body as NedoDeformable3D).get_simulated_positions())
	return all


func _measure(rig_name: String, bodies: Array, steps: int, csv: FileAccess) -> void:
	var first := bodies[0] as NedoDeformable3D
	var names := PackedStringArray()
	for body in bodies:
		names.append(body.name)
	var label := "+".join(names)
	var before := _positions(bodies)
	print("\n== %s / %s (%d vertices)" % [rig_name, label, before.size()])
	print("  step  motion max / rms (mm)   update RMS per iteration (um)   [largest, um]")
	for step in range(1, steps + 1):
		if not first.simulate_steps(1):
			print("  simulate_steps failed: ", first.get_last_error())
			return
		var after := _positions(bodies)
		var largest := 0.0
		var squares := 0.0
		for i in after.size():
			var d := after[i].distance_squared_to(before[i])
			largest = maxf(largest, d)
			squares += d
		var motion_max := sqrt(largest)
		var motion_rms := sqrt(squares / maxf(after.size(), 1))
		before = after
		var stats := first.get_last_step_stats()
		var rms: PackedFloat32Array = stats.get("update_rms", PackedFloat32Array())
		var peak: PackedFloat32Array = stats.get("update_max", PackedFloat32Array())
		var residual_rms: PackedFloat32Array = stats.get("residual_rms", PackedFloat32Array())
		var residual_max: PackedFloat32Array = stats.get("residual_max", PackedFloat32Array())
		for k in rms.size():
			csv.store_line(
				(
					"%s,%s,%d,%.9f,%.9f,%d,%.9f,%.9f,%.9f,%.9f"
					% [
						rig_name,
						label,
						step,
						motion_max,
						motion_rms,
						k,
						rms[k],
						peak[k],
						residual_rms[k],
						residual_max[k]
					]
				)
			)
		if step in CHECKPOINTS:
			var rms_text := PackedStringArray()
			var peak_text := PackedStringArray()
			for k in rms.size():
				rms_text.append("%.2f" % (rms[k] * 1e6))
				peak_text.append("%.1f" % (peak[k] * 1e6))
			print(
				(
					"  %4d  %8.4f / %8.4f   %s   [%s]"
					% [
						step,
						motion_max * 1e3,
						motion_rms * 1e3,
						" ".join(rms_text),
						" ".join(peak_text)
					]
				)
			)
