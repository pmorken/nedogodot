extends SceneTree
## Phase 8 chunk 4: the Character Walk rig (the character walking round a circle in its dress and
## vest) with real frames on the GPU backend, per inertia scale and walking speed: GPU ms a tick
## (mean / max), the worst crossings (cloth with the body, between the garments, within them)
## sampled every 10 ticks, the body parts held back, and the garments' fastest vertex, over
## `seconds` (default 20) after the T-pose and the blend.
##   godot --path project -s res://measure/character_walk.gd [-- <seconds>]   (windowed: GPU)

const RIG := "res://rigs/character_walk.tscn"
const WAIT := 2.5  # the T-pose, the blend and up to speed
const RUNS := [[1.0, 0], [0.5, 0], [0.0, 0], [1.0, 2], [0.5, 2]]  # inertia scale, speed index

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	var args := OS.get_cmdline_user_args()
	var seconds := float(args[0]) if args.size() > 0 else 20.0
	print("inertia  speed m/s  GPU ms/tick (mean / max)  body  garments  self  held  fastest m/s")
	for run in RUNS:
		var rig: Node = (load(RIG) as PackedScene).instantiate()
		root.add_child(rig)
		var character: NedoCharacter = rig.get("_character")
		rig.set("_inertia_index", rig.INERTIA.find(run[0]))
		rig.set("_speed_index", run[1])
		character.set_inertia_scale(run[0])
		character.player.speed_scale = rig.SPEEDS[run[1]]
		for i in int(WAIT * 60):
			await physics_frame
		var total := 0.0
		var worst := 0.0
		var samples := 0
		var crossings := [0, 0, 0]
		var held := 0
		var fastest := 0.0
		for i in int(seconds * 60):
			await physics_frame
			var stats := character.dress.get_last_step_stats()
			if stats.has("gpu_ms"):
				total += stats["gpu_ms"]
				worst = maxf(worst, stats["gpu_ms"])
				samples += 1
			held = maxi(held, stats.get("held_colliders", 0))
			fastest = maxf(fastest, stats.get("max_speed", 0.0))
			if i % 10 == 9:
				crossings[0] = maxi(crossings[0], character.body_crossings())
				crossings[1] = maxi(crossings[1], character.garment_crossings())
				crossings[2] = maxi(crossings[2], character.self_intersections())
		print(
			(
				"%7.1f  %9.2f  %11.1f / %5.1f         %4d  %8d  %4d  %4d  %11.2f"
				% [
					run[0],
					rig.get("_speed"),
					total / maxi(samples, 1),
					worst,
					crossings[0],
					crossings[1],
					crossings[2],
					held,
					fastest,
				]
			)
		)
		rig.free()
		await process_frame
	quit()
