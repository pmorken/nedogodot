extends SceneTree
## Phase 4 chunk 7: does the convergence gate change how soft_drop's ball behaves, beyond what any
## tiny perturbation does? (gate_drift.gd: the gate's trajectory drifts faster than 1-30 um nudges
## there.) Runs the variants of gate_drift.gd for DURATION and compares statistics, not
## trajectories: bounce apex heights and impact times, the squash at each impact, kinetic energy
## (the centroid's and the rest: rotation and wobble), the distance rolled, and the settle time.
## Velocities are finite differences of per-tick positions (every vertex weighs the same).
##   godot --path project -s res://measure/gate_plausibility.gd [-- --rig=soft_drop]

## [label, backend, convergence_tolerance, nudge seed (0: none), nudge (m)]
const VARIANTS := [
	["reference", NedoDeformable3D.BACKEND_GPU, 0.0, 0, 0.0],
	["nudge 1/1", NedoDeformable3D.BACKEND_GPU, 0.0, 1, 1.0e-6],
	["nudge 1/2", NedoDeformable3D.BACKEND_GPU, 0.0, 2, 1.0e-6],
	["nudge 1/3", NedoDeformable3D.BACKEND_GPU, 0.0, 3, 1.0e-6],
	["nudge 30/1", NedoDeformable3D.BACKEND_GPU, 0.0, 1, 3.0e-5],
	["nudge 30/2", NedoDeformable3D.BACKEND_GPU, 0.0, 2, 3.0e-5],
	["nudge 30/3", NedoDeformable3D.BACKEND_GPU, 0.0, 3, 3.0e-5],
	["cpu", NedoDeformable3D.BACKEND_CPU, 0.0, 0, 0.0],
	["gate 0.1", NedoDeformable3D.BACKEND_GPU, 0.1, 0, 0.0],
	["gate 0.25", NedoDeformable3D.BACKEND_GPU, 0.25, 0, 0.0],
	["gate 0.5", NedoDeformable3D.BACKEND_GPU, 0.5, 0, 0.0],
	["0.1 n30/1", NedoDeformable3D.BACKEND_GPU, 0.1, 1, 3.0e-5],
	["0.1 n30/2", NedoDeformable3D.BACKEND_GPU, 0.1, 2, 3.0e-5],
	["0.25 n30/1", NedoDeformable3D.BACKEND_GPU, 0.25, 1, 3.0e-5],
	["0.25 n30/2", NedoDeformable3D.BACKEND_GPU, 0.25, 2, 3.0e-5],
	["0.25 n30/3", NedoDeformable3D.BACKEND_GPU, 0.25, 3, 3.0e-5],
	["0.5 n30/1", NedoDeformable3D.BACKEND_GPU, 0.5, 1, 3.0e-5],
	["0.5 n30/2", NedoDeformable3D.BACKEND_GPU, 0.5, 2, 3.0e-5],
]
const DURATION := 600  # physics ticks (60 per second)
const BOUNCES := 4
## Settled: the mean vertex speed stays below this to the end.
const SETTLE_SPEED := 0.02
## An apex counts when the centroid rises this far above the floor contact height first.
const APEX_RISE := 0.002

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
	var rig_name := _arg("rig", "soft_drop")
	print(
		"%s: %d ticks; heights in mm above the resting centroid, times in s" % [rig_name, DURATION]
	)
	print(
		(
			"%-10s %-38s %-30s %-24s %-26s %7s %7s %5s"
			% [
				"variant",
				"apex heights",
				"impact times",
				"squash at impacts (%)",
				"KE c/rest (mJ/kg) @1,2,5 s",
				"rolled",
				"settle",
				"iters"
			]
		)
	)
	for variant in VARIANTS:
		var r: Dictionary = await _simulate(rig_name, variant)
		print(
			(
				"%-10s %-38s %-30s %-24s %-26s %5.0fmm %6.2fs %5.1f"
				% [
					variant[0],
					_list(r["apexes"], "%.1f"),
					_list(r["impacts"], "%.2f"),
					_list(r["squash"], "%.0f"),
					_list(r["energy"], "%.0f"),
					r["rolled"] * 1e3,
					r["settle"],
					r["iterations"]
				]
			)
		)
	quit()


func _list(values: Array, format: String) -> String:
	var parts := PackedStringArray()
	for v in values:
		parts.append(format % v)
	return " ".join(parts)


func _simulate(rig_name: String, variant: Array) -> Dictionary:
	var rig: Node = (load("res://rigs/%s.tscn" % rig_name) as PackedScene).instantiate()
	root.add_child(rig)
	var bodies := rig.find_children("*", "NedoDeformable3D", true, false)
	for node in bodies:
		var body := node as NedoDeformable3D
		body.backend = variant[1]
		body.convergence_tolerance = variant[2]
	for node in bodies:
		(node as NedoDeformable3D).simulate_steps(0)
	if variant[3] != 0:
		_nudge(bodies, variant)
	var dt := 1.0 / Engine.physics_ticks_per_second
	var previous := _positions(bodies)
	var rest_height := _extent_y(previous)
	var start := _centroid(previous)
	var heights := PackedFloat32Array()
	var extents := PackedFloat32Array()
	var speeds := PackedFloat32Array()
	var energy_c := PackedFloat32Array()
	var energy_rest := PackedFloat32Array()
	var iterations := 0.0
	var centroid := start
	for tick in DURATION:
		await physics_frame
		var now := _positions(bodies)
		var c := _centroid(now)
		var vc := (c - centroid) / dt
		var ke_total := 0.0
		var speed := 0.0
		for i in now.size():
			var v := (now[i] - previous[i]) / dt
			ke_total += 0.5 * v.length_squared()
			speed += v.length()
		ke_total /= now.size()
		var ke_c := 0.5 * vc.length_squared()
		heights.append(c.y)
		extents.append(_extent_y(now))
		speeds.append(speed / now.size())
		energy_c.append(ke_c)
		energy_rest.append(ke_total - ke_c)
		var s: Dictionary = (bodies[0] as NedoDeformable3D).get_last_step_stats()
		iterations += s.get("iterations_run", s.get("iterations", 0))
		previous = now
		centroid = c
	rig.queue_free()
	await process_frame
	return _summarise(
		heights,
		extents,
		speeds,
		energy_c,
		energy_rest,
		rest_height,
		Vector2(centroid.x - start.x, centroid.z - start.z).length(),
		iterations / DURATION,
		dt
	)


func _summarise(
	heights: PackedFloat32Array,
	extents: PackedFloat32Array,
	speeds: PackedFloat32Array,
	energy_c: PackedFloat32Array,
	energy_rest: PackedFloat32Array,
	rest_height: float,
	rolled: float,
	iterations: float,
	dt: float
) -> Dictionary:
	var resting := heights[heights.size() - 1]
	# Impacts: local minima of the centroid's height; apexes: maxima after an impact that rise
	# APEX_RISE above it.
	var impacts: Array = []
	var apexes: Array = []
	var squash: Array = []
	var falling := true
	var low := INF
	var low_tick := 0
	var high := -INF
	for t in range(1, heights.size()):
		var h := heights[t]
		if falling:
			if h < low:
				low = h
				low_tick = t
			elif h > low + APEX_RISE:
				falling = false
				high = h
				impacts.append(low_tick * dt)
				var squashed := INF
				for k in range(maxi(low_tick - 3, 0), mini(low_tick + 4, extents.size())):
					squashed = minf(squashed, extents[k])
				squash.append((1.0 - squashed / rest_height) * 100.0)
		else:
			if h > high:
				high = h
			elif h < high - APEX_RISE:
				falling = true
				apexes.append((high - resting) * 1e3)
				low = h
				low_tick = t
		if impacts.size() >= BOUNCES and apexes.size() >= BOUNCES:
			break
	var settle := 0.0
	for t in range(speeds.size() - 1, -1, -1):
		if speeds[t] > SETTLE_SPEED:
			settle = (t + 1) * dt
			break
	var energy: Array = []
	for second in [1, 2, 5]:
		var t := mini(int(second / dt) - 1, energy_c.size() - 1)
		energy.append(energy_c[t] * 1e3)
		energy.append(energy_rest[t] * 1e3)
	return {
		"apexes": apexes.slice(0, BOUNCES),
		"impacts": impacts.slice(0, BOUNCES),
		"squash": squash.slice(0, BOUNCES),
		"energy": energy,
		"rolled": rolled,
		"settle": settle,
		"iterations": iterations,
	}


func _positions(bodies: Array[Node]) -> PackedVector3Array:
	var all := PackedVector3Array()
	for node in bodies:
		all.append_array((node as NedoDeformable3D).get_simulated_positions())
	return all


func _centroid(points: PackedVector3Array) -> Vector3:
	var sum := Vector3()
	for p in points:
		sum += p
	return sum / maxi(points.size(), 1)


func _extent_y(points: PackedVector3Array) -> float:
	var lo := INF
	var hi := -INF
	for p in points:
		lo = minf(lo, p.y)
		hi = maxf(hi, p.y)
	return hi - lo


## Moves every vertex variant[4] metres in a random direction (seed variant[3]), before the first
## tick (set_simulated_positions zeroes the velocities and the solver's history, as they are then).
func _nudge(bodies: Array[Node], variant: Array) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = variant[3]
	for node in bodies:
		var body := node as NedoDeformable3D
		var positions := body.get_simulated_positions()
		for i in positions.size():
			var direction := Vector3(rng.randfn(), rng.randfn(), rng.randfn()).normalized()
			positions[i] += direction * float(variant[4])
		if not body.set_simulated_positions(positions):
			push_error("nudge failed on %s: %s" % [body.name, body.get_last_error()])
