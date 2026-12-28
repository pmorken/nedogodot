extends SceneTree
## Phase 11 chunk 1: how much bodies bounce. A soft body (NedoSoftBody3D, GPU unless asked) dropped
## from rest onto the floor, onto a resting soft ball, or a sheet onto a sphere (cloth_drop_sphere),
## stepped with real frames: per bounce, the restitution (the square root of the centroid's apex
## over the one before, both above its resting height: rebound over impact speed), the first apex,
## and when the body settles (its mean vertex speed stays under 2 cm/s) and falls asleep. The
## `damped` cases (Phase 11 chunk 4) give the user notes' table of internal_damping; the `pile`
## cases (six balls in one heap, 15 s: settle and sleep are the whole pile's) and the `stiff
## contact` / `soft contact` ones (collider_stiffness against stiff, damped bodies) the exit's; the
## `contact damped` ones (chunk 6) collider_damping's. `run` is the mean of the iterations run per
## substep while the body is awake.
##   godot --path project -s res://measure/bounce.gd [-- <case label prefix>...] [cpu] (windowed:
##   GPU; every case by default, else those whose label starts with one of the prefixes)

const DURATION := 6.0  # simulated seconds
const BOUNCES := 3
## A rise of the centroid counts as a bounce once it is this far (m) above its resting height.
const APEX_MIN := 0.003
const SETTLE_SPEED := 0.02

## label: {shape (ball, box, ball_on_ball, pile, cloth), drop (m, the body's lowest point above what it
## falls on), young (Pa, 0: the default), substeps, iterations (0: the default), gate (-1: the
## default), collider_stiffness, collider_damping, damping (internal_damping), poisson (0: the
## default), duration (s, DURATION if absent)}
const CASES := [
	["ball 0.25 m", {"drop": 0.25}],
	["ball 0.5 m", {"drop": 0.5}],
	["ball 1 m", {"drop": 1.0}],
	["ball 30 kPa", {"drop": 0.5, "young": 3.0e4}],
	["ball 300 kPa", {"drop": 0.5, "young": 3.0e5}],
	["ball 1 MPa", {"drop": 0.5, "young": 1.0e6}],
	["ball 3 substeps", {"drop": 0.5, "substeps": 3}],
	["ball 10 substeps", {"drop": 0.5, "substeps": 10}],
	["ball 5 iterations", {"drop": 0.5, "iterations": 5}],
	["ball 20 iterations", {"drop": 0.5, "iterations": 20}],
	["ball gate 0", {"drop": 0.5, "gate": 0.0}],
	["ball gate 0.5", {"drop": 0.5, "gate": 0.5}],
	["ball stiff floor", {"drop": 0.5, "collider_stiffness": 1.0e5}],
	["box 0.5 m", {"drop": 0.5, "shape": "box"}],
	["ball on ball", {"drop": 0.3, "shape": "ball_on_ball"}],
	["cloth on sphere", {"shape": "cloth"}],
	["damped 0.1", {"drop": 0.5, "damping": 0.1}],
	["damped 0.3", {"drop": 0.5, "damping": 0.3}],
	["damped 1", {"drop": 0.5, "damping": 1.0}],
	["damped 3", {"drop": 0.5, "damping": 3.0}],
	["damped 10", {"drop": 0.5, "damping": 10.0}],
	["damped 0.3 from 0.25 m", {"drop": 0.25, "damping": 0.3}],
	["damped 0.3 from 1 m", {"drop": 1.0, "damping": 0.3}],
	["damped 1 from 0.25 m", {"drop": 0.25, "damping": 1.0}],
	["damped 1 from 1 m", {"drop": 1.0, "damping": 1.0}],
	["damped 3 from 1 m", {"drop": 1.0, "damping": 3.0}],
	["damped 0.3 30 kPa", {"drop": 0.5, "young": 3.0e4, "damping": 0.3}],
	["damped 0.3 1 MPa", {"drop": 0.5, "young": 1.0e6, "damping": 0.3}],
	["damped 1 30 kPa", {"drop": 0.5, "young": 3.0e4, "damping": 1.0}],
	["damped 1 1 MPa", {"drop": 0.5, "young": 1.0e6, "damping": 1.0}],
	["damped 0.3 box", {"drop": 0.5, "shape": "box", "damping": 0.3}],
	["damped 1 box", {"drop": 0.5, "shape": "box", "damping": 1.0}],
	["damped 3 30 kPa", {"drop": 0.5, "young": 3.0e4, "damping": 3.0}],
	["damped 3 1 MPa", {"drop": 0.5, "young": 1.0e6, "damping": 3.0}],
	["damped 3 1 MPa from 1 m", {"drop": 1.0, "young": 1.0e6, "damping": 3.0}],
	["damped 3 box", {"drop": 0.5, "shape": "box", "damping": 3.0}],
	["damped 10 1 MPa", {"drop": 0.5, "young": 1.0e6, "damping": 10.0}],
	["damped 10 1 MPa from 1 m", {"drop": 1.0, "young": 1.0e6, "damping": 10.0}],
	["damped 30 1 MPa", {"drop": 0.5, "young": 1.0e6, "damping": 30.0}],
	["damped 10 box", {"drop": 0.5, "shape": "box", "damping": 10.0}],
	[
		"stiff contact 3 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 3.0, "collider_stiffness": 1.0e5}
	],
	[
		"stiff contact 3 1 MPa from 1 m",
		{"drop": 1.0, "young": 1.0e6, "damping": 3.0, "collider_stiffness": 1.0e5}
	],
	[
		"stiff contact 10 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 10.0, "collider_stiffness": 1.0e5}
	],
	[
		"stiff contact 3 box",
		{"drop": 0.5, "shape": "box", "damping": 3.0, "collider_stiffness": 1.0e5}
	],
	["stiff contact 3", {"drop": 0.5, "damping": 3.0, "collider_stiffness": 1.0e5}],
	["stiff contact 1", {"drop": 0.5, "damping": 1.0, "collider_stiffness": 1.0e5}],
	[
		"soft contact 3 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 3.0, "collider_stiffness": 3.0e3}
	],
	["damped 1 on ball", {"drop": 0.3, "shape": "ball_on_ball", "damping": 1.0}],
	["pile", {"drop": 0.3, "shape": "pile", "duration": 15.0}],
	["pile damped 0.3", {"drop": 0.3, "shape": "pile", "damping": 0.3, "duration": 15.0}],
	["pile damped 1", {"drop": 0.3, "shape": "pile", "damping": 1.0, "duration": 15.0}],
	["pile damped 3", {"drop": 0.3, "shape": "pile", "damping": 3.0, "duration": 15.0}],
	[
		"contact damped 1 3 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 3.0, "collider_damping": 1.0}
	],
	[
		"contact damped 3 3 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 3.0, "collider_damping": 3.0}
	],
	[
		"contact damped 10 3 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 3.0, "collider_damping": 10.0}
	],
	[
		"contact damped 30 3 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 3.0, "collider_damping": 30.0}
	],
	[
		"contact damped 3 10 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 10.0, "collider_damping": 3.0}
	],
	[
		"contact damped 10 10 1 MPa",
		{"drop": 0.5, "young": 1.0e6, "damping": 10.0, "collider_damping": 10.0}
	],
	[
		"contact damped 10 10 1 MPa from 1 m",
		{"drop": 1.0, "young": 1.0e6, "damping": 10.0, "collider_damping": 10.0}
	],
	[
		"contact damped 10 3 rubber",
		{"drop": 0.5, "young": 1.0e6, "poisson": 0.45, "damping": 3.0, "collider_damping": 10.0}
	],
	[
		"contact damped 10 10 rubber",
		{"drop": 0.5, "young": 1.0e6, "poisson": 0.45, "damping": 10.0, "collider_damping": 10.0}
	],
	[
		"contact damped 30 10 rubber",
		{"drop": 0.5, "young": 1.0e6, "poisson": 0.45, "damping": 10.0, "collider_damping": 30.0}
	],
	[
		"contact damped 10 3 box",
		{"drop": 0.5, "shape": "box", "damping": 3.0, "collider_damping": 10.0}
	],
	["contact damped 10 3", {"drop": 0.5, "damping": 3.0, "collider_damping": 10.0}],
	["contact damped 10 1", {"drop": 0.5, "damping": 1.0, "collider_damping": 10.0}],
	["contact damped 10 0.3", {"drop": 0.5, "damping": 0.3, "collider_damping": 10.0}],
	["contact damped 10 0", {"drop": 0.5, "collider_damping": 10.0}],
	[
		"contact damped 3 pile 3",
		{"drop": 0.3, "shape": "pile", "damping": 3.0, "collider_damping": 3.0, "duration": 15.0}
	],
	[
		"contact damped 10 pile 3",
		{"drop": 0.3, "shape": "pile", "damping": 3.0, "collider_damping": 10.0, "duration": 15.0}
	],
]

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	var args := Array(OS.get_cmdline_user_args())
	var backend := NedoDeformable3D.BACKEND_GPU
	if args.has("cpu"):
		backend = NedoDeformable3D.BACKEND_CPU
		args.erase("cpu")
	var camera := Camera3D.new()
	camera.position = Vector3(0, 0.5, 2.5)
	root.add_child(camera)
	print(
		(
			"%-20s %8s %6s %5s %6s %-22s %9s %7s %7s %5s"
			% [
				"case",
				"E (kPa)",
				"steps",
				"iters",
				"gate",
				"restitution",
				"apex (mm)",
				"settle",
				"asleep",
				"run"
			]
		)
	)
	for case in CASES:
		if (
			not args.is_empty()
			and not args.any(func(a: String) -> bool: return case[0].begins_with(a))
		):
			continue
		var r := await _simulate(case[1], backend)
		print(
			(
				"%-20s %8s %6d %5d %6.2f %-22s %9.1f %6.2fs %6s %5.1f"
				% [
					case[0],
					"-" if r["young"] == 0.0 else "%.0f" % (r["young"] / 1e3),
					r["substeps"],
					r["iterations"],
					r["gate"],
					" ".join(r["restitution"].map(func(e: float) -> String: return "%.3f" % e)),
					r["apex"] * 1e3,
					r["settle"],
					"-" if r["asleep"] < 0.0 else "%.2fs" % r["asleep"],
					r["iterations_run"],
				]
			)
		)
	quit()


func _simulate(setup: Dictionary, backend: int) -> Dictionary:
	var scene := Node3D.new()
	root.add_child(scene)
	var shape: String = setup.get("shape", "ball")
	var body: NedoDeformable3D
	if shape == "cloth":
		var rig: Node = (load("res://rigs/cloth_drop_sphere.tscn") as PackedScene).instantiate()
		scene.add_child(rig)
		body = rig.get_node("Cloth") as NedoDeformable3D
	else:
		NedoRigUtil.add_floor(scene)
		var drop: float = setup.get("drop", 0.5)
		var soft := _soft_body(shape, setup)
		var base := 0.0
		if shape == "pile":
			# Four balls just above the floor in a square, a fifth dropped onto their middle and a
			# sixth onto it: one solver. The bounces are the top ball's; settle and sleep the pile's.
			for corner in [Vector2(-1, -1), Vector2(1, -1), Vector2(-1, 1), Vector2(1, 1)]:
				var under := _soft_body("ball", setup)
				under.position = Vector3(0.16 * corner.x, under.radius + 0.01, 0.16 * corner.y)
				scene.add_child(under)
			var middle := _soft_body("ball", setup)
			middle.position = Vector3(0, 2.0 * middle.radius + 0.12 + middle.radius, 0)
			scene.add_child(middle)
			base = middle.position.y + middle.radius
		elif shape == "ball_on_ball":
			var lower := _soft_body("ball", setup)
			lower.position = Vector3(0, lower.radius, 0)
			scene.add_child(lower)
			base = 2.0 * lower.radius
		var half: float = soft.size.y / 2.0 if shape == "box" else soft.radius
		soft.position = Vector3(0, base + drop + half, 0)
		scene.add_child(soft)
		body = soft
	for node in scene.find_children("*", "NedoDeformable3D", true, false):
		var b := node as NedoDeformable3D
		b.backend = backend
		if setup.has("substeps"):
			b.time_step = 1.0 / (60.0 * setup["substeps"])
		if setup.get("iterations", 0) > 0:
			b.iterations = setup["iterations"]
		if setup.get("gate", -1.0) >= 0.0:
			b.convergence_tolerance = setup["gate"]
		if setup.has("collider_stiffness"):
			b.collider_stiffness = setup["collider_stiffness"]
		b.collider_damping = setup.get("collider_damping", 0.0)
	# What settles and sleeps: the pile's every body, else the dropped one.
	var watched: Array[NedoDeformable3D] = [body]
	if shape == "pile":
		watched.assign(scene.find_children("*", "NedoDeformable3D", true, false))
	var dt := 1.0 / Engine.physics_ticks_per_second
	await physics_frame
	var previous := _positions(watched)
	var heights := PackedFloat32Array()
	var speeds := PackedFloat32Array()
	var asleep := -1.0
	var iterations := 0.0
	var awake_ticks := 0
	var ticks := int(setup.get("duration", DURATION) / dt)
	for tick in ticks:
		await physics_frame
		var now := _positions(watched)
		heights.append(_centroid(body.get_simulated_positions()).y)
		var speed := 0.0
		for i in now.size():
			speed += (now[i] - previous[i]).length() / dt
		speeds.append(speed / maxi(now.size(), 1))
		var all_asleep := watched.all(func(b: NedoDeformable3D) -> bool: return b.is_sleeping())
		if asleep < 0.0 and all_asleep:
			asleep = (tick + 1) * dt
		if not all_asleep:  # asleep, the stats repeat its last step's
			var stats := body.get_last_step_stats()
			iterations += stats.get("iterations_run", stats.get("iterations", 0))
			awake_ticks += 1
		previous = now

	var out := _bounces(heights)
	out["settle"] = 0.0
	for t in range(speeds.size() - 1, -1, -1):
		if speeds[t] > SETTLE_SPEED:
			out["settle"] = (t + 1) * dt
			break
	out["asleep"] = asleep
	out["young"] = setup.get("young", 0.0)
	out["substeps"] = roundi(dt / body.time_step)
	out["iterations"] = body.iterations
	out["gate"] = body.convergence_tolerance
	out["iterations_run"] = iterations / maxi(awake_ticks, 1)  # per awake tick
	scene.queue_free()
	await process_frame
	return out


func _positions(bodies: Array[NedoDeformable3D]) -> PackedVector3Array:
	var out := PackedVector3Array()
	for b in bodies:
		out.append_array(b.get_simulated_positions())
	return out


func _soft_body(shape: String, setup: Dictionary) -> NedoSoftBody3D:
	var soft := NedoSoftBody3D.new()
	soft.shape = NedoSoftBody3D.SHAPE_BOX if shape == "box" else NedoSoftBody3D.SHAPE_BALL
	if setup.get("young", 0.0) > 0.0:
		soft.young_modulus = setup["young"]
	if setup.get("poisson", 0.0) > 0.0:
		soft.poisson_ratio = setup["poisson"]
	soft.internal_damping = setup.get("damping", 0.0)
	return soft


## Restitution per bounce from the centroid's heights above its resting height (where it ends):
## sqrt(apex / previous apex), the drop's start the first; an apex is the highest point between
## two dips below the resting height + APEX_MIN (lower rises are wobble in contact, not bounces).
func _bounces(heights: PackedFloat32Array) -> Dictionary:
	var resting := heights[heights.size() - 1]
	var previous := heights[0] - resting
	var restitution: Array = []
	var apexes: Array = []
	var peak := 0.0
	var airborne := false
	for h in heights:
		var above := h - resting
		if not airborne:
			peak = minf(peak, above)  # the lowest point since the last apex
			if above > APEX_MIN and peak < 0.0:
				airborne = true
				peak = above
		else:
			peak = maxf(peak, above)
			if above < APEX_MIN:
				airborne = false
				apexes.append(peak)
				restitution.append(sqrt(maxf(peak, 0.0) / previous))
				previous = peak
				peak = 0.0
				if restitution.size() >= BOUNCES:
					break
	return {"restitution": restitution, "apex": apexes[0] if not apexes.is_empty() else 0.0}


func _centroid(points: PackedVector3Array) -> Vector3:
	var sum := Vector3()
	for p in points:
		sum += p
	return sum / maxi(points.size(), 1)
