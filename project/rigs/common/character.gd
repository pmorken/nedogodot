class_name NedoCharacter
extends Node3D
## The Phase 5 character: Quaternius's CC0 mannequin (rigs/assets/character/mannequin.glb, trimmed
## by tools/examples/trim_character.py; 1.83 m, a T-pose bind), given a feminine figure (bust,
## slimmer shoulders and arms, waist, hips) by tools/examples/shape_character.py (mannequin_f.glb),
## with a NedoSkinnedCollider3D on a proxy of its mesh (`proxy`: the body with each hand as a convex
## hull per bone, tools/examples/make_character_proxy.py), and the dress and short open vest of
## tools/examples/make_character_garments.py, fitted to its T-pose, sharing one solver, each
## attached to the body by its green band (the dress's top, the vest's collar). The character holds
## its T-pose for `dress_time` (the garments settle), then blends into its animation over
## `blend_time` and loops it. The character advances its animation in the physics process (its
## AnimationPlayer in manual mode), then turns the upper arms out by ARM_SPREAD, before the garments
## (its children) step, so that the collider's pose matches the tick; with `manual` (set before it
## enters the tree) nothing runs by itself: tick() advances the animation and the cloth by one physics
## tick, for tests that step without frames.

const DIR := "res://rigs/assets/character/"
const MODEL := DIR + "mannequin_f.glb"
const PROXY := DIR + "mannequin_f_collider.glb"
## The garments' grab_reach: a mouse drag pulls a garment with at most 0.4 times its weight. More
## (or no limit) stretches it against its band and the dancing body until the solver gives way
## (Phase 7: 7 of 16 drags failed unlimited, 5 at 5 cm, 2 at 2 cm, none at 1 cm). On the proxy,
## drags stepped tick by tick pass unlimited, but with real frames the dress dragged back through
## the body crosses it at 2 and 5 cm (20 and 27 crossings), not at 1 cm (PLAN, Phase 8 chunk 1).
const GRAB_REACH := 0.01
## Degrees each upper arm is turned out (about the body's forward axis) per animation, eased in over
## the blend. In the idle the right hand swings against the thigh (its proxy 1.5 mm in) twice a loop,
## and the skirt between them must cross one or the other; 3 degrees keep it clear. Not the jog,
## which ran worse with it (PLAN, Phase 8 chunk 2).
const ARM_SPREAD := {"Idle": 3.0}
## The garments' [substeps, iterations] per animation, set when it starts (the T-pose and the others:
## 5 substeps a 60 Hz tick, 8 iterations). The jog's thighs rise into the skirt at 6-8 m/s, faster
## than 5 substeps let the cloth move out of their way: their DAT copies were held behind the hem a
## third of the time, the drawn legs through it; at 10 substeps, 8 % (and for about the same GPU
## time a tick, with 5 iterations). More substeps for the slower animations cost 8 ms a tick and
## damp their swing (PLAN, Phase 9 chunk 2).
const SOLVER := {"Jog_Fwd": [10, 5]}
const DEFAULT_SOLVER := [0, 8]

var dress_time := 0.5
var blend_time := 1.0
var animation := "Dance"  # also in mannequin.glb: Idle, Walk, Jog_Fwd
var manual := false
## [substeps, iterations] per animation (SOLVER by default); a measure may change them before the
## animation starts.
var solver := SOLVER.duplicate()
var skeleton: Skeleton3D
var mesh_instance: MeshInstance3D
var proxy: MeshInstance3D  # hidden, under `skeleton`
var player: AnimationPlayer
var collider: NedoSkinnedCollider3D
var dress: NedoCloth3D
var vest: NedoCloth3D
var _time := 0.0
var _started := false
var _spread := 0.0  # degrees, now
var _arm_poses := {}  # upper arm bone: [its pose as animated, as spread]
var _mesh_surface: NedoSkinnedCollider3D  # the drawn mesh, skinned for mesh_crossings() only


## `with_vest` false: the dress alone. `garments`: the directory of dress.json and vest.json (finer
## ones written elsewhere by make_character_garments.py, for measures).
func _init(with_vest := true, backend := NedoDeformable3D.BACKEND_GPU, garments := DIR) -> void:
	var model: Node3D = load(MODEL).instantiate()
	model.name = "Mannequin"
	add_child(model)
	skeleton = model.find_children("*", "Skeleton3D")[0]
	mesh_instance = model.find_children("*", "MeshInstance3D")[0]
	player = model.get_node("AnimationPlayer")
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL

	# The proxy's mesh and skin under the character's skeleton, so the same pose drives it.
	var proxy_model: Node3D = load(PROXY).instantiate()
	var source: MeshInstance3D = proxy_model.find_children("*", "MeshInstance3D")[0]
	proxy = MeshInstance3D.new()
	proxy.name = "ColliderProxy"
	proxy.mesh = source.mesh
	proxy.skin = source.skin
	proxy.visible = false
	proxy_model.free()
	skeleton.add_child(proxy)
	proxy.skeleton = proxy.get_path_to(skeleton)

	collider = NedoSkinnedCollider3D.new()
	collider.name = "Collider"
	# Every bone collides, hands too (upstream leaves the hands out). Without the hands the arms'
	# surface is open at the wrists: cloth passing a hand meets the forearm's inside, whose contact
	# planes push it with a force growing with the square of the depth, and the optimizer's step runs
	# away (Phase 7 chunk 2: 20 blow-ups in 4 minutes of dance, none with the hands). The proxy keeps
	# the surface closed with an eighth of the hands' triangles (PLAN, Phase 8 chunk 1).
	add_child(collider)
	collider.mesh_instance = collider.get_path_to(proxy)

	dress = _garment(garments + "dress.json", Color(0.72, 0.22, 0.3), backend)
	dress.name = "Dress"
	if with_vest:
		vest = _garment(garments + "vest.json", Color(0.22, 0.36, 0.6), backend)
		vest.name = "Vest"


func _garment(path: String, color: Color, backend: int) -> NedoCloth3D:
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = NedoGarment.mesh(
		NedoGarment.read(path.get_file(), path.get_base_dir() + "/"),
		NedoRigUtil.cloth_material(color)
	)
	cloth.iterations = DEFAULT_SOLVER[1]
	cloth.grab_reach = GRAB_REACH
	cloth.backend = backend
	add_child(cloth)
	return cloth


## Collides with the character's own mesh instead of the proxy (for comparisons; before the first
## tick).
func use_full_mesh() -> void:
	collider.mesh_instance = collider.get_path_to(mesh_instance)


## The garments (the dress, then the vest if any).
func garments() -> Array[NedoCloth3D]:
	var out: Array[NedoCloth3D] = [dress]
	if vest != null:
		out.append(vest)
	return out


func _ready() -> void:
	if manual:
		set_physics_process(false)
	# Attach each garment's green vertices to the body where they are now (the T-pose).
	for cloth in garments():
		cloth.attach_to(collider)


func _physics_process(delta: float) -> void:
	_advance(delta)


func _animate(delta: float) -> void:
	_time += delta
	if not _started and _time >= dress_time:
		_started = true
		player.play("A_TPose")
		player.advance(0.0)
		player.play(animation, blend_time)
		_set_solver(solver.get(animation, DEFAULT_SOLVER))


# Each garment's substeps and iterations (only on a change: changing them rebuilds the solver).
func _set_solver(setting: Array) -> void:
	for cloth in garments():
		if cloth.substeps != setting[0]:
			cloth.substeps = setting[0]
		if cloth.iterations != setting[1]:
			cloth.iterations = setting[1]


# The animation by one tick (advance() moves a paused player too), then the arms' spread.
func _advance(delta: float) -> void:
	_animate(delta)
	if player.is_playing():
		player.advance(delta)
	_spread_arms(delta)


# Turns the upper arms out by ARM_SPREAD[animation] degrees, eased towards it at 3 degrees per
# `blend_time` (none in the T-pose). A pose the animation did not write this tick (paused) is still
# the spread one: the spread then applies to the pose it was made from, not on top of itself.
func _spread_arms(delta: float) -> void:
	var target: float = ARM_SPREAD.get(animation, 0.0) if _started else 0.0
	_spread = move_toward(_spread, target, 3.0 * delta / maxf(blend_time, 1e-6))
	for side in [["DEF-upper_arm.L", 1.0], ["DEF-upper_arm.R", -1.0]]:
		var bone := skeleton.find_bone(side[0])
		var pose := skeleton.get_bone_pose_rotation(bone)
		if _arm_poses.has(bone) and pose.is_equal_approx(_arm_poses[bone][1]):
			pose = _arm_poses[bone][0]
		if _spread == 0.0:
			skeleton.set_bone_pose_rotation(bone, pose)
			_arm_poses.erase(bone)
			continue
		var parent := skeleton.get_bone_global_pose(skeleton.get_bone_parent(bone)).basis
		var to_parent := parent.get_rotation_quaternion()
		var turn := Quaternion(Vector3.BACK, deg_to_rad(_spread) * side[1])
		var spread := to_parent.inverse() * turn * to_parent * pose
		skeleton.set_bone_pose_rotation(bone, spread)
		_arm_poses[bone] = [pose, spread]


## In `manual` mode: one physics tick of `delta` seconds (the animation, then the garments' solver).
func tick(delta := 1.0 / 60.0) -> bool:
	_advance(delta)
	var substeps := (
		dress.substeps if dress.substeps > 0 else maxi(1, roundi(delta / dress.time_step))
	)
	return dress.simulate_steps(substeps)


## For a character moving through the world: the garments move with the character's root (their
## motion_frame) and see only `scale` of its acceleration (NedoDeformable3D.inertia_scale; 1 sees
## all of it).
func set_inertia_scale(scale: float) -> void:
	for cloth in garments():
		cloth.motion_frame = NodePath("..")
		cloth.inertia_scale = scale


## Seconds since the character entered the tree or restarted (the T-pose, then the blend).
func elapsed() -> float:
	return _time


## The upper arms' spread now, in degrees (ARM_SPREAD, eased).
func arm_spread() -> float:
	return _spread


## Blends into another animation over `blend_time` (or sets the one to start after the T-pose).
func play(next: String) -> void:
	animation = next
	if _started:
		player.play(animation, blend_time)
		_set_solver(solver.get(animation, DEFAULT_SOLVER))


## Back to the T-pose, the garments as modelled; the animation starts again after `dress_time`.
func restart() -> void:
	player.stop()
	skeleton.reset_bone_poses()
	_time = 0.0
	_started = false
	_spread = 0.0
	_arm_poses.clear()
	collider.reset()
	_set_solver(DEFAULT_SOLVER)
	for cloth in garments():
		cloth.reset_simulation()


## Garment edges through the body's skinned surface and body edges through the garments.
func body_crossings() -> int:
	var vertices := collider.get_skinned_vertices()
	var triangles := collider.get_triangles()
	var out := 0
	for cloth in garments():
		out += cloth.count_collider_crossings(vertices, triangles)
	return out


## As body_crossings(), against the drawn mesh instead of the collider's proxy (the cloth lies on the
## proxy, whose hands stand up to 1 mm off the drawn ones and leave fingers up to 4.3 mm outside).
func mesh_crossings() -> int:
	if _mesh_surface == null:
		_mesh_surface = NedoSkinnedCollider3D.new()
		_mesh_surface.name = "MeshSurface"
		_mesh_surface.enabled = false
		_mesh_surface.collision_layer = 0
		add_child(_mesh_surface)
		_mesh_surface.mesh_instance = _mesh_surface.get_path_to(mesh_instance)
	var vertices := _mesh_surface.get_skinned_vertices()
	var triangles := _mesh_surface.get_triangles()
	var out := 0
	for cloth in garments():
		out += cloth.count_collider_crossings(vertices, triangles)
	return out


## Edges of one garment through the other's faces, both ways (0 without the vest).
func garment_crossings() -> int:
	if vest == null:
		return 0
	return dress.count_collider_crossings(
		vest.get_simulated_positions(), vest.get_simulated_faces()
	)


## Intersections within each garment.
func self_intersections() -> int:
	var out := 0
	for cloth in garments():
		out += cloth.count_self_intersections()
	return out
