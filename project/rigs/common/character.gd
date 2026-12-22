class_name NedoCharacter
extends Node3D
## The Phase 5 character: Quaternius's CC0 mannequin (rigs/assets/character/mannequin.glb, trimmed
## by tools/examples/trim_character.py; 1.83 m, a T-pose bind), given a feminine figure (bust,
## slimmer shoulders and arms, waist, hips) by tools/examples/shape_character.py (mannequin_f.glb),
## with a NedoSkinnedCollider3D on its mesh, and the dress and short open vest of
## tools/examples/make_character_garments.py, fitted to its T-pose, sharing one solver, each
## attached to the body by its green band (the dress's top, the vest's collar). The character holds
## its T-pose for `dress_time` (the garments settle), then blends into its animation over
## `blend_time` and loops it. Animations run in the physics process, so that the collider's pose
## matches the tick; with `manual` (set before it enters the tree) nothing runs by itself: tick()
## advances the animation and the cloth by one physics tick, for tests that step without frames.

const DIR := "res://rigs/assets/character/"
const MODEL := DIR + "mannequin_f.glb"
## The garments' grab_reach: a mouse drag pulls a garment with at most 0.4 times its weight. More
## (or no limit) stretches it against its band and the dancing body until the solver gives way
## (Phase 7: 7 of 16 drags failed unlimited, 5 at 5 cm, 2 at 2 cm, none at 1 cm).
const GRAB_REACH := 0.01

var dress_time := 0.5
var blend_time := 1.0
var animation := "Dance"  # also in mannequin.glb: Idle, Walk, Jog_Fwd (see the plan's findings)
var manual := false
var skeleton: Skeleton3D
var mesh_instance: MeshInstance3D
var player: AnimationPlayer
var collider: NedoSkinnedCollider3D
var dress: NedoCloth3D
var vest: NedoCloth3D
var _time := 0.0
var _started := false


## `with_vest` false: the dress alone.
func _init(with_vest := true, backend := NedoDeformable3D.BACKEND_GPU) -> void:
	var model: Node3D = load(MODEL).instantiate()
	model.name = "Mannequin"
	add_child(model)
	skeleton = model.find_children("*", "Skeleton3D")[0]
	mesh_instance = model.find_children("*", "MeshInstance3D")[0]
	player = model.get_node("AnimationPlayer")
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_PHYSICS

	collider = NedoSkinnedCollider3D.new()
	collider.name = "Collider"
	# Every bone collides, hands too (upstream leaves the hands out). Without the hands the arms'
	# surface is open at the wrists: cloth passing a hand meets the forearm's inside, whose contact
	# planes push it with a force growing with the square of the depth, and the optimizer's step runs
	# away (Phase 7 chunk 2: 20 blow-ups in 4 minutes of dance, none with the hands).
	add_child(collider)
	collider.mesh_instance = collider.get_path_to(mesh_instance)

	dress = _garment("dress.json", Color(0.72, 0.22, 0.3), backend)
	dress.name = "Dress"
	if with_vest:
		vest = _garment("vest.json", Color(0.22, 0.36, 0.6), backend)
		vest.name = "Vest"


func _garment(file: String, color: Color, backend: int) -> NedoCloth3D:
	var cloth := NedoCloth3D.new()
	cloth.cloth_mesh = NedoGarment.mesh(
		NedoGarment.read(file, DIR), NedoRigUtil.cloth_material(color)
	)
	cloth.iterations = 8
	cloth.grab_reach = GRAB_REACH
	cloth.backend = backend
	add_child(cloth)
	return cloth


## The garments (the dress, then the vest if any).
func garments() -> Array[NedoCloth3D]:
	var out: Array[NedoCloth3D] = [dress]
	if vest != null:
		out.append(vest)
	return out


func _ready() -> void:
	if manual:
		set_physics_process(false)
		player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	# Attach each garment's green vertices to the body where they are now (the T-pose).
	for cloth in garments():
		cloth.attach_to(collider)


func _physics_process(delta: float) -> void:
	_animate(delta)


func _animate(delta: float) -> void:
	_time += delta
	if not _started and _time >= dress_time:
		_started = true
		player.play("A_TPose")
		player.advance(0.0)
		player.play(animation, blend_time)


## In `manual` mode: one physics tick of `delta` seconds (the animation, then the garments' solver).
func tick(delta := 1.0 / 60.0) -> bool:
	_animate(delta)
	player.advance(delta)
	var substeps := (
		dress.substeps if dress.substeps > 0 else maxi(1, roundi(delta / dress.time_step))
	)
	return dress.simulate_steps(substeps)


## Back to the T-pose, the garments as modelled; the animation starts again after `dress_time`.
func restart() -> void:
	player.stop()
	skeleton.reset_bone_poses()
	_time = 0.0
	_started = false
	collider.reset()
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
