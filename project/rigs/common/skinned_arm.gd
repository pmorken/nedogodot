class_name NedoSkinnedArm
extends Node3D
## A procedural skinned arm (no assets): a Skeleton3D of three bones along +X (upper arm from the
## shoulder at the origin, forearm from the elbow, hand from the wrist) and a capped tube skinned to
## them with smooth blends at the elbow and wrist, followed by a NedoSkinnedCollider3D. The Skin
## names its binds (bone lookup by name), as imported characters do.

const RADIUS := 0.045
const UPPER := 0.28
const FORE := 0.26
const HAND := 0.08
const LENGTH := UPPER + FORE + HAND
const SEGMENTS := 24
const RING_SPACING := 0.015
const BLEND := 0.04  # half width of the elbow blend (the wrist's is half that)

var skeleton: Skeleton3D
var mesh_instance: MeshInstance3D
var collider: NedoSkinnedCollider3D


func _init() -> void:
	skeleton = Skeleton3D.new()
	skeleton.name = "Skeleton"
	skeleton.add_bone("upper")
	skeleton.add_bone("fore")
	skeleton.set_bone_parent(1, 0)
	skeleton.set_bone_rest(1, Transform3D(Basis(), Vector3(UPPER, 0, 0)))
	skeleton.add_bone("hand")
	skeleton.set_bone_parent(2, 1)
	skeleton.set_bone_rest(2, Transform3D(Basis(), Vector3(FORE, 0, 0)))
	skeleton.reset_bone_poses()
	add_child(skeleton)

	var skin := Skin.new()
	skin.add_named_bind("upper", Transform3D())
	skin.add_named_bind("fore", Transform3D(Basis(), Vector3(-UPPER, 0, 0)))
	skin.add_named_bind("hand", Transform3D(Basis(), Vector3(-(UPPER + FORE), 0, 0)))
	mesh_instance = MeshInstance3D.new()
	mesh_instance.name = "Mesh"
	mesh_instance.mesh = build_mesh()
	mesh_instance.skin = skin
	mesh_instance.skeleton = NodePath("..")
	skeleton.add_child(mesh_instance)

	collider = NedoSkinnedCollider3D.new()
	collider.name = "Collider"
	collider.mesh_instance = NodePath("../Skeleton/Mesh")
	add_child(collider)


## Shoulder raise (about Z), elbow bend (about Z, towards +Y) and forearm twist (about X), radians.
func set_pose(shoulder: float, elbow: float, twist: float) -> void:
	skeleton.set_bone_pose_rotation(0, Quaternion(Vector3.BACK, shoulder))
	skeleton.set_bone_pose_rotation(
		1, Quaternion(Vector3.BACK, elbow) * Quaternion(Vector3.RIGHT, twist)
	)


## Weights of (upper, fore, hand) at distance `x` along the arm.
static func weights_at(x: float) -> Vector3:
	var elbow := smoothstep(UPPER - BLEND, UPPER + BLEND, x)
	var wrist := smoothstep(UPPER + FORE - BLEND * 0.5, UPPER + FORE + BLEND * 0.5, x)
	return Vector3(1.0 - elbow, elbow - wrist, wrist)


static func build_mesh() -> ArrayMesh:
	var points := PackedVector3Array()
	var normals := PackedVector3Array()
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	var indices := PackedInt32Array()
	var add := func(p: Vector3, n: Vector3) -> int:
		points.append(p)
		normals.append(n)
		var w := weights_at(p.x)
		bones.append_array([0, 1, 2, 0])
		weights.append_array([w.x, w.y, w.z, 0.0])
		return points.size() - 1
	var rings := int(ceil(LENGTH / RING_SPACING)) + 1
	for k in rings:
		var x := LENGTH if k == rings - 1 else LENGTH * k / (rings - 1)
		for j in SEGMENTS:
			var angle := TAU * j / SEGMENTS
			var n := Vector3(0, cos(angle), sin(angle))
			add.call(Vector3(x, 0, 0) + n * RADIUS, n)
	# Godot winds front faces clockwise seen from outside.
	for k in rings - 1:
		for j in SEGMENTS:
			var a := k * SEGMENTS + j
			var b := (k + 1) * SEGMENTS + j
			var c := (k + 1) * SEGMENTS + (j + 1) % SEGMENTS
			var d := k * SEGMENTS + (j + 1) % SEGMENTS
			indices.append_array([a, b, c, a, c, d])
	for end in [0.0, LENGTH]:
		var outward := Vector3.LEFT if end == 0.0 else Vector3.RIGHT
		var centre: int = add.call(Vector3(end, 0, 0), outward)
		var rim := PackedInt32Array()
		for j in SEGMENTS:
			var angle := TAU * j / SEGMENTS
			# Computed as the tube's end rings are, so that they weld exactly.
			rim.append(
				add.call(Vector3(end, 0, 0) + Vector3(0, cos(angle), sin(angle)) * RADIUS, outward)
			)
		for j in SEGMENTS:
			var a := rim[j]
			var d := rim[(j + 1) % SEGMENTS]
			indices.append_array([centre, a, d] if end == 0.0 else [centre, d, a])
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = points
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_BONES] = bones
	arrays[Mesh.ARRAY_WEIGHTS] = weights
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh
