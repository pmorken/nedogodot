extends NedoRig
## Phase 3 rig: Godot primitive meshes (torus, capsule, sphere, prism) as gel NedoSoftBody3D Mesh
## shapes: each is voxelised into tets and drawn embedded in them. Holding F flattens every body
## onto the floor (keeping its volume) and holds it there with springs (set_attachments); releasing
## F lets it go. J twists and warps it (smoothly, so the surface never crosses itself); they spring back
## to their shape. T shows the tets instead of the meshes. The bodies share one solver, so they
## would collide: they stand far enough apart that a flattened body does not reach its neighbour
## (flattening one into another would leave them intersecting, and they could not recover).

const HELP := "F (hold): flatten | J: twist | T: show tets / meshes | Space: drop again"
## Stiffness of the springs that hold a flattened body (N/m per vertex).
const HOLD_STIFFNESS := 2000.0
const COLORS := [
	Color(0.85, 0.55, 0.3), Color(0.35, 0.6, 0.85), Color(0.5, 0.75, 0.4), Color(0.8, 0.4, 0.65)
]

var _bodies: Array[NedoSoftBody3D] = []
var _rng := RandomNumberGenerator.new()


func _ready() -> void:
	_rng.seed = 7
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_camera(self, Vector3(0, 0.12, 0), 2.1)
	NedoRigUtil.add_hud(self, HELP)

	var torus := TorusMesh.new()
	torus.inner_radius = 0.06
	torus.outer_radius = 0.14
	var capsule := CapsuleMesh.new()
	capsule.radius = 0.06
	capsule.height = 0.3
	var sphere := SphereMesh.new()
	sphere.radius = 0.1
	sphere.height = 0.2
	var prism := PrismMesh.new()
	prism.size = Vector3(0.22, 0.18, 0.12)
	var meshes: Array[PrimitiveMesh] = [torus, capsule, sphere, prism]
	var names := ["Torus", "Capsule", "Sphere", "Prism"]
	for i in meshes.size():
		var body := NedoSoftBody3D.new()
		body.name = names[i]
		body.shape = NedoSoftBody3D.SHAPE_MESH
		body.source_mesh = meshes[i]
		body.resolution = 6
		# Gel with damping 10: a flattened body stores a lot of elastic energy; undamped, it jumps
		# up to a metre away on release (physically right, but into its neighbours).
		body.material_preset = NedoSoftBody3D.PRESET_GEL
		body.damping = 10.0
		body.surface_material = NedoRigUtil.solid_material(COLORS[i])
		# 0.7 m apart: flattened, the torus and the capsule spread to about 0.55 m.
		body.position = Vector3(-1.05 + 0.7 * i, 0.25, 0)
		if i == 1:
			body.rotation = Vector3(0, 0, PI / 2)  # the capsule lies down
		add_child(body)
		_bodies.append(body)


## Squashes each body to 30% of its height and spreads it sideways to keep its volume (it is
## nearly incompressible: a flattening that lost volume would store enough energy to launch it).
func _flatten() -> void:
	var height_scale := 0.3
	var side_scale := 1.0 / sqrt(height_scale)
	for body in _bodies:
		var positions := body.get_simulated_positions()
		var centre := Vector3.ZERO
		var lowest := INF
		for p in positions:
			centre += p / positions.size()
			lowest = minf(lowest, p.y)
		for i in positions.size():
			var p := positions[i]
			positions[i] = Vector3(
				centre.x + (p.x - centre.x) * side_scale,
				0.003 + (p.y - lowest) * height_scale,
				centre.z + (p.z - centre.z) * side_scale
			)
		body.set_simulated_positions(positions)
		var vertices := PackedInt32Array()
		vertices.resize(positions.size())
		for i in positions.size():
			vertices[i] = i
		body.set_attachments(vertices, positions, HOLD_STIFFNESS)


func _let_go() -> void:
	for body in _bodies:
		body.clear_attachments()


## Twists each body by up to 90 degrees about the vertical through its centre and adds a smooth
## random warp: both are one-to-one, so no tet inverts and the surface does not cross itself.
func _twist() -> void:
	for body in _bodies:
		var positions := body.get_simulated_positions()
		var centre := Vector3.ZERO
		var lo := INF
		var hi := -INF
		for p in positions:
			centre += p / positions.size()
			lo = minf(lo, p.y)
			hi = maxf(hi, p.y)
		var wave := TAU / 0.2
		var amplitude := 0.6 / wave  # gradient below 1: the warp stays one-to-one
		var phase := Vector3(_rng.randf() * TAU, _rng.randf() * TAU, _rng.randf() * TAU)
		for i in positions.size():
			var p := positions[i] - centre
			var angle := PI / 2 * (positions[i].y - lo) / maxf(hi - lo, 1e-3)
			p = p.rotated(Vector3.UP, angle)
			p += (
				amplitude
				* Vector3(
					sin(wave * p.y + phase.x),
					0.5 * sin(wave * p.z + phase.y),
					sin(wave * p.x + phase.z)
				)
			)
			positions[i] = centre + p
		body.set_simulated_positions(positions)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if event is InputEventKey and not event.pressed and event.keycode == KEY_F:
		_let_go()
		return
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_F:
			_flatten()
		KEY_J:
			_twist()
		KEY_T:
			for body in _bodies:
				body.show_tets = not body.show_tets
		KEY_SPACE:
			_let_go()
			for body in _bodies:
				body.reset_simulation()
