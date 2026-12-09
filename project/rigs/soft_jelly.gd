extends NedoRig
## Phase 3 rig: three gel puddings (CylinderMesh shapes, embedded in tets) stuck to a plate. S
## shakes the plate side to side, Space gives it one sharp push. Left to right: 5 kPa, 15 kPa
## (the Gel preset) and 50 kPa; softer puddings wobble wider and slower. T shows the tets.

const HELP := "S: shake on / off | Space: push | T: show tets / meshes | R: reset"
const STIFFNESS := [5.0e3, 1.5e4, 5.0e4]
const COLORS := [
	Color(0.9, 0.15, 0.2, 0.8), Color(0.95, 0.6, 0.1, 0.8), Color(0.3, 0.75, 0.25, 0.8)
]
const HEIGHT := 0.1
const SHAKE_AMPLITUDE := 0.04
const SHAKE_HZ := 2.0
const PUSH_DISTANCE := 0.05
const PUSH_TIME := 0.08

var _plate: AnimatableBody3D
var _puddings: Array[NedoSoftBody3D] = []
var _shaking := false
var _time := 0.0
var _push_time := -1.0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_camera(self, Vector3(0, 0.12, 0), 0.9)
	NedoRigUtil.add_hud(self, HELP)

	_plate = AnimatableBody3D.new()
	_plate.name = "Plate"
	_plate.sync_to_physics = false
	_plate.position = Vector3(0, 0.03, 0)
	var visual := MeshInstance3D.new()
	var plate_mesh := CylinderMesh.new()
	plate_mesh.top_radius = 0.42
	plate_mesh.bottom_radius = 0.38
	plate_mesh.height = 0.02
	plate_mesh.material = NedoRigUtil.solid_material(Color(0.88, 0.88, 0.9))
	visual.mesh = plate_mesh
	visual.position = Vector3(0, -0.01, 0)
	_plate.add_child(visual)
	add_child(_plate)

	for i in STIFFNESS.size():
		var pudding := NedoSoftBody3D.new()
		pudding.name = "Pudding%d" % (i + 1)
		var mesh := CylinderMesh.new()
		mesh.top_radius = 0.055
		mesh.bottom_radius = 0.08
		mesh.height = HEIGHT
		mesh.radial_segments = 32
		mesh.rings = 3
		pudding.shape = NedoSoftBody3D.SHAPE_MESH
		pudding.source_mesh = mesh
		pudding.resolution = 6
		pudding.material_preset = NedoSoftBody3D.PRESET_GEL
		pudding.young_modulus = STIFFNESS[i]
		pudding.damping = 1.0
		pudding.collision_mask = 0  # stuck to the plate by its pinned base
		pudding.surface_material = _jelly_material(COLORS[i])
		pudding.position = Vector3(-0.22 + 0.22 * i, HEIGHT / 2, 0)
		_plate.add_child(pudding)  # pins follow the node, so the base moves with the plate
		pudding.pin_vertices_in_box(
			AABB(Vector3(-0.1, -HEIGHT / 2 - 0.002, -0.1), Vector3(0.2, 0.004, 0.2))
		)
		_puddings.append(pudding)


func _jelly_material(color: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	material.roughness = 0.08
	material.metallic_specular = 0.9
	material.rim_enabled = true
	material.rim = 0.4
	return material


func _physics_process(delta: float) -> void:
	_time += delta
	var x := 0.0
	if _shaking:
		x = SHAKE_AMPLITUDE * sin(TAU * SHAKE_HZ * _time)
	if _push_time >= 0.0:
		_push_time += delta
		# Out and back in PUSH_TIME each (a smooth step), then rest.
		var t := _push_time / PUSH_TIME
		x += PUSH_DISTANCE * (smoothstep(0.0, 1.0, t) - smoothstep(1.0, 2.0, t))
		if t > 2.0:
			_push_time = -1.0
	_plate.position.x = x


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_S:
			_shaking = not _shaking
			_time = 0.0
		KEY_SPACE:
			_push_time = 0.0
		KEY_T:
			for pudding in _puddings:
				pudding.show_tets = not pudding.show_tets
		KEY_R:
			_shaking = false
			_push_time = -1.0
			_plate.position.x = 0.0
			for pudding in _puddings:
				pudding.reset_simulation()
