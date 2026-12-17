extends NedoRig
## Phase 5 rig: a skinned collider (NedoSkinnedCollider3D). A procedural arm (a Skeleton3D of upper
## arm, forearm and hand, a tube skinned to them) bends at the elbow up to 130 degrees, twists its
## forearm and raises its shoulder, inside a sleeve whose shoulder end is attached to the arm
## (attach_to: it follows the shoulder's raise). The collider skins its own copy of the arm every
## tick; the sleeve must slide over the moving arm and bunch in the crook of the elbow without going
## inside. The arm's triangles are in DAT, so not even a fast elbow cuts through the cloth (D turns
## that off: then contact planes alone hold the sleeve, and at speed x2 the elbow pokes through). A
## soft pad is attached hard to the back of the hand by its underside (stiffness 0: placed on the
## hand every substep, an object fixed to it) and jiggles as the hand swings.
## C cuts the animation (jumps half a cycle) and resets the collider, so the cloth is not swept
## across the jump; X turns the collider off (the sleeve falls through the arm, still attached at
## the shoulder).

const HELP := (
	"S: speed | P: pause | C: animation cut (reset) | X: collider on / off | D: DAT on / off"
	+ " | Space: restart"
)
const SPEEDS := [1.0, 2.0, 0.5]
const HEIGHT := 1.1
const CYCLE := 4.0  # seconds per elbow bend
const SLEEVE_GAP := 0.012
const SLEEVE_START := -0.01
const SLEEVE_END := NedoSkinnedArm.UPPER + NedoSkinnedArm.FORE - 0.02

var _arm: NedoSkinnedArm
var _sleeve: NedoCloth3D
var _pad: NedoSoftBody3D
var _speed_index := 0
var _paused := false
var _time := 0.0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0.3, HEIGHT, 0), 1.3)
	camera.pitch = -0.25
	camera.yaw = 0.35
	NedoRigUtil.add_hud(self, HELP)

	_arm = NedoSkinnedArm.new()
	_arm.name = "Arm"
	_arm.position = Vector3(0, HEIGHT, 0)
	_arm.mesh_instance.material_override = NedoRigUtil.solid_material(Color(0.85, 0.66, 0.55))
	add_child(_arm)

	# The sleeve: an open tube around the arm (a cylinder along local Y, turned to lie along +X),
	# its shoulder end attached to the arm.
	var length := SLEEVE_END - SLEEVE_START
	var tube := CylinderMesh.new()
	tube.top_radius = NedoSkinnedArm.RADIUS + SLEEVE_GAP
	tube.bottom_radius = tube.top_radius
	tube.height = length
	tube.radial_segments = 32
	tube.rings = int(length / 0.012)
	tube.cap_top = false
	tube.cap_bottom = false
	tube.material = NedoRigUtil.cloth_material(Color(0.3, 0.5, 0.8))
	_sleeve = NedoCloth3D.new()
	_sleeve.name = "Sleeve"
	_sleeve.cloth_mesh = tube
	_sleeve.iterations = 8
	_sleeve.position = Vector3(SLEEVE_START + length * 0.5, HEIGHT, 0)
	_sleeve.rotation = Vector3(0, 0, -PI / 2.0)  # local +Y along world +X
	add_child(_sleeve)
	_pose(0.0)
	var ring := PackedInt32Array()
	var positions := _sleeve.get_simulated_positions()
	for v in positions.size():
		if positions[v].x < SLEEVE_START + 0.005:
			ring.append(v)
	_sleeve.attach_to(_arm.collider, ring)

	# The pad: a soft block on the back of the hand, attached by its underside.
	_pad = NedoSoftBody3D.new()
	_pad.name = "Pad"
	_pad.shape = NedoSoftBody3D.SHAPE_BOX
	_pad.size = Vector3(0.06, 0.025, 0.05)
	_pad.resolution = 4
	_pad.material_preset = NedoSoftBody3D.PRESET_GEL
	_pad.surface_material = NedoRigUtil.solid_material(Color(0.9, 0.4, 0.3))
	_pad.share_solver = false  # its own solver (a soft body's settings differ from the sleeve's)
	# Small and attached: the CPU is cheaper than the GPU's fixed cost per dispatch, and DAT is not
	# needed (with the arm's 2,000 triangles in it a step would cost the pad more than twice as much).
	_pad.backend = NedoDeformable3D.BACKEND_CPU
	_pad.colliders_in_dat = false
	var hand := NedoSkinnedArm.UPPER + NedoSkinnedArm.FORE + NedoSkinnedArm.HAND * 0.5
	_pad.position = Vector3(hand, HEIGHT + NedoSkinnedArm.RADIUS + 0.0135, 0)
	add_child(_pad)
	var underside := PackedInt32Array()
	positions = _pad.get_simulated_positions()
	for v in positions.size():
		if positions[v].y < HEIGHT + NedoSkinnedArm.RADIUS + 0.002:
			underside.append(v)
	_pad.attach_to(_arm.collider, underside, 0.0)  # hard: fixed to the hand


## Elbow 0-130 degrees, forearm twist +-50, shoulder +-15, at time `t` (seconds at speed 1).
func _pose(t: float) -> void:
	var phase := TAU * t / CYCLE
	_arm.set_pose(
		deg_to_rad(15.0) * sin(phase * 0.5),
		deg_to_rad(65.0) * (1.0 - cos(phase)),
		deg_to_rad(50.0) * sin(phase * 0.7)
	)


func _physics_process(delta: float) -> void:
	if not _paused:
		_time += delta * SPEEDS[_speed_index]
	_pose(_time)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_S:
			_speed_index = (_speed_index + 1) % SPEEDS.size()
		KEY_P:
			_paused = not _paused
		KEY_C:
			_time += CYCLE * 0.5
			_arm.collider.reset()
		KEY_X:
			_arm.collider.enabled = not _arm.collider.enabled
		KEY_D:
			_sleeve.colliders_in_dat = not _sleeve.colliders_in_dat
		KEY_SPACE:
			_time = 0.0
			_pose(0.0)
			_arm.collider.reset()
			_sleeve.reset_simulation()
			_pad.reset_simulation()
