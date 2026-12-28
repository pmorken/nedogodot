extends NedoRig
## Phase 3 rig: a NedoSoftBody3D (set up in soft_drop.tscn, upstream's squishy-ball configuration)
## dropped onto the floor. 1-3 set Young's modulus to 30 / 100 / 300 kPa, 4 the Gel preset; Tab
## switches the body between the generated ball and box and the example meshes imported from
## Gmsh (.msh), TetGen (.node / .ele) and JSON files. D steps internal_damping through 0, 0.3, 1
## and 3 (shown in the HUD) and drops the body again.

const HELP := (
	"1 / 2 / 3: E = 30 / 100 / 300 kPa | 4: Gel preset | Tab: ball / box / torus .msh / torus"
	+ " .node / bracket .json | D: internal_damping 0 / 0.3 / 1 / 3 | Space: drop again"
)
const DAMPING := [0.0, 0.3, 1.0, 3.0]
const SHAPES := [
	"ball",
	"box",
	"res://rigs/assets/tet/torus.msh",
	"res://rigs/assets/tet/torus.ele",
	"res://rigs/assets/tet/bracket.json"
]

var _shape := 0
var _damping := 0

@onready var _body: NedoSoftBody3D = $Body


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_camera(self, Vector3(0, 0.25, 0), 1.3)
	NedoRigUtil.add_hud(self, HELP)


func _apply_shape() -> void:
	var source: String = SHAPES[_shape]
	if source == "ball":
		_body.shape = NedoSoftBody3D.SHAPE_BALL
	elif source == "box":
		_body.shape = NedoSoftBody3D.SHAPE_BOX
	else:
		_body.tet_mesh = NedoTetMesh.load_file(source)
		_body.shape = NedoSoftBody3D.SHAPE_TET_MESH
	_body.reset_simulation()


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_1:
			_body.young_modulus = 3.0e4
		KEY_2:
			_body.young_modulus = 1.0e5
		KEY_3:
			_body.young_modulus = 3.0e5
		KEY_4:
			_body.material_preset = NedoSoftBody3D.PRESET_GEL
		KEY_TAB:
			_shape = (_shape + 1) % SHAPES.size()
			_apply_shape()
		KEY_D:
			_damping = (_damping + 1) % DAMPING.size()
			_body.internal_damping = DAMPING[_damping]
			_body.reset_simulation()
		KEY_SPACE:
			_body.reset_simulation()
