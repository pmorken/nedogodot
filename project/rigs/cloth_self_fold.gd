extends NedoRig
## Rig: a tall vertical sheet dropped onto the floor, so it buckles and piles up on itself.
## Stresses self-collision (DAT). Toggling self-collision off shows what it prevents.

const HELP := "T: toggle self-collision (off = layers may pass through each other)"

var _cloth: NedoCloth3D


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	NedoRigUtil.add_camera(self, Vector3(0, 0.25, 0), 1.6)
	NedoRigUtil.add_hud(self, HELP)

	var plane := PlaneMesh.new()
	plane.orientation = PlaneMesh.FACE_Z
	plane.size = Vector2(0.5, 1.0)
	plane.subdivide_width = 13
	plane.subdivide_depth = 27
	plane.material = NedoRigUtil.cloth_material(Color(0.3, 0.7, 0.4))
	_cloth = NedoCloth3D.new()
	_cloth.name = "Sheet"
	_cloth.cloth_mesh = plane
	_cloth.position = Vector3(0, 0.53, 0)
	_cloth.rotation_degrees = Vector3(6, 0, 0)  # lean so it folds one way
	_cloth.iterations = 8
	add_child(_cloth)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_T:
		_cloth.self_collision = not _cloth.self_collision
		print("self_collision = ", _cloth.self_collision)
