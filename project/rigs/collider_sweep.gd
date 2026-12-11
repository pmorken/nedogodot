extends NedoRig
## Phase 4 rig: collider triangles in DAT (colliders_in_dat). Two curtains hang side by side: a
## 4 mm blade slides back and forth through the left one at mid-height, a paddle swings fast
## through the right one's lower part. With their triangles in DAT neither cuts the cloth: the
## curtain folds over the blade's edge and is carried along, the paddle slaps the curtain aside.
## D switches colliders_in_dat off: then only the contact planes act and both cut through. When the
## cloth cannot get out of the way (pinned above, pressed hard), the collider's DAT copy is held
## back and the HUD reports it ("held": more than 1 mm behind the collider). A collider glows while
## a curtain touches it (contact signals: collider_entered / collider_exited). Turning DAT back on
## while a collider pierces the cloth: it waits ("waiting") until the cloth has fallen free of it.

const HELP := "D: colliders in DAT on / off | S: speed | Space: reset"
const SPEEDS := [1.0, 2.0, 0.5]
const BLADE_HALF := Vector3(0.25, 0.002, 0.12)
const PADDLE_HALF := Vector3(0.2, 0.12, 0.01)

var _curtains: Array[NedoCloth3D] = []
var _blade: AnimatableBody3D
var _paddle: AnimatableBody3D
var _speed_index := 0
var _time := 0.0
var _touching := {}  # collider -> how many curtains touch it


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.7, 0), 2.1)
	camera.pitch = -0.35
	camera.yaw = -0.45
	NedoRigUtil.add_hud(self, HELP)
	for side in [-1.0, 1.0]:
		var plane := PlaneMesh.new()
		plane.orientation = PlaneMesh.FACE_Z
		plane.size = Vector2(0.8, 0.8)
		plane.subdivide_width = 31
		plane.subdivide_depth = 31
		plane.material = NedoRigUtil.cloth_material(
			Color(0.3, 0.55, 0.85) if side < 0.0 else Color(0.85, 0.45, 0.35)
		)
		var curtain := NedoCloth3D.new()
		curtain.name = "BladeCurtain" if side < 0.0 else "PaddleCurtain"
		curtain.cloth_mesh = plane
		curtain.iterations = 8
		curtain.position = Vector3(0.5 * side, 0.8, 0)
		curtain.pin_vertices_in_box(AABB(Vector3(-0.5, 0.39, -0.01), Vector3(1.0, 0.02, 0.02)))
		add_child(curtain)
		_curtains.append(curtain)
		curtain.collider_entered.connect(_on_contact.bind(1))
		curtain.collider_exited.connect(_on_contact.bind(-1))
	_blade = _collider("Blade", BLADE_HALF, Color(0.8, 0.8, 0.85))
	_paddle = _collider("Paddle", PADDLE_HALF, Color(0.95, 0.75, 0.3))
	_place(0.0)


func _on_contact(collider: Node3D, change: int) -> void:
	_touching[collider] = _touching.get(collider, 0) + change
	var mesh := collider.get_node_or_null("Mesh") as MeshInstance3D
	if mesh != null:
		var material := mesh.material_override as StandardMaterial3D
		material.emission_enabled = _touching[collider] > 0
		material.emission = material.albedo_color
		material.emission_energy_multiplier = 0.8


func _collider(collider_name: String, half: Vector3, color: Color) -> AnimatableBody3D:
	var body := AnimatableBody3D.new()
	body.name = collider_name
	body.sync_to_physics = false
	var collision := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = half * 2.0
	collision.shape = box
	body.add_child(collision)
	var mesh := MeshInstance3D.new()
	mesh.name = "Mesh"
	var box_mesh := BoxMesh.new()
	box_mesh.size = half * 2.0
	mesh.mesh = box_mesh
	mesh.material_override = NedoRigUtil.solid_material(color)
	body.add_child(mesh)
	add_child(body)
	return body


## The blade slides along z through the left curtain (peak 1.1 m/s at speed 1); the paddle swings
## +-60 degrees about a vertical axis beside the right curtain (tip up to about 1.6 m/s). Both start
## away from the cloth (one that crosses it waits outside DAT, without contact, until it is clear).
## Faster colliders move more than DAT's motion budget per substep, so the contacts are detected
## again more often (the cost grows with the speed).
func _place(t: float) -> void:
	var blade_z := -0.35 * cos(TAU * 0.5 * t)
	_blade.position = Vector3(-0.5, 0.65, blade_z)
	var angle := deg_to_rad(60.0) * cos(TAU * 0.6 * t)
	var pivot := Vector3(0.5, 0.55, 0.25)
	var arm := Vector3(0.0, 0.0, -PADDLE_HALF.x)
	_paddle.transform = Transform3D(
		Basis(Vector3.UP, angle + PI / 2.0), pivot + arm.rotated(Vector3.UP, angle)
	)


func _physics_process(delta: float) -> void:
	_time += delta * SPEEDS[_speed_index]
	_place(_time)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_D:
			for curtain in _curtains:
				curtain.colliders_in_dat = not curtain.colliders_in_dat
		KEY_S:
			_speed_index = (_speed_index + 1) % SPEEDS.size()
		KEY_SPACE:
			_time = 0.0
			_place(0.0)
			for curtain in _curtains:
				curtain.reset_simulation()
