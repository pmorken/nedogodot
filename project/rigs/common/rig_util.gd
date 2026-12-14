class_name NedoRigUtil
extends RefCounted
## Builders shared by the manual test rigs.


static func add_environment(parent: Node) -> void:
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-50, -30, 0)
	light.shadow_enabled = true
	parent.add_child(light)
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.17, 0.18, 0.21)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.55, 0.57, 0.62)
	parent.add_child(env)


static func cloth_material(color: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.roughness = 0.85
	return material


static func solid_material(color: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	return material


## Static floor (world boundary for collision, 4 m box for visuals) at height y.
static func add_floor(parent: Node, y: float = 0.0) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.position = Vector3(0, y, 0)
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	body.add_child(shape)
	var visual := MeshInstance3D.new()
	var box := BoxMesh.new()
	box.size = Vector3(4, 0.02, 4)
	box.material = solid_material(Color(0.35, 0.36, 0.38))
	visual.mesh = box
	visual.position = Vector3(0, -0.01, 0)
	body.add_child(visual)
	# Hides what is behind the floor when occlusion culling is on (Project Settings > Rendering >
	# Occlusion Culling): meshes alone hide nothing, only occluders do.
	var occluder := OccluderInstance3D.new()
	var occluder_box := BoxOccluder3D.new()
	occluder_box.size = box.size
	occluder.occluder = occluder_box
	occluder.position = visual.position
	body.add_child(occluder)
	parent.add_child(body)
	return body


static func add_sphere(parent: Node, radius: float, origin: Vector3, kinematic := false) -> Node3D:
	var body: CollisionObject3D = AnimatableBody3D.new() if kinematic else StaticBody3D.new()
	body.position = origin
	var shape := CollisionShape3D.new()
	var sphere := SphereShape3D.new()
	sphere.radius = radius
	shape.shape = sphere
	body.add_child(shape)
	var visual := MeshInstance3D.new()
	var mesh := SphereMesh.new()
	mesh.radius = radius * 0.985  # draw slightly inside: cloth rests at the contact radius
	mesh.height = 2.0 * radius * 0.985
	mesh.material = solid_material(Color(0.75, 0.45, 0.3))
	visual.mesh = mesh
	body.add_child(visual)
	parent.add_child(body)
	return body


static func add_capsule(
	parent: Node, radius: float, height: float, origin: Vector3
) -> AnimatableBody3D:
	var body := AnimatableBody3D.new()
	body.sync_to_physics = false
	body.position = origin
	var shape := CollisionShape3D.new()
	var capsule := CapsuleShape3D.new()
	capsule.radius = radius
	capsule.height = height
	shape.shape = capsule
	body.add_child(shape)
	var visual := MeshInstance3D.new()
	var mesh := CapsuleMesh.new()
	mesh.radius = radius * 0.985
	mesh.height = height * 0.985
	mesh.material = solid_material(Color(0.35, 0.55, 0.8))
	visual.mesh = mesh
	body.add_child(visual)
	parent.add_child(body)
	return body


static func add_camera(parent: Node, target: Vector3, distance: float) -> NedoOrbitCamera:
	var camera := NedoOrbitCamera.new()
	camera.target = target
	camera.distance = distance
	parent.add_child(camera)
	# Every rig can grab its bodies with the left mouse button.
	var grabber := NedoGrabber.new()
	grabber.name = "Grabber"
	parent.add_child(grabber)
	return camera


static func add_hud(parent: Node, help: String) -> NedoClothHud:
	var hud := NedoClothHud.new()
	hud.help_text = help
	parent.add_child(hud)
	return hud
