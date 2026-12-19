extends SceneTree
## Writes rigs/editor/sew_skirt.tscn (Phase 6 chunk 2): the four skirt panels of
## tools/examples/make_garments.py hanging apart round the dress form, with no stitches, for the
## seam tool to sew. Meshes and shapes are saved in the scene.
##   godot --headless --path project -s res://rigs/editor/make_sew_skirt.gd

const OUT := "res://rigs/editor/sew_skirt.tscn"

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	var scene := Node3D.new()
	scene.name = "SewSkirt"
	root.add_child(scene)

	var environment := Environment.new()
	environment.background_mode = Environment.BG_SKY
	environment.sky = Sky.new()
	environment.sky.sky_material = ProceduralSkyMaterial.new()
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	var world := WorldEnvironment.new()
	world.name = "WorldEnvironment"
	world.environment = environment
	_add(scene, world)
	var sun := DirectionalLight3D.new()
	sun.name = "Sun"
	sun.rotation = Vector3(-0.8, 0.5, 0)
	sun.shadow_enabled = true
	_add(scene, sun)
	var camera := Camera3D.new()
	camera.name = "Camera3D"
	camera.position = Vector3(0, 1.1, 2.2)
	camera.rotation = Vector3(-0.2, 0, 0)
	_add(scene, camera)

	var floor_body := StaticBody3D.new()
	floor_body.name = "Floor"
	_add(scene, floor_body)
	var floor_shape := CollisionShape3D.new()
	floor_shape.name = "Shape"
	floor_shape.shape = WorldBoundaryShape3D.new()
	_add(floor_body, floor_shape)
	var floor_mesh := MeshInstance3D.new()
	floor_mesh.name = "Mesh"
	floor_mesh.mesh = PlaneMesh.new()
	(floor_mesh.mesh as PlaneMesh).size = Vector2(4, 4)
	_add(floor_body, floor_mesh)

	var form := NedoGarment.add_mannequin(scene)
	form.name = "DressForm"
	for child in form.get_children():
		child.name = "Shape" if child is CollisionShape3D else "Mesh"
	_own(form, scene)

	var panels := NedoGarment.read("skirt_panels.json")
	var skirt := NedoCloth3D.new()
	skirt.name = "Skirt"
	skirt.cloth_mesh = NedoGarment.mesh(panels, NedoRigUtil.cloth_material(Color(0.75, 0.3, 0.35)))
	skirt.iterations = 8
	_add(scene, skirt)

	var packed := PackedScene.new()
	var error := packed.pack(scene)
	if error == OK:
		error = ResourceSaver.save(packed, OUT)
	print("%s: %s" % [OUT, error_string(error)])
	quit(0 if error == OK else 1)


func _add(parent: Node, child: Node) -> void:
	parent.add_child(child)
	child.owner = parent if parent.owner == null else parent.owner


func _own(node: Node, scene: Node) -> void:
	for child in node.get_children():
		child.owner = scene
		_own(child, scene)
	node.owner = scene
