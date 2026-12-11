extends NedoTestCase
## Contact signals: collider_entered / collider_exited and get_colliders_in_contact(). Two sheets in
## one shared solver fall onto two boxes; each reports only its own box, and loses it when the box
## is moved away. Headless on the CPU backend; tests/gpu/test_contact_signals_gpu.gd reruns them on
## the GPU, where the contacts arrive a frame or two late.

var _entered := {}  # sheet name -> Array of collider names
var _exited := {}


func _box(name: String, x: float) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.name = name
	var collision := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(0.3, 0.1, 0.3)
	collision.shape = box
	body.add_child(collision)
	body.position = Vector3(x, 0.0, 0.0)
	add_to_tree(body)
	return body


func _sheet(name: String, x: float) -> NedoCloth3D:
	var plane := PlaneMesh.new()
	plane.size = Vector2(0.2, 0.2)
	plane.subdivide_width = 8
	plane.subdivide_depth = 8
	var cloth := NedoCloth3D.new()
	cloth.name = name
	cloth.cloth_mesh = plane
	cloth.iterations = 6
	cloth.position = Vector3(x, 0.056, 0.0)  # 6 mm above the box: it settles without bouncing
	_entered[name] = []
	_exited[name] = []
	cloth.collider_entered.connect(
		func(node: Node3D) -> void: _entered[name].append(String(node.name))
	)
	cloth.collider_exited.connect(
		func(node: Node3D) -> void: _exited[name].append(String(node.name))
	)
	add_to_tree(cloth)
	return cloth


## Steps one tick at a time (on the GPU the contact counts are read back asynchronously).
func _run(sheets: Array, ticks: int) -> void:
	for i in ticks:
		for sheet in sheets:
			check(sheet.simulate_steps(1), sheet.get_last_error())
		RenderingServer.force_draw(false)


func _names(cloth: NedoCloth3D) -> Array:
	var out := []
	for node in cloth.get_colliders_in_contact():
		out.append(String(node.name))
	return out


func test_each_sheet_reports_the_box_it_lies_on() -> void:
	var left_box := _box("LeftBox", -0.3)
	_box("RightBox", 0.3)
	var left := _sheet("Left", -0.3)
	var right := _sheet("Right", 0.3)
	_run([left, right], 60)
	check_eq(
		left.get_last_step_stats().get("group_bodies", 0), 2, "the sheets should share a solver"
	)
	check_eq(_names(left), ["LeftBox"], "left sheet's colliders in contact")
	check_eq(_names(right), ["RightBox"], "right sheet's colliders in contact")
	check_eq(_entered["Left"], ["LeftBox"], "left sheet's collider_entered signals")
	check_eq(_entered["Right"], ["RightBox"], "right sheet's collider_entered signals")
	check_eq(_exited["Left"], [], "no collider_exited yet")

	# The left box is taken away: the sheet falls off it.
	left_box.position = Vector3(-0.3, -2.0, 0.0)
	_run([left, right], 30)
	check_eq(_names(left), [], "left sheet after its box left")
	check_eq(_exited["Left"], ["LeftBox"], "left sheet's collider_exited signals")
	check_eq(_names(right), ["RightBox"], "the right sheet still lies on its box")
	check_eq(_exited["Right"], [], "the right sheet lost nothing")
