@tool
extends EditorPlugin
## nedogodot's editor tools, in a bar in the 3D view's toolbar while a NedoCloth3D or
## NedoSoftBody3D is selected.
## Drape (NedoDraper): Drape runs the edited scene's bodies in the editor against its colliders,
## Stop halts them, Keep makes where they are their starting shape (initial_positions, undoable) and
## Revert puts them back. Clear drops the selected body's starting shape.
## Seams (NedoSeams, NedoCloth3D only): with Sew on, click four border vertices (side A's start
## and end, then side B's start and end) to sew the two stretches together; click a seam's line to
## select it, then Flip (B the other way round) or Delete it (or press Delete). Esc drops the picks.
## Seams live in the cloth's metadata and set its stitches (undoable).
## Bake (NedoVatBaker): records the selected body over a run of the scene from its starting shape
## (seconds, frames per second, a crossfade for loops) and writes a vertex animation texture with a
## scene that plays it (NedoVatPlayer) into a folder; Stop cancels it.

## Picking radius in pixels.
const PICK_PIXELS := 12.0

## Seam tool state, read by the gizmo (editor/seam_gizmo.gd).
var sewing := false
var picks: Array[Vector3] = []
var hover := -1
var selected_seam := -1

var _bar: HBoxContainer
var _drape: Button
var _stop: Button
var _keep: Button
var _revert: Button
var _clear: Button
var _max_time: SpinBox
var _damping: SpinBox
var _sew: Button
var _flip: Button
var _delete: Button
var _bake: Button
var _bake_dialog: ConfirmationDialog
var _bake_seconds: SpinBox
var _bake_fps: SpinBox
var _bake_crossfade: SpinBox
var _bake_folder: LineEdit
var _bake_name: LineEdit
var _baker: NedoVatBaker  # while baking
var _bake_message := ""
var _status: Label
var _draper := NedoDraper.new()
var _selected: NedoDeformable3D
var _draped := false  # a drape has run and is waiting for Keep or Revert
var _gizmo: EditorNode3DGizmoPlugin
var _seams: NedoSeams  # of the selected cloth's mesh
var _seams_mesh: Mesh


func _enter_tree() -> void:
	_bar = HBoxContainer.new()
	_bar.add_child(VSeparator.new())
	_drape = _button("Drape", "Simulate the scene's bodies in the editor until they rest", _on_drape)
	_stop = _button("Stop", "Stop the drape where it is", _on_stop)
	_keep = _button("Keep", "Make where the bodies are their starting shape", _on_keep)
	_revert = _button("Revert", "Put the bodies back at their starting shape", _on_revert)
	_clear = _button(
		"Clear", "Drop the selected body's starting shape (back to its rest shape)", _on_clear
	)
	var label := Label.new()
	label.text = "Max s"
	_bar.add_child(label)
	_max_time = SpinBox.new()
	_max_time.min_value = 0.5
	_max_time.max_value = 120.0
	_max_time.step = 0.5
	_max_time.value = _draper.max_time
	_max_time.tooltip_text = "Simulated seconds after which the drape stops if the bodies have not come to rest"
	_bar.add_child(_max_time)
	label = Label.new()
	label.text = "Damping"
	_bar.add_child(label)
	_damping = SpinBox.new()
	_damping.min_value = 0.0
	_damping.max_value = 10.0
	_damping.step = 0.1
	_damping.value = _draper.damping
	_damping.tooltip_text = "Extra damping per second while draping (settles sooner; where the bodies rest stays the same)"
	_bar.add_child(_damping)
	_bar.add_child(VSeparator.new())
	_sew = _button(
		"Sew",
		"Click side A's start and end on the border, then side B's start and end, to sew them",
		_on_sew
	)
	_sew.toggle_mode = true
	_flip = _button("Flip", "Sew the selected seam's side B the other way round", _on_flip)
	_delete = _button("Delete", "Delete the selected seam", _on_delete)
	_bar.add_child(VSeparator.new())
	_bake = _button(
		"Bake...", "Record the selected body to a vertex animation texture", _on_bake_pressed
	)
	_build_bake_dialog()
	_status = Label.new()
	_bar.add_child(_status)
	add_control_to_container(CONTAINER_SPATIAL_EDITOR_MENU, _bar)
	_bar.hide()
	_gizmo = preload("seam_gizmo.gd").new()
	_gizmo.plugin = self
	add_node_3d_gizmo_plugin(_gizmo)
	scene_changed.connect(_on_scene_changed)
	set_process(false)
	_update()


func _exit_tree() -> void:
	_draper.revert()
	_end_bake()
	_bake_dialog.queue_free()
	scene_changed.disconnect(_on_scene_changed)
	remove_node_3d_gizmo_plugin(_gizmo)
	remove_control_from_container(CONTAINER_SPATIAL_EDITOR_MENU, _bar)
	_bar.queue_free()


func _handles(object: Object) -> bool:
	return object is NedoDeformable3D


func _edit(object: Object) -> void:
	var previous := seam_cloth()
	_selected = object as NedoDeformable3D
	if seam_cloth() != previous:
		_end_sewing()
		_seams = null
		if previous != null and is_instance_valid(previous):
			previous.update_gizmos()
	_redraw()
	_update()


func _make_visible(visible: bool) -> void:
	_bar.visible = visible or _draper.running or _draped or _baker != null
	if not visible:
		_end_sewing()


func _process(delta: float) -> void:
	if _baker != null:
		_bake_step()
		return
	if not _draper.running:
		set_process(false)
		return
	_draper.step(delta)
	_update()


func _button(text: String, tooltip: String, pressed: Callable) -> Button:
	var button := Button.new()
	button.text = text
	button.tooltip_text = tooltip
	button.flat = true
	button.pressed.connect(pressed)
	_bar.add_child(button)
	return button


# --- seams -----------------------------------------------------------------------------------


## The selected cloth (the seam tool's), or null.
func seam_cloth() -> NedoCloth3D:
	if _selected != null and is_instance_valid(_selected):
		return _selected as NedoCloth3D
	return null


## The selected cloth's borders, rebuilt when its mesh is another or has changed.
func seam_data() -> NedoSeams:
	var cloth := seam_cloth()
	if cloth == null or cloth.cloth_mesh == null:
		return null
	if _seams == null or _seams_mesh != cloth.cloth_mesh:
		if _seams_mesh != null and _seams_mesh.changed.is_connected(_on_mesh_changed):
			_seams_mesh.changed.disconnect(_on_mesh_changed)
		_seams_mesh = cloth.cloth_mesh
		_seams_mesh.changed.connect(_on_mesh_changed)
		_seams = NedoSeams.from_mesh(_seams_mesh)
	return _seams


func _on_mesh_changed() -> void:
	_seams = null
	_redraw()


func _seam_list() -> Array:
	var cloth := seam_cloth()
	return cloth.get_meta(NedoSeams.META, []).duplicate(true) if cloth != null else []


func _forward_3d_gui_input(camera: Camera3D, event: InputEvent) -> int:
	var cloth := seam_cloth()
	if cloth == null or not sewing or seam_data() == null:
		return AFTER_GUI_INPUT_PASS
	if event is InputEventMouseMotion:
		var nearest := _nearest_border_vertex(camera, cloth, event.position)
		if nearest != hover:
			hover = nearest
			_redraw()
		return AFTER_GUI_INPUT_PASS
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var vertex := _nearest_border_vertex(camera, cloth, event.position)
		if vertex >= 0:
			_pick(_seams.points[vertex])
		else:
			selected_seam = _nearest_seam(camera, cloth, event.position)
			_redraw()
			_update()
		return AFTER_GUI_INPUT_STOP
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_ESCAPE and not picks.is_empty():
			picks.clear()
			_redraw()
			_update()
			return AFTER_GUI_INPUT_STOP
		if event.keycode == KEY_DELETE and selected_seam >= 0:
			_on_delete()
			return AFTER_GUI_INPUT_STOP
	return AFTER_GUI_INPUT_PASS


func _nearest_border_vertex(camera: Camera3D, cloth: NedoCloth3D, at: Vector2) -> int:
	var best := -1
	var best_distance := PICK_PIXELS
	var xform := cloth.global_transform
	for v in _seams.points.size():
		if not _seams.is_on_border(v):
			continue
		var world := xform * _seams.points[v]
		if camera.is_position_behind(world):
			continue
		var d := camera.unproject_position(world).distance_to(at)
		if d < best_distance:
			best = v
			best_distance = d
	return best


## The seam with a stitch line within the picking radius, or -1.
func _nearest_seam(camera: Camera3D, cloth: NedoCloth3D, at: Vector2) -> int:
	var list := _seam_list()
	var best := -1
	var best_distance := PICK_PIXELS
	var xform := cloth.global_transform
	for i in list.size():
		var lines := _seams.stitches([list[i]])
		for k in range(0, lines.size(), 2):
			var a := camera.unproject_position(xform * lines[k])
			var b := camera.unproject_position(xform * lines[k + 1])
			var d := Geometry2D.get_closest_point_to_segment(at, a, b).distance_to(at)
			if d < best_distance:
				best = i
				best_distance = d
	return best


func _pick(point: Vector3) -> void:
	if picks.size() % 2 == 1 and _seams.border_path(picks[-1], point).is_empty():
		_status.text = "That vertex is not on the same border as the side's start"
		return
	picks.append(point)
	if picks.size() == 4:
		var list := _seam_list()
		list.append({"a": [picks[0], picks[1]], "b": [picks[2], picks[3]]})
		picks.clear()
		_set_seams(list, "Sew seam")
		selected_seam = list.size() - 1
	_redraw()
	_update()


func _set_seams(list: Array, action: String) -> void:
	var cloth := seam_cloth()
	var old: Array = cloth.get_meta(NedoSeams.META, [])
	var undo_redo := get_undo_redo()
	undo_redo.create_action(action)
	undo_redo.add_do_method(cloth, "set_meta", NedoSeams.META, list)
	undo_redo.add_do_property(cloth, "stitches", seam_data().stitches(list))
	undo_redo.add_undo_method(cloth, "set_meta", NedoSeams.META, old)
	undo_redo.add_undo_property(cloth, "stitches", cloth.stitches)
	undo_redo.add_do_method(self, "_redraw")
	undo_redo.add_undo_method(self, "_redraw")
	undo_redo.commit_action()


func _on_sew() -> void:
	sewing = _sew.button_pressed and seam_cloth() != null
	picks.clear()
	hover = -1
	_redraw()
	_update()


func _end_sewing() -> void:
	sewing = false
	picks.clear()
	hover = -1
	selected_seam = -1
	if _sew != null:
		_sew.set_pressed_no_signal(false)


func _on_flip() -> void:
	var list := _seam_list()
	if selected_seam < 0 or selected_seam >= list.size():
		return
	var ends: Array = list[selected_seam]["b"]
	list[selected_seam]["b"] = [ends[1], ends[0]]
	_set_seams(list, "Flip seam")
	_update()


func _on_delete() -> void:
	var list := _seam_list()
	if selected_seam < 0 or selected_seam >= list.size():
		return
	list.remove_at(selected_seam)
	selected_seam = -1
	_set_seams(list, "Delete seam")
	_update()


func _redraw() -> void:
	var cloth := seam_cloth()
	if cloth != null:
		cloth.update_gizmos()


# --- drape -----------------------------------------------------------------------------------


func _scene_bodies() -> Array:
	var out := []
	var root := get_editor_interface().get_edited_scene_root()
	if root == null:
		return out
	var stack: Array[Node] = [root]
	while not stack.is_empty():
		var node: Node = stack.pop_back()
		if node is NedoDeformable3D and node.simulating:
			out.append(node)
		stack.append_array(node.get_children())
	return out


func _on_drape() -> void:
	_end_sewing()
	_draper.revert()
	_draper.max_time = _max_time.value
	_draper.damping = _damping.value
	_draped = _draper.start(_scene_bodies())
	set_process(_draper.running)
	_redraw()
	_update()


func _on_stop() -> void:
	if _baker != null:
		_bake_message = "Bake cancelled"
		_end_bake()
	_draper.stop()
	_update()


# --- bake ------------------------------------------------------------------------------------


func _build_bake_dialog() -> void:
	_bake_dialog = ConfirmationDialog.new()
	_bake_dialog.title = "Bake to a vertex animation texture"
	_bake_dialog.ok_button_text = "Bake"
	var grid := GridContainer.new()
	grid.columns = 2
	_bake_seconds = _dialog_spin(grid, "Seconds", 0.1, 60.0, 0.1, 2.0)
	_bake_fps = _dialog_spin(grid, "Frames per second", 1.0, 120.0, 1.0, 30.0)
	_bake_crossfade = _dialog_spin(grid, "Loop crossfade (frames)", 0.0, 120.0, 1.0, 0.0)
	_bake_crossfade.tooltip_text = "Frames recorded past the end and blended into the start, so the bake loops (0: no loop)"
	_bake_folder = _dialog_line(grid, "Folder")
	_bake_name = _dialog_line(grid, "Name")
	_bake_dialog.add_child(grid)
	_bake_dialog.confirmed.connect(_on_bake_confirmed)
	get_editor_interface().get_base_control().add_child(_bake_dialog)


func _dialog_spin(
	grid: GridContainer, text: String, low: float, high: float, step: float, value: float
) -> SpinBox:
	var label := Label.new()
	label.text = text
	grid.add_child(label)
	var spin := SpinBox.new()
	spin.min_value = low
	spin.max_value = high
	spin.step = step
	spin.value = value
	grid.add_child(spin)
	return spin


func _dialog_line(grid: GridContainer, text: String) -> LineEdit:
	var label := Label.new()
	label.text = text
	grid.add_child(label)
	var line := LineEdit.new()
	line.custom_minimum_size.x = 320
	grid.add_child(line)
	return line


func _on_bake_pressed() -> void:
	if _selected == null:
		return
	var root := get_editor_interface().get_edited_scene_root()
	var folder := "res://"
	if root != null and root.scene_file_path != "":
		folder = root.scene_file_path.get_base_dir()
	var name := String(_selected.name).to_snake_case()
	_bake_folder.text = folder.path_join(name + "_vat")
	_bake_name.text = name
	_bake_dialog.popup_centered()


func _on_bake_confirmed() -> void:
	_end_sewing()
	_draper.revert()
	_draped = false
	_baker = NedoVatBaker.new()
	_baker.fps = _bake_fps.value
	_baker.crossfade = int(_bake_crossfade.value)
	var frames := maxi(2, roundi(_bake_seconds.value * _bake_fps.value))
	if not _baker.start(_selected, _scene_bodies(), frames):
		_bake_message = _baker.error
		_baker = null
	set_process(_baker != null)
	_update()


## One frame of the bake per editor frame; at the end, the files.
func _bake_step() -> void:
	_baker.step()
	if _baker.error != "":
		_bake_message = "Bake failed: " + _baker.error
		_end_bake()
	elif _baker.is_done():
		var baked := _baker.bake()
		var path := ""
		if baked != null:
			path = NedoVatBaker.save(baked, _bake_folder.text, _bake_name.text)
		if path != "":
			var size := baked.positions.get_size()
			_bake_message = (
				"Baked %d frames (%d x %d texels) to %s" % [baked.frames, size.x, size.y, path]
			)
			get_editor_interface().get_resource_filesystem().scan()
		else:
			_bake_message = "Bake failed: " + (_baker.error if baked == null else "could not save")
		_end_bake()
	_update()


func _end_bake() -> void:
	if _baker != null:
		_baker.finish()
		_baker = null
	set_process(_draper.running)


func _on_keep() -> void:
	_draper.keep(get_undo_redo())
	_draped = false
	_update()


func _on_revert() -> void:
	_draper.revert()
	_draped = false
	_update()


func _on_clear() -> void:
	if _selected == null or _selected.initial_positions.is_empty():
		return
	var undo_redo := get_undo_redo()
	undo_redo.create_action("Clear starting shape")
	undo_redo.add_do_property(_selected, "initial_positions", PackedVector3Array())
	undo_redo.add_undo_property(_selected, "initial_positions", _selected.initial_positions)
	undo_redo.commit_action()
	_update()


func _on_scene_changed(_root: Node) -> void:
	_draper.revert()
	_end_bake()
	_draped = false
	_end_sewing()
	set_process(false)
	_update()


func _update() -> void:
	var baking := _baker != null
	var running := _draper.running or baking
	_drape.disabled = running
	_stop.disabled = not running
	_keep.disabled = running or not _draped
	_revert.disabled = not (running or _draped)
	_clear.disabled = (
		running or _draped or _selected == null or _selected.initial_positions.is_empty()
	)
	var cloth := seam_cloth()
	var busy := running or _draped
	_sew.disabled = cloth == null or busy
	var has_seam := cloth != null and selected_seam >= 0 and selected_seam < _seam_list().size()
	_flip.disabled = not has_seam or busy
	_delete.disabled = not has_seam or busy
	_bake.disabled = _selected == null or busy
	var count := _draper.bodies.size()
	var bodies := "%d bod%s" % [count, "y" if count == 1 else "ies"]
	if baking:
		_status.text = "Baking: frame %d of %d" % [
			_baker.positions.size(), _baker.frames + _baker.crossfade
		]
	elif _bake_message != "":
		_status.text = _bake_message
		_bake_message = ""
	elif _draper.error != "":
		_status.text = _draper.error
	elif running:
		_status.text = "Draping %s: %.1f s" % [bodies, _draper.elapsed]
	elif _draped and _draper.resting:
		_status.text = "%s at rest after %.1f s: Keep or Revert" % [bodies, _draper.elapsed]
	elif _draped:
		_status.text = "%s stopped at %.1f s: Keep or Revert" % [bodies, _draper.elapsed]
	elif sewing:
		_status.text = _sewing_status(cloth)
	elif _selected != null and not _selected.initial_positions.is_empty():
		_status.text = "Starting shape: draped"
	else:
		_status.text = ""


func _sewing_status(cloth: NedoCloth3D) -> String:
	var steps := ["side A's start", "side A's end", "side B's start", "side B's end"]
	var text := "Click %s" % steps[picks.size()]
	var list := _seam_list()
	if list.is_empty() and not cloth.stitches.is_empty():
		text += " (replaces the cloth's %d stitches)" % (cloth.stitches.size() / 2)
	elif not list.is_empty():
		text += " | %d seam%s, %d stitches" % [list.size(), "" if list.size() == 1 else "s", cloth.stitches.size() / 2]
	if selected_seam >= 0:
		text += " | seam %d selected" % (selected_seam + 1)
	return text
