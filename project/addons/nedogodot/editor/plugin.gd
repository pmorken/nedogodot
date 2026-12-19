@tool
extends EditorPlugin
## nedogodot's editor tools. While a NedoCloth3D or NedoSoftBody3D is selected, a bar in the 3D
## view's toolbar drapes the edited scene's bodies (NedoDraper): Drape runs them in the editor
## against the scene's colliders, Stop halts them, Keep makes where they are their starting shape
## (initial_positions, undoable) and Revert puts them back. Clear drops the selected body's
## starting shape.

var _bar: HBoxContainer
var _drape: Button
var _stop: Button
var _keep: Button
var _revert: Button
var _clear: Button
var _max_time: SpinBox
var _status: Label
var _draper := NedoDraper.new()
var _selected: NedoDeformable3D
var _draped := false  # a drape has run and is waiting for Keep or Revert


func _enter_tree() -> void:
	_bar = HBoxContainer.new()
	_bar.add_child(VSeparator.new())
	_drape = _button("Drape", "Simulate the scene's bodies in the editor until they rest", _on_drape)
	_stop = _button("Stop", "Stop the drape where it is", _on_stop)
	_keep = _button("Keep", "Make where the bodies are their starting shape", _on_keep)
	_revert = _button("Revert", "Put the bodies back at their starting shape", _on_revert)
	_clear = _button("Clear", "Drop the selected body's starting shape (back to its rest shape)", _on_clear)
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
	_status = Label.new()
	_bar.add_child(_status)
	add_control_to_container(CONTAINER_SPATIAL_EDITOR_MENU, _bar)
	_bar.hide()
	scene_changed.connect(_on_scene_changed)
	set_process(false)
	_update()


func _exit_tree() -> void:
	_draper.revert()
	scene_changed.disconnect(_on_scene_changed)
	remove_control_from_container(CONTAINER_SPATIAL_EDITOR_MENU, _bar)
	_bar.queue_free()


func _handles(object: Object) -> bool:
	return object is NedoDeformable3D


func _edit(object: Object) -> void:
	_selected = object as NedoDeformable3D
	_update()


func _make_visible(visible: bool) -> void:
	_bar.visible = visible or _draper.running or _draped


func _process(delta: float) -> void:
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
	_draper.revert()
	_draper.max_time = _max_time.value
	_draped = _draper.start(_scene_bodies())
	set_process(_draper.running)
	_update()


func _on_stop() -> void:
	_draper.stop()
	_update()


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
	_draped = false
	set_process(false)
	_update()


func _update() -> void:
	var running := _draper.running
	_drape.disabled = running
	_stop.disabled = not running
	_keep.disabled = running or not _draped
	_revert.disabled = not (running or _draped)
	_clear.disabled = running or _draped or _selected == null or _selected.initial_positions.is_empty()
	var count := _draper.bodies.size()
	var bodies := "%d bod%s" % [count, "y" if count == 1 else "ies"]
	if _draper.error != "":
		_status.text = _draper.error
	elif running:
		_status.text = "Draping %s: %.1f s" % [bodies, _draper.elapsed]
	elif _draped and _draper.resting:
		_status.text = "%s at rest after %.1f s: Keep or Revert" % [bodies, _draper.elapsed]
	elif _draped:
		_status.text = "%s stopped at %.1f s: Keep or Revert" % [bodies, _draper.elapsed]
	elif _selected != null and not _selected.initial_positions.is_empty():
		_status.text = "Starting shape: draped"
	else:
		_status.text = ""
