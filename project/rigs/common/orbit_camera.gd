class_name NedoOrbitCamera
extends Camera3D
## Orbit camera for rigs: right mouse drag orbits, wheel zooms, middle drag pans.

## Setting any of these moves the camera at once (also after it has entered the tree).
@export var target := Vector3(0, 0.3, 0):
	set(value):
		target = value
		_reapply()
@export var distance := 2.0:
	set(value):
		distance = value
		_reapply()
@export var yaw := 0.6:
	set(value):
		yaw = value
		_reapply()
@export var pitch := -0.45:
	set(value):
		pitch = value
		_reapply()


func _ready() -> void:
	_apply()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		var motion := event as InputEventMouseMotion
		if motion.button_mask & MOUSE_BUTTON_MASK_RIGHT:
			yaw -= motion.relative.x * 0.008
			pitch = clampf(pitch - motion.relative.y * 0.008, -1.5, 1.5)
			_apply()
		elif motion.button_mask & MOUSE_BUTTON_MASK_MIDDLE:
			var right := global_basis.x
			var up := global_basis.y
			target += (-right * motion.relative.x + up * motion.relative.y) * distance * 0.0015
			_apply()
	elif event is InputEventMouseButton and event.pressed:
		var button := event as InputEventMouseButton
		if button.button_index == MOUSE_BUTTON_WHEEL_UP:
			distance = maxf(0.2, distance * 0.9)
			_apply()
		elif button.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			distance = minf(20.0, distance * 1.1)
			_apply()


func _reapply() -> void:
	if is_inside_tree():
		_apply()


func _apply() -> void:
	var offset := Vector3(sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)) * distance
	look_at_from_position(target + offset, target)
