extends NedoRig
## Phase 3 rig: the CPU solver on volumetric (tet) bodies, before the NedoSoftBody3D node exists.
## NedoTetDemo runs preset scenes (upstream's beam, squishy-ball and teapot configurations where they
## exist); this rig draws the surface and reports what the solver does. The ball scenes run slower
## than real time on the CPU (the HUD shows the factor); the GPU port comes in chunk 5.

const HELP := (
	"1-6: scene | Space: restart | Up / Down: ball resolution | [ / ]: Young's modulus / x2"
	+ " | P: pause | Esc: back"
)
const SCENES := [
	"beam_stiffness", "beam_mass", "ball_drop", "flat_recover", "jitter_recover", "hanging"
]
## Camera target, distance, yaw and pitch per scene (the beams and the column from the side).
const VIEWS := {
	"beam_stiffness": [Vector3(0.2, -0.1, 0.025), 0.8, 0.15, -0.1],
	"beam_mass": [Vector3(0.025, -0.2, 0.025), 0.8, 0.3, -0.1],
	"ball_drop": [Vector3(0, 0.3, 0), 1.4, 0.6, -0.35],
	"flat_recover": [Vector3(0, 0.15, 0), 0.6, 0.6, -0.45],
	"jitter_recover": [Vector3(0, 0.15, 0), 0.6, 0.6, -0.45],
	"hanging": [Vector3(0.025, 0.1, 0.025), 0.6, 0.3, -0.1],
}

var _scene := 2
var _resolution := 6
var _young_factor := 1.0
var _paused := false
var _demo := NedoTetDemo.new()
var _info: Dictionary = {}
var _faces := PackedInt32Array()
var _colors := PackedColorArray()
var _mesh_instance := MeshInstance3D.new()
var _floor: Node3D
var _camera: NedoOrbitCamera
var _label := Label.new()
var _wall_start_usec := 0
var _wall_seconds := 0.0
var _last: Dictionary = {}


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	_floor = NedoRigUtil.add_floor(self)
	_camera = NedoRigUtil.add_camera(self, Vector3(0, 0.3, 0), 1.4)
	var material := StandardMaterial3D.new()
	material.vertex_color_use_as_albedo = true
	material.roughness = 0.6
	_mesh_instance.material_override = material
	add_child(_mesh_instance)
	var layer := CanvasLayer.new()
	_label.position = Vector2(12, 12)
	_label.add_theme_font_size_override("font_size", 15)
	_label.add_theme_color_override("font_outline_color", Color.BLACK)
	_label.add_theme_constant_override("outline_size", 4)
	layer.add_child(_label)
	add_child(layer)
	_setup()


func _setup() -> void:
	var scene: String = SCENES[_scene]
	_demo = NedoTetDemo.new()
	var young := 0.0
	if _young_factor != 1.0:
		_demo.setup(scene, _resolution)  # read the scene's own modulus first
		young = _demo.get_info()["young_modulus"] * _young_factor
	if not _demo.setup(scene, _resolution, young):
		_label.text = "setup failed: %s\n%s" % [_demo.get_last_error(), HELP]
		return
	_info = _demo.get_info()
	_faces = _demo.get_faces()
	_colors = _demo.get_colors()
	_floor.visible = scene == "ball_drop"
	var view: Array = VIEWS[scene]
	_camera.target = view[0]
	_camera.distance = view[1]
	_camera.yaw = view[2]
	_camera.pitch = view[3]
	_wall_start_usec = Time.get_ticks_usec()
	_wall_seconds = 0.0
	_last = _demo.step(0)
	_update_mesh()


func _process(_delta: float) -> void:
	if _info.is_empty():
		return
	if not _paused:
		_last = _demo.step(_info["steps_per_frame"])
		_wall_seconds = (Time.get_ticks_usec() - _wall_start_usec) / 1.0e6
		_update_mesh()
	_label.text = "\n".join(_hud_lines())


func _update_mesh() -> void:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = _last["positions"]
	arrays[Mesh.ARRAY_NORMAL] = _last["normals"]
	arrays[Mesh.ARRAY_COLOR] = _colors
	arrays[Mesh.ARRAY_INDEX] = _faces
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	_mesh_instance.mesh = mesh


func _hud_lines() -> PackedStringArray:
	var r := _last
	var lines := PackedStringArray()
	lines.append(HELP)
	lines.append("%d. %s: %s" % [_scene + 1, _info["scene"], _info["description"]])
	(
		lines
		. append(
			(
				"%d vertices (%d on the surface), %d tets | E %.0f kPa, Poisson %.2f%s | dt 1/%d s, %d iterations, DAT %s"
				% [
					_info["vertices"],
					_info["surface_vertices"],
					_info["tets"],
					_info["young_modulus"] / 1000.0,
					_info["poisson_ratio"],
					", Lame-shifted" if _info["lame_shift"] else "",
					roundi(1.0 / _info["dt"]),
					_info["iterations"],
					"on" if _info["dat"] else "off",
				]
			)
		)
	)
	var speed: float = r["time"] / _wall_seconds if _wall_seconds > 0.0 else 0.0
	lines.append(
		(
			"time %.2f s (%.0f%% of real time%s) | %.1f ms per step"
			% [r["time"], 100.0 * speed, ", paused" if _paused else "", r["step_ms"]]
		)
	)
	(
		lines
		. append(
			(
				(
					"detections %d, pairs VT %d / EE %d, truncated %d | intersections %d"
					+ " | inverted tets %d, smallest volume %.0f%% of rest"
				)
				% [
					r["detections"],
					r["vt_pairs"],
					r["ee_pairs"],
					r["truncated"],
					r["intersections"],
					r["inverted"],
					100.0 * r["min_volume_ratio"],
				]
			)
		)
	)
	if r.has("stretch_mm"):
		lines.append(
			"stretch of the bottom %.2f mm, theory %.2f mm" % [r["stretch_mm"], r["analytic_mm"]]
		)
	return lines


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	var key: int = event.keycode
	if key >= KEY_1 and key < KEY_1 + SCENES.size():
		_scene = key - KEY_1
		_young_factor = 1.0
	elif key == KEY_SPACE:
		pass
	elif key == KEY_UP:
		_resolution = mini(_resolution + 2, 16)
	elif key == KEY_DOWN:
		_resolution = maxi(_resolution - 2, 2)
	elif key == KEY_BRACKETRIGHT:
		_young_factor *= 2.0
	elif key == KEY_BRACKETLEFT:
		_young_factor /= 2.0
	elif key == KEY_P:
		_paused = not _paused
		if not _paused:  # do not count the pause against the solver
			_wall_start_usec = Time.get_ticks_usec() - int(_wall_seconds * 1.0e6)
		return
	else:
		return
	_setup()
