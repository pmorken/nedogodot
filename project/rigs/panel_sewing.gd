extends NedoRig
## Phase 5 rig: garments from panels. Left: four flat trapezoid panels hang 30 cm around a
## mannequin, apart, and stitches (NedoCloth3D.stitches, upstream's StitchEnergy) sew each panel's
## side onto the next one's: the panels are drawn together into a flared skirt, which drops onto
## the hips. Right: the same skirt modelled carelessly in 3D as a straight tube of 20 cm radius
## (clear of the form's hips), with the flared sewing pattern as its UVs; with rest_from_uv (on at
## the start, U toggles it) each triangle rests in its pattern shape, so the waistband closes onto
## the form's waist and the hem flares out to the pattern's; without it, the tube keeps its shape,
## too wide to stay on, and slides down to the floor.
## Garments from tools/examples/make_garments.py.

const HELP := "Space: sew again | T: stitch stiffness 10 / 100 / 1000 N/m | U: tube rest from UVs on / off"
const STIFFNESS := [100.0, 1000.0, 10.0]
const TUBE_OFFSET := Vector3(0.9, 0, 0)

var _skirt: NedoCloth3D
var _tube: NedoCloth3D
var _stiffness_index := 0
var _status := Label.new()
var _frame := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0.45, 0.9, 0), 2.4)
	camera.pitch = -0.2
	NedoRigUtil.add_hud(self, HELP)
	_status.position = Vector2(12, 120)
	_status.add_theme_font_size_override("font_size", 15)
	_status.add_theme_color_override("font_outline_color", Color.BLACK)
	_status.add_theme_constant_override("outline_size", 4)
	var layer := CanvasLayer.new()
	layer.add_child(_status)
	add_child(layer)

	NedoGarment.add_mannequin(self)
	var panels := NedoGarment.read("skirt_panels.json")
	_skirt = NedoCloth3D.new()
	_skirt.name = "Skirt"
	_skirt.cloth_mesh = NedoGarment.mesh(panels, NedoRigUtil.cloth_material(Color(0.75, 0.3, 0.35)))
	_skirt.stitches = NedoGarment.stitches(panels)
	_skirt.stitch_stiffness = STIFFNESS[0]
	_skirt.iterations = 8
	add_child(_skirt)

	var mannequin := NedoGarment.add_mannequin(self, TUBE_OFFSET)
	mannequin.name = "TubeMannequin"
	_tube = NedoCloth3D.new()
	_tube.name = "Tube"
	_tube.cloth_mesh = NedoGarment.mesh(
		NedoGarment.read("flared_tube.json"), NedoRigUtil.cloth_material(Color(0.3, 0.55, 0.75))
	)
	_tube.rest_from_uv = true
	_tube.iterations = 8
	_tube.position = TUBE_OFFSET
	add_child(_tube)


func _process(_delta: float) -> void:
	_frame += 1
	if _frame % 15 != 0:
		return  # the stitch gap reads the positions back from the GPU
	_status.text = (
		"Skirt: %d stitches of %.0f N/m, widest gap %.1f mm\nTube: rest from %s"
		% [
			_skirt.get_stitch_count(),
			_skirt.stitch_stiffness,
			1000.0 * _skirt.get_max_stitch_gap(),
			"its UVs (the pattern)" if _tube.rest_from_uv else "its 3D shape",
		]
	)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_SPACE:
			_skirt.reset_simulation()
			_tube.reset_simulation()
		KEY_T:
			_stiffness_index = (_stiffness_index + 1) % STIFFNESS.size()
			_skirt.stitch_stiffness = STIFFNESS[_stiffness_index]
			_skirt.reset_simulation()
		KEY_U:
			_tube.rest_from_uv = not _tube.rest_from_uv
			_tube.reset_simulation()
