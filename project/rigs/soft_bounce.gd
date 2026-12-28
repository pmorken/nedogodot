extends NedoRig
## Phase 11 rig: five soft balls (30 cm, the Soft Rubber preset) dropped side by side onto the
## floor at internal_damping 0, 0.3, 1, 3 and 10. Each label shows the ball's setting, its
## rebound (its centroid's highest rise after its deepest point, above where it is now: read it
## once the ball has settled) and whether it sleeps; the labels lie on the floor in front of the
## balls. They share one solver (they never touch), so the HUD lists one of them, with the preset
## and drop height. H steps the drop height, P the material preset, C the collider stiffness
## (10000, the soft body default, or 100000: stiff, damped bodies bounce off a soft contact), K the
## collider damping (0, 10, 30: the other way to take that bounce out).

const HELP := (
	"Space: drop again | H: drop height 0.25 / 0.5 / 1 m | P: preset Soft Rubber / Gel / Rubber"
	+ " / Foam | C: collider stiffness 10000 / 100000 | K: collider damping 0 / 10 / 30"
)
const CONTACT := [1.0e4, 1.0e5]
const CONTACT_DAMPING := [0.0, 10.0, 30.0]
const DAMPING := [0.0, 0.3, 1.0, 3.0, 10.0]
const SPACING := 0.6
const RADIUS := 0.15
const HEIGHTS := [0.5, 1.0, 0.25]
const PRESETS := [
	NedoSoftBody3D.PRESET_SOFT_RUBBER,
	NedoSoftBody3D.PRESET_GEL,
	NedoSoftBody3D.PRESET_RUBBER,
	NedoSoftBody3D.PRESET_FOAM,
]
const PRESET_NAMES := ["Soft Rubber", "Gel", "Rubber", "Foam"]

var _balls: Array[NedoSoftBody3D] = []
var _hud: NedoClothHud
var _height := 0
var _preset := 0
var _contact := 0
var _contact_damping := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	# Framed low and from above, so the balls and their floor labels sit below the HUD.
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 0.62, 0.2), 2.0)
	camera.yaw = 0.0
	camera.pitch = -0.45
	_hud = NedoRigUtil.add_hud(self, HELP)
	_hud.max_bodies = 1  # they share one solver: the same stats; each label has its setting
	for i in DAMPING.size():
		var ball := NedoSoftBody3D.new()
		ball.name = "Damping%s" % str(DAMPING[i]).replace(".", "_")
		ball.shape = NedoSoftBody3D.SHAPE_BALL
		ball.radius = RADIUS
		ball.resolution = 6
		ball.internal_damping = DAMPING[i]
		ball.surface_material = NedoRigUtil.solid_material(Color.from_hsv(0.6 - 0.15 * i, 0.6, 0.9))
		ball.position = Vector3((i - (DAMPING.size() - 1) / 2.0) * SPACING, 0.0, 0)
		add_child(ball)
		_balls.append(ball)
		# Flat on the floor in front of the ball, out of its way.
		var label := Label3D.new()
		label.font_size = 48
		label.pixel_size = 0.0014
		label.outline_size = 12
		label.position = Vector3(ball.position.x, 0.002, RADIUS + 0.15)
		label.rotation = Vector3(-PI / 2.0, 0.0, 0.0)
		add_child(label)
		ball.set_meta("label", label)
	_drop()


func _drop() -> void:
	for ball in _balls:
		ball.material_preset = PRESETS[_preset]
		ball.collider_stiffness = CONTACT[_contact]
		ball.collider_damping = CONTACT_DAMPING[_contact_damping]
		ball.position.y = HEIGHTS[_height] + RADIUS
		ball.reset_simulation()
		ball.set_meta("low", INF)
		ball.set_meta("apex", -INF)
	_hud.help_text = (
		"%s, dropped from %s m, collider stiffness %d, collider damping %d\n%s"
		% [
			PRESET_NAMES[_preset],
			HEIGHTS[_height],
			CONTACT[_contact],
			CONTACT_DAMPING[_contact_damping],
			HELP
		]
	)


func _process(_delta: float) -> void:
	for ball in _balls:
		var positions := ball.get_simulated_positions()
		if positions.is_empty():
			continue
		var y := 0.0
		for p in positions:
			y += p.y
		y /= positions.size()
		var low: float = ball.get_meta("low")
		var apex: float = ball.get_meta("apex")
		if y < low:
			low = y
			apex = -INF
		apex = maxf(apex, y)
		ball.set_meta("low", low)
		ball.set_meta("apex", apex)
		var label: Label3D = ball.get_meta("label")
		label.text = (
			"damping %s\nrebound %.0f mm%s"
			% [
				DAMPING[_balls.find(ball)],
				maxf(apex - y, 0.0) * 1000.0,
				"\nasleep" if ball.is_sleeping() else "",
			]
		)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_SPACE:
			_drop()
		KEY_H:
			_height = (_height + 1) % HEIGHTS.size()
			_drop()
		KEY_P:
			_preset = (_preset + 1) % PRESETS.size()
			_drop()
		KEY_C:
			_contact = (_contact + 1) % CONTACT.size()
			_drop()
		KEY_K:
			_contact_damping = (_contact_damping + 1) % CONTACT_DAMPING.size()
			_drop()
