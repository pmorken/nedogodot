extends NedoRig
## Phase 5 rig: a CC0 character (Quaternius's mannequin, NedoCharacter) looping a dance in a dress
## and a short open vest over it: two layers of cloth in one solver, both on a NedoSkinnedCollider3D
## that follows the character's whole mesh (hands included, unlike upstream: see NedoCharacter),
## each attached to the body by a
## band (the dress's top, the vest's collar). The garments are fitted to the T-pose: the character
## holds it for half a second, then blends into the animation. The status line counts the cloth's
## crossings with the body's skinned surface (garment edges through body faces and body edges
## through the garments), between the garments and within them; all should stay 0. Only the dance:
## in the character's other animations (idle, walk, jog) the hanging forearms pinch the flared skirt
## against the thighs (see the plan's findings).
## Garments from tools/examples/make_character_garments.py.

const HELP := "S: speed | P: pause | Space: dress again (T-pose) | J: vest on / off"
const SPEEDS := [1.0, 0.5, 2.0]

var _character: NedoCharacter
var _speed_index := 0
var _status := Label.new()
var _frame := 0
var _worst := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 1.0, 0), 2.6)
	camera.pitch = -0.15
	camera.yaw = 0.4
	NedoRigUtil.add_hud(self, HELP)
	_status.position = Vector2(12, 120)
	_status.add_theme_font_size_override("font_size", 15)
	_status.add_theme_color_override("font_outline_color", Color.BLACK)
	_status.add_theme_constant_override("outline_size", 4)
	var layer := CanvasLayer.new()
	layer.add_child(_status)
	add_child(layer)
	_dress(true)


func _dress(with_vest: bool) -> void:
	if _character != null:
		_character.free()
	_character = NedoCharacter.new(with_vest)
	_character.name = "Character"
	_character.player.speed_scale = SPEEDS[_speed_index]
	add_child(_character)
	_worst = 0


func _process(_delta: float) -> void:
	_frame += 1
	if _frame % 30 != 0:
		return  # the counts read the positions back from the GPU
	var body := _character.body_crossings()
	_worst = maxi(_worst, body)
	_status.text = (
		"%s, %d cloth vertices\nCrossings: body %d (worst %d), between garments %d, within %d"
		% [
			_character.animation,
			(
				_character.dress.get_simulated_vertex_count()
				+ (_character.vest.get_simulated_vertex_count() if _character.vest else 0)
			),
			body,
			_worst,
			_character.garment_crossings(),
			_character.self_intersections(),
		]
	)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_S:
			_speed_index = (_speed_index + 1) % SPEEDS.size()
			_character.player.speed_scale = SPEEDS[_speed_index]
		KEY_P:
			if _character.player.is_playing():
				_character.player.pause()
			else:
				_character.player.play()
		KEY_SPACE:
			_character.restart()
			_worst = 0
		KEY_J:
			_dress(_character.vest == null)
