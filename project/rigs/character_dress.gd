extends NedoRig
## Phase 5 rig: a CC0 character (Quaternius's mannequin, NedoCharacter) in a dress and a short open
## vest over it: two layers of cloth in one solver, both on a NedoSkinnedCollider3D that follows a
## proxy of the character's mesh (hands included, unlike upstream: see NedoCharacter), each attached
## to the body by a band (the dress's top, the vest's collar). The garments are fitted to the T-pose:
## the character holds it for half a second, then blends into its animation (A switches between the
## dance, idle, walk and jog; the jog is beyond the solver's limit, see the user notes). The status
## line counts the cloth's crossings with the body's skinned surface (garment edges through body
## faces and body edges through the garments), between the garments and within them, all of which
## should stay 0, and shows the GPU time a tick, the body parts held back by the cloth and how often
## the garments were re-placed after crossing the body (recover_crossings; R switches it). Garments
## from tools/examples/make_character_garments.py.

const HELP := (
	"A: animation | S: speed | P: pause | Space: dress again (T-pose) | J: vest on / off"
	+ " | R: recovery on / off"
)
const SPEEDS := [1.0, 0.5, 2.0]
const ANIMATIONS := ["Dance", "Idle", "Walk", "Jog_Fwd"]
## The jog's thighs rise into the skirt faster than the solver moves cloth: the drawn legs pass
## through the hem each stride, and run for long enough the garments blow off (Phase 8 chunk 5).
const BEYOND_LIMIT := ["Jog_Fwd"]

var _character: NedoCharacter
var _speed_index := 0
var _animation_index := 0
var _status := Label.new()
var _frame := 0
var _worst := 0
var _recover := true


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
	_character.animation = ANIMATIONS[_animation_index]
	_character.player.speed_scale = SPEEDS[_speed_index]
	for cloth in _character.garments():
		cloth.recover_crossings = _recover
	add_child(_character)
	_worst = 0


func _process(_delta: float) -> void:
	_frame += 1
	if _frame % 30 != 0:
		return  # the counts read the positions back from the GPU
	var body := _character.body_crossings()
	_worst = maxi(_worst, body)
	var stats := _character.dress.get_last_step_stats()
	_status.text = (
		(
			"%s%s x%.1f, %d cloth vertices, GPU %.1f ms a tick, body parts held %d"
			+ "\nCrossings: body %d (worst %d), between garments %d, within %d"
			+ "\nRecovery %s, garments re-placed %d times"
		)
		% [
			_character.animation,
			" (beyond the solver's limit)" if _character.animation in BEYOND_LIMIT else "",
			SPEEDS[_speed_index],
			(
				_character.dress.get_simulated_vertex_count()
				+ (_character.vest.get_simulated_vertex_count() if _character.vest else 0)
			),
			stats.get("gpu_ms", 0.0),
			stats.get("held_colliders", 0),
			body,
			_worst,
			_character.garment_crossings(),
			_character.self_intersections(),
			"on" if _recover else "off",
			_character.dress.get_recovery_count(),
		]
	)


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_A:
			_animation_index = (_animation_index + 1) % ANIMATIONS.size()
			_character.play(ANIMATIONS[_animation_index])
			_worst = 0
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
		KEY_R:
			_recover = not _recover
			for cloth in _character.garments():
				cloth.recover_crossings = _recover
