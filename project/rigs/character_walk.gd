extends NedoRig
## Phase 8 rig: the character (NedoCharacter) in its dress and vest walking round a circle. The walk
## animation steps in place, so the rig moves the character's root along the circle at the walk's
## stride (1.06 m/s, scaled by the speed switch), facing the way it goes; it sets off as the T-pose
## blends into the walk; P stops it (into the idle) and walks on. The garments move with the root
## (NedoCharacter.set_inertia_scale) and see only part of its acceleration: I switches between all
## of it (1, as without a frame), half, and none. The status line counts the cloth's crossings
## with the body, between the garments and within them, which should stay 0, and shows the GPU time
## a tick and the body parts held back by the cloth.

const HELP := "I: inertia scale | S: speed | P: stop / walk | Space: dress again (T-pose)"
const WALK_SPEED := 1.06  # m/s: the walk's planted foot slides back this fast in place
const RADIUS := 1.5  # metres
const SPEEDS := [1.0, 0.5, 1.5]
const INERTIA := [1.0, 0.5, 0.0]

var _character: NedoCharacter
var _camera: NedoOrbitCamera
var _speed_index := 0
var _inertia_index := 0
var _walking := true
var _speed := 0.0  # m/s along the circle, now
var _angle := 0.0  # radians round the circle
var _status := Label.new()
var _frame := 0
var _worst := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	_camera = NedoRigUtil.add_camera(self, Vector3(0, 1.0, RADIUS), 3.2)
	_camera.pitch = -0.25
	NedoRigUtil.add_hud(self, HELP)
	_status.position = Vector2(12, 120)
	_status.add_theme_font_size_override("font_size", 15)
	_status.add_theme_color_override("font_outline_color", Color.BLACK)
	_status.add_theme_constant_override("outline_size", 4)
	var layer := CanvasLayer.new()
	layer.add_child(_status)
	add_child(layer)
	_character = NedoCharacter.new()
	_character.name = "Character"
	_character.animation = "Walk"
	_place()  # before it enters the tree: the garments are attached where they are then
	add_child(_character)
	_character.set_inertia_scale(INERTIA[_inertia_index])


## The character at _angle on the circle, facing along it (the mannequin faces +z).
func _place() -> void:
	var at := Vector3(RADIUS * sin(_angle), 0, RADIUS * cos(_angle))
	var ahead := Vector3(cos(_angle), 0, -sin(_angle))
	_character.position = at
	_character.rotation = Vector3(0, atan2(ahead.x, ahead.z), 0)


# Before the character's own physics process (a child), so its animation and garments see this
# tick's place.
func _physics_process(delta: float) -> void:
	var target := 0.0
	if _walking and _character.elapsed() >= _character.dress_time:
		target = WALK_SPEED * SPEEDS[_speed_index]
	# Up to speed over the blend into the walk.
	_speed = move_toward(_speed, target, WALK_SPEED / _character.blend_time * delta)
	_angle += _speed / RADIUS * delta
	_place()


func _process(_delta: float) -> void:
	_camera.target = _character.position + Vector3(0, 1.0, 0)
	_frame += 1
	if _frame % 30 != 0:
		return  # the counts read the positions back from the GPU
	var body := _character.body_crossings()
	_worst = maxi(_worst, body)
	var stats := _character.dress.get_last_step_stats()
	_status.text = (
		(
			"Walking %.2f m/s, inertia scale %.1f, GPU %.1f ms a tick, body parts held %d"
			+ "\nCrossings: body %d (worst %d), between garments %d, within %d"
		)
		% [
			_speed,
			INERTIA[_inertia_index],
			stats.get("gpu_ms", 0.0),
			stats.get("held_colliders", 0),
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
		KEY_I:
			_inertia_index = (_inertia_index + 1) % INERTIA.size()
			_character.set_inertia_scale(INERTIA[_inertia_index])
		KEY_S:
			_speed_index = (_speed_index + 1) % SPEEDS.size()
			_character.player.speed_scale = SPEEDS[_speed_index]
		KEY_P:
			_walking = not _walking
			_character.play("Walk" if _walking else "Idle")
		KEY_SPACE:
			_character.restart()
			_speed = 0.0
			_worst = 0
