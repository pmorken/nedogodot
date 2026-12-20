extends NedoRig
## Phase 6 rig: the character's dress baked to a vertex animation texture, played on a dancing
## mannequin (right; no solver, no extension: a NedoVatPlayer following the mannequin's
## AnimationPlayer) beside the simulated dress (left). The first run bakes the dress
## (NedoCharacterBake, about 9 s on the GPU) into rigs/character_vat/; K bakes it again. M measures
## for 2 s each the GPU time to draw the frame as it is and with 100 more baked dresses behind (one
## alone is below the timer's resolution), the baked player's CPU time, and the simulated dress's
## solver times. In the Compatibility renderer (no compute) only the baked side runs.

const FOLDER := "res://rigs/character_vat"
const NAME := "dress"
const BAKED := FOLDER + "/" + NAME + ".tscn"
const HELP := "K: bake again | M: measure | V: baked dress on / off | S: simulated side on / off"
const SIDE := 0.6
const MEASURE_FRAMES := 120
const COPIES := 100

var _status := Label.new()
var _bake: NedoCharacterBake
var _bake_started := 0
var _simulated: NedoCharacter
var _baked_side: Node3D
var _baked_player: AnimationPlayer
var _vat: NedoVatPlayer
var _synced := false
var _message := ""
# Measuring: the frames left alone, then with COPIES more baked dresses; the GPU times summed.
var _measure_left := 0
var _alone_ms := 0.0
var _crowd_ms := 0.0
var _copies: Array[NedoVatPlayer] = []
var _solver_gpu_ms := 0.0
var _solver_cpu_ms := 0.0
var _solver_frames := 0


func _ready() -> void:
	NedoRigUtil.add_environment(self)
	NedoRigUtil.add_floor(self)
	var camera := NedoRigUtil.add_camera(self, Vector3(0, 1.0, 0), 3.2)
	camera.pitch = -0.12
	NedoRigUtil.add_hud(self, HELP)
	_status.position = Vector2(12, 140)
	_status.add_theme_font_size_override("font_size", 15)
	_status.add_theme_color_override("font_outline_color", Color.BLACK)
	_status.add_theme_constant_override("outline_size", 4)
	var layer := CanvasLayer.new()
	layer.add_child(_status)
	add_child(layer)
	if ResourceLoader.exists(BAKED):
		_play()
	else:
		_start_bake()


func _has_compute() -> bool:
	return RenderingServer.get_rendering_device() != null


func _start_bake() -> void:
	_clear()
	if not _has_compute():
		_message = "No bake at %s, and baking needs the Forward+ renderer." % BAKED
		return
	_bake = NedoCharacterBake.new()
	_bake.warm_up_loops = 1
	add_child(_bake.character)
	if not _bake.start():
		_message = "Bake failed: " + _bake.error
		_bake.character.queue_free()
		_bake = null
		return
	_bake_started = Time.get_ticks_msec()


func _bake_step() -> void:
	for i in 2:  # four ticks a frame: twice real time where the GPU keeps up
		if not _bake.step():
			break
	var progress := _bake.progress()
	_message = (
		"Baking the dress: frame %d of %d (T-pose, blend, a warm-up loop, then the loop)"
		% [progress.x, progress.y]
	)
	if _bake.error != "":
		_message = "Bake failed: " + _bake.error
	elif not _bake.baker.is_done():
		return
	else:
		var seconds := (Time.get_ticks_msec() - _bake_started) / 1000.0
		var baked := _bake.baker.bake()
		var path := "" if baked == null else NedoVatBaker.save(baked, FOLDER, NAME)
		_message = (
			"Baked %d frames in %.1f s to %s" % [baked.frames, seconds, path]
			if path != ""
			else "Bake failed: could not save"
		)
	_bake.baker.finish()
	_bake.character.queue_free()
	_bake = null
	if ResourceLoader.exists(BAKED):
		_play.call_deferred()


func _clear() -> void:
	for node: Node in [_simulated, _baked_side]:
		if node != null:
			node.queue_free()
	_simulated = null
	_baked_side = null
	_vat = null
	_baked_player = null
	_synced = false


## Both sides: the simulated character (left), and the mannequin dancing in the baked dress.
func _play() -> void:
	_clear()
	if _has_compute():
		_simulated = NedoCharacter.new(false)
		_simulated.name = "Simulated"
		_simulated.position.x = -SIDE
		add_child(_simulated)
	_baked_side = Node3D.new()
	_baked_side.name = "Baked"
	_baked_side.position.x = SIDE if _simulated != null else 0.0
	add_child(_baked_side)
	var model: Node3D = load(NedoCharacter.DIR + "mannequin.glb").instantiate()
	model.name = "Mannequin"
	_baked_side.add_child(model)
	_baked_player = model.get_node("AnimationPlayer")
	_baked_player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_PHYSICS
	_baked_player.play("Dance")
	# A fresh copy: the editor may have the scene cached from before a bake.
	var scene := (
		ResourceLoader.load(BAKED, "", ResourceLoader.CACHE_MODE_REPLACE_DEEP) as PackedScene
	)
	_vat = scene.instantiate()
	_baked_side.add_child(_vat)
	_vat.animation_player = _vat.get_path_to(_baked_player)
	_vat.animation = &"Dance"


func _process(_delta: float) -> void:
	_sync()
	if _bake != null:
		_bake_step()
	if _measure_left > 0:
		_measure_step()
	var lines := PackedStringArray([_message])
	if _vat != null:
		var dance := _baked_player.current_animation_position
		var sim := ""
		if _simulated != null and _simulated.player.current_animation == "Dance":
			sim = ", simulated %.3f s" % _simulated.player.current_animation_position
		lines.append(
			(
				"%s | baked dress at %.3f s of the dance%s"
				% [RenderingServer.get_current_rendering_method(), dance, sim]
			)
		)
	_status.text = "\n".join(lines)


## Once the simulated character dances (after its T-pose), puts the baked one in step with it
## (here, after the physics ticks have moved both). Its player holds the first tick after play()
## at 0, so this waits for it to move.
func _sync() -> void:
	if _synced or _simulated == null or _baked_player == null:
		return
	var player := _simulated.player
	if (
		player.is_playing()
		and player.current_animation == "Dance"
		and player.current_animation_position > 0.0
	):
		_baked_player.seek(player.current_animation_position, true)
		_synced = true


func _start_measure() -> void:
	if _vat == null or _measure_left > 0:
		return
	RenderingServer.viewport_set_measure_render_time(get_viewport().get_viewport_rid(), true)
	_measure_left = 2 * MEASURE_FRAMES
	_alone_ms = 0.0
	_crowd_ms = 0.0
	_solver_gpu_ms = 0.0
	_solver_cpu_ms = 0.0
	_solver_frames = 0
	_message = "Measuring..."


func _measure_step() -> void:
	_measure_left -= 1
	var gpu := RenderingServer.viewport_get_measured_render_time_gpu(
		get_viewport().get_viewport_rid()
	)
	# The first frames of each half may still show the previous state: skipped.
	var half := _measure_left % MEASURE_FRAMES
	if half < MEASURE_FRAMES - 10:
		if _measure_left >= MEASURE_FRAMES:
			_alone_ms += gpu
		else:
			_crowd_ms += gpu
	if _measure_left == MEASURE_FRAMES:
		_add_copies()
	if _simulated != null:
		var stats := _simulated.dress.get_last_step_stats()
		_solver_gpu_ms += stats.get("gpu_ms", 0.0)
		_solver_cpu_ms += stats.get("frame_ms", 0.0)
		_solver_frames += 1
	if _measure_left > 0:
		return
	for copy in _copies:
		copy.queue_free()
	_copies.clear()
	RenderingServer.viewport_set_measure_render_time(get_viewport().get_viewport_rid(), false)
	var counted := MEASURE_FRAMES - 10
	var alone := _alone_ms / counted
	var crowd := _crowd_ms / counted
	_message = (
		"Baked dress: %.4f ms GPU to draw each (the frame %.3f ms, %.3f with %d more), %.1f us CPU"
		% [(crowd - alone) / COPIES, alone, crowd, COPIES, _time_player()]
	)
	if _solver_frames > 0:
		_message += (
			"\nSimulated dress: GPU %.2f ms per tick, CPU %.2f ms"
			% [_solver_gpu_ms / _solver_frames, _solver_cpu_ms / _solver_frames]
		)
	var positions := (
		(_vat.mesh.surface_get_material(0) as ShaderMaterial).get_shader_parameter(&"vat_positions")
		as Texture2D
	)
	_message += (
		"\nTextures: %d x %d texels, positions %.2f MB, normals %.2f MB"
		% [
			positions.get_width(),
			positions.get_height(),
			positions.get_width() * positions.get_height() * 8 / 1048576.0,
			positions.get_width() * positions.get_height() * 4 / 1048576.0,
		]
	)
	print(_message)


## COPIES more baked dresses behind the characters, each following the same dance.
func _add_copies() -> void:
	for i in COPIES:
		var copy := _vat.duplicate() as NedoVatPlayer
		copy.position = Vector3(
			(i % 10) * 0.5 - 2.25 - _baked_side.position.x, 0, -1.5 - (i / 10) * 0.5
		)
		_baked_side.add_child(copy)
		_copies.append(copy)


## The baked player's _process (its per-frame CPU work), in microseconds per call.
func _time_player() -> float:
	var start := Time.get_ticks_usec()
	for i in 1000:
		_vat._process(1.0 / 60.0)
	return (Time.get_ticks_usec() - start) / 1000.0


func _unhandled_input(event: InputEvent) -> void:
	super(event)
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match event.keycode:
		KEY_K:
			if _bake == null:
				_start_bake()
		KEY_M:
			_start_measure()
		KEY_V:
			if _vat != null:
				_vat.visible = not _vat.visible
		KEY_S:
			if _simulated != null:
				_simulated.visible = not _simulated.visible
				_simulated.process_mode = (
					Node.PROCESS_MODE_INHERIT if _simulated.visible else Node.PROCESS_MODE_DISABLED
				)
