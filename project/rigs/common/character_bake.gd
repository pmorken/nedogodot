class_name NedoCharacterBake
extends RefCounted
## Bakes the character's dress over one loop of its dance to a vertex animation texture (Phase 6
## chunk 4). A NedoCharacter in manual mode (the dress alone) is driven tick by tick by a
## NedoVatBaker: the T-pose while the dress settles, the blend into the dance, `warm_up_loops`
## loops so the dress swings as it does in a loop, then one loop recorded with `crossfade` more
## frames blended into its start. The warm-up is timed so that recorded frame f shows the dance at
## f / fps, as NedoVatPlayer plays it against the dance's AnimationPlayer.
##   var bake := NedoCharacterBake.new()
##   add_child(bake.character)
##   bake.start()
##   while bake.step(): pass
##   NedoVatBaker.save(bake.baker.bake(), "res://rigs/character_vat", "dress")
## The plugin's Bake cannot do this from the editor: the dress's attachment to the body and the
## dance are set up by script.

var fps := 30.0
var crossfade := 6
var warm_up_loops := 2
var tick_rate := 60.0
var character: NedoCharacter
var baker := NedoVatBaker.new()
## The dance's position after each recorded frame (as recorded, before the crossfade).
var dance_positions := PackedFloat32Array()
var error := ""
var _done := 0


## The character to bake, for the caller to add to the tree: manual, the dress alone, on the GPU
## by default.
func _init(backend := NedoDeformable3D.BACKEND_GPU) -> void:
	character = NedoCharacter.new(false, backend)
	character.name = "BakeCharacter"
	character.manual = true


func length() -> float:
	return character.player.get_animation(character.animation).length


## Warm-up frames for the dance starting at tick `dance_tick` (its position after tick n being
## (n - dance_tick + 1) / tick_rate), `ticks_per_frame` ticks a frame: the fewest past the blend
## and `loops` loops after which the first recorded frame ends at the dance's start. -1 if no
## frame boundary meets it.
static func warm_up_frames(
	dance_tick: int, ticks_per_frame: int, loop_ticks: int, blend_ticks: int, loops: int
) -> int:
	var frame := ceili(float(dance_tick + blend_ticks + loops * loop_ticks) / ticks_per_frame)
	for i in loop_ticks:
		var end := (frame + i + 1) * ticks_per_frame
		if posmod(end - dance_tick + 1, loop_ticks) == 0:
			return frame + i
	return -1


## Starts the bake (the character in the tree). False with `error`.
func start() -> bool:
	error = ""
	dance_positions.clear()
	_done = 0
	var per_frame := roundi(tick_rate / fps)
	var loop_ticks := roundi(length() * tick_rate)
	if absf(length() * tick_rate - loop_ticks) > 1e-3 or absf(tick_rate / fps - per_frame) > 1e-4:
		error = "the dance's length and the frame rate must be whole numbers of ticks"
		return false
	# The dance starts on the tick that passes dress_time; place it half a tick before, so float
	# sums cannot move it, on a tick whose loops meet a frame boundary.
	var dance_tick := roundi(character.dress_time * tick_rate)
	var warm := -1
	while warm < 0 and dance_tick < roundi(character.dress_time * tick_rate) + per_frame:
		dance_tick += 1
		warm = warm_up_frames(
			dance_tick,
			per_frame,
			loop_ticks,
			roundi(character.blend_time * tick_rate),
			warm_up_loops
		)
	if warm < 0:
		error = "no frame boundary meets the dance's start"
		return false
	character.dress_time = (dance_tick - 0.5) / tick_rate
	baker.fps = fps
	baker.crossfade = crossfade
	baker.tick_rate = tick_rate
	baker.tick = character.tick
	baker.warm_up = warm
	if not baker.start(character.dress, [character.dress], roundi(length() * fps)):
		error = baker.error
		return false
	return true


## One frame (warm-up or recorded); returns whether more are to come.
func step() -> bool:
	var recording := baker.is_recording()
	var more := baker.step()
	_done += 1
	if baker.error != "":
		error = baker.error
		return false
	if recording:
		dance_positions.push_back(character.player.current_animation_position)
	return more


## Frames done of the whole run (warm-up included) and the total.
func progress() -> Vector2i:
	return Vector2i(_done, baker.warm_up + baker.frames + baker.crossfade)
