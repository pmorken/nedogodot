extends SceneTree
## Phase 7 chunk 2: does the character's cloth blow up by itself? NedoCharacter (the dress and the
## vest on the dancing mannequin, GPU), stepped tick by tick (manual mode, a frame drawn per tick,
## so a run is repeatable), no grab, once per start (the T-pose held 0.5, 0.6, 0.7 or 0.8 s, so the
## cloth meets the dance in different states). Per run: blow-ups (episodes of ticks whose fastest
## vertex passes 8 m/s; the dance itself stays under about 5), the first one's time, the worst
## speed, the seconds whose crossing count (cloth with the body, between the garments) was not 0,
## the crossings at the end, and when the run was given up as diverged (crossings 5 s in a row, or
## a simulated second taking over 15 s), if it was. A progress line every 10 simulated seconds.
##   godot --path project -s res://measure/character_stability.gd [-- <seconds> [<runs> [<animation>
##   [<speed>]]]]   (an animation of NedoCharacter's, the dance by default; speed 1 by default)
##   (windowed: GPU; 60 s and 4 runs by default, a few minutes per run)

const TICK := 1.0 / 60.0
const BLOW_UP := 8.0  # m/s
const STARTS := [0.5, 0.6, 0.7, 0.8]

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return true


func _run() -> void:
	root.add_child(Camera3D.new())
	var args := OS.get_cmdline_user_args()
	var seconds := int(args[0]) if args.size() > 0 else 60
	var runs := int(args[1]) if args.size() > 1 else STARTS.size()
	var animation: String = args[2] if args.size() > 2 else "Dance"
	var speed := float(args[3]) if args.size() > 3 else 1.0
	print("%s at %.1fx" % [animation, speed])
	print(
		"start  blow-ups  first (s)  worst m/s  crossed s  end body  end between  ms/tick  diverged (s)"
	)
	var failed := 0
	var blow_ups := 0
	for r in runs:
		var result := _one(STARTS[r % STARTS.size()], seconds, animation, speed)
		blow_ups += result[0]
		if result[0] > 0 or result[3] > 0 or result[7] >= 0.0:
			failed += 1
		print(
			(
				"%.1f    %8d  %9s  %9.1f  %9d  %8d  %11d  %7.1f  %12s"
				% [
					STARTS[r % STARTS.size()],
					result[0],
					"-" if result[1] < 0 else "%.1f" % result[1],
					result[2],
					result[3],
					result[4],
					result[5],
					result[6],
					"-" if result[7] < 0.0 else "%.0f" % result[7],
				]
			)
		)
	print("SUMMARY %d s x %d runs: %d failed, %d blow-ups" % [seconds, runs, failed, blow_ups])


## [blow-ups, first blow-up (s, -1 if none), worst speed, crossed seconds, end body, end between,
## mean ms per tick, diverged at (s, -1 if not)]
func _one(start: float, seconds: int, animation: String, rate: float) -> Array:
	var character := NedoCharacter.new()
	character.manual = true
	character.animation = animation
	character.player.speed_scale = rate
	character.dress_time = start
	root.add_child(character)
	var episodes := 0
	var first := -1.0
	var worst := 0.0
	var crossed := 0
	var in_episode := false
	var total_ms := 0.0
	var ticks := seconds * 60
	var run := 0
	var crossed_in_row := 0
	var diverged := -1.0
	var second_start := Time.get_ticks_msec()
	for t in ticks:
		run = t + 1
		var t0 := Time.get_ticks_usec()
		character.tick(TICK)
		RenderingServer.force_draw(false)  # drains the GPU's timers
		total_ms += (Time.get_ticks_usec() - t0) / 1000.0
		var speed: float = character.dress.get_last_step_stats().get("max_speed", 0.0)
		if t < 120:
			continue  # the T-pose and the blend
		worst = maxf(worst, speed)
		if speed > BLOW_UP and not in_episode:
			episodes += 1
			if first < 0.0:
				first = (t + 1) * TICK
		in_episode = speed > BLOW_UP
		if t % 60 != 59:
			continue
		if character.body_crossings() + character.garment_crossings() > 0:
			crossed += 1
			crossed_in_row += 1
		else:
			crossed_in_row = 0
		var wall := Time.get_ticks_msec() - second_start
		second_start = Time.get_ticks_msec()
		if crossed_in_row >= 5 or wall > 15000:
			diverged = (t + 1) * TICK
			break
		if t % 600 == 599:
			print(
				(
					"  ... %.1f: %d s, %d blow-ups, worst %.1f m/s"
					% [start, (t + 1) / 60, episodes, worst]
				)
			)
	var out := [
		episodes,
		first,
		worst,
		crossed,
		character.body_crossings(),
		character.garment_crossings(),
		total_ms / run,
		diverged,
	]
	character.free()
	return out
