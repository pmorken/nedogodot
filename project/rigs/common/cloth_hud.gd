class_name NedoClothHud
extends CanvasLayer
## On-screen stats for every NedoCloth3D and NedoSoftBody3D in the scene, plus the rig's key help.
## Self-intersections and inverted tets are recounted every `intersection_interval` frames (on the
## GPU backend each count reads the positions back, which stalls the GPU).

@export var help_text := ""
@export var intersection_interval := 15
## Bodies listed (-1: all); the rest are counted on one line. Self-intersections are still counted
## for every body.
@export var max_bodies := -1

var _label: Label
var _frame := 0
var _intersections := {}
var _inverted := {}
var _max_intersections := 0


func _ready() -> void:
	_label = Label.new()
	_label.position = Vector2(12, 8)
	_label.add_theme_font_size_override("font_size", 15)
	_label.add_theme_color_override("font_outline_color", Color.BLACK)
	_label.add_theme_constant_override("outline_size", 4)
	add_child(_label)


func _process(_delta: float) -> void:
	_frame += 1
	var lines := PackedStringArray()
	lines.append(
		(
			"FPS %d   (Esc: back, R: restart, B: GPU / CPU, W: weights, left drag: grab)"
			% Engine.get_frames_per_second()
		)
	)
	var listed := 0
	var hidden := 0
	for node in get_tree().root.find_children("*", "NedoDeformable3D", true, false):
		var cloth := node as NedoDeformable3D
		var id := cloth.get_instance_id()
		if _frame % intersection_interval == 0 or not _intersections.has(id):
			_intersections[id] = cloth.count_self_intersections()
			_max_intersections = maxi(_max_intersections, _intersections[id])
			if cloth is NedoSoftBody3D:
				_inverted[id] = (cloth as NedoSoftBody3D).count_inverted_tets()
		if max_bodies >= 0 and listed >= max_bodies:
			hidden += 1
			continue
		listed += 1
		var s := cloth.get_last_step_stats()
		if s.is_empty():
			lines.append("%s: not running  %s" % [cloth.name, cloth.get_last_error()])
			continue
		var timing := (
			"frame %.1f ms (%.2f ms/step)" % [s.get("frame_ms", 0.0), s.get("step_ms", 0.0)]
		)
		if s.get("backend", "CPU") == "GPU":
			# The GPU works after the CPU has recorded the commands; both are shown.
			timing = (
				"GPU %.2f ms per tick, CPU %.2f ms" % [s.get("gpu_ms", 0.0), s.get("frame_ms", 0.0)]
			)
		var shared: int = s.get("group_bodies", 1)
		var parked: int = s.get("group_parked", 0)
		if shared > 1:
			# Bodies sharing a solver report the whole group's times and contacts.
			timing += " (solver shared by %d bodies)" % shared
		if parked > 0:
			timing += " (%d parked)" % parked
		if s.get("parked", false):
			timing += " | PARKED (asleep, out of the solver)"
		elif cloth.is_sleeping():
			timing += " | ASLEEP"
		if s.get("frozen", false):
			timing += " | FROZEN (off screen)"
		elif not s.get("on_screen", true):
			timing += " | off screen"
		# With convergence_tolerance, a step can stop before its iteration count (last substep).
		var iters := "%d iters" % s.get("iterations", 0)
		var run: int = s.get("iterations_run", s.get("iterations", 0))
		if run != s.get("iterations", 0):
			iters += " (%d run)" % run
		(
			lines
			. append(
				(
					"%s [%s, %s]: %d verts | %d substeps x %s | %s"
					% [
						cloth.name,
						s.get("backend", "CPU"),
						cloth.weights_path.get_file().get_basename().trim_prefix("nedo_"),
						cloth.get_simulated_vertex_count(),
						s.get("substeps", 0),
						iters,
						timing,
					]
				)
			)
		)
		(
			lines
			. append(
				(
					(
						"    contacts VT %d / EE %d | detections %d | truncated %d | colliders %d"
						+ " (in DAT %d, held %d, waiting %d) | intersections %d"
					)
					% [
						s.get("vt_pairs", 0),
						s.get("ee_pairs", 0),
						s.get("detections", 0),
						s.get("truncated_vertices", 0),
						s.get("colliders", 0),
						s.get("dat_colliders", 0),
						s.get("held_colliders", 0),
						s.get("waiting_colliders", 0),
						_intersections[id],
					]
				)
			)
		)
		var soft := cloth as NedoSoftBody3D
		if soft != null:
			(
				lines
				. append(
					(
						"    %d tets, inverted %d | E %.0f kPa, Poisson %.2f, %.0f kg/m3, damping %.2f"
						% [
							soft.get_tet_count(),
							_inverted.get(id, 0),
							soft.young_modulus / 1000.0,
							soft.poisson_ratio,
							soft.density,
							soft.internal_damping,
						]
					)
				)
			)
	if hidden > 0:
		lines.append("(%d more bodies not listed)" % hidden)
	lines.append("max self-intersections seen: %d (must stay 0)" % _max_intersections)
	if not help_text.is_empty():
		lines.append(help_text)
	_label.text = "\n".join(lines)
