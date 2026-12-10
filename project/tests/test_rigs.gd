extends NedoTestCase
## Smoke-tests every manual rig headlessly: each NedoCloth3D / NedoSoftBody3D is stepped directly
## (soft bodies a quarter as long: they are slower on the CPU) and must stay
## finite and free of self-intersections. (The rigs themselves are for visual checks.)

const RIG_DIR := "res://rigs"
const STEPS := 120


func test_every_rig_runs_intersection_free() -> void:
	var rigs := 0
	for file in DirAccess.get_files_at(RIG_DIR):
		if not file.ends_with(".tscn") or file == "rig_launcher.tscn":
			continue
		var scene: PackedScene = load(RIG_DIR.path_join(file))
		var rig := add_to_tree(scene.instantiate())
		var cloths := rig.find_children("*", "NedoDeformable3D", true, false)
		if file.begins_with("cloth_"):
			check(not cloths.is_empty(), "%s: no NedoCloth3D found" % file)
		if file.begins_with("soft_") and file != "soft_lab.tscn":
			check(not cloths.is_empty(), "%s: no NedoSoftBody3D found" % file)
		for node in cloths:
			var cloth := node as NedoDeformable3D
			var label := "%s/%s" % [file, cloth.name]
			var soft := cloth as NedoSoftBody3D
			check(
				cloth.simulate_steps(STEPS / 4 if soft != null else STEPS),
				"%s: simulate_steps failed: %s" % [label, cloth.get_last_error()]
			)
			check_eq(cloth.count_self_intersections(), 0, "%s self-intersections" % label)
			if soft != null:
				check_eq(soft.count_inverted_tets(), 0, "%s inverted tets" % label)
			for p in cloth.get_simulated_positions():
				if not (is_finite(p.x) and is_finite(p.y) and is_finite(p.z)):
					check(false, "%s: non-finite position" % label)
					break
		rigs += 1
		rig.free()  # one rig at a time: rigs in one world would touch (and share solvers)
	check(rigs >= 5, "expected at least 5 rigs, found %d" % rigs)
