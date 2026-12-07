extends NedoTestCase
## Smoke-tests every manual rig headlessly: each NedoCloth3D is stepped directly and must stay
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
		var cloths := rig.find_children("*", "NedoCloth3D", true, false)
		if file.begins_with("cloth_"):
			check(not cloths.is_empty(), "%s: no NedoCloth3D found" % file)
		for node in cloths:
			var cloth := node as NedoCloth3D
			var label := "%s/%s" % [file, cloth.name]
			check(
				cloth.simulate_steps(STEPS),
				"%s: simulate_steps failed: %s" % [label, cloth.get_last_error()]
			)
			check_eq(cloth.count_self_intersections(), 0, "%s self-intersections" % label)
			for p in cloth.get_simulated_positions():
				if not (is_finite(p.x) and is_finite(p.y) and is_finite(p.z)):
					check(false, "%s: non-finite position" % label)
					break
		rigs += 1
	check(rigs >= 5, "expected at least 5 rigs, found %d" % rigs)
