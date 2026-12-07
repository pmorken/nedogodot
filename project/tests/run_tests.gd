extends SceneTree
## Headless test runner: godot --headless --path project -s res://tests/run_tests.gd
## Runs every `test_*` method of every res://tests/test_*.gd script. Exit code 1 on failure.
## Tests start on the first frame: in _initialize() the root is not inside the tree yet, so nodes
## added there would never become part of the scene.

const TEST_DIR := "res://tests"

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run_all()
	return false


func _run_all() -> void:
	var failed := 0
	var passed := 0
	for file in DirAccess.get_files_at(TEST_DIR):
		if not (file.begins_with("test_") and file.ends_with(".gd")) or file == "test_case.gd":
			continue
		var script: GDScript = load(TEST_DIR.path_join(file))
		for method in script.get_script_method_list():
			var method_name: String = method["name"]
			if not method_name.begins_with("test_"):
				continue
			var instance: NedoTestCase = script.new()
			instance.tree = self
			instance.call(method_name)
			instance.cleanup()
			if instance.failures.is_empty():
				passed += 1
				print("  ok    %s::%s" % [file, method_name])
			else:
				failed += 1
				print("  FAIL  %s::%s" % [file, method_name])
				for failure in instance.failures:
					print("        - " + failure)
	print("%d passed, %d failed" % [passed, failed])
	quit(1 if failed > 0 or passed == 0 else 0)
