extends SceneTree
## Test runner: godot --headless --path project -s res://tests/run_tests.gd [-- --dir=res://tests/gpu]
## Runs every `test_*` method of every test_*.gd script in the directory (default res://tests).
## GPU tests (res://tests/gpu) need a RenderingDevice, so run them windowed (without --headless).
## Exit code 1 on failure.
## Tests start on the first frame: in _initialize() the root is not inside the tree yet, so nodes
## added there would never become part of the scene.

const DEFAULT_DIR := "res://tests"

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run_all()
	return false


func _test_dir() -> String:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--dir="):
			return arg.trim_prefix("--dir=")
	return DEFAULT_DIR


func _run_all() -> void:
	var failed := 0
	var passed := 0
	var test_dir := _test_dir()
	for file in DirAccess.get_files_at(test_dir):
		if not (file.begins_with("test_") and file.ends_with(".gd")) or file == "test_case.gd":
			continue
		var script: GDScript = load(test_dir.path_join(file))
		for method in script.get_script_method_list():
			var method_name: String = method["name"]
			if not method_name.begins_with("test_"):
				continue
			var instance: NedoTestCase = script.new()
			instance.tree = self
			await instance.call(method_name)  # tests may await frames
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
