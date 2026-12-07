class_name NedoTestCase
extends RefCounted
## Base class for headless integration tests. Methods named `test_*` are run by run_tests.gd.

var failures: PackedStringArray = []
## Set by the runner before each test method.
var tree: SceneTree
var _owned: Array[Node] = []


func check(condition: bool, message: String) -> void:
	if not condition:
		failures.append(message)


func check_eq(actual: Variant, expected: Variant, message: String) -> void:
	if actual != expected:
		failures.append("%s: expected %s, got %s" % [message, str(expected), str(actual)])


## Adds `node` under the scene root; it is freed automatically after the test.
func add_to_tree(node: Node) -> Node:
	tree.root.add_child(node)
	_owned.append(node)
	return node


func cleanup() -> void:
	for node in _owned:
		if is_instance_valid(node):
			node.free()
	_owned.clear()
