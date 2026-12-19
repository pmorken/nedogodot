@tool
extends EditorNode3DGizmoPlugin
## Draws the seam tool's state on the selected NedoCloth3D (editor/plugin.gd): its border while
## sewing, its seams as lines from each stitched vertex to its point (the selected seam brighter),
## the points picked so far and the border vertex under the mouse. Mesh space, so a cloth with a
## draped starting shape shows them on its mesh's shape.

const CROSS := 0.008

var plugin: EditorPlugin


func _init() -> void:
	create_material("border", Color(0.55, 0.6, 0.7), false, true)
	create_material("seam", Color(1.0, 0.55, 0.1), false, true)
	create_material("selected", Color(1.0, 0.95, 0.2), false, true)
	create_material("pick", Color(0.2, 0.9, 1.0), false, true)
	create_material("hover", Color(1, 1, 1), false, true)


func _get_gizmo_name() -> String:
	return "NedoCloth3D seams"


func _has_gizmo(node: Node3D) -> bool:
	return node is NedoCloth3D


func _redraw(gizmo: EditorNode3DGizmo) -> void:
	gizmo.clear()
	var cloth := gizmo.get_node_3d() as NedoCloth3D
	if plugin == null or cloth != plugin.seam_cloth():
		return
	var seams: NedoSeams = plugin.seam_data()
	if seams == null:
		return
	if plugin.sewing:
		var border := PackedVector3Array()
		for loop in seams.loops:
			for k in loop.size():
				border.push_back(seams.points[loop[k]])
				border.push_back(seams.points[loop[(k + 1) % loop.size()]])
		if not border.is_empty():
			gizmo.add_lines(border, get_material("border", gizmo))
	var list: Array = cloth.get_meta(NedoSeams.META, [])
	for i in list.size():
		var lines := seams.stitches([list[i]])
		var name := "selected" if i == plugin.selected_seam else "seam"
		for side in ["a", "b"]:
			var path := seams.side(list[i], side)
			for k in range(1, path.size()):
				lines.push_back(path[k - 1])
				lines.push_back(path[k])
		if not lines.is_empty():
			gizmo.add_lines(lines, get_material(name, gizmo))
	var picks := PackedVector3Array()
	for p in plugin.picks:
		_cross(picks, p)
	if plugin.picks.size() >= 2:
		var path := seams.border_path(plugin.picks[0], plugin.picks[1])
		for k in range(1, path.size()):
			picks.push_back(path[k - 1])
			picks.push_back(path[k])
	if not picks.is_empty():
		gizmo.add_lines(picks, get_material("pick", gizmo))
	if plugin.sewing and plugin.hover >= 0:
		var hover := PackedVector3Array()
		_cross(hover, seams.points[plugin.hover])
		gizmo.add_lines(hover, get_material("hover", gizmo))


static func _cross(lines: PackedVector3Array, p: Vector3) -> void:
	for axis in [Vector3.RIGHT, Vector3.UP, Vector3.BACK]:
		lines.push_back(p - axis * CROSS)
		lines.push_back(p + axis * CROSS)
