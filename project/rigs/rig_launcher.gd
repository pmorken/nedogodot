extends Control
## Lists every rig scene in res://rigs and opens the chosen one. Rigs return here with Esc.

const RIG_DIR := "res://rigs"

@onready var _list: VBoxContainer = %RigList


func _ready() -> void:
	for file in DirAccess.get_files_at(RIG_DIR):
		if not file.ends_with(".tscn") or file == "rig_launcher.tscn":
			continue
		var button := Button.new()
		button.text = file.get_basename().capitalize()
		button.pressed.connect(get_tree().change_scene_to_file.bind(RIG_DIR.path_join(file)))
		_list.add_child(button)
