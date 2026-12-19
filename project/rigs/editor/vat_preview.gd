extends Node3D
## Plays the tablecloth bake made in the editor (Phase 6 chunk 3 manual tests: Bake from
## drape_table.tscn into the default folder, rigs/editor/tablecloth_vat/) over the table, with no
## solver: the baked scene is a NedoVatPlayer. Runs in any renderer:
##   godot --path project --rendering-method gl_compatibility res://rigs/editor/vat_preview.tscn

const BAKED := "res://rigs/editor/tablecloth_vat/tablecloth.tscn"

var _player: NedoVatPlayer

@onready var _label: Label = $HUD/Label


func _ready() -> void:
	if not ResourceLoader.exists(BAKED):
		_label.text = "No bake at %s: bake the tablecloth from drape_table.tscn first." % BAKED
		return
	_player = (load(BAKED) as PackedScene).instantiate()
	_player.position = Vector3(0, 0.8, 0)  # where the tablecloth node is in drape_table.tscn
	add_child(_player)


func _process(_delta: float) -> void:
	if _player == null:
		return
	_label.text = (
		"%s | %d fps | %.2f / %.2f s | Space: pause"
		% [
			RenderingServer.get_current_rendering_method(),
			Engine.get_frames_per_second(),
			_player.time,
			_player.length,
		]
	)


func _unhandled_input(event: InputEvent) -> void:
	if _player != null and event is InputEventKey and event.pressed and event.keycode == KEY_SPACE:
		_player.playing = not _player.playing
