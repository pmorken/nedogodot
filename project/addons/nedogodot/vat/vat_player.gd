@tool
class_name NedoVatPlayer
extends MeshInstance3D
## Plays a baked vertex animation (NedoVatBaker; the mesh's materials use nedo_vat.gdshader) by
## setting its `vat_time` instance parameter each frame: its own clock (`playing`, `speed`), or,
## with `animation_player` set, that player's position in `animation` (any animation if empty), so
## a baked garment follows its character's animation. Pure GDScript: needs no extension.

@export var playing := true
@export var speed := 1.0
## Seconds into the animation.
@export var time := 0.0:
	set(value):
		time = value
		set_instance_shader_parameter(&"vat_time", value)
## The baked animation's length in seconds (written by the baker; the clock wraps at it).
@export var length := 0.0
@export var animation_player: NodePath
@export var animation: StringName = &""


func _ready() -> void:
	set_instance_shader_parameter(&"vat_time", time)


func _process(delta: float) -> void:
	var player := get_node_or_null(animation_player) as AnimationPlayer
	if player != null:
		if player.is_playing() and (animation == &"" or player.current_animation == animation):
			time = player.current_animation_position
		return
	if playing:
		var next := time + delta * speed
		time = fposmod(next, length) if length > 0.0 else next
