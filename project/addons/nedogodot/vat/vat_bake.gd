@tool
class_name NedoVatBake
extends RefCounted
## A baked vertex animation (NedoVatBaker.bake()): the textures, the mesh with its playback
## materials, and the layout the shader reads.

var positions: ImageTexture
var normals: ImageTexture
var mesh: ArrayMesh
var frames := 0
var fps := 30.0
## Whether the last frame leads into the first (baked with a crossfade).
var looping := false
## Vector2i(width, rows per frame).
var layout := Vector2i.ONE
