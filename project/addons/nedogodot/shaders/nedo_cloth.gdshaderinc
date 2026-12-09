// Custom materials for a NedoCloth3D or NedoSoftBody3D on the GPU backend.
//
// The GPU backend draws the body from two textures instead of updating the mesh: the world
// position and normal of each render vertex. A ShaderMaterial used as the body's material (or
// material_override) that includes this file gets these uniforms set by the body (a soft body's
// embedded mesh with several surfaces gets a copy per surface, with its own nedo_vertex_offset):
//
//   shader_type spatial;
//   render_mode world_vertex_coords;
//   #include "res://addons/nedogodot/shaders/nedo_cloth.gdshaderinc"
//
//   void vertex() {
//       VERTEX = nedo_cloth_position(VERTEX_ID);
//       NORMAL = nedo_cloth_normal(VERTEX_ID);
//   }
//
// world_vertex_coords is required: the positions are in world space. Other materials are copied
// into NedoCloth3D's built-in cloth shader (albedo colour and texture, vertex colour, roughness,
// metallic, UV scale and offset, cull mode).

uniform sampler2D nedo_positions : filter_nearest, repeat_disable;
uniform sampler2D nedo_normals : filter_nearest, repeat_disable;
uniform int nedo_texture_width = 1024;
uniform int nedo_vertex_offset = 0;

ivec2 nedo_cloth_texel(int vertex_id) {
	int index = vertex_id + nedo_vertex_offset;
	return ivec2(index % nedo_texture_width, index / nedo_texture_width);
}

vec3 nedo_cloth_position(int vertex_id) {
	return texelFetch(nedo_positions, nedo_cloth_texel(vertex_id), 0).xyz;
}

vec3 nedo_cloth_normal(int vertex_id) {
	return texelFetch(nedo_normals, nedo_cloth_texel(vertex_id), 0).xyz;
}
