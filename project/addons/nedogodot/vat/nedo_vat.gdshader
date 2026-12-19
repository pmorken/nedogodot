// nedogodot vertex animation texture playback (NedoVatBaker writes the textures and this
// material). Each vertex reads its position and normal for the current frame from two textures by
// VERTEX_ID: one texel per vertex per frame, a frame's vertices wrapped over `vat_rows` rows of
// `vat_width` texels, frames stacked below one another. Frames are interpolated. Positions are
// relative to the node (half floats), normals are stored as rgb = normal * 0.5 + 0.5.
// The time comes from the instance parameter `vat_time` (seconds), which NedoVatPlayer sets.
// No extension or compute: runs in every renderer, Compatibility included.
shader_type spatial;
render_mode cull_disabled;

uniform sampler2D vat_positions : filter_nearest, repeat_disable;
uniform sampler2D vat_normals : filter_nearest, repeat_disable;
uniform int vat_width = 1;
uniform int vat_rows = 1;
uniform int vat_frames = 1;
uniform float vat_fps = 30.0;
uniform bool vat_loop = true;
// The surface's first vertex in the textures (VERTEX_ID starts at 0 in every surface).
uniform int vat_vertex_offset = 0;
instance uniform float vat_time = 0.0;

uniform vec4 albedo : source_color = vec4(1.0);
uniform sampler2D albedo_texture : source_color, hint_default_white;
uniform vec2 uv_scale = vec2(1.0);
uniform vec2 uv_offset = vec2(0.0);
uniform float roughness : hint_range(0.0, 1.0) = 0.85;
uniform float metallic : hint_range(0.0, 1.0) = 0.0;

ivec2 vat_texel(int frame, int id) {
	return ivec2(id % vat_width, frame * vat_rows + id / vat_width);
}

void vertex() {
	int last = max(vat_frames - 1, 0);
	float f = vat_time * vat_fps;
	float at = vat_loop ? mod(f, float(vat_frames)) : clamp(f, 0.0, float(last));
	int f0 = min(int(floor(at)), last);
	float t = at - float(f0);
	int f1 = vat_loop ? (f0 + 1) % max(vat_frames, 1) : min(f0 + 1, last);
	int id = VERTEX_ID + vat_vertex_offset;
	vec3 p0 = texelFetch(vat_positions, vat_texel(f0, id), 0).xyz;
	vec3 p1 = texelFetch(vat_positions, vat_texel(f1, id), 0).xyz;
	vec3 n0 = texelFetch(vat_normals, vat_texel(f0, id), 0).xyz * 2.0 - 1.0;
	vec3 n1 = texelFetch(vat_normals, vat_texel(f1, id), 0).xyz * 2.0 - 1.0;
	VERTEX = mix(p0, p1, t);
	NORMAL = normalize(mix(n0, n1, t));
	UV = UV * uv_scale + uv_offset;
}

void fragment() {
	vec4 color = albedo * texture(albedo_texture, UV);
	ALBEDO = color.rgb;
	ROUGHNESS = roughness;
	METALLIC = metallic;
}
