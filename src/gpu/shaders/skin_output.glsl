#version 450
// Writes an embedded render mesh into the render textures, one thread per render vertex (texel
// (r % width, r / width)): the position is the weighted sum of its tet's corners (weights may be
// slightly outside [0, 1] for points just outside the tets), the normal is cof(F) n_rest with F the
// same weighting of the corners' deformation gradients (tet_deformation.glsl), normalised. Folds
// every position into `bounds` like render_output.glsl. CPU mirror: nedo::skin_points.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Corners { ivec4 corners[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Weights { vec4 weights[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer RestNormals { float rest_normals[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer VertexF { float vertex_f[]; };
layout(set = 0, binding = 5, std430) restrict buffer Bounds { uint bounds[]; };
layout(set = 0, binding = 6, rgba32f) uniform restrict writeonly image2D positions_image;
layout(set = 0, binding = 7, rgba32f) uniform restrict writeonly image2D normals_image;

layout(push_constant, std430) uniform Params {
	uint render_count;
	uint width;
	uint pad0;
	uint pad1;
}
params;

uint order_key(float f) {
	uint bits = floatBitsToUint(f);
	return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

void main() {
	uint r = NEDO_GLOBAL_INDEX;
	if (r >= params.render_count) {
		return;
	}
	ivec4 c = corners[r];
	vec4 w = weights[r];
	vec3 p = vec3(0.0);
	vec3 f0 = vec3(0.0);
	vec3 f1 = vec3(0.0);
	vec3 f2 = vec3(0.0);
	for (int k = 0; k < 4; ++k) {
		uint v = uint(c[k]);
		p += LOAD3(x, v) * w[k];
		f0 += LOAD3(vertex_f, 3u * v) * w[k];
		f1 += LOAD3(vertex_f, 3u * v + 1u) * w[k];
		f2 += LOAD3(vertex_f, 3u * v + 2u) * w[k];
	}
	// cof(F) n, with the columns of cof(F) = f1 x f2, f2 x f0, f0 x f1.
	vec3 rest = LOAD3(rest_normals, r);
	vec3 n = cross(f1, f2) * rest.x + cross(f2, f0) * rest.y + cross(f0, f1) * rest.z;
	float len = length(n);
	n = len > 0.0 ? n / len : vec3(0.0, 1.0, 0.0);
	ivec2 texel = ivec2(int(r % params.width), int(r / params.width));
	imageStore(positions_image, texel, vec4(p, 1.0));
	imageStore(normals_image, texel, vec4(n, 0.0));
	for (uint axis = 0u; axis < 3u; ++axis) {
		uint key = order_key(p[axis]);
		atomicMin(bounds[axis], key);
		atomicMin(bounds[3u + axis], ~key);
	}
}
