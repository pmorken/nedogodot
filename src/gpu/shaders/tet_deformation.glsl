#version 450
// Volume-weighted mean deformation gradient around each simulated vertex, for skinning an
// embedded render mesh: F_v = sum over the vertex's tets (ascending) of volume * F, divided by
// their total volume (identity for a vertex in no tet). One thread per vertex; writes the three
// columns of F_v, 9 floats per vertex. CPU mirror: nedo::vertex_deformation
// (src/core/tet_embedding.cpp), same order.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Tets { ivec4 tets[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer DmInverse { float dm[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer TetVolume { float tet_volume[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer VertexTetOffsets { int vertex_tet_offsets[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer VertexTets { int vertex_tets[]; };
layout(set = 0, binding = 6, std430) restrict writeonly buffer VertexF { float vertex_f[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

void main() {
	uint v = NEDO_GLOBAL_INDEX;
	if (v >= params.vertex_count) {
		return;
	}
	vec3 a0 = vec3(0.0);
	vec3 a1 = vec3(0.0);
	vec3 a2 = vec3(0.0);
	float volume = 0.0;
	for (int k = vertex_tet_offsets[v]; k < vertex_tet_offsets[v + 1u]; ++k) {
		uint t = uint(vertex_tets[k]);
		ivec4 tet = tets[t];
		vec3 x0 = LOAD3(x, uint(tet.x));
		vec3 e1 = LOAD3(x, uint(tet.y)) - x0;
		vec3 e2 = LOAD3(x, uint(tet.z)) - x0;
		vec3 e3 = LOAD3(x, uint(tet.w)) - x0;
		uint m = 9u * t;
		float w = tet_volume[t];
		a0 += (e1 * dm[m + 0u] + e2 * dm[m + 3u] + e3 * dm[m + 6u]) * w;
		a1 += (e1 * dm[m + 1u] + e2 * dm[m + 4u] + e3 * dm[m + 7u]) * w;
		a2 += (e1 * dm[m + 2u] + e2 * dm[m + 5u] + e3 * dm[m + 8u]) * w;
		volume += w;
	}
	if (volume > 0.0) {
		a0 = a0 / volume;
		a1 = a1 / volume;
		a2 = a2 / volume;
	} else {
		a0 = vec3(1.0, 0.0, 0.0);
		a1 = vec3(0.0, 1.0, 0.0);
		a2 = vec3(0.0, 0.0, 1.0);
	}
	STORE3(vertex_f, 3u * v, a0);
	STORE3(vertex_f, 3u * v + 1u, a1);
	STORE3(vertex_f, 3u * v + 2u, a2);
}
