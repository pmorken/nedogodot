#version 450
// Per-tet Stable Neo-Hookean gradients into the element slot array (4 slots per tet, from
// tet_slots): slot tet_slots + 4t + c is the gradient w.r.t. corner c. CPU mirror:
// nedo::element_gradients (elements::tet_elasticity, src/core/cloth_elements.h), same operation
// order.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Tets { ivec4 tets[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer DmInverse { float dm[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer TetWeight { float tet_weight[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Slots { float slots[]; };

layout(push_constant, std430) uniform Params {
	uint tet_count;
	uint tet_slots;
	float mu;
	float lambda;
}
params;

void main() {
	uint t = NEDO_GLOBAL_INDEX;
	if (t >= params.tet_count) {
		return;
	}
	ivec4 tet = tets[t];
	vec3 x0 = LOAD3(positions, uint(tet.x));
	vec3 e1 = LOAD3(positions, uint(tet.y)) - x0;
	vec3 e2 = LOAD3(positions, uint(tet.z)) - x0;
	vec3 e3 = LOAD3(positions, uint(tet.w)) - x0;
	uint m = 9u * t; // row-major Dm^-1
	// Columns of F = [e1 e2 e3] Dm^-1.
	vec3 f0 = e1 * dm[m + 0u] + e2 * dm[m + 3u] + e3 * dm[m + 6u];
	vec3 f1 = e1 * dm[m + 1u] + e2 * dm[m + 4u] + e3 * dm[m + 7u];
	vec3 f2 = e1 * dm[m + 2u] + e2 * dm[m + 5u] + e3 * dm[m + 8u];
	// Columns of cof(F) = d(det F)/dF.
	vec3 c0 = cross(f1, f2);
	vec3 c1 = cross(f2, f0);
	vec3 c2 = cross(f0, f1);
	float stretch = dot(f0, c0) - 1.0 - params.mu / params.lambda;
	float pressure = params.lambda * stretch;
	// H = weight * P * Dm^-T with P = mu F + pressure cof(F); its columns are the corner gradients.
	vec3 p0 = params.mu * f0 + pressure * c0;
	vec3 p1 = params.mu * f1 + pressure * c1;
	vec3 p2 = params.mu * f2 + pressure * c2;
	float weight = tet_weight[t];
	vec3 g1 = weight * (p0 * dm[m + 0u] + p1 * dm[m + 1u] + p2 * dm[m + 2u]);
	vec3 g2 = weight * (p0 * dm[m + 3u] + p1 * dm[m + 4u] + p2 * dm[m + 5u]);
	vec3 g3 = weight * (p0 * dm[m + 6u] + p1 * dm[m + 7u] + p2 * dm[m + 8u]);
	uint base = params.tet_slots + 4u * t;
	STORE3(slots, base, -g1 - g2 - g3);
	STORE3(slots, base + 1u, g1);
	STORE3(slots, base + 2u, g2);
	STORE3(slots, base + 3u, g3);
}
