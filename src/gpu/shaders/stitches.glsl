#version 450
// Per-stitch gradients into the element slot array (3 slots per stitch, from stitch_slots): the
// gap x_i - x_j - r (x_k - x_j) times k for i, -(1 - r) times that for j, -r times that for k.
// CPU mirror: nedo::element_gradients (elements::stitch_gap), same operation order.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Stitches { ivec4 stitches[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer StitchData { vec2 stitch_data[]; }; // ratio, k
layout(set = 0, binding = 3, std430) restrict writeonly buffer Slots { float slots[]; };

layout(push_constant, std430) uniform Params {
	uint stitch_count;
	uint stitch_slots;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint s = NEDO_GLOBAL_INDEX;
	if (s >= params.stitch_count) {
		return;
	}
	ivec4 stitch = stitches[s];
	float ratio = stitch_data[s].x;
	vec3 xi = LOAD3(positions, uint(stitch.x));
	vec3 xj = LOAD3(positions, uint(stitch.y));
	vec3 xk = LOAD3(positions, uint(stitch.z));
	precise vec3 gap = (xi - xj) - ratio * (xk - xj);
	precise vec3 force = stitch_data[s].y * gap;
	uint base = params.stitch_slots + 3u * s;
	STORE3(slots, base, force);
	STORE3(slots, base + 1u, -(1.0 - ratio) * force);
	STORE3(slots, base + 2u, -ratio * force);
}
