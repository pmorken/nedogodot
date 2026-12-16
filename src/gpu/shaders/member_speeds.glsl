#version 450
// Per-member sleep (BodyGroup): the largest vertex speed of each group member, one thread per
// vertex. speeds[1 + member] holds the float bits of the member's largest speed (non-negative
// floats order as uints, so atomicMax picks the largest); speeds[0] is the request's sequence
// number, so an asynchronous readback can be matched to its tick. `speeds` must be zeroed first.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Velocity { float velocity[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Member { int member_of_vertex[]; };
layout(set = 0, binding = 2, std430) restrict buffer Speeds { uint speeds[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint member_count;
	uint sequence;
	uint pad0;
}
params;

void main() {
	uint v = NEDO_GLOBAL_INDEX;
	if (v == 0u) {
		speeds[0] = params.sequence;
	}
	if (v >= params.vertex_count) {
		return;
	}
	int member = member_of_vertex[v];
	if (member < 0 || uint(member) >= params.member_count) {
		return;
	}
	atomicMax(speeds[1u + uint(member)], floatBitsToUint(length(LOAD3(velocity, v))));
}
