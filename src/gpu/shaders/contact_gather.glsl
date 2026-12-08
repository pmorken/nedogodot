#version 450
// Sums each vertex's cloth self-contact slots (listed by the incidence index) into contact_sum,
// one workgroup per vertex: each thread adds every NEDO_GROUP_SIZE-th slot of the list, then a tree
// reduction in shared memory. The order is fixed, so results are deterministic; it is not the CPU's
// serial order, so the sum differs from the CPU by rounding (the kernel checks compare against a
// double-precision reference).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer IncOffsets { uint inc_offsets[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer IncSlots { uint inc_slots[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer ContactSlots { float contact_slots[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer ContactSum { float contact_sum[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

shared vec3 partial[NEDO_GROUP_SIZE];

void main() {
	uint v = NEDO_GROUP_INDEX;
	if (v >= params.vertex_count) {
		return; // uniform across the workgroup
	}
	uint tid = gl_LocalInvocationID.x;
	vec3 sum = vec3(0.0);
	for (uint k = inc_offsets[v] + tid; k < inc_offsets[v + 1u]; k += NEDO_GROUP_SIZE) {
		sum += LOAD3(contact_slots, inc_slots[k]);
	}
	partial[tid] = sum;
	memoryBarrierShared();
	barrier();
	for (uint stride = NEDO_GROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
		if (tid < stride) {
			partial[tid] += partial[tid + stride];
		}
		memoryBarrierShared();
		barrier();
	}
	if (tid == 0u) {
		STORE3(contact_sum, v, partial[0]);
	}
}
