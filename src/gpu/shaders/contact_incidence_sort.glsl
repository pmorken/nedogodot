#version 450
// Sorts each vertex's incidence list (contact slots) ascending, one workgroup per vertex: a bitonic
// sort in shared memory for lists of up to SORT_MAX entries, a serial insertion sort beyond that
// (not expected at realistic contact densities; correct either way).

#include "common.glsl"

#define SORT_GROUP 256
#define SORT_MAX 2048

layout(local_size_x = SORT_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer IncOffsets { uint inc_offsets[]; };
layout(set = 0, binding = 1, std430) restrict buffer IncSlots { uint inc_slots[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

shared uint keys[SORT_MAX];

void main() {
	uint v = NEDO_GROUP_INDEX;
	if (v >= params.vertex_count) {
		return; // uniform across the workgroup
	}
	uint tid = gl_LocalInvocationID.x;
	uint begin = inc_offsets[v];
	uint count = inc_offsets[v + 1u] - begin;
	if (count < 2u) {
		return;
	}
	if (count > SORT_MAX) {
		if (tid == 0u) {
			for (uint i = begin + 1u; i < begin + count; ++i) {
				uint value = inc_slots[i];
				uint j = i;
				while (j > begin && inc_slots[j - 1u] > value) {
					inc_slots[j] = inc_slots[j - 1u];
					j -= 1u;
				}
				inc_slots[j] = value;
			}
		}
		return;
	}
	uint size = 2u;
	while (size < count) {
		size <<= 1u;
	}
	for (uint i = tid; i < size; i += SORT_GROUP) {
		keys[i] = i < count ? inc_slots[begin + i] : 0xFFFFFFFFu;
	}
	memoryBarrierShared();
	barrier();
	for (uint k = 2u; k <= size; k <<= 1u) {
		for (uint j = k >> 1u; j > 0u; j >>= 1u) {
			for (uint i = tid; i < size; i += SORT_GROUP) {
				uint partner = i ^ j;
				if (partner > i) {
					bool ascending = (i & k) == 0u;
					uint a = keys[i];
					uint b = keys[partner];
					if ((a > b) == ascending) {
						keys[i] = b;
						keys[partner] = a;
					}
				}
			}
			memoryBarrierShared();
			barrier();
		}
	}
	for (uint i = tid; i < count; i += SORT_GROUP) {
		inc_slots[begin + i] = keys[i];
	}
}
