#version 450
// Sorts each vertex's incidence list (contact slots) ascending, one workgroup per vertex: a bitonic
// sort in shared memory for lists of up to SORT_MAX entries, a serial heapsort beyond that (not
// expected at realistic contact densities; correct either way).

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

// Heapsort of inc_slots[begin, begin + count) on one thread (lists longer than SORT_MAX).
void sift_down(uint begin, uint root, uint end) {
	while (2u * root + 1u < end) {
		uint child = 2u * root + 1u;
		if (child + 1u < end && inc_slots[begin + child] < inc_slots[begin + child + 1u]) {
			child += 1u;
		}
		if (inc_slots[begin + root] >= inc_slots[begin + child]) {
			return;
		}
		uint swap = inc_slots[begin + root];
		inc_slots[begin + root] = inc_slots[begin + child];
		inc_slots[begin + child] = swap;
		root = child;
	}
}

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
			for (uint start = count / 2u; start > 0u; --start) {
				sift_down(begin, start - 1u, count);
			}
			for (uint end = count; end > 1u; --end) {
				uint swap = inc_slots[begin];
				inc_slots[begin] = inc_slots[begin + end - 1u];
				inc_slots[begin + end - 1u] = swap;
				sift_down(begin, 0u, end - 1u);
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
