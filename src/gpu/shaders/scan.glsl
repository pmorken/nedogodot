#version 450
// Exclusive prefix sum, one workgroup: offsets[i] = counts[0] + ... + counts[i-1] for i <= count,
// so offsets[count] is the total. Each thread scans a contiguous chunk. Also records whether the
// total exceeds `capacity` in status[status_index] (1 = overflow, 0 = fits).

#include "common.glsl"

#define SCAN_GROUP 1024

layout(local_size_x = SCAN_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Counts { uint counts[]; };
layout(set = 0, binding = 1, std430) restrict writeonly buffer Offsets { uint offsets[]; };
layout(set = 0, binding = 2, std430) restrict writeonly buffer Status { uint status[]; };

layout(push_constant, std430) uniform Params {
	uint count;
	uint capacity;
	uint status_index;
	uint pad0;
}
params;

shared uint partial[SCAN_GROUP];

void main() {
	uint tid = gl_LocalInvocationID.x;
	uint chunk = (params.count + SCAN_GROUP - 1u) / SCAN_GROUP;
	uint begin = min(tid * chunk, params.count);
	uint end = min(begin + chunk, params.count);
	uint sum = 0u;
	for (uint i = begin; i < end; ++i) {
		sum += counts[i];
	}
	partial[tid] = sum;
	memoryBarrierShared();
	barrier();
	if (tid == 0u) {
		uint running = 0u;
		for (uint t = 0u; t < SCAN_GROUP; ++t) {
			uint value = partial[t];
			partial[t] = running;
			running += value;
		}
		offsets[params.count] = running;
		status[params.status_index] = running > params.capacity ? 1u : 0u;
	}
	memoryBarrierShared();
	barrier();
	uint running = partial[tid];
	for (uint i = begin; i < end; ++i) {
		offsets[i] = running;
		running += counts[i];
	}
}
