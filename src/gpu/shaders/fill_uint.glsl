#version 450
// Sets `count` uints of `data` to `value` (counters and atomics reset inside a compute list).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict writeonly buffer Data { uint data[]; };

layout(push_constant, std430) uniform Params {
	uint count;
	uint value;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	if (i < params.count) {
		data[i] = params.value;
	}
}
