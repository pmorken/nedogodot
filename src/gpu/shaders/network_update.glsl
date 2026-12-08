#version 450
// Per-vertex update = step * tanh(direction), also stored as the history's last_update.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Direction { float direction[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer ScaleState { float scale_state[]; };
layout(set = 0, binding = 2, std430) restrict writeonly buffer Update { float update[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer LastUpdate { float last_update[]; };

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
	vec3 step = vec3(scale_state[3], scale_state[4], scale_state[5]);
	vec3 u = step * tanh(LOAD3(direction, v));
	STORE3(update, v, u);
	STORE3(last_update, v, u);
}
