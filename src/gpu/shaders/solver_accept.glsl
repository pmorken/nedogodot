#version 450
// Accepts a projected step: candidate = projected. With write_update, the history keeps the
// *applied* update, last_update = projected - candidate (ClothSolver::step).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Projected { float projected[]; };
layout(set = 0, binding = 1, std430) restrict buffer Candidate { float candidate[]; };
layout(set = 0, binding = 2, std430) restrict writeonly buffer LastUpdate { float last_update[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint write_update;
	uint update_count; // last_update holds the simulated vertices only
	uint pad1;
}
params;

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	if (i >= params.vertex_count) {
		return;
	}
	vec3 p = LOAD3(projected, i);
	if (params.write_update != 0u && i < params.update_count) {
		STORE3(last_update, i, p - LOAD3(candidate, i));
	}
	STORE3(candidate, i, p);
}
