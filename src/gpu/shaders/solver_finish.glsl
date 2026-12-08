#version 450
// End of a step (ClothSolver::step "finish"): previous_velocity = velocity,
// velocity = (candidate - positions) / dt, positions = candidate.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Candidate { float candidate[]; };
layout(set = 0, binding = 1, std430) restrict buffer Positions { float positions[]; };
layout(set = 0, binding = 2, std430) restrict buffer Velocity { float velocity[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer PreviousVelocity { float previous_velocity[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	float dt;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	if (i >= params.vertex_count) {
		return;
	}
	vec3 c = LOAD3(candidate, i);
	STORE3(previous_velocity, i, LOAD3(velocity, i));
	STORE3(velocity, i, (c - LOAD3(positions, i)) / params.dt);
	STORE3(positions, i, c);
}
