#version 450
// Iteration proposal (ClothSolver::step): proposal = candidate + update, then pinned vertices are
// placed at their targets (apply_pins).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Candidate { float candidate[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Update { float update[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer PinSlot { int pin_slot[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer PinTargets { float pin_targets[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Proposal { float proposal[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	if (i >= params.vertex_count) {
		return;
	}
	vec3 p = LOAD3(candidate, i) + LOAD3(update, i);
	int slot = pin_slot[i];
	if (slot >= 0) {
		p = LOAD3(pin_targets, uint(slot));
	}
	STORE3(proposal, i, p);
}
