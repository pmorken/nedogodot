#version 450
// Per-hinge bending gradients into the element slot array (4 slots per hinge, after the face
// slots). CPU mirror: nedo::element_gradients.

#include "common.glsl"
#include "cloth_math.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Hinges { ivec4 hinges[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer BendingWeight { float bending_weight[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer Slots { float slots[]; };

layout(push_constant, std430) uniform Params {
	uint hinge_count;
	uint face_slots;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint h = gl_GlobalInvocationID.x;
	if (h >= params.hinge_count) {
		return;
	}
	ivec4 hinge = hinges[h];
	vec3 g0;
	vec3 g1;
	vec3 g2;
	vec3 g3;
	bending_gradient(LOAD3(positions, uint(hinge.x)), LOAD3(positions, uint(hinge.y)), LOAD3(positions, uint(hinge.z)),
			LOAD3(positions, uint(hinge.w)), bending_weight[h], g0, g1, g2, g3);
	uint base = params.face_slots + 4u * h;
	STORE3(slots, base, g0);
	STORE3(slots, base + 1u, g1);
	STORE3(slots, base + 2u, g2);
	STORE3(slots, base + 3u, g3);
}
