#version 450
// Per-triangle stretching gradients into the element slot array (3 slots per face):
// slot 3f + 0 = -(g1 + g2), 3f + 1 = g1, 3f + 2 = g2. CPU mirror: nedo::element_gradients.

#include "common.glsl"
#include "cloth_math.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer DmInverse { vec4 dm_inverse[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer FaceArea { float face_area[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Slots { float slots[]; };

layout(push_constant, std430) uniform Params {
	uint face_count;
	float mu;
	float bulk;
	float slope;
}
params;

void main() {
	uint f = NEDO_GLOBAL_INDEX;
	if (f >= params.face_count) {
		return;
	}
	if (face_area[f] == 0.0) {
		return; // tet boundary face: no cloth stretching, its slots stay zero
	}
	uint i = uint(faces[3u * f]);
	uint j = uint(faces[3u * f + 1u]);
	uint k = uint(faces[3u * f + 2u]);
	vec3 xi = LOAD3(positions, i);
	vec3 g1;
	vec3 g2;
	stretching_gradient(LOAD3(positions, j) - xi, LOAD3(positions, k) - xi, dm_inverse[f], face_area[f], params.mu,
			params.bulk, params.slope, g1, g2);
	STORE3(slots, 3u * f, -(g1 + g2));
	STORE3(slots, 3u * f + 1u, g1);
	STORE3(slots, 3u * f + 2u, g2);
}
