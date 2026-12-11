#version 450
// Contact with colliders (GPU nedo::ClothSolver::count_collider_contacts), one thread per (vertex,
// collider): counts[1 + member * colliders + c] counts the vertices of each group member that end
// the step within `distance` of collider c's contact plane. counts[0] is the request's sequence
// number, so an asynchronous readback can be matched to its tick. `counts` must be zeroed first.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Points { float points[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Normals { float normals[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer Member { int member_of_vertex[]; };
layout(set = 0, binding = 4, std430) restrict buffer Counts { uint counts[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint collider_count;
	uint member_count;
	uint sequence;
	float distance;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

void main() {
	uint idx = NEDO_GLOBAL_INDEX;
	if (idx == 0u) {
		counts[0] = params.sequence;
	}
	if (idx >= params.vertex_count * params.collider_count) {
		return;
	}
	uint v = idx / params.collider_count;
	uint c = idx % params.collider_count;
	int member = member_of_vertex[v];
	if (member < 0 || uint(member) >= params.member_count) {
		return;
	}
	if (dot(LOAD3(positions, v) - LOAD3(points, idx), LOAD3(normals, idx)) < params.distance) {
		atomicAdd(counts[1u + uint(member) * params.collider_count + c], 1u);
	}
}
