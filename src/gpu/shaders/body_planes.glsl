#version 450
// Per-vertex collider contact planes. GPU port of nedo::build_body_planes (src/core/colliders.cpp):
// one invocation per (vertex, collider) pair, entry index = vertex * collider_count + collider.

#include "common.glsl"
#include "cloth_math.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Colliders { vec4 colliders[]; };
layout(set = 0, binding = 2, std430) restrict writeonly buffer Points { float points[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer Displacement { float displacement[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Normals { float normals[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint collider_count;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint idx = gl_GlobalInvocationID.x;
	if (idx >= params.vertex_count * params.collider_count) {
		return;
	}
	uint v = idx / params.collider_count;
	uint base = (idx % params.collider_count) * NEDO_COLLIDER_VEC4S;
	vec4 header = colliders[base];
	vec4 extents = colliders[base + 1u];
	vec3 plane_normal = colliders[base + 2u].xyz;
	vec3 c0 = colliders[base + 3u].xyz;
	vec3 c1 = colliders[base + 4u].xyz;
	vec3 c2 = colliders[base + 5u].xyz;
	vec3 co = colliders[base + 6u].xyz;
	vec3 p0 = colliders[base + 7u].xyz;
	vec3 p1 = colliders[base + 8u].xyz;
	vec3 p2 = colliders[base + 9u].xyz;
	vec3 po = colliders[base + 10u].xyz;
	float margin = header.w;

	vec3 local_point;
	vec3 local_normal;
	local_closest(int(header.x), header.y, header.z, extents.xyz, plane_normal, extents.w,
			pose_inverse_apply(c0, c1, c2, co, LOAD3(positions, v)), local_point, local_normal);
	vec3 normal = normalized_or(pose_apply_vector(c0, c1, c2, local_normal), vec3(0.0, 1.0, 0.0));
	vec3 point = pose_apply(c0, c1, c2, co, local_point) + normal * margin;
	// Motion of the same material surface point from the previous pose to the current one.
	vec3 before = pose_apply(p0, p1, p2, po, local_point) +
			normalized_or(pose_apply_vector(p0, p1, p2, local_normal), vec3(0.0, 1.0, 0.0)) * margin;
	STORE3(points, idx, point);
	STORE3(normals, idx, normal);
	STORE3(displacement, idx, point - before);
}
