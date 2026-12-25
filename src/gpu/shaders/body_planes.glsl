#version 450
// Per-vertex collider contact planes. GPU port of nedo::build_body_planes (src/core/colliders.cpp):
// one invocation per (vertex, collider) pair, entry index = vertex * collider_count + collider.
// Mesh colliders (shape 4) keep their node and face offsets into `mesh_data` in the radius and
// half-height slots (as bits), their local bounds in the half-extents and plane-normal slots and
// their cull distance in the plane-d slot, whether they are in DAT in the plane-normal's w; a
// deforming mesh (vec4 11) uses its MeshPool entry.

#include "common.glsl"
#include "cloth_math.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Colliders { vec4 colliders[]; };
layout(set = 0, binding = 2, std430) restrict writeonly buffer Points { float points[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer Displacement { float displacement[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Normals { float normals[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer MeshData { vec4 mesh_data[]; };

#include "collider_mesh.glsl"

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint collider_count;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint idx = NEDO_GLOBAL_INDEX;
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

	vec3 x = LOAD3(positions, v);
	vec3 q = pose_inverse_apply(c0, c1, c2, co, x);
	vec3 local_point;
	vec3 local_normal;
	vec3 local_before; // where that material point was at the step start (local)
	if (int(header.x) == 4) {
		// Mesh: far vertices get a plane 1e8 below them (no force), as nedo::build_body_planes.
		float cull = extents.w;
		if (cull > 0.0) {
			float grow = cull / max(length(c0), NEDO_COLLIDER_TINY);
			if (any(lessThan(q, extents.xyz - vec3(grow))) || any(greaterThan(q, plane_normal + vec3(grow)))) {
				STORE3(points, idx, x - vec3(0.0, 1e8, 0.0));
				STORE3(normals, idx, vec3(0.0, 1.0, 0.0));
				STORE3(displacement, idx, vec3(0.0));
				return;
			}
		}
		vec4 motion = colliders[base + 11u];
		if (motion.x != 0.0) {
			// Deforming: the surface at the substep's end, and the same material point at its start.
			MovingMesh m = moving_mesh(floatBitsToUint(motion.y), motion.w);
			int face;
			vec3 bary;
			moving_mesh_closest(m, q, local_point, local_normal, face, bary);
			local_before = moving_mesh_point(m, face, bary, motion.z);
		} else {
			mesh_closest(floatBitsToUint(header.y), floatBitsToUint(header.z), q, local_point, local_normal);
			local_before = local_point;
		}
		if (colliders[base + 2u].w != 0.0 && dot(q - local_point, local_normal) < 0.0) {
			local_normal = -local_normal; // in DAT: never pushed in (nedo::Collider::dat_body)
		}
	} else {
		local_closest(int(header.x), header.y, header.z, extents.xyz, plane_normal, extents.w, q, local_point,
				local_normal);
		local_before = local_point;
	}
	vec3 normal = normalized_or(pose_apply_vector(c0, c1, c2, local_normal), vec3(0.0, 1.0, 0.0));
	vec3 point = pose_apply(c0, c1, c2, co, local_point) + normal * margin;
	// Motion of the same material surface point from the previous pose to the current one.
	vec3 before = pose_apply(p0, p1, p2, po, local_before) +
			normalized_or(pose_apply_vector(p0, p1, p2, local_normal), vec3(0.0, 1.0, 0.0)) * margin;
	STORE3(points, idx, point);
	STORE3(normals, idx, normal);
	STORE3(displacement, idx, point - before);
}
