#version 450
// Per-vertex gradient of the incremental potential: inertia, gravity and external acceleration,
// body contact and lagged friction against the per-vertex collider planes, then the vertex's
// stretching / bending element slots summed in the CPU's order, and (when has_contacts) its cloth
// self-contact sum (contact_gather.glsl). Attachment springs add k (x - target) after body contact
// (one merged spring per vertex, cloth_buffers.h pack_attachments). GPU port of
// nedo::cloth_gradient (src/core/cloth_energy.cpp).

#include "common.glsl"
#include "cloth_math.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer X { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Inertial { float inertial[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Current { float current[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer VertexMass { float vertex_mass[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer GatherOffsets { int gather_offsets[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer GatherSlots { int gather_slots[]; };
layout(set = 0, binding = 6, std430) restrict readonly buffer Slots { float slots[]; };
layout(set = 0, binding = 7, std430) restrict readonly buffer BodyPoints { float body_points[]; };
layout(set = 0, binding = 8, std430) restrict readonly buffer BodyDisplacement { float body_displacement[]; };
layout(set = 0, binding = 9, std430) restrict readonly buffer BodyNormals { float body_normals[]; };
layout(set = 0, binding = 10, std430) restrict writeonly buffer Gradient { float gradient[]; };
layout(set = 0, binding = 11, std430) restrict readonly buffer ContactSum { float contact_sum[]; };
layout(set = 0, binding = 12, std430) restrict readonly buffer AttachSlot { int attach_slot[]; };
layout(set = 0, binding = 13, std430) restrict readonly buffer AttachData { vec4 attach_data[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint body_shapes; // colliders per vertex (0: no body contact)
	float dt;
	float gravity;
	float external_x;
	float external_y;
	float external_z;
	float friction;
	float friction_epsilon; // friction_eps * dt
	float body_radius;
	float body_stiffness;
	uint has_contacts;
	uint has_attachments;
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
	float mass = vertex_mass[i];
	vec3 xi = LOAD3(x, i);
	vec3 g = mass * (xi - LOAD3(inertial, i)) / (params.dt * params.dt);
	g.y += params.gravity * mass;
	g -= mass * vec3(params.external_x, params.external_y, params.external_z);

	if (params.body_shapes > 0u) {
		vec3 contact = vec3(0.0);
		vec3 slip = vec3(0.0);
		vec3 ci = LOAD3(current, i);
		for (uint s = 0u; s < params.body_shapes; ++s) {
			uint idx = i * params.body_shapes + s;
			vec3 normal = LOAD3(body_normals, idx);
			float gap = dot(xi - LOAD3(body_points, idx), normal);
			float load = contact_load(gap, params.body_radius, params.body_stiffness);
			if (load > 0.0) {
				contact -= load * normal;
				// `precise`: (x - current) is exact for nearby points and the slip may nearly cancel
				// the displacement; without it the driver may reassociate into x - (current + d),
				// losing ~3 digits in friction's smoothing region.
				precise vec3 relative = (xi - ci) - LOAD3(body_displacement, idx);
				slip += friction_gradient(relative, normal, params.friction * load, params.friction_epsilon);
			}
		}
		g += contact + slip;
	}
	if (params.has_attachments != 0u) {
		int a = attach_slot[i];
		if (a >= 0) {
			// nedo::cloth_gradient: linear up to the reach, a constant pull beyond it.
			vec4 spring = attach_data[2 * a];
			float reach = attach_data[2 * a + 1].x;
			vec3 d = xi - spring.xyz;
			float stretch = length(d);
			g += spring.w * (reach > 0.0 && stretch > reach ? d * (reach / stretch) : d);
		}
	}

	for (int k = gather_offsets[i]; k < gather_offsets[i + 1u]; ++k) {
		g += LOAD3(slots, uint(gather_slots[k]));
	}
	if (params.has_contacts != 0u) {
		g += LOAD3(contact_sum, i);
	}
	STORE3(gradient, i, g);
}
