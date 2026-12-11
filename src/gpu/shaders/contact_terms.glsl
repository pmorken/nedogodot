#version 450
// Cloth self-contact forces (the cloth_pairs part of nedo::cloth_gradient), one thread per pair (row
// entry p below the row total and the capacity; the rest exit). For pair P (VT: its row index; EE: vt_capacity + its row index) the gradient contribution
// to its corner c is written to contact_slots[4P + c]; inactive pairs write zeros. The per-vertex
// sum happens in cloth_gradient.glsl through the incidence index.

#include "common.glsl"
#include "cloth_math.glsl"
#include "geometry.glsl"
#include "cloth_contact.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer X { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Current { float current[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer Edges { int edges[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer RowOffsets { uint row_offsets[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer RowItems { int row_items[]; };
layout(set = 0, binding = 6, std430) restrict writeonly buffer ContactSlots { float contact_slots[]; };
layout(set = 0, binding = 7, std430) restrict readonly buffer RowOwner { int row_owner[]; };

layout(push_constant, std430) uniform Params {
	uint count; // row owners: vertices (VT) or edges (EE); row_offsets[count] is the pair total
	uint kind;  // 0 VT, 1 EE
	uint pair_base; // 0 for VT, vt_capacity for EE
	uint capacity;  // row capacity of this kind
	float radius;
	float stiffness;
	float friction;
	float friction_epsilon; // friction_eps * dt
	float edge_epsilon;
	// Collider triangles in DAT (dat_bodies.h): primitives at or past these counts are colliders'.
	// VT pairs owner < simulated_a (vertices) and item < simulated_b (faces) and EE pairs item <
	// simulated_a (edges) are cloth self-contact; collider-vertex / simulated-face VT and simulated /
	// collider EE pairs are cross contact (nedo::cross_contact_gradient) with the cross_* values;
	// simulated-vertex / collider-face pairs exert no force here (the contact planes cover them).
	uint simulated_a;
	uint simulated_b;
	uint pad0;
	float cross_radius;
	float cross_stiffness;
	float cross_friction;
	uint pad1;
}
params;

void write_pair(uint pair, PairGeometry g) {
	vec3 contribution[4] = vec3[4](vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
	float distance = length(g.separation);
	if (g.hit && !isinf(distance) && !isnan(distance) && distance < params.radius) {
		float load = contact_load(distance, params.radius, params.stiffness);
		vec3 normal = vec3(0.0);
		if (distance > 0.0) {
			normal = g.separation / distance;
		} else {
			load = 0.0;
		}
		vec3 relative = vec3(0.0);
		for (int c = 0; c < 4; ++c) {
			// `precise`: x - current is exact for nearby points; see cloth_gradient.glsl.
			precise vec3 moved = LOAD3(x, uint(g.ids[c])) - LOAD3(current, uint(g.ids[c]));
			relative += g.weights[c] * moved;
		}
		vec3 force = -load * normal + friction_gradient(relative, normal, params.friction * load, params.friction_epsilon);
		for (int c = 0; c < 4; ++c) {
			contribution[c] = g.weights[c] * force;
		}
	}
	for (uint c = 0u; c < 4u; ++c) {
		STORE3(contact_slots, 4u * pair + c, contribution[c]);
	}
}

// nedo::cross_pair (upstream _cross_contact_pair): a plain bounds cull, no force at distance 0.
void write_cross_pair(uint pair, ivec4 ids, bool vt) {
	vec3 contribution[4] = vec3[4](vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
	float radius = params.cross_radius;
	vec3 separation = vec3(0.0);
	vec4 weights = vec4(0.0);
	bool near = false;
	if (vt) {
		vec3 point = LOAD3(x, uint(ids.x));
		vec3 a = LOAD3(x, uint(ids.y));
		vec3 b = LOAD3(x, uint(ids.z));
		vec3 c = LOAD3(x, uint(ids.w));
		vec3 gap = max(max(min(a, min(b, c)) - point, point - max(a, max(b, c))), vec3(0.0));
		if (dot(gap, gap) < radius * radius) {
			vec3 closest;
			vec3 bary;
			triangle_closest_point(a, b, c, point, closest, bary);
			separation = point - closest;
			weights = vec4(1.0, -bary.x, -bary.y, -bary.z);
			near = true;
		}
	} else {
		vec3 a = LOAD3(x, uint(ids.x));
		vec3 b = LOAD3(x, uint(ids.y));
		vec3 c = LOAD3(x, uint(ids.z));
		vec3 d = LOAD3(x, uint(ids.w));
		vec3 gap = max(max(min(a, b) - max(c, d), min(c, d) - max(a, b)), vec3(0.0));
		if (dot(gap, gap) < radius * radius) {
			vec3 st = closest_point_edge_edge(a, b, c, d, params.edge_epsilon);
			weights = vec4(1.0 - st.x, st.x, st.y - 1.0, -st.y);
			separation = (a + st.x * (b - a)) - (c + st.y * (d - c));
			near = true;
		}
	}
	float distance = length(separation);
	if (near && distance > 1.0e-9 && distance < radius) {
		vec3 normal = separation / distance;
		float load = contact_load(distance, radius, params.cross_stiffness);
		vec3 slip = vec3(0.0);
		for (int k = 0; k < 4; ++k) {
			precise vec3 moved = LOAD3(x, uint(ids[k])) - LOAD3(current, uint(ids[k]));
			slip += weights[k] * moved;
		}
		vec3 force = friction_gradient(slip, normal, params.cross_friction * load, params.friction_epsilon) - load * normal;
		for (int k = 0; k < 4; ++k) {
			contribution[k] = weights[k] * force;
		}
	}
	for (uint k = 0u; k < 4u; ++k) {
		STORE3(contact_slots, 4u * pair + k, contribution[k]);
	}
}

void main() {
	uint p = NEDO_GLOBAL_INDEX;
	if (p >= min(row_offsets[params.count], params.capacity)) {
		return;
	}
	uint owner = uint(row_owner[p]);
	int item = row_items[p];
	PairGeometry g;
	bool simulated = params.kind == 0u ? owner < params.simulated_a && uint(item) < params.simulated_b
									   : uint(item) < params.simulated_a;
	bool cross_pair = params.kind == 0u ? owner >= params.simulated_a && uint(item) < params.simulated_b
										: uint(item) >= params.simulated_a;
	if (cross_pair) {
		ivec4 ids = params.kind == 0u
				? ivec4(int(owner), faces[3 * item], faces[3 * item + 1], faces[3 * item + 2])
				: ivec4(edges[2u * owner], edges[2u * owner + 1u], edges[2 * item], edges[2 * item + 1]);
		write_cross_pair(params.pair_base + p, ids, params.kind == 0u);
		return;
	}
	if (!simulated) {
		g.hit = false;
		g.separation = vec3(0.0);
	} else if (params.kind == 0u) {
		ivec4 ids = ivec4(int(owner), faces[3 * item], faces[3 * item + 1], faces[3 * item + 2]);
		g = resolve_vt(LOAD3(x, owner), LOAD3(x, uint(ids.y)), LOAD3(x, uint(ids.z)), LOAD3(x, uint(ids.w)), ids,
				params.radius);
	} else {
		ivec4 ids = ivec4(edges[2u * owner], edges[2u * owner + 1u], edges[2 * item], edges[2 * item + 1]);
		g = resolve_ee(LOAD3(x, uint(ids.x)), LOAD3(x, uint(ids.y)), LOAD3(x, uint(ids.z)), LOAD3(x, uint(ids.w)), ids,
				params.radius, params.edge_epsilon);
	}
	write_pair(params.pair_base + p, g);
}
