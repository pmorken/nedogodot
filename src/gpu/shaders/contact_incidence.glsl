#version 450
// Incidence index of the contact pairs: for each vertex, the contact slots (4 * pair + corner) that
// add to its gradient, ascending, so cloth_gradient.glsl sums them in the CPU's pair order. Built
// once per detection:
//   mode 0 (per pair row owner): inc_count[corner vertex] += 1         (inc_count zeroed first)
//   mode 1 (per pair row owner): inc_slots[inc_offsets[v] + cursor] = slot (inc_cursor zeroed first)
// then contact_incidence_sort.glsl sorts each vertex's slots.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Edges { int edges[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer RowOffsets { uint row_offsets[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer RowItems { int row_items[]; };
layout(set = 0, binding = 4, std430) restrict buffer IncCount { uint inc_count[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer IncOffsets { uint inc_offsets[]; };
layout(set = 0, binding = 6, std430) restrict buffer IncCursor { uint inc_cursor[]; };
layout(set = 0, binding = 7, std430) restrict buffer IncSlots { uint inc_slots[]; };

layout(push_constant, std430) uniform Params {
	uint count; // row owners
	uint kind;  // 0 VT, 1 EE
	uint mode;
	uint pair_base; // 0 for VT, vt_capacity for EE
	uint capacity;  // row capacity of this kind
	// Collider triangles in DAT: simulated-vertex / collider-face pairs exert no contact force and
	// are left out; cross pairs (collider-vertex / simulated-face VT, simulated / collider EE) list
	// only their simulated corners. Simulated pairs: VT owner < simulated_a and item < simulated_b,
	// EE item < simulated_a.
	uint simulated_a;
	uint simulated_b;
	uint pad0;
}
params;

void visit(uint vertex, uint slot) {
	if (params.mode == 0u) {
		atomicAdd(inc_count[vertex], 1u);
	} else {
		inc_slots[inc_offsets[vertex] + atomicAdd(inc_cursor[vertex], 1u)] = slot;
	}
}

void main() {
	uint id = NEDO_GLOBAL_INDEX;
	if (id >= params.count) {
		return;
	}
	uint end = min(row_offsets[id + 1u], params.capacity);
	for (uint p = row_offsets[id]; p < end; ++p) {
		int item = row_items[p];
		uint first_corner = 0u; // corners [first_corner, last_corner) are simulated
		uint last_corner = 4u;
		if (params.kind == 0u) {
			if (uint(item) >= params.simulated_b) {
				continue; // a simulated vertex against a collider face
			}
			first_corner = id < params.simulated_a ? 0u : 1u;
		} else if (uint(item) >= params.simulated_a) {
			last_corner = 2u; // a collider edge
		}
		ivec4 ids = params.kind == 0u ? ivec4(int(id), faces[3 * item], faces[3 * item + 1], faces[3 * item + 2])
									  : ivec4(edges[2u * id], edges[2u * id + 1u], edges[2 * item], edges[2 * item + 1]);
		uint base = 4u * (params.pair_base + p);
		for (uint c = first_corner; c < last_corner; ++c) {
			visit(uint(ids[c]), base + c);
		}
	}
}
