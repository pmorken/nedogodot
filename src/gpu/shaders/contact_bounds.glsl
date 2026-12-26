#version 450
// AABBs of every face (ids 0..F-1) and edge (ids F..F+E-1), and the largest extent (AABB side) of
// each kind: extents[0] simulated faces, [1] simulated edges, [2] collider faces, [3] collider edges
// (float bits, maxed with atomicMax: valid for non-negative floats, and exact regardless of order).
// Primitives flagged in large_mask (collider triangles too large for the grid) do not count.
// `extents` must be zeroed first.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer X { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Edges { int edges[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer FaceBounds { float face_bounds[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer EdgeBounds { float edge_bounds[]; };
layout(set = 0, binding = 5, std430) restrict buffer Extents { uint extents[]; };
layout(set = 0, binding = 6, std430) restrict readonly buffer LargeMask { uint large_mask[]; };

layout(push_constant, std430) uniform Params {
	uint face_count;
	uint edge_count;
	uint simulated_faces; // faces / edges at or past these are colliders' (DAT copies)
	uint simulated_edges;
}
params;

void main() {
	uint id = NEDO_GLOBAL_INDEX;
	if (id >= params.face_count + params.edge_count) {
		return;
	}
	vec3 lo;
	vec3 hi;
	if (id < params.face_count) {
		vec3 a = LOAD3(x, uint(faces[3u * id]));
		vec3 b = LOAD3(x, uint(faces[3u * id + 1u]));
		vec3 c = LOAD3(x, uint(faces[3u * id + 2u]));
		lo = min(a, min(b, c));
		hi = max(a, max(b, c));
		STORE3(face_bounds, 2u * id, lo);
		STORE3(face_bounds, 2u * id + 1u, hi);
	} else {
		uint e = id - params.face_count;
		vec3 a = LOAD3(x, uint(edges[2u * e]));
		vec3 b = LOAD3(x, uint(edges[2u * e + 1u]));
		lo = min(a, b);
		hi = max(a, b);
		STORE3(edge_bounds, 2u * e, lo);
		STORE3(edge_bounds, 2u * e + 1u, hi);
	}
	if (large_mask[id] != 0u) {
		return;
	}
	vec3 span = hi - lo;
	float extent = max(span.x, max(span.y, span.z));
	bool face = id < params.face_count;
	bool collider = face ? id >= params.simulated_faces : id - params.face_count >= params.simulated_edges;
	atomicMax(extents[(face ? 0u : 1u) + (collider ? 2u : 0u)], floatBitsToUint(extent));
}
