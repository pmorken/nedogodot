#version 450
// Contact pair rows (GPU port of detect_contacts in src/core/contact_detection.cpp), one thread per
// row owner:
//   kind 0 (VT): owner = vertex v, items = faces f with v not in f, dist(v, f) < radius, not filtered
//   kind 1 (EE): owner = edge e,  items = edges e2 > e sharing no vertex, dist < radius, not filtered
//   mode 0: row_count[owner] = number of items
//   mode 1: writes the items at row_offsets[owner].., sorted ascending, with row_owner alongside
// Flattened, the rows give exactly the CPU's pair order (VT by vertex then face; EE by a then b).
// Rows past `capacity` are dropped; the scan between the passes flags that as overflow.

#include "common.glsl"
#include "contact_grid.glsl"
#include "geometry.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer X { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Edges { int edges[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer FaceBounds { float face_bounds[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer EdgeBounds { float edge_bounds[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer Extents { uint extents[]; };
layout(set = 0, binding = 6, std430) restrict readonly buffer BucketOffsets { uint bucket_offsets[]; };
layout(set = 0, binding = 7, std430) restrict readonly buffer Items { int items[]; };
layout(set = 0, binding = 8, std430) restrict readonly buffer FilterOffsets { int filter_offsets[]; };
layout(set = 0, binding = 9, std430) restrict readonly buffer FilterItems { int filter_items[]; };
layout(set = 0, binding = 10, std430) restrict writeonly buffer RowCount { uint row_count[]; };
layout(set = 0, binding = 11, std430) restrict readonly buffer RowOffsets { uint row_offsets[]; };
layout(set = 0, binding = 12, std430) restrict buffer RowItems { int row_items[]; };
layout(set = 0, binding = 13, std430) restrict writeonly buffer RowOwner { int row_owner[]; };

layout(push_constant, std430) uniform Params {
	uint count; // row owners: vertices (VT) or edges (EE)
	uint kind;
	uint mode;
	uint table_size;
	float radius;
	float edge_epsilon;
	uint capacity;
	uint use_filter;
}
params;

// Binary search for `item` in the owner's sorted filter row.
bool filtered(uint owner, int item) {
	if (params.use_filter == 0u) {
		return false;
	}
	int lo = filter_offsets[owner];
	int hi = filter_offsets[owner + 1u];
	while (lo < hi) {
		int mid = (lo + hi) / 2;
		int value = filter_items[mid];
		if (value == item) {
			return true;
		}
		if (value < item) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	return false;
}

float aabb_gap_sq(vec3 lo_a, vec3 hi_a, vec3 lo_b, vec3 hi_b) {
	vec3 gap = max(max(lo_a - hi_b, lo_b - hi_a), vec3(0.0));
	return dot(gap, gap);
}

bool vt_hit(uint v, int f, vec3 p) {
	int a = faces[3 * f];
	int b = faces[3 * f + 1];
	int c = faces[3 * f + 2];
	if (a == int(v) || b == int(v) || c == int(v)) {
		return false;
	}
	vec3 point;
	vec3 bary;
	triangle_closest_point(LOAD3(x, uint(a)), LOAD3(x, uint(b)), LOAD3(x, uint(c)), p, point, bary);
	if (!(length(p - point) < params.radius)) {
		return false;
	}
	return !filtered(v, f);
}

bool ee_hit(uint e, int other) {
	int a0 = edges[2u * e];
	int a1 = edges[2u * e + 1u];
	int b0 = edges[2 * other];
	int b1 = edges[2 * other + 1];
	if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) {
		return false;
	}
	vec3 c = closest_point_edge_edge(LOAD3(x, uint(a0)), LOAD3(x, uint(a1)), LOAD3(x, uint(b0)), LOAD3(x, uint(b1)),
			params.edge_epsilon);
	if (!(c.z < params.radius)) {
		return false;
	}
	return !filtered(e, other);
}

void main() {
	uint owner = NEDO_GLOBAL_INDEX;
	if (owner >= params.count) {
		return;
	}
	bool vt = params.kind == 0u;
	float pad = params.radius + 1e-6;
	float pad_sq = pad * pad;
	vec3 lo;
	vec3 hi;
	if (vt) {
		lo = LOAD3(x, owner);
		hi = lo;
	} else {
		lo = LOAD3(edge_bounds, 2u * owner);
		hi = LOAD3(edge_bounds, 2u * owner + 1u);
	}
	float cell = vt ? grid_cell_size(params.radius, uintBitsToFloat(extents[0]), 0.5)
					: grid_cell_size(params.radius, uintBitsToFloat(extents[1]), 1.0);
	uint buckets[27];
	uint bucket_total = grid_neighbour_buckets(grid_cell_of((lo + hi) * 0.5, cell), params.table_size, buckets);

	uint base = params.mode == 1u ? row_offsets[owner] : 0u;
	uint found = 0u;
	for (uint k = 0u; k < bucket_total; ++k) {
		for (uint slot = bucket_offsets[buckets[k]]; slot < bucket_offsets[buckets[k] + 1u]; ++slot) {
			int item = items[slot];
			bool hit;
			if (vt) {
				hit = aabb_gap_sq(lo, hi, LOAD3(face_bounds, 2u * uint(item)), LOAD3(face_bounds, 2u * uint(item) + 1u)) <
								pad_sq &&
						vt_hit(owner, item, lo);
			} else {
				hit = uint(item) > owner &&
						aabb_gap_sq(lo, hi, LOAD3(edge_bounds, 2u * uint(item)), LOAD3(edge_bounds, 2u * uint(item) + 1u)) <
								pad_sq &&
						ee_hit(owner, item);
			}
			if (!hit) {
				continue;
			}
			if (params.mode == 1u && base + found < params.capacity) {
				row_items[base + found] = item;
				row_owner[base + found] = int(owner);
			}
			found += 1u;
		}
	}
	if (params.mode == 0u) {
		row_count[owner] = found;
		return;
	}
	// Insertion sort of the row (rows are short).
	uint end = min(base + found, params.capacity);
	for (uint i = base + 1u; i < end; ++i) {
		int value = row_items[i];
		uint j = i;
		while (j > base && row_items[j - 1u] > value) {
			row_items[j] = row_items[j - 1u];
			j -= 1u;
		}
		row_items[j] = value;
	}
}
