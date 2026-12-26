#version 450
// Contact pair rows (GPU port of detect_contacts in src/core/contact_detection.cpp), one workgroup
// per row owner: the threads split the owner's candidates (the primitives in the buckets of the 27
// cells around it), collect the hits in shared memory and sort them there (bitonic).
//   kind 0 (VT): owner = vertex v, items = faces f with v not in f, dist(v, f) < radius, not filtered;
//                with a query mask (volumetric bodies), vertices off the surface have empty rows
//   kind 1 (EE): owner = edge e,  items = edges e2 > e sharing no vertex, dist < radius, not filtered
//   mode 0: row_count[owner] = number of items; rows of up to SCRATCH_WIDTH items are also stored,
//           sorted, in scratch[owner * SCRATCH_WIDTH ..]
//   mode 1: writes the items at row_offsets[owner].., sorted ascending, with row_owner alongside:
//           copied from the scratch, or (longer rows) found again; rows longer than ROW_SHARED_MAX
//           fall back to one thread and a heapsort in global memory
// Flattened, the rows give exactly the CPU's pair order (VT by vertex then face; EE by a then b).
// Rows past `capacity` are dropped; the scan between the passes flags that as overflow.
//
// Collider triangles in DAT (dat_bodies.h): primitives at or past the simulated counts belong to
// colliders. No pair joins two of them (collider edges own empty rows), the filter applies only
// between simulated primitives, and simulated owners also test the `large_items` (collider faces /
// edges kept out of the grid) directly.

#include "common.glsl"
#include "contact_grid.glsl"
#include "geometry.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

#define ROW_SHARED_MAX 1024
#define SCRATCH_WIDTH 128 // must match ContactBuffers::kScratchWidth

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
layout(set = 0, binding = 10, std430) restrict buffer RowCount { uint row_count[]; };
layout(set = 0, binding = 11, std430) restrict readonly buffer RowOffsets { uint row_offsets[]; };
layout(set = 0, binding = 12, std430) restrict buffer RowItems { int row_items[]; };
layout(set = 0, binding = 13, std430) restrict writeonly buffer RowOwner { int row_owner[]; };
layout(set = 0, binding = 14, std430) restrict readonly buffer SlotBounds { float slot_bounds[]; };
layout(set = 0, binding = 15, std430) restrict buffer Scratch { int scratch[]; };
layout(set = 0, binding = 16, std430) restrict readonly buffer QueryMask { uint query_mask[]; };
layout(set = 0, binding = 17, std430) restrict readonly buffer LargeItems { int large_items[]; };

#define NEDO_PAIRS_FILTER 1u // flags: the filter rows apply
#define NEDO_PAIRS_QUERY 2u  // flags: VT rows only for vertices with query_mask[v] != 0

layout(push_constant, std430) uniform Params {
	uint count; // row owners: vertices (VT) or edges (EE)
	uint kind;
	uint mode;
	uint table_size;
	float radius;
	float edge_epsilon;
	uint capacity;
	uint flags;
	uint simulated_vertices;
	uint simulated_faces;
	uint simulated_edges;
	uint large_count; // large_items of this kind
}
params;

// Binary search for `item` in the owner's sorted filter row.
bool filtered(uint owner, int item) {
	if ((params.flags & NEDO_PAIRS_FILTER) == 0u) {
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
	bool simulated = v < params.simulated_vertices && uint(f) < params.simulated_faces;
	if (v >= params.simulated_vertices && uint(f) >= params.simulated_faces) {
		return false;
	}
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
	return !simulated || !filtered(v, f);
}

bool ee_hit(uint e, int other) {
	if (uint(other) >= params.simulated_edges && e >= params.simulated_edges) {
		return false;
	}
	bool simulated = uint(other) < params.simulated_edges;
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
	return !simulated || !filtered(e, other);
}

shared uint s_bucket_start[27];
shared uint s_bucket_id[27];
shared uint s_prefix[28]; // exclusive prefix of the bucket sizes; s_prefix[bucket_total] = candidates
shared uint s_bucket_total;
shared uint s_found;
shared int s_hits[ROW_SHARED_MAX];

struct Query {
	vec3 lo;
	vec3 hi;
	float pad_sq;
	vec3 centre; // of the query's cell
	float cell;
	float simulated_extent; // grid_spans
};

// Candidate `item` with bounds [lo, hi].
bool candidate_hit_bounds(uint owner, Query q, vec3 lo, vec3 hi, int item) {
	if (params.kind == 1u && uint(item) <= owner) {
		return false;
	}
	if (!(aabb_gap_sq(q.lo, q.hi, lo, hi) < q.pad_sq)) {
		return false;
	}
	return params.kind == 0u ? vt_hit(owner, item, q.lo) : ee_hit(owner, item);
}

// Candidate `item` in slot `slot` of bucket `bucket` (its bounds are slot_bounds[2 slot],
// [2 slot + 1]). A spanning collider primitive counts only in its home bucket (contact_grid.glsl).
bool candidate_hit(uint owner, Query q, uint bucket, uint slot, int item) {
	vec3 lo = LOAD3(slot_bounds, 2u * slot);
	vec3 hi = LOAD3(slot_bounds, 2u * slot + 1u);
	uint simulated = params.kind == 0u ? params.simulated_faces : params.simulated_edges;
	if (grid_spans(uint(item) >= simulated, lo, hi, q.simulated_extent) &&
			grid_spanning_home(q.centre, lo, hi, q.cell, params.table_size) != bucket) {
		return false;
	}
	return candidate_hit_bounds(owner, q, lo, hi, item);
}

// Large candidate `k` (large_items[k], bounds from the face / edge bounds).
bool large_hit(uint owner, Query q, uint k, out int item) {
	item = large_items[k];
	uint at = 2u * uint(item);
	vec3 lo = params.kind == 0u ? LOAD3(face_bounds, at) : LOAD3(edge_bounds, at);
	vec3 hi = params.kind == 0u ? LOAD3(face_bounds, at + 1u) : LOAD3(edge_bounds, at + 1u);
	return candidate_hit_bounds(owner, q, lo, hi, item);
}

// Simulated owners also test the large collider primitives.
uint large_candidates(uint owner) {
	bool simulated = params.kind == 0u ? owner < params.simulated_vertices : owner < params.simulated_edges;
	return simulated ? params.large_count : 0u;
}

// Heapsort of row_items[base, base + count) (long rows: O(count log count) on one thread).
void row_sift_down(uint base, uint root, uint end) {
	while (2u * root + 1u < end) {
		uint child = 2u * root + 1u;
		if (child + 1u < end && row_items[base + child] < row_items[base + child + 1u]) {
			child += 1u;
		}
		if (row_items[base + root] >= row_items[base + child]) {
			return;
		}
		int swap = row_items[base + root];
		row_items[base + root] = row_items[base + child];
		row_items[base + child] = swap;
		root = child;
	}
}

void row_heapsort(uint base, uint count) {
	for (uint start = count / 2u; start > 0u; --start) {
		row_sift_down(base, start - 1u, count);
	}
	for (uint end = count; end > 1u; --end) {
		int swap = row_items[base];
		row_items[base] = row_items[base + end - 1u];
		row_items[base + end - 1u] = swap;
		row_sift_down(base, 0u, end - 1u);
	}
}

// One thread fills and heapsorts a row in global memory (rows too long for shared memory).
void fill_row_serial(uint owner, Query q, uint base) {
	uint found = 0u;
	for (uint k = 0u; k < s_bucket_total; ++k) {
		for (uint i = 0u; i < s_prefix[k + 1u] - s_prefix[k]; ++i) {
			uint slot = s_bucket_start[k] + i;
			int item = items[slot];
			if (candidate_hit(owner, q, s_bucket_id[k], slot, item)) {
				if (base + found < params.capacity) {
					row_items[base + found] = item;
					row_owner[base + found] = int(owner);
				}
				found += 1u;
			}
		}
	}
	for (uint k = 0u; k < large_candidates(owner); ++k) {
		int item;
		if (large_hit(owner, q, k, item)) {
			if (base + found < params.capacity) {
				row_items[base + found] = item;
				row_owner[base + found] = int(owner);
			}
			found += 1u;
		}
	}
	uint end = min(base + found, params.capacity);
	if (end > base) {
		row_heapsort(base, end - base);
	}
}

void main() {
	uint owner = NEDO_GROUP_INDEX;
	if (owner >= params.count) {
		return; // uniform across the workgroup
	}
	uint tid = gl_LocalInvocationID.x;
	if (params.kind == 0u && (params.flags & NEDO_PAIRS_QUERY) != 0u && query_mask[owner] == 0u) {
		if (params.mode == 0u && tid == 0u) {
			row_count[owner] = 0u; // mode 1 then copies the empty row
		}
		return; // uniform across the workgroup
	}
	if (params.kind == 1u && owner >= params.simulated_edges) {
		if (params.mode == 0u && tid == 0u) {
			row_count[owner] = 0u; // collider edges own no pairs
		}
		return; // uniform across the workgroup
	}
	if (params.mode == 1u) {
		uint stored = row_count[owner];
		if (stored <= SCRATCH_WIDTH) {
			uint base = row_offsets[owner];
			for (uint i = tid; i < stored; i += NEDO_GROUP_SIZE) {
				if (base + i < params.capacity) {
					row_items[base + i] = scratch[owner * SCRATCH_WIDTH + i];
					row_owner[base + i] = int(owner);
				}
			}
			return; // uniform: every thread read the same count
		}
	}
	bool vt = params.kind == 0u;
	float pad = params.radius + 1e-6;
	Query q;
	q.pad_sq = pad * pad;
	if (vt) {
		q.lo = LOAD3(x, owner);
		q.hi = q.lo;
	} else {
		q.lo = LOAD3(edge_bounds, 2u * owner);
		q.hi = LOAD3(edge_bounds, 2u * owner + 1u);
	}
	q.simulated_extent = uintBitsToFloat(extents[params.kind]);
	q.cell = grid_cell_size(params.radius, q.simulated_extent, uintBitsToFloat(extents[2u + params.kind]),
			vt ? 0.5 : 1.0);
	q.centre = (q.lo + q.hi) * 0.5;
	if (tid == 0u) {
		uint buckets[27];
		uint bucket_total = grid_neighbour_buckets(grid_cell_of(q.centre, q.cell), params.table_size, buckets);
		uint running = 0u;
		for (uint k = 0u; k < bucket_total; ++k) {
			uint begin = bucket_offsets[buckets[k]];
			s_bucket_start[k] = begin;
			s_bucket_id[k] = buckets[k];
			s_prefix[k] = running;
			running += bucket_offsets[buckets[k] + 1u] - begin;
		}
		s_prefix[bucket_total] = running;
		s_bucket_total = bucket_total;
		s_found = 0u;
	}
	memoryBarrierShared();
	barrier();

	uint candidates = s_prefix[s_bucket_total];
	uint total = candidates + large_candidates(owner);
	uint k = 0u;
	for (uint c = tid; c < total; c += NEDO_GROUP_SIZE) {
		int item;
		bool hit;
		if (c < candidates) {
			while (s_prefix[k + 1u] <= c) {
				k += 1u;
			}
			uint slot = s_bucket_start[k] + (c - s_prefix[k]);
			item = items[slot];
			hit = candidate_hit(owner, q, s_bucket_id[k], slot, item);
		} else {
			hit = large_hit(owner, q, c - candidates, item);
		}
		if (hit) {
			uint hit = atomicAdd(s_found, 1u);
			if (hit < ROW_SHARED_MAX) {
				s_hits[hit] = item;
			}
		}
	}
	memoryBarrierShared();
	barrier();
	uint found = s_found;
	if (params.mode == 0u && tid == 0u) {
		row_count[owner] = found;
	}
	if (params.mode == 0u && found > SCRATCH_WIDTH) {
		return; // found again by mode 1
	}
	uint base = params.mode == 1u ? row_offsets[owner] : 0u;
	if (found > ROW_SHARED_MAX) {
		if (tid == 0u) {
			fill_row_serial(owner, q, base);
		}
		return;
	}
	// Bitonic sort of the hits (items are distinct: each primitive is counted in one bucket only).
	uint size = 1u;
	while (size < found) {
		size <<= 1u;
	}
	for (uint i = found + tid; i < size; i += NEDO_GROUP_SIZE) {
		s_hits[i] = 0x7FFFFFFF;
	}
	memoryBarrierShared();
	barrier();
	for (uint span = 2u; span <= size; span <<= 1u) {
		for (uint j = span >> 1u; j > 0u; j >>= 1u) {
			for (uint i = tid; i < size; i += NEDO_GROUP_SIZE) {
				uint partner = i ^ j;
				if (partner > i) {
					bool ascending = (i & span) == 0u;
					int a = s_hits[i];
					int b = s_hits[partner];
					if ((a > b) == ascending) {
						s_hits[i] = b;
						s_hits[partner] = a;
					}
				}
			}
			memoryBarrierShared();
			barrier();
		}
	}
	for (uint i = tid; i < found; i += NEDO_GROUP_SIZE) {
		if (params.mode == 0u) {
			scratch[owner * SCRATCH_WIDTH + i] = s_hits[i];
		} else if (base + i < params.capacity) {
			row_items[base + i] = s_hits[i];
			row_owner[base + i] = int(owner);
		}
	}
}
