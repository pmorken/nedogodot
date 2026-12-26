// Spatial hash shared by the detection kernels. Cells hash into a power-of-two table, so a bucket
// may also hold primitives of colliding far cells; that only costs extra candidate tests, as every
// candidate is checked exactly afterwards. A query visits the 27 cells around the cell of its
// centre (a vertex, or an edge's AABB centre), which finds every primitive whose AABB lies within
// `radius` of the query's AABB.
//
// The cell is sized by the simulated primitives (extents[kind], the largest face / edge AABB side
// of the simulated bodies): radius + extent / 2 for the VT grid, radius + extent for the EE grid
// (the CPU's CenterGrid sizes it so by every primitive). Simulated primitives, and collider
// primitives no larger than the simulated ones, are bucketed by their AABB centre. Larger collider
// primitives (DAT's copies of a body's proxy, often several times the cloth's size) go into every
// cell their AABB overlaps instead ("spanning"), so they no longer enlarge every cell: a query
// counts one only in the bucket of the cell holding the point of its AABB nearest the query's
// centre (grid_spanning_home), which is one of the 27 whenever it is within reach. The cell is never
// below a third of the largest collider primitive (extents[2 + kind]), so a spanning primitive
// covers at most 4 x 4 x 4 cells. The pairs found are the same as with one cell sized by every
// primitive.

#define GRID_MAX_SPAN 64u // cells a spanning primitive may cover (ContactBuffers sizes its slots by it)

float grid_cell_size(float radius, float simulated_extent, float collider_extent, float extent_factor) {
	return max(radius + extent_factor * simulated_extent, collider_extent / 3.0) * 1.001 + 1e-6;
}

// A primitive with bounds [lo, hi] spans cells if it is a collider's and larger than every simulated one.
bool grid_spans(bool collider, vec3 lo, vec3 hi, float simulated_extent) {
	vec3 span = hi - lo;
	return collider && max(span.x, max(span.y, span.z)) > simulated_extent;
}

ivec3 grid_cell_of(vec3 p, float cell) {
	return ivec3(floor(p / cell));
}

uint grid_bucket(ivec3 c, uint table_size) {
	return ((uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u)) & (table_size - 1u);
}

// The bucket in which a query centred at `centre` counts a spanning primitive with bounds [lo, hi].
uint grid_spanning_home(vec3 centre, vec3 lo, vec3 hi, float cell, uint table_size) {
	return grid_bucket(grid_cell_of(clamp(centre, lo, hi), cell), table_size);
}

// The distinct buckets of the 27 cells around `c` (neighbouring cells may hash together; visiting
// a bucket twice would report its primitives twice). Returns how many were written to `buckets`.
uint grid_neighbour_buckets(ivec3 c, uint table_size, out uint buckets[27]) {
	uint count = 0u;
	for (int dz = -1; dz <= 1; ++dz) {
		for (int dy = -1; dy <= 1; ++dy) {
			for (int dx = -1; dx <= 1; ++dx) {
				uint b = grid_bucket(c + ivec3(dx, dy, dz), table_size);
				bool seen = false;
				for (uint k = 0u; k < count; ++k) {
					seen = seen || buckets[k] == b;
				}
				if (!seen) {
					buckets[count] = b;
					count += 1u;
				}
			}
		}
	}
	return count;
}
