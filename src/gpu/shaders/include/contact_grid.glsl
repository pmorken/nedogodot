// Spatial hash shared by the detection kernels (GPU port of CenterGrid in
// src/core/contact_detection.cpp). Primitives are bucketed by the cell of their AABB centre; cells
// hash into a power-of-two table, so a bucket may also hold primitives of colliding far cells.
// That only costs extra candidate tests: every candidate is checked exactly afterwards.
//
// Cell sizes follow the CPU: VT grid (radius + extent / 2) * 1.001 + 1e-6 with the largest face
// extent; EE grid (radius + extent) * 1.001 + 1e-6 with the largest edge extent. A query visits the
// 27 cells around its cell, which then finds every primitive whose AABB lies within `radius`.

float grid_cell_size(float radius, float extent, float extent_factor) {
	return (radius + extent_factor * extent) * 1.001 + 1e-6;
}

ivec3 grid_cell_of(vec3 p, float cell) {
	return ivec3(floor(p / cell));
}

uint grid_bucket(ivec3 c, uint table_size) {
	return ((uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u)) & (table_size - 1u);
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
