#version 450
// Builds one spatial hash (faces or edges) by counting sort:
//   mode 0: bucket_count[b] += 1 for each primitive (bucket_count zeroed first)
//   mode 1: items[bucket_offsets[b] + cursor] = primitive (bucket_cursor zeroed first)
// A spanning collider primitive (contact_grid.glsl) is entered once in each distinct bucket of the
// cells its AABB overlaps. Order within a bucket depends on scheduling; queries sort their results,
// so it never matters.

#include "common.glsl"
#include "contact_grid.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Bounds { float bounds[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Extents { uint extents[]; };
layout(set = 0, binding = 2, std430) restrict buffer BucketCount { uint bucket_count[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer BucketOffsets { uint bucket_offsets[]; };
layout(set = 0, binding = 4, std430) restrict buffer BucketCursor { uint bucket_cursor[]; };
layout(set = 0, binding = 5, std430) restrict writeonly buffer Items { int items[]; };
// Mode 1 also copies each primitive's bounds into its slot (lo, hi), so queries scanning a bucket
// read contiguous memory.
layout(set = 0, binding = 6, std430) restrict writeonly buffer SlotBounds { float slot_bounds[]; };
layout(set = 0, binding = 7, std430) restrict readonly buffer LargeMask { uint large_mask[]; };

layout(push_constant, std430) uniform Params {
	uint count;
	uint mode;
	uint table_size;
	uint extent_index; // 0: faces (VT grid), 1: edges (EE grid)
	float radius;
	float extent_factor; // 0.5 for the VT grid, 1.0 for the EE grid
	uint mask_offset;    // primitive id's entry in large_mask: 0 for faces, F for edges
	uint simulated;      // primitives at or past this are colliders'
}
params;

void main() {
	uint id = NEDO_GLOBAL_INDEX;
	if (id >= params.count || large_mask[params.mask_offset + id] != 0u) {
		return; // large primitives stay out of the grid
	}
	float simulated_extent = uintBitsToFloat(extents[params.extent_index]);
	float cell = grid_cell_size(params.radius, simulated_extent, uintBitsToFloat(extents[params.extent_index + 2u]),
			params.extent_factor);
	vec3 lo = LOAD3(bounds, 2u * id);
	vec3 hi = LOAD3(bounds, 2u * id + 1u);
	ivec3 first = grid_cell_of((lo + hi) * 0.5, cell);
	ivec3 last = first;
	if (grid_spans(id >= params.simulated, lo, hi, simulated_extent)) {
		first = grid_cell_of(lo, cell);
		last = grid_cell_of(hi, cell);
	}
	uint seen[GRID_MAX_SPAN];
	uint count = 0u;
	for (int z = first.z; z <= last.z; ++z) {
		for (int y = first.y; y <= last.y; ++y) {
			for (int x = first.x; x <= last.x; ++x) {
				uint b = grid_bucket(ivec3(x, y, z), params.table_size);
				bool repeat = false;
				for (uint k = 0u; k < count; ++k) {
					repeat = repeat || seen[k] == b;
				}
				if (repeat || count == GRID_MAX_SPAN) {
					continue; // the cell's size keeps within GRID_MAX_SPAN; this only guards the array
				}
				seen[count] = b;
				count += 1u;
				if (params.mode == 0u) {
					atomicAdd(bucket_count[b], 1u);
				} else {
					uint slot = bucket_offsets[b] + atomicAdd(bucket_cursor[b], 1u);
					items[slot] = int(id);
					STORE3(slot_bounds, 2u * slot, lo);
					STORE3(slot_bounds, 2u * slot + 1u, hi);
				}
			}
		}
	}
}
