#version 450
// Builds one spatial hash (faces or edges) by counting sort:
//   mode 0: bucket_count[b] += 1 for each primitive (bucket_count zeroed first)
//   mode 1: items[bucket_offsets[b] + cursor] = primitive (bucket_cursor zeroed first)
// Order within a bucket depends on scheduling; queries sort their results, so it never matters.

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
	uint pad1;
}
params;

void main() {
	uint id = NEDO_GLOBAL_INDEX;
	if (id >= params.count || large_mask[params.mask_offset + id] != 0u) {
		return; // large primitives stay out of the grid
	}
	float cell = grid_cell_size(params.radius, uintBitsToFloat(extents[params.extent_index]), params.extent_factor);
	vec3 center = (LOAD3(bounds, 2u * id) + LOAD3(bounds, 2u * id + 1u)) * 0.5;
	uint b = grid_bucket(grid_cell_of(center, cell), params.table_size);
	if (params.mode == 0u) {
		atomicAdd(bucket_count[b], 1u);
	} else {
		uint slot = bucket_offsets[b] + atomicAdd(bucket_cursor[b], 1u);
		items[slot] = int(id);
		STORE3(slot_bounds, 2u * slot, LOAD3(bounds, 2u * id));
		STORE3(slot_bounds, 2u * slot + 1u, LOAD3(bounds, 2u * id + 1u));
	}
}
