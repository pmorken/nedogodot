#version 450
// DAT step 2, one thread per snapshot pair (VT or EE row entry): for each pair whose
// swept bounds overlap and that moves, a certified division plane between the two primitives clips
// the step of all four vertices. A vertex keeps the smallest fraction over its pairs: atomicMin on
// the float bits (fractions are in [0, 1], where uint order equals float order), so the result does
// not depend on scheduling.

#include "common.glsl"
#include "geometry.glsl"
#include "separators.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Current { float current[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Displacement { float displacement[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer Edges { int edges[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer OwnerBounds { float owner_bounds[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer ItemBounds { float item_bounds[]; };
layout(set = 0, binding = 6, std430) restrict readonly buffer RowOffsets { uint row_offsets[]; };
layout(set = 0, binding = 7, std430) restrict readonly buffer RowItems { int row_items[]; };
layout(set = 0, binding = 8, std430) restrict buffer Fractions { uint fractions[]; };
layout(set = 0, binding = 9, std430) restrict readonly buffer RowOwner { int row_owner[]; };

layout(push_constant, std430) uniform Params {
	uint count; // row owners; row_offsets[count] is the pair total
	uint kind;  // 0 VT, 1 EE
	uint capacity;
	float gamma;
}
params;

bool separated(vec3 lo_a, vec3 hi_a, vec3 lo_b, vec3 hi_b) {
	return any(lessThan(hi_a, lo_b)) || any(lessThan(hi_b, lo_a));
}

void clip(uint v, vec3 normal, DivisionPlane plane) {
	float t = plane_truncation_t(LOAD3(current, v), LOAD3(displacement, v), normal, plane.point, params.gamma,
			plane.eps);
	if (t < 1.0) {
		atomicMin(fractions[v], floatBitsToUint(t));
	}
}

void main() {
	// One thread per pair (row entry p); the per-vertex fractions combine by atomicMin, so the result
	// does not depend on the order.
	uint p = NEDO_GLOBAL_INDEX;
	if (p >= min(row_offsets[params.count], params.capacity)) {
		return;
	}
	uint owner = uint(row_owner[p]);
	vec3 owner_lo = LOAD3(owner_bounds, 2u * owner);
	vec3 owner_hi = LOAD3(owner_bounds, 2u * owner + 1u);
	{
		uint item = uint(row_items[p]);
		if (separated(owner_lo, owner_hi, LOAD3(item_bounds, 2u * item), LOAD3(item_bounds, 2u * item + 1u))) {
			return;
		}
		uvec4 ids = params.kind == 0u
				? uvec4(owner, uint(faces[3u * item]), uint(faces[3u * item + 1u]), uint(faces[3u * item + 2u]))
				: uvec4(uint(edges[2u * owner]), uint(edges[2u * owner + 1u]), uint(edges[2u * item]),
						  uint(edges[2u * item + 1u]));
		vec3 d0 = LOAD3(displacement, ids.x);
		vec3 d1 = LOAD3(displacement, ids.y);
		vec3 d2 = LOAD3(displacement, ids.z);
		vec3 d3 = LOAD3(displacement, ids.w);
		if (dot(d0, d0) == 0.0 && dot(d1, d1) == 0.0 && dot(d2, d2) == 0.0 && dot(d3, d3) == 0.0) {
			return; // all static
		}
		vec3 p0 = LOAD3(current, ids.x);
		vec3 p1 = LOAD3(current, ids.y);
		vec3 p2 = LOAD3(current, ids.z);
		vec3 p3 = LOAD3(current, ids.w);
		if (params.kind == 0u) {
			DivisionPlane plane = vt_division_plane(p0, d0, p1, d1, p2, d2, p3, d3);
			if (plane.valid) {
				clip(ids.x, plane.normal, plane);
				clip(ids.y, -plane.normal, plane);
				clip(ids.z, -plane.normal, plane);
				clip(ids.w, -plane.normal, plane);
			}
		} else {
			DivisionPlane plane = ee_division_plane(p0, d0, p1, d1, p2, d2, p3, d3);
			if (plane.valid) {
				clip(ids.x, plane.normal, plane);
				clip(ids.y, plane.normal, plane);
				clip(ids.z, -plane.normal, plane);
				clip(ids.w, -plane.normal, plane);
			}
		}
	}
}
