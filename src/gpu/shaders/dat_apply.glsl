#version 450
// DAT step 3 (end of Dat::project), one thread per vertex: scale the step by its fraction, then
// limit it to the motion budget, a ball of `budget_radius` around the snapshot reference. steps[i]
// gets the fraction of the step finally taken (Dat::steps, float bits).
// result[0] |= 1 when the snapshot needs refreshing; result[1] counts truncated vertices.
// If the last detection overflowed its pair capacity (status[0] or status[1]), the pair rows are
// incomplete and no step is certified: every vertex stays where it is until the caller enlarges
// the capacity and detects again.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Current { float current[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Displacement { float displacement[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Fractions { uint fractions[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer Reference { float reference[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Out { float out_positions[]; };
layout(set = 0, binding = 5, std430) restrict buffer Result { uint result[]; };
layout(set = 0, binding = 6, std430) restrict readonly buffer Status { uint status[]; };
layout(set = 0, binding = 7, std430) restrict writeonly buffer Steps { uint steps[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	float budget_radius;
	float refresh_radius;
	uint refresh_count; // only vertices below this decide result[0] (DAT copies: dat_bodies.glsl)
}
params;

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	if (i >= params.vertex_count) {
		return;
	}
	vec3 point = LOAD3(current, i);
	if ((status[0] | status[1]) != 0u) {
		STORE3(out_positions, i, point);
		steps[i] = floatBitsToUint(0.0);
		atomicAdd(result[1], 1u);
		return;
	}
	float fraction = uintBitsToFloat(fractions[i]);
	vec3 ref = LOAD3(reference, i);
	vec3 direction = LOAD3(displacement, i) * fraction;
	vec3 offset = point - ref;
	float radius = params.budget_radius;
	float a = dot(direction, direction);
	float b = 2.0 * dot(offset, direction);
	float c = dot(offset, offset) - radius * radius;
	float budget = 1.0;
	if (length(offset + direction) > radius && a > 0.0) {
		float disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
		// Avoid cancellation for small outward steps.
		float root = b >= 0.0 ? -2.0 * c / max(b + disc, 1.0e-30) : (-b + disc) / max(2.0 * a, 1.0e-30);
		budget = clamp(root, 0.0, 1.0);
	}
	vec3 moved = point + direction * budget;
	STORE3(out_positions, i, moved);
	steps[i] = floatBitsToUint(fraction * budget);
	if (i < params.refresh_count && (budget < 1.0 || length(moved - ref) >= params.refresh_radius)) {
		atomicOr(result[0], 1u);
	}
	if (fraction < 1.0) {
		atomicAdd(result[1], 1u);
	}
}
