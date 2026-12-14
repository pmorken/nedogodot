#version 450
// Solver control, one workgroup, so a whole substep runs without reading anything back.
//
// Thread 0 reads DAT's result after a projection, accumulates the step's statistics and decides
// whether the gated regions run; then every thread writes their indirect dispatch arguments: the
// full grid from `base`, or zero groups. Region "refresh" is the contact detection that refreshes
// the snapshot; region "project" is the next start-of-step projection attempt; region "planes"
// rebuilds the contact planes after an iteration in which a collider's DAT copy moved (DAT's
// result[2], set by dat_bodies.glsl).
//
//   mode 0 FORCE           refresh on.
//   mode 1 AFTER_PROJECT   count DAT's truncated vertices; refresh on if DAT asked for it; planes
//                          on if a DAT copy moved. Once the step has converged (control[1], set by
//                          solver_converge: this iteration's DAT did not run) all stays off.
//   mode 2 FIRST_ATTEMPT   as 1, and the next attempt runs only if refreshing (control[0]).
//   mode 3 NEXT_ATTEMPT    as 2 if this attempt ran (control[0] set); otherwise all stays off.
//   mode 4 STATS           only records pair totals and overflow.
//   mode 5 CLEAR           zeroes the statistics and the converged flag (control[1]).
//
// stats: [0] detections, [1] truncated vertices (summed over projections), [2] VT pairs, [3] EE
// pairs (totals found, which may exceed the capacity), [4] overflow (sticky until CLEAR), [5]
// detections since the solver was created (not cleared), [6] DAT copies held back (dat_bodies),
// [7] iterations run (solver_converge; with the convergence gate only), [8] the largest vertex
// speed at the end of the step (float bits, solver_finish).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer DatResult { uint result[]; };
layout(set = 0, binding = 1, std430) restrict buffer Control { uint control[]; };
layout(set = 0, binding = 2, std430) restrict buffer Stats { uint stats[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer Status { uint status[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer VtOffsets { uint vt_offsets[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer EeOffsets { uint ee_offsets[]; };
layout(set = 0, binding = 6, std430) restrict readonly buffer Base { uint base[]; };
layout(set = 0, binding = 7, std430) restrict writeonly buffer Args { uint args[]; };

layout(push_constant, std430) uniform Params {
	uint mode;
	uint refresh_first;
	uint refresh_count;
	uint project_first;
	uint project_count;
	uint vertex_count;
	uint edge_count;
	uint planes_first;
	uint planes_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

#define MODE_FORCE 0u
#define MODE_AFTER_PROJECT 1u
#define MODE_FIRST_ATTEMPT 2u
#define MODE_NEXT_ATTEMPT 3u
#define MODE_STATS 4u
#define MODE_CLEAR 5u

shared uint refresh_on;
shared uint project_on;
shared uint project_written;
shared uint planes_on;

void write_slot(uint slot, bool on) {
	args[4u * slot] = on ? base[4u * slot] : 0u;
	args[4u * slot + 1u] = base[4u * slot + 1u];
	args[4u * slot + 2u] = base[4u * slot + 2u];
	args[4u * slot + 3u] = 0u;
}

void main() {
	uint tid = gl_LocalInvocationID.x;
	if (tid == 0u) {
		uint mode = params.mode;
		bool refresh = false;
		bool project = false;
		bool touch_project = false;
		if (mode == MODE_CLEAR) {
			for (uint i = 0u; i < 5u; ++i) {
				stats[i] = 0u;
			}
			stats[6] = 0u;
			stats[7] = 0u;
			stats[8] = 0u;
			control[1] = 0u;
		} else {
			if (mode == MODE_FORCE) {
				refresh = true;
			} else if (mode == MODE_AFTER_PROJECT && control[1] == 0u) {
				stats[1] += result[1];
				refresh = result[0] != 0u;
			} else if (mode == MODE_FIRST_ATTEMPT || mode == MODE_NEXT_ATTEMPT) {
				bool ran = mode == MODE_FIRST_ATTEMPT || control[0] != 0u;
				if (ran) {
					stats[1] += result[1];
					refresh = result[0] != 0u;
				}
				control[0] = refresh ? 1u : 0u;
				project = refresh;
				touch_project = true;
			}
			if (refresh) {
				stats[0] += 1u;
				stats[5] += 1u;
			}
			stats[2] = vt_offsets[params.vertex_count];
			stats[3] = ee_offsets[params.edge_count];
			stats[4] |= (status[0] | status[1]) != 0u ? 1u : 0u;
		}
		planes_on = mode == MODE_AFTER_PROJECT && control[1] == 0u && result[2] != 0u ? 1u : 0u;
		refresh_on = refresh ? 1u : 0u;
		project_on = project ? 1u : 0u;
		project_written = touch_project ? 1u : 0u;
	}
	memoryBarrierShared();
	barrier();
	if (params.mode == MODE_CLEAR || params.mode == MODE_STATS) {
		return;
	}
	for (uint k = tid; k < params.refresh_count; k += NEDO_GROUP_SIZE) {
		write_slot(params.refresh_first + k, refresh_on != 0u);
	}
	if (params.mode == MODE_AFTER_PROJECT) {
		for (uint k = tid; k < params.planes_count; k += NEDO_GROUP_SIZE) {
			write_slot(params.planes_first + k, planes_on != 0u);
		}
	}
	if (project_written != 0u) {
		for (uint k = tid; k < params.project_count; k += NEDO_GROUP_SIZE) {
			write_slot(params.project_first + k, project_on != 0u);
		}
	}
}
