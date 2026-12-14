#version 450
// Convergence gate (SolverConfig::convergence_tolerance; params.tolerance is convergence_threshold,
// metres), one workgroup, after an iteration's
// gradient: the largest residual of the free vertices, |gradient| * dt^2 / mass, as
// ClothSolver::record_residual. Below the tolerance the step has converged: control[1] is set
// (until solver_gate's CLEAR) and every slot of the iterate region gets zero groups, switching off
// the rest of this iteration and all later ones (solver_gate then ignores DAT's stale result).
// Otherwise the iteration counts (stats[7]) and the slots get their full grids. Once converged the
// kernel does nothing.

#include "common.glsl"

#define CONVERGE_GROUP 1024

layout(local_size_x = CONVERGE_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Gradient { float gradient[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Mass { float vertex_mass[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Pinned { int pinned[]; };
layout(set = 0, binding = 3, std430) restrict buffer Control { uint control[]; };
layout(set = 0, binding = 4, std430) restrict buffer Stats { uint stats[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer Base { uint base[]; };
layout(set = 0, binding = 6, std430) restrict writeonly buffer Args { uint args[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint slot_count;
	float tolerance;
	float dt_squared;
}
params;

shared float partial[CONVERGE_GROUP];
shared uint converged;

void main() {
	uint tid = gl_LocalInvocationID.x;
	if (control[1] != 0u) {
		return; // uniform: nothing writes control[1] before the barriers below
	}
	float peak = 0.0;
	for (uint i = tid; i < params.vertex_count; i += CONVERGE_GROUP) {
		float mass = vertex_mass[i];
		if (pinned[i] == 0 && mass > 0.0) {
			vec3 g = vec3(gradient[3u * i], gradient[3u * i + 1u], gradient[3u * i + 2u]);
			peak = max(peak, length(g) * params.dt_squared / mass);
		}
	}
	partial[tid] = peak;
	memoryBarrierShared();
	barrier();
	for (uint stride = CONVERGE_GROUP / 2u; stride > 0u; stride >>= 1u) {
		if (tid < stride) {
			partial[tid] = max(partial[tid], partial[tid + stride]);
		}
		memoryBarrierShared();
		barrier();
	}
	if (tid == 0u) {
		bool done = partial[0] < params.tolerance;
		converged = done ? 1u : 0u;
		if (done) {
			control[1] = 1u;
		} else {
			stats[7] += 1u;
		}
	}
	memoryBarrierShared();
	barrier();
	bool on = converged == 0u;
	for (uint k = tid; k < params.slot_count; k += CONVERGE_GROUP) {
		args[4u * k] = on ? base[4u * k] : 0u;
		args[4u * k + 1u] = base[4u * k + 1u];
		args[4u * k + 2u] = base[4u * k + 2u];
		args[4u * k + 3u] = 0u;
	}
}
