#version 450
// Global statistics for the network features (LearnedOptimizer::node_features): the RMS of the
// free (unpinned) gradient entries, computed scale-safely as peak * sqrt(mean((g / peak)^2)), and the
// per-axis update scale exp(log_scale). One workgroup; the peak and free count are exact, the sum of
// squares is reduced in a tree (a different order from the CPU, so it differs by rounding).
//
// stats out: [rms, update_scale.x, update_scale.y, update_scale.z]

#include "common.glsl"
#include "network_math.glsl"

#define STATS_GROUP 1024

layout(local_size_x = STATS_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Gradient { float gradient[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Pinned { int pinned[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer ScaleState { float scale_state[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer Stats { float stats[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

shared float partial[STATS_GROUP];
shared uint partial_free[STATS_GROUP];

void main() {
	uint tid = gl_LocalInvocationID.x;
	uint entries = 3u * params.vertex_count;

	float peak = 0.0;
	uint free_count = 0u;
	for (uint e = tid; e < entries; e += STATS_GROUP) {
		if (pinned[e / 3u] == 0) {
			peak = max(peak, abs(gradient[e]));
			free_count += (e % 3u == 0u) ? 1u : 0u;
		}
	}
	partial[tid] = peak;
	partial_free[tid] = free_count;
	NET_SYNC
	for (uint stride = STATS_GROUP / 2u; stride > 0u; stride >>= 1u) {
		if (tid < stride) {
			partial[tid] = max(partial[tid], partial[tid + stride]);
			partial_free[tid] += partial_free[tid + stride];
		}
		NET_SYNC
	}
	peak = partial[0];
	free_count = partial_free[0];
	NET_SYNC

	float divisor = peak > 0.0 ? peak : 1.0;
	float sum_sq = 0.0;
	for (uint e = tid; e < entries; e += STATS_GROUP) {
		if (pinned[e / 3u] == 0) {
			float s = gradient[e] / divisor;
			sum_sq += s * s;
		}
	}
	partial[tid] = sum_sq;
	NET_SYNC
	for (uint stride = STATS_GROUP / 2u; stride > 0u; stride >>= 1u) {
		if (tid < stride) {
			partial[tid] += partial[tid + stride];
		}
		NET_SYNC
	}

	if (tid == 0u) {
		float count = float(max(free_count * 3u, 1u));
		float mean_sq = max(partial[0] / count, NET_TINY);
		stats[0] = max(peak * sqrt(mean_sq), NET_TINY);
		for (uint k = 0u; k < 3u; ++k) {
			stats[1u + k] = max(exp(scale_state[k]), NET_TINY);
		}
	}
}
