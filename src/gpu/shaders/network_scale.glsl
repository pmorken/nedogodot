#version 450
// Global step-size controller, one workgroup: the vertex mean of the output-normalised hidden state
// (the head's per-tile sums added in tile order; the CPU sums vertices one by one, so results differ
// by rounding), Linear -> SiLU -> Linear(3), then
//   log_scale = max(log_scale + 2 tanh(c / 2) - 1, -20),  step = exp(log_scale),
// and stores min(log_scale, max_log_scale) for the next iteration (the step uses the uncapped one;
// upstream Solver.max_log_scale).
// The tile-shaped layer macros are reused with only row 0 meaningful (other rows are zero).
//
// scale_state (in/out): [log_scale.xyz, step.xyz, unused, unused]

#include "common.glsl"
#include "network_math.glsl"

layout(local_size_x = NET_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Weights { float weights[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer PoolTiles { float pool_tiles[]; };
layout(set = 0, binding = 2, std430) restrict buffer ScaleState { float scale_state[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint width;
	uint scale0_w;
	uint scale0_b;
	uint scale1_w;
	uint scale1_b;
	float max_log_scale;
	uint pad0;
}
params;

const float NET_MIN_LOG_SCALE = -20.0;

shared float pooled[NET_TILE * NET_MAX_WIDTH];
shared float hidden_row[NET_TILE * NET_MAX_WIDTH];
shared float controller[NET_TILE * 3];

void main() {
	uint tid = gl_LocalInvocationID.x;
	uint w = params.width;
	for (uint k = tid; k < NET_TILE * NET_MAX_WIDTH; k += NET_GROUP) {
		pooled[k] = 0.0;
	}
	NET_SYNC
	for (uint i = tid; i < w; i += NET_GROUP) {
		float sum = 0.0;
		uint tiles = (params.vertex_count + NET_TILE - 1u) / NET_TILE;
		for (uint tile = 0u; tile < tiles; ++tile) {
			sum += pool_tiles[tile * w + i];
		}
		pooled[i] = sum / float(max(params.vertex_count, 1u));
	}
	NET_SYNC
	NET_LINEAR(pooled, NET_MAX_WIDTH, hidden_row, NET_MAX_WIDTH, w, w, params.scale0_w, params.scale0_b)
	NET_APPLY(hidden_row, NET_MAX_WIDTH, w, silu)
	NET_LINEAR(hidden_row, NET_MAX_WIDTH, controller, 3u, w, 3u, params.scale1_w, params.scale1_b)
	if (tid < 3u) {
		float c = 2.0 * tanh(controller[tid] / 2.0) - 1.0;
		float log_scale = max(scale_state[tid] + c, NET_MIN_LOG_SCALE);
		scale_state[tid] = min(log_scale, params.max_log_scale);
		scale_state[3u + tid] = exp(log_scale);
	}
}
