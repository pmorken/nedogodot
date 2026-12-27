#version 450
// Global step-size controller, one workgroup: the vertex mean of the output-normalised hidden state
// (the head's per-tile sums added in SCALE_PARTS interleaved parts, the parts then in order; the CPU
// sums vertices one by one, so results differ by rounding), Linear -> SiLU -> Linear(3), then
//   log_scale = max(log_scale + 2 tanh(c / 2) - 1, -20),  step = exp(log_scale),
// and stores min(log_scale, max_log_scale) for the next iteration (the step uses the uncapped one;
// upstream Solver.max_log_scale).
// The tile-shaped layer macros are reused with only vertex 0 meaningful (the others are zero); the
// workgroup is wider than theirs for the sum, and its threads past NET_GROUP sit the layers out.
//
// scale_state (in/out): [log_scale.xyz, step.xyz, unused, unused]

#include "common.glsl"
#include "network_math.glsl"

#define SCALE_GROUP 1024
#define SCALE_PARTS (SCALE_GROUP / NET_MAX_WIDTH)

layout(local_size_x = SCALE_GROUP) in;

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

NET_BUFFER(pooled, NET_MAX_WIDTH);
NET_BUFFER(hidden_row, NET_MAX_WIDTH);
NET_BUFFER(controller, 3);
shared float parts[SCALE_PARTS * NET_MAX_WIDTH];

void main() {
	uint tid = gl_LocalInvocationID.x;
	uint w = params.width;
	for (uint k = tid; k < NET_MAX_WIDTH * NET_COL4; k += SCALE_GROUP) {
		pooled[k] = vec4(0.0);
	}
	uint i = tid % NET_MAX_WIDTH;
	uint part = tid / NET_MAX_WIDTH;
	if (i < w) {
		float sum = 0.0;
		uint tiles = (params.vertex_count + NET_TILE - 1u) / NET_TILE;
		for (uint tile = part; tile < tiles; tile += SCALE_PARTS) {
			sum += pool_tiles[tile * w + i];
		}
		parts[part * NET_MAX_WIDTH + i] = sum;
	}
	NET_SYNC
	if (tid < w) {
		float sum = 0.0;
		for (uint p = 0u; p < SCALE_PARTS; ++p) {
			sum += parts[p * NET_MAX_WIDTH + tid];
		}
		NET_AT(pooled, tid, 0u) = sum / float(max(params.vertex_count, 1u));
	}
	NET_SYNC
	NET_LINEAR(pooled, hidden_row, w, w, params.scale0_w, params.scale0_b)
	NET_APPLY(hidden_row, w, silu)
	NET_LINEAR(hidden_row, controller, w, 3u, params.scale1_w, params.scale1_b)
	if (tid < 3u) {
		float c = 2.0 * tanh(NET_AT(controller, tid, 0u) / 2.0) - 1.0;
		float log_scale = max(scale_state[tid] + c, NET_MIN_LOG_SCALE);
		scale_state[tid] = min(log_scale, params.max_log_scale);
		scale_state[3u + tid] = exp(log_scale);
	}
}
