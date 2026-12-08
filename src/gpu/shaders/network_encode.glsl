#version 450
// Network stage 1, one workgroup per tile of NET_TILE vertices: the 9 input features, the encoder
// (Linear -> SiLU -> Linear) into `hidden`, and the first graph block's LN1 into `norm_out`.
// Also records this iteration's masked gradient as the history's last_gradient.

#include "common.glsl"
#include "network_math.glsl"

layout(local_size_x = NET_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Weights { float weights[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Gradient { float gradient[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Pinned { int pinned[]; };
layout(set = 0, binding = 3, std430) restrict buffer LastGradient { float last_gradient[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer LastUpdate { float last_update[]; };
layout(set = 0, binding = 5, std430) restrict readonly buffer Stats { float stats[]; };
layout(set = 0, binding = 6, std430) restrict writeonly buffer Hidden { float hidden[]; };
layout(set = 0, binding = 7, std430) restrict writeonly buffer NormOut { float norm_out[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint width;
	uint encoder0_w;
	uint encoder0_b;
	uint encoder1_w;
	uint encoder1_b;
	uint norm1_gamma;
	uint norm1_beta;
	uint has_blocks;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

shared float features[NET_TILE * NET_FEATURES];
shared float row_a[NET_TILE * NET_MAX_WIDTH];
shared float row_b[NET_TILE * NET_MAX_WIDTH];

void main() {
	uint first = NET_TILE_FIRST;
	if (first >= params.vertex_count) {
		return; // uniform across the workgroup
	}
	uint count = NET_TILE_COUNT(params.vertex_count);
	uint tid = gl_LocalInvocationID.x;
	uint w = params.width;

	for (uint k = tid; k < NET_TILE * NET_FEATURES; k += NET_GROUP) {
		uint t = k / NET_FEATURES;
		uint part = (k % NET_FEATURES) / 3u;
		uint axis = k % 3u;
		float value = 0.0;
		if (t < count) {
			uint v = first + t;
			bool pin = pinned[v] != 0;
			if (part == 0u) {
				value = (pin ? 0.0 : gradient[3u * v + axis]) / stats[0];
			} else if (part == 1u) {
				value = (pin ? 0.0 : last_gradient[3u * v + axis]) / stats[0];
			} else {
				value = (pin ? 0.0 : last_update[3u * v + axis]) / stats[1u + axis];
			}
		}
		features[k] = soft_clip(value);
	}
	NET_SYNC
	// Every read of the old last_gradient is done; record the masked gradient for the next iteration.
	for (uint k = tid; k < 3u * count; k += NET_GROUP) {
		uint v = first + k / 3u;
		last_gradient[3u * v + k % 3u] = pinned[v] != 0 ? 0.0 : gradient[3u * v + k % 3u];
	}

	NET_LINEAR(features, NET_FEATURES, row_a, NET_MAX_WIDTH, NET_FEATURES, w, params.encoder0_w, params.encoder0_b)
	NET_APPLY(row_a, NET_MAX_WIDTH, w, silu)
	NET_LINEAR(row_a, NET_MAX_WIDTH, row_b, NET_MAX_WIDTH, w, w, params.encoder1_w, params.encoder1_b)
	for (uint k = tid; k < count * w; k += NET_GROUP) {
		hidden[(first + k / w) * w + k % w] = row_b[(k / w) * NET_MAX_WIDTH + k % w];
	}
	if (params.has_blocks != 0u) {
		NET_LAYER_NORM(row_b, row_a, NET_MAX_WIDTH, w, params.norm1_gamma, params.norm1_beta)
		for (uint k = tid; k < count * w; k += NET_GROUP) {
			norm_out[(first + k / w) * w + k % w] = row_a[(k / w) * NET_MAX_WIDTH + k % w];
		}
	}
}
