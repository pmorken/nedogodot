#version 450
// Direction head, one workgroup per tile of NET_TILE vertices: output LayerNorm, then
// Linear -> SiLU -> Linear(3) into `direction`. For the pooled scale controller it also writes the
// tile's per-channel sum of the normalised rows (its vertices in order) into `pool_tiles`.

#include "common.glsl"
#include "network_math.glsl"

layout(local_size_x = NET_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Weights { float weights[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Hidden { float hidden[]; };
layout(set = 0, binding = 2, std430) restrict writeonly buffer PoolTiles { float pool_tiles[]; };
layout(set = 0, binding = 3, std430) restrict writeonly buffer Direction { float direction[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint width;
	uint norm_gamma;
	uint norm_beta;
	uint direction0_w;
	uint direction0_b;
	uint direction1_w;
	uint direction1_b;
}
params;

shared float row_a[NET_TILE * NET_MAX_WIDTH];
shared float row_b[NET_TILE * NET_MAX_WIDTH];
shared float out3[NET_TILE * 3];

void main() {
	uint first = NET_TILE_FIRST;
	if (first >= params.vertex_count) {
		return; // uniform across the workgroup
	}
	uint count = NET_TILE_COUNT(params.vertex_count);
	uint tid = gl_LocalInvocationID.x;
	uint w = params.width;
	for (uint k = tid; k < NET_TILE * w; k += NET_GROUP) {
		uint t = k / w;
		row_a[t * NET_MAX_WIDTH + k % w] = t < count ? hidden[(first + t) * w + k % w] : 0.0;
	}
	NET_SYNC
	NET_LAYER_NORM(row_a, row_b, NET_MAX_WIDTH, w, params.norm_gamma, params.norm_beta)
	for (uint i = tid; i < w; i += NET_GROUP) {
		float sum = 0.0;
		for (uint t = 0u; t < count; ++t) {
			sum += row_b[t * NET_MAX_WIDTH + i];
		}
		pool_tiles[NEDO_GROUP_INDEX * w + i] = sum;
	}
	NET_LINEAR(row_b, NET_MAX_WIDTH, row_a, NET_MAX_WIDTH, w, w, params.direction0_w, params.direction0_b)
	NET_APPLY(row_a, NET_MAX_WIDTH, w, silu)
	NET_LINEAR(row_a, NET_MAX_WIDTH, out3, 3u, w, 3u, params.direction1_w, params.direction1_b)
	for (uint k = tid; k < 3u * count; k += NET_GROUP) {
		direction[3u * first + k] = out3[k];
	}
}
