#version 450
// One graph block, one workgroup per tile of NET_TILE vertices:
//   h += projection(mean over graph neighbours (incl. self) of LN1(h))
//   h += mlp1(gelu(mlp0(LN2(h))))
// then the next block's LN1(h) into `norm_out` when there is a next block. `norm_in` holds LN1(h)
// of every vertex from the previous stage (complete before this dispatch).
//
// Each thread keeps its channel of h (and of mlp1's sums) for the tile in registers. The MLP's
// 4W-wide hidden layer is made NET_MAX_WIDTH channels at a time and fed straight into mlp1's sums,
// which carry on across the pieces in input order, so only one piece is ever in shared memory.

#include "common.glsl"
#include "network_math.glsl"

layout(local_size_x = NET_GROUP) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Weights { float weights[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer RowPtr { int row_ptr[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Neighbors { int neighbors[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer NormIn { float norm_in[]; };
layout(set = 0, binding = 4, std430) restrict buffer Hidden { float hidden[]; };
layout(set = 0, binding = 5, std430) restrict writeonly buffer NormOut { float norm_out[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint width;
	uint projection_w;
	uint projection_b;
	uint norm2_gamma;
	uint norm2_beta;
	uint mlp0_w;
	uint mlp0_b;
	uint mlp1_w;
	uint mlp1_b;
	uint next_norm1_gamma;
	uint next_norm1_beta;
	uint has_next;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

NET_BUFFER(row_x, NET_MAX_WIDTH);
NET_BUFFER(row_c, NET_MAX_WIDTH);

void main() {
	uint first = NET_TILE_FIRST;
	if (first >= params.vertex_count) {
		return; // uniform across the workgroup
	}
	uint count = NET_TILE_COUNT(params.vertex_count);
	uint tid = gl_LocalInvocationID.x;
	uint w = params.width;
	uint wide = 4u * w;

	// row_x: the mean of LN1(h) over the neighbours; row_c: h.
	for (uint k = tid; k < NET_TILE * w; k += NET_GROUP) {
		uint t = k / w;
		uint i = k % w;
		float mean = 0.0;
		float h = 0.0;
		if (t < count) {
			uint v = first + t;
			int begin = row_ptr[v];
			int end = row_ptr[v + 1u];
			for (int e = begin; e < end; ++e) {
				mean += norm_in[uint(neighbors[e]) * w + i];
			}
			mean *= end > begin ? 1.0 / float(end - begin) : 0.0;
			h = hidden[v * w + i];
		}
		NET_AT(row_x, i, t) = mean;
		NET_AT(row_c, i, t) = h;
	}
	NET_SYNC
	vec4 h[NET_ACC];
	for (uint r = 0u; r < NET_R; ++r) {
		for (uint q = 0u; q < NET_Q; ++q) {
			h[r * NET_Q + q] = NET_O0 + r < w ? row_c[(NET_O0 + r) * NET_COL4 + q] : vec4(0.0);
		}
	}

	vec4 acc[NET_ACC];
	NET_BIAS(acc, w, params.projection_b)
	NET_LINEAR_ACC(row_x, w, w, params.projection_w, w, acc)
	for (uint a = 0u; a < NET_ACC; ++a) {
		h[a] += acc[a];
	}
	NET_SYNC
	NET_STORE(h, w, row_x)
	NET_SYNC
	NET_LAYER_NORM(row_x, row_x, w, params.norm2_gamma, params.norm2_beta)

	NET_BIAS(acc, w, params.mlp1_b)
	for (uint c0 = 0u; c0 < wide; c0 += NET_MAX_WIDTH) {
		uint cw = min(uint(NET_MAX_WIDTH), wide - c0);
		vec4 piece[NET_ACC];
		NET_BIAS(piece, cw, params.mlp0_b + c0)
		NET_LINEAR_ACC(row_x, w, cw, params.mlp0_w + c0, wide, piece)
		NET_MAP(piece, gelu)
		NET_SYNC // the previous piece read
		NET_STORE(piece, cw, row_c)
		NET_SYNC
		NET_LINEAR_ACC(row_c, cw, w, params.mlp1_w + c0 * w, w, acc)
	}
	for (uint a = 0u; a < NET_ACC; ++a) {
		h[a] += acc[a];
	}
	NET_SYNC
	NET_STORE(h, w, row_c)
	NET_SYNC
	for (uint k = tid; k < count * w; k += NET_GROUP) {
		hidden[(first + k / w) * w + k % w] = NET_AT(row_c, k % w, k / w);
	}
	if (params.has_next != 0u) {
		NET_LAYER_NORM(row_c, row_c, w, params.next_norm1_gamma, params.next_norm1_beta)
		for (uint k = tid; k < count * w; k += NET_GROUP) {
			norm_out[(first + k / w) * w + k % w] = NET_AT(row_c, k % w, k / w);
		}
	}
}
