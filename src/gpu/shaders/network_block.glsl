#version 450
// One graph block, one workgroup per tile of NET_TILE vertices:
//   h += projection(mean over graph neighbours (incl. self) of LN1(h))
//   h += mlp1(gelu(mlp0(LN2(h))))
// then the next block's LN1(h) into `norm_out` when there is a next block. `norm_in` holds LN1(h)
// of every vertex from the previous stage (complete before this dispatch).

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

shared float row_h[NET_TILE * NET_MAX_WIDTH];
shared float row_m[NET_TILE * NET_MAX_WIDTH];
shared float row_t[NET_TILE * NET_MAX_WIDTH];
shared float wide[NET_TILE * NET_MAX_WIDE];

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
		row_m[t * NET_MAX_WIDTH + i] = mean;
		row_h[t * NET_MAX_WIDTH + i] = h;
	}
	NET_SYNC

	NET_LINEAR(row_m, NET_MAX_WIDTH, row_t, NET_MAX_WIDTH, w, w, params.projection_w, params.projection_b)
	for (uint k = tid; k < NET_TILE * w; k += NET_GROUP) {
		row_h[(k / w) * NET_MAX_WIDTH + k % w] += row_t[(k / w) * NET_MAX_WIDTH + k % w];
	}
	NET_SYNC
	NET_LAYER_NORM(row_h, row_t, NET_MAX_WIDTH, w, params.norm2_gamma, params.norm2_beta)
	NET_LINEAR(row_t, NET_MAX_WIDTH, wide, NET_MAX_WIDE, w, 4u * w, params.mlp0_w, params.mlp0_b)
	NET_APPLY(wide, NET_MAX_WIDE, 4u * w, gelu)
	NET_LINEAR(wide, NET_MAX_WIDE, row_t, NET_MAX_WIDTH, 4u * w, w, params.mlp1_w, params.mlp1_b)
	for (uint k = tid; k < NET_TILE * w; k += NET_GROUP) {
		uint t = k / w;
		uint i = k % w;
		float h = row_h[t * NET_MAX_WIDTH + i] + row_t[t * NET_MAX_WIDTH + i];
		row_h[t * NET_MAX_WIDTH + i] = h;
		if (t < count) {
			hidden[(first + t) * w + i] = h;
		}
	}
	NET_SYNC
	if (params.has_next != 0u) {
		NET_LAYER_NORM(row_h, row_t, NET_MAX_WIDTH, w, params.next_norm1_gamma, params.next_norm1_beta)
		for (uint k = tid; k < count * w; k += NET_GROUP) {
			norm_out[(first + k / w) * w + k % w] = row_t[(k / w) * NET_MAX_WIDTH + k % w];
		}
	}
}
