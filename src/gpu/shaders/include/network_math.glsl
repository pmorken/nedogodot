// Shared pieces of the LearnedOptimizer kernels (GPU port of src/core/network.cpp).
//
// Per-vertex kernels run one workgroup of NET_GROUP threads per tile of NET_TILE vertices, with the
// tile's activations in shared memory channel by channel: a buffer is a vec4 array holding channel
// i of vertex t at NET_AT(BUF, i, t), i.e. float (i * NET_COL + t), so the tile's values of one
// channel are NET_Q vec4s (NET_COL, a little more than the tile, staggers the channels' banks).
//
// Linear layers give each thread NET_R neighbouring output channels (every layer is at most
// NET_MAX_WIDTH == NET_R * NET_GROUP wide) for all of the tile's vertices, accumulated in vec4
// registers: each weight is read from global memory once per tile, by one thread, with neighbouring
// threads reading neighbouring weights, and each input channel's NET_TILE values are read from
// shared memory as NET_Q vec4s that every thread shares, each read feeding 4 * NET_R multiply-adds. Each vertex's inputs are summed in the CPU's order (bias
// first, then inputs in index order). Layer-norm statistics are summed sequentially per vertex, as
// on the CPU. Weights are one float buffer; layers are located by offsets in push constants, with
// matrices stored transposed ([in][out], as Linear::weight_t).
//
// Requires: a `weights` float array declared by the including kernel.

#define NET_R 2
#define NET_GROUP 64
#define NET_TILE 8
#define NET_MAX_WIDTH 128
#define NET_COL (NET_TILE + 4)
#define NET_COL4 (NET_COL / 4)
#define NET_Q (NET_TILE / 4)
#define NET_FEATURES 9
#if NET_MAX_WIDTH != NET_GROUP * NET_R || NET_TILE % 4 != 0 || NET_GROUP < NET_TILE
#error NET_R output channels per thread, the tile in whole vec4s
#endif

const float NET_LAYER_NORM_EPS = 1e-5;
const float NET_TINY = 1.17549435e-38; // FLT_MIN, as std::numeric_limits<float>::min()

#define NET_SYNC                                                                                           \
	memoryBarrierShared();                                                                                 \
	barrier();

// A buffer of CHANNELS channels for the tile, and channel I of vertex T in it.
#define NET_BUFFER(NAME, CHANNELS) shared vec4 NAME[(CHANNELS) * NET_COL4]
#define NET_AT(BUF, I, T) BUF[(I) * NET_COL4 + ((T) >> 2u)][(T) & 3u]

shared float net_norm_mean[NET_TILE];
shared float net_norm_inv[NET_TILE];

// This thread's first output channel; its outputs are NET_O0 + r, r < NET_R, and an accumulator
// set (NET_ACC) holds the tile's values of output r in ACC[r * NET_Q + q], q < NET_Q.
#define NET_O0 (NET_R * gl_LocalInvocationID.x)
#define NET_ACC (NET_R * NET_Q)

// ACC = bias[o] for this thread's outputs o (0 past OUT).
#define NET_BIAS(ACC, OUT, BOFF)                                                                           \
	for (uint net_r = 0u; net_r < NET_R; ++net_r) {                                                        \
		float net_b = NET_O0 + net_r < (OUT) ? weights[(BOFF) + NET_O0 + net_r] : 0.0;                     \
		for (uint net_q = 0u; net_q < NET_Q; ++net_q) {                                                    \
			ACC[net_r * NET_Q + net_q] = vec4(net_b);                                                      \
		}                                                                                                  \
	}

// One input channel I into ACC: weights W[r] for this thread's outputs, the tile's values read once.
#define NET_ACC_INPUT(SRC, I, W, ACC)                                                                      \
	for (uint net_q = 0u; net_q < NET_Q; ++net_q) {                                                        \
		vec4 net_x = SRC[(I) * NET_COL4 + net_q];                                                          \
		for (uint net_r = 0u; net_r < NET_R; ++net_r) {                                                    \
			ACC[net_r * NET_Q + net_q] += net_x * W[net_r];                                                \
		}                                                                                                  \
	}
#define NET_LOAD_W(W, I, OUT, WOFF, WSTRIDE)                                                               \
	for (uint net_r = 0u; net_r < NET_R; ++net_r) {                                                        \
		W[net_r] = NET_O0 + net_r < (OUT) ? weights[(WOFF) + (I) * (WSTRIDE) + NET_O0 + net_r] : 0.0;      \
	}

// ACC += sum_i SRC channel i * W[i][o], i < IN in order, for this thread's outputs o < OUT, where
// W[i][o] is weights[WOFF + i * WSTRIDE + o]. No barriers.
#define NET_LINEAR_ACC(SRC, IN, OUT, WOFF, WSTRIDE, ACC)                                                   \
	if (NET_O0 < (OUT)) {                                                                                  \
		uint net_i = 0u;                                                                                   \
		for (; net_i + 4u <= (IN); net_i += 4u) {                                                          \
			float net_w0[NET_R], net_w1[NET_R], net_w2[NET_R], net_w3[NET_R];                              \
			NET_LOAD_W(net_w0, net_i, OUT, WOFF, WSTRIDE)                                                  \
			NET_LOAD_W(net_w1, net_i + 1u, OUT, WOFF, WSTRIDE)                                             \
			NET_LOAD_W(net_w2, net_i + 2u, OUT, WOFF, WSTRIDE)                                             \
			NET_LOAD_W(net_w3, net_i + 3u, OUT, WOFF, WSTRIDE)                                             \
			NET_ACC_INPUT(SRC, net_i, net_w0, ACC)                                                         \
			NET_ACC_INPUT(SRC, net_i + 1u, net_w1, ACC)                                                    \
			NET_ACC_INPUT(SRC, net_i + 2u, net_w2, ACC)                                                    \
			NET_ACC_INPUT(SRC, net_i + 3u, net_w3, ACC)                                                    \
		}                                                                                                  \
		for (; net_i < (IN); ++net_i) {                                                                    \
			float net_w0[NET_R];                                                                           \
			NET_LOAD_W(net_w0, net_i, OUT, WOFF, WSTRIDE)                                                  \
			NET_ACC_INPUT(SRC, net_i, net_w0, ACC)                                                         \
		}                                                                                                  \
	}

// DST channel o = ACC for this thread's outputs o < OUT (no barrier).
#define NET_STORE(ACC, OUT, DST)                                                                           \
	for (uint net_r = 0u; net_r < NET_R; ++net_r) {                                                        \
		if (NET_O0 + net_r < (OUT)) {                                                                      \
			for (uint net_q = 0u; net_q < NET_Q; ++net_q) {                                                \
				DST[(NET_O0 + net_r) * NET_COL4 + net_q] = ACC[net_r * NET_Q + net_q];                     \
			}                                                                                              \
		}                                                                                                  \
	}

// ACC = FN(ACC) component-wise.
#define NET_MAP(ACC, FN)                                                                                   \
	for (uint net_a = 0u; net_a < NET_ACC; ++net_a) {                                                      \
		ACC[net_a] = vec4(FN(ACC[net_a].x), FN(ACC[net_a].y), FN(ACC[net_a].z), FN(ACC[net_a].w));         \
	}

// For every vertex t of the tile: DST channel o = bias[o] + sum_i SRC channel i * W[i][o], o < OUT.
#define NET_LINEAR(SRC, DST, IN, OUT, WOFF, BOFF)                                                          \
	{                                                                                                      \
		vec4 net_acc[NET_ACC];                                                                             \
		NET_BIAS(net_acc, OUT, BOFF)                                                                       \
		NET_LINEAR_ACC(SRC, IN, OUT, WOFF, OUT, net_acc)                                                   \
		NET_STORE(net_acc, OUT, DST)                                                                       \
	}                                                                                                      \
	NET_SYNC

// For every vertex t: DST(i, t) = (SRC(i, t) - mean_t) * inv_std_t * gamma[i] + beta[i], i < WIDTH
// (SRC and DST may be the same buffer).
#define NET_LAYER_NORM(SRC, DST, WIDTH, GOFF, BOFF)                                                        \
	if (gl_LocalInvocationID.x < NET_TILE) {                                                               \
		uint net_t = gl_LocalInvocationID.x;                                                               \
		float net_mean = 0.0;                                                                              \
		for (uint net_i = 0u; net_i < (WIDTH); ++net_i) {                                                  \
			net_mean += NET_AT(SRC, net_i, net_t);                                                         \
		}                                                                                                  \
		net_mean /= float(WIDTH);                                                                          \
		float net_var = 0.0;                                                                               \
		for (uint net_i = 0u; net_i < (WIDTH); ++net_i) {                                                  \
			float net_d = NET_AT(SRC, net_i, net_t) - net_mean;                                            \
			net_var += net_d * net_d;                                                                      \
		}                                                                                                  \
		net_var /= float(WIDTH);                                                                           \
		net_norm_mean[net_t] = net_mean;                                                                   \
		net_norm_inv[net_t] = 1.0 / sqrt(net_var + NET_LAYER_NORM_EPS);                                    \
	}                                                                                                      \
	NET_SYNC                                                                                               \
	for (uint net_k = gl_LocalInvocationID.x; net_k < NET_Q * (WIDTH); net_k += gl_WorkGroupSize.x) {         \
		uint net_i = net_k / NET_Q;                                                                        \
		uint net_q = net_k % NET_Q;                                                                        \
		vec4 net_mean = vec4(net_norm_mean[4u * net_q], net_norm_mean[4u * net_q + 1u],                    \
				net_norm_mean[4u * net_q + 2u], net_norm_mean[4u * net_q + 3u]);                           \
		vec4 net_inv = vec4(net_norm_inv[4u * net_q], net_norm_inv[4u * net_q + 1u],                       \
				net_norm_inv[4u * net_q + 2u], net_norm_inv[4u * net_q + 3u]);                             \
		DST[net_i * NET_COL4 + net_q] =                                                                    \
				(SRC[net_i * NET_COL4 + net_q] - net_mean) * net_inv * weights[(GOFF) + net_i] +           \
				weights[(BOFF) + net_i];                                                                   \
	}                                                                                                      \
	NET_SYNC

// In-place activation over the first COUNT channels.
#define NET_APPLY(BUF, COUNT, FN)                                                                          \
	for (uint net_k = gl_LocalInvocationID.x; net_k < NET_Q * (COUNT); net_k += gl_WorkGroupSize.x) {         \
		uint net_idx = (net_k / NET_Q) * NET_COL4 + net_k % NET_Q;                                         \
		BUF[net_idx] = vec4(FN(BUF[net_idx].x), FN(BUF[net_idx].y), FN(BUF[net_idx].z), FN(BUF[net_idx].w)); \
	}                                                                                                      \
	NET_SYNC

// First vertex of this workgroup's tile, and how many of the tile's vertices exist.
#define NET_TILE_FIRST (NEDO_GROUP_INDEX * NET_TILE)
#define NET_TILE_COUNT(N) min(NET_TILE, (N) - min(NET_TILE_FIRST, (N)))

float soft_clip(float v) {
	return 10.0 * tanh(v / 10.0);
}

float silu(float v) {
	return v / (1.0 + exp(-v));
}

// erf via the Numerical Recipes Chebyshev fit of erfc (fractional error < 1.2e-7). C++ mirror and
// unit test: src/core/gpu_math.h, tests/core/test_gpu_math.cpp.
float net_erf(float x) {
	float z = abs(x);
	float t = 1.0 / (1.0 + 0.5 * z);
	float poly = -z * z - 1.26551223 +
			t * (1.00002368 +
					t * (0.37409196 +
							t * (0.09678418 +
									t * (-0.18628806 +
											t * (0.27886807 +
													t * (-1.13520398 +
															t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
	float erfc = t * exp(poly);
	return x >= 0.0 ? 1.0 - erfc : erfc - 1.0;
}

float gelu(float v) {
	return 0.5 * v * (1.0 + net_erf(v * 0.70710678118654752));
}
