// Shared pieces of the LearnedOptimizer kernels (GPU port of src/core/network.cpp).
//
// Per-vertex kernels run one workgroup of NET_GROUP threads per tile of NET_TILE vertices, with the
// tile's activations in shared memory (row t of a buffer at offset t * stride). Each weight is
// loaded once per tile and applied to every vertex in it, which is what makes the network fast:
// with one vertex per workgroup every vertex re-reads all ~450 KB of weights.
//
// Linear layers give each thread a strided set of output channels and sum each vertex's inputs in
// the CPU's order (bias first, then inputs in index order). Layer-norm statistics are summed
// sequentially per vertex, as on the CPU. Weights are one float buffer; layers are located by
// offsets in push constants, with matrices stored transposed ([in][out], as Linear::weight_t) so
// neighbouring threads read neighbouring weights.
//
// Requires: a `weights` float array declared by the including kernel.

#define NET_GROUP 128
#define NET_TILE 8
#define NET_MAX_WIDTH 128
#define NET_MAX_WIDE 512
#define NET_FEATURES 9

const float NET_LAYER_NORM_EPS = 1e-5;
const float NET_TINY = 1.17549435e-38; // FLT_MIN, as std::numeric_limits<float>::min()

#define NET_SYNC                                                                                           \
	memoryBarrierShared();                                                                                 \
	barrier();

shared float net_norm_stats[2 * NET_TILE];

// For every vertex t of the tile: DST[t * DS + o] = bias[o] + sum_i SRC[t * SS + i] * W[i][o], o < OUT.
#define NET_LINEAR(SRC, SS, DST, DS, IN, OUT, WOFF, BOFF)                                                  \
	for (uint net_o = gl_LocalInvocationID.x; net_o < (OUT); net_o += NET_GROUP) {                         \
		float net_acc[NET_TILE];                                                                           \
		float net_bias = weights[(BOFF) + net_o];                                                          \
		for (uint net_t = 0u; net_t < NET_TILE; ++net_t) {                                                 \
			net_acc[net_t] = net_bias;                                                                     \
		}                                                                                                  \
		for (uint net_i = 0u; net_i < (IN); ++net_i) {                                                     \
			float net_w = weights[(WOFF) + net_i * (OUT) + net_o];                                         \
			for (uint net_t = 0u; net_t < NET_TILE; ++net_t) {                                             \
				net_acc[net_t] += SRC[net_t * (SS) + net_i] * net_w;                                       \
			}                                                                                              \
		}                                                                                                  \
		for (uint net_t = 0u; net_t < NET_TILE; ++net_t) {                                                 \
			DST[net_t * (DS) + net_o] = net_acc[net_t];                                                    \
		}                                                                                                  \
	}                                                                                                      \
	NET_SYNC

// For every vertex t: DST[t * S + i] = (SRC[t * S + i] - mean_t) * inv_std_t * gamma[i] + beta[i],
// i < WIDTH (SRC and DST may be the same buffer).
#define NET_LAYER_NORM(SRC, DST, S, WIDTH, GOFF, BOFF)                                                     \
	if (gl_LocalInvocationID.x < NET_TILE) {                                                               \
		uint net_row = gl_LocalInvocationID.x * (S);                                                       \
		float net_mean = 0.0;                                                                              \
		for (uint net_i = 0u; net_i < (WIDTH); ++net_i) {                                                  \
			net_mean += SRC[net_row + net_i];                                                              \
		}                                                                                                  \
		net_mean /= float(WIDTH);                                                                          \
		float net_var = 0.0;                                                                               \
		for (uint net_i = 0u; net_i < (WIDTH); ++net_i) {                                                  \
			float net_d = SRC[net_row + net_i] - net_mean;                                                 \
			net_var += net_d * net_d;                                                                      \
		}                                                                                                  \
		net_var /= float(WIDTH);                                                                           \
		net_norm_stats[2u * gl_LocalInvocationID.x] = net_mean;                                            \
		net_norm_stats[2u * gl_LocalInvocationID.x + 1u] = 1.0 / sqrt(net_var + NET_LAYER_NORM_EPS);       \
	}                                                                                                      \
	NET_SYNC                                                                                               \
	for (uint net_k = gl_LocalInvocationID.x; net_k < NET_TILE * (WIDTH); net_k += NET_GROUP) {            \
		uint net_t = net_k / (WIDTH);                                                                      \
		uint net_i = net_k % (WIDTH);                                                                      \
		DST[net_t * (S) + net_i] =                                                                         \
				(SRC[net_t * (S) + net_i] - net_norm_stats[2u * net_t]) * net_norm_stats[2u * net_t + 1u] *   \
						weights[(GOFF) + net_i] +                                                          \
				weights[(BOFF) + net_i];                                                                   \
	}                                                                                                      \
	NET_SYNC

// In-place activation over the first COUNT values of every row (row stride S).
#define NET_APPLY(BUF, S, COUNT, FN)                                                                       \
	for (uint net_k = gl_LocalInvocationID.x; net_k < NET_TILE * (COUNT); net_k += NET_GROUP) {            \
		uint net_idx = (net_k / (COUNT)) * (S) + net_k % (COUNT);                                          \
		BUF[net_idx] = FN(BUF[net_idx]);                                                                   \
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
