// Shared definitions for nedogodot compute kernels.
//
// Conventions:
// - Per-vertex vectors are tightly packed float arrays (x0 y0 z0 x1 ...), matching the CPU core's
//   std::vector<Vec3> layout byte for byte (std430 vec3 arrays would be padded to 16 bytes).
// - One invocation per element, workgroups of NEDO_GROUP_SIZE; kernels guard against overrun.
// - Push constant blocks are padded to a multiple of 16 bytes.

#define NEDO_GROUP_SIZE 64

#define LOAD3(buf, i) vec3(buf[3u * (i)], buf[3u * (i) + 1u], buf[3u * (i) + 2u])
#define STORE3(buf, i, v)                                                                                  \
	{                                                                                                      \
		vec3 nedo_store_tmp = (v);                                                                         \
		buf[3u * (i)] = nedo_store_tmp.x;                                                                  \
		buf[3u * (i) + 1u] = nedo_store_tmp.y;                                                             \
		buf[3u * (i) + 2u] = nedo_store_tmp.z;                                                             \
	}

// Matches nedo::Initialization (src/core/predict.h).
#define NEDO_INIT_INERTIAL 0
#define NEDO_INIT_ADAPTIVE 1
#define NEDO_INIT_GRAVITY 2
