// Shared definitions for nedogodot compute kernels.
//
// Conventions:
// - Per-vertex vectors are tightly packed float arrays (x0 y0 z0 x1 ...), matching the CPU core's
//   std::vector<Vec3> layout byte for byte (std430 vec3 arrays would be padded to 16 bytes).
// - One invocation per element (NEDO_GLOBAL_INDEX), workgroups of NEDO_GROUP_SIZE; kernels guard
//   against overrun. Network kernels instead run one workgroup per vertex (NEDO_GROUP_INDEX).
// - Push constant blocks are padded to a multiple of 16 bytes.

#define NEDO_GROUP_SIZE 64

// Large dispatches are split over x and y (at most 65535 groups per dimension); these flatten the
// group grid back to one index. Kernels still guard against overrun.
#define NEDO_GROUP_INDEX (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x)
#define NEDO_GLOBAL_INDEX (NEDO_GROUP_INDEX * gl_WorkGroupSize.x + gl_LocalInvocationID.x)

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
