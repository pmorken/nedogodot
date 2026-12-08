#version 450
// dst[i] = src[i] for i < count (32-bit words: floats are copied bit for bit).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Src { uint src[]; };
layout(set = 0, binding = 1, std430) restrict writeonly buffer Dst { uint dst[]; };

layout(push_constant, std430) uniform Params {
	uint count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	if (i < params.count) {
		dst[i] = src[i];
	}
}
