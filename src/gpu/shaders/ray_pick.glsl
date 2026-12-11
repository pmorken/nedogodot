#version 450
// Ray picking for grabbing: GPU port of nedo::ray_pick (src/core/ray_pick.cpp), in four passes
// over one result buffer (header: nearest distance as float bits, its face, vertex count,
// capacity; then per vertex: index, position):
//   mode 0  one thread: clear the header;
//   mode 1  per face: the distance to the face along the ray (either side), atomicMin;
//   mode 2  per face: the lowest face index at that distance;
//   mode 3  per vertex of the body: those within `radius` of the hit point, and the hit face's
//           corners, appended (in arbitrary order; past the capacity they are dropped).
// Faces index the positions buffer directly; vertices are reported relative to vertex_offset.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 2, std430) restrict buffer Result { uint result[]; };

layout(push_constant, std430) uniform Params {
	uint mode;
	uint face_count;
	uint vertex_offset;
	uint vertex_count;
	float origin_x;
	float origin_y;
	float origin_z;
	float direction_x;
	float direction_y;
	float direction_z;
	float radius;
	uint capacity;
}
params;

const uint kInfinity = 0x7f800000u;
const uint kHeader = 4u;

// nedo::ray_triangle: distance along the ray, or -1.
float ray_triangle(vec3 origin, vec3 direction, vec3 a, vec3 b, vec3 c) {
	vec3 e1 = b - a;
	vec3 e2 = c - a;
	vec3 p = cross(direction, e2);
	float det = dot(e1, p);
	if (abs(det) < 1e-12) {
		return -1.0;
	}
	float inv = 1.0 / det;
	vec3 s = origin - a;
	float u = dot(s, p) * inv;
	if (u < 0.0 || u > 1.0) {
		return -1.0;
	}
	vec3 q = cross(s, e1);
	float v = dot(direction, q) * inv;
	if (v < 0.0 || u + v > 1.0) {
		return -1.0;
	}
	float t = dot(e2, q) * inv;
	return t > 0.0 ? t : -1.0;
}

float face_distance(uint f, vec3 origin, vec3 direction) {
	vec3 a = LOAD3(positions, uint(faces[3u * f]));
	vec3 b = LOAD3(positions, uint(faces[3u * f + 1u]));
	vec3 c = LOAD3(positions, uint(faces[3u * f + 2u]));
	return ray_triangle(origin, direction, a, b, c);
}

void main() {
	uint i = NEDO_GLOBAL_INDEX;
	vec3 origin = vec3(params.origin_x, params.origin_y, params.origin_z);
	vec3 direction = vec3(params.direction_x, params.direction_y, params.direction_z);
	if (params.mode == 0u) {
		if (i == 0u) {
			result[0] = kInfinity;
			result[1] = 0xffffffffu;
			result[2] = 0u;
			result[3] = params.capacity;
		}
	} else if (params.mode == 1u) {
		if (i < params.face_count) {
			float t = face_distance(i, origin, direction);
			if (t > 0.0) {
				atomicMin(result[0], floatBitsToUint(t));
			}
		}
	} else if (params.mode == 2u) {
		if (i < params.face_count && result[0] != kInfinity) {
			float t = face_distance(i, origin, direction);
			if (t > 0.0 && floatBitsToUint(t) == result[0]) {
				atomicMin(result[1], i);
			}
		}
	} else if (i < params.vertex_count && result[0] != kInfinity) {
		uint v = params.vertex_offset + i;
		vec3 hit = origin + uintBitsToFloat(result[0]) * direction;
		uint f = result[1];
		bool corner = int(v) == faces[3u * f] || int(v) == faces[3u * f + 1u] || int(v) == faces[3u * f + 2u];
		vec3 p = LOAD3(positions, v);
		if (corner || length(p - hit) < params.radius) {
			uint slot = atomicAdd(result[2], 1u);
			if (slot < params.capacity) {
				uint base = kHeader + 4u * slot;
				result[base] = i;
				result[base + 1u] = floatBitsToUint(p.x);
				result[base + 2u] = floatBitsToUint(p.y);
				result[base + 3u] = floatBitsToUint(p.z);
			}
		}
	}
}
