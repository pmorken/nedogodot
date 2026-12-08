#version 450
// DAT step 1 (GPU port of the start of Dat::project): for ids 0..N-1 the displacement, swept vertex
// bounds and a fresh step fraction (1.0, as float bits); for faces (N..N+F-1) and edges
// (N+F..N+F+E-1) their swept bounds.

#include "common.glsl"
#include "geometry.glsl"
#include "separators.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Proposed { float proposed[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Current { float current[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer Edges { int edges[]; };
layout(set = 0, binding = 4, std430) restrict writeonly buffer Displacement { float displacement[]; };
layout(set = 0, binding = 5, std430) restrict writeonly buffer VertexBounds { float vertex_bounds[]; };
layout(set = 0, binding = 6, std430) restrict writeonly buffer FaceBounds { float face_bounds[]; };
layout(set = 0, binding = 7, std430) restrict writeonly buffer EdgeBounds { float edge_bounds[]; };
layout(set = 0, binding = 8, std430) restrict writeonly buffer Fractions { uint fractions[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	uint face_count;
	uint edge_count;
	uint pad0;
}
params;

vec3 displacement_of(uint v) {
	return LOAD3(proposed, v) - LOAD3(current, v);
}

float len_sq(vec3 v) {
	return dot(v, v);
}

void main() {
	uint id = NEDO_GLOBAL_INDEX;
	vec3 lo;
	vec3 hi;
	if (id < params.vertex_count) {
		vec3 d = displacement_of(id);
		vec3 p = LOAD3(current, id);
		STORE3(displacement, id, d);
		expand_box(p, p, length(d), lo, hi);
		STORE3(vertex_bounds, 2u * id, lo);
		STORE3(vertex_bounds, 2u * id + 1u, hi);
		fractions[id] = floatBitsToUint(1.0);
		return;
	}
	id -= params.vertex_count;
	if (id < params.face_count) {
		uint a = uint(faces[3u * id]);
		uint b = uint(faces[3u * id + 1u]);
		uint c = uint(faces[3u * id + 2u]);
		vec3 pa = LOAD3(current, a);
		vec3 pb = LOAD3(current, b);
		vec3 pc = LOAD3(current, c);
		float motion =
				sqrt(max(len_sq(displacement_of(a)), max(len_sq(displacement_of(b)), len_sq(displacement_of(c)))));
		expand_box(min(pa, min(pb, pc)), max(pa, max(pb, pc)), motion, lo, hi);
		STORE3(face_bounds, 2u * id, lo);
		STORE3(face_bounds, 2u * id + 1u, hi);
		return;
	}
	id -= params.face_count;
	if (id < params.edge_count) {
		uint a = uint(edges[2u * id]);
		uint b = uint(edges[2u * id + 1u]);
		vec3 pa = LOAD3(current, a);
		vec3 pb = LOAD3(current, b);
		float motion = sqrt(max(len_sq(displacement_of(a)), len_sq(displacement_of(b))));
		expand_box(min(pa, pb), max(pa, pb), motion, lo, hi);
		STORE3(edge_bounds, 2u * id, lo);
		STORE3(edge_bounds, 2u * id + 1u, hi);
	}
}
