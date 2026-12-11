#version 450
// Colliders' triangles in DAT (GPU counterpart of the DAT-body parts of nedo::ClothSolver, see
// src/core/dat_bodies.h). The body vertices are the vertices past `first_vertex` (the simulated
// count) of the solver's position buffers; body vertex i belongs to body body_index[i].
//
// Per body, `state` holds 9 vec4: the copy's start pose (3 basis columns, origin), the collider's
// target pose, then (reached, 0, 0, 0): the copy is at lerp(start, target, reached).
//
//   mode 0 BEGIN  (body vertices, then bodies) a new step: the copy carries over (positions <-
//                 candidate; a copy that had reached its collider is placed at that pose exactly, so
//                 a still collider proposes no motion at all), the colliders' new poses (`targets`)
//                 give the vertices' proposals (target, inertial and proposal buffers); each body
//                 starts where it ended.
//   mode 1 RESET  (bodies) scratch = (1.0, 0) before a projection.
//   mode 2 MIN    (body vertices) after DAT: the smallest step fraction of each body, and whether it
//                 proposed any motion.
//   mode 3 APPLY  (body vertices, then bodies) every vertex of a body takes its body's fraction
//                 (result[0] set when one ends at the edge of its motion budget, around the
//                 snapshot reference in d); reached accumulates; result[2] is set when a copy moved.
//   mode 4 POSE   (colliders) the contact planes' poses of colliders tied to a body: the rigid part
//                 of the copy now (current) and at the start of the step (previous).
//   mode 5 STATS  (body vertices) marks the bodies with a vertex over 1 mm from its target (b:
//                 candidate, c: target); mode 6 STATS_COUNT (bodies) counts them in stats[6].

#include "common.glsl"
#include "cloth_math.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer BodyLocal { float body_local[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer BodyIndex { int body_index[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer Targets { vec4 targets[]; };
layout(set = 0, binding = 3, std430) restrict buffer State { vec4 state[]; };
layout(set = 0, binding = 4, std430) restrict buffer Scratch { uint scratch[]; };
layout(set = 0, binding = 5, std430) restrict buffer A { float a[]; };
layout(set = 0, binding = 6, std430) restrict buffer B { float b[]; };
layout(set = 0, binding = 7, std430) restrict buffer C { float c[]; };
layout(set = 0, binding = 8, std430) restrict buffer D { float d[]; };
layout(set = 0, binding = 9, std430) restrict buffer E { float e[]; };
layout(set = 0, binding = 10, std430) restrict buffer Flags { uint flags[]; };
layout(set = 0, binding = 11, std430) restrict buffer Colliders { vec4 colliders[]; };
layout(set = 0, binding = 12, std430) restrict readonly buffer ColliderBody { int collider_body[]; };

layout(push_constant, std430) uniform Params {
	uint mode;
	uint body_count;
	uint vertex_count; // body vertices
	uint first_vertex; // simulated vertices
	uint collider_count;
	float refresh_radius;
	uint pad1;
	uint pad2;
}
params;

#define MODE_BEGIN 0u
#define MODE_RESET 1u
#define MODE_MIN 2u
#define MODE_APPLY 3u
#define MODE_POSE 4u
#define MODE_STATS 5u
#define MODE_STATS_COUNT 6u
#define HELD_DISTANCE 0.001
#define STATE_VEC4S 9u

struct Pose {
	vec3 b0;
	vec3 b1;
	vec3 b2;
	vec3 origin;
};

Pose load_pose(uint at) { return Pose(state[at].xyz, state[at + 1u].xyz, state[at + 2u].xyz, state[at + 3u].xyz); }

void store_pose(uint at, Pose p) {
	state[at] = vec4(p.b0, 0.0);
	state[at + 1u] = vec4(p.b1, 0.0);
	state[at + 2u] = vec4(p.b2, 0.0);
	state[at + 3u] = vec4(p.origin, 0.0);
}

// nedo::lerp_pose
Pose lerp_pose(Pose a, Pose b, float t) {
	if (t >= 1.0) {
		return b;
	}
	if (t <= 0.0) {
		return a;
	}
	return Pose(a.b0 + (b.b0 - a.b0) * t, a.b1 + (b.b1 - a.b1) * t, a.b2 + (b.b2 - a.b2) * t,
			a.origin + (b.origin - a.origin) * t);
}

// nedo::rigid_part
Pose rigid_part(Pose p) {
	float scale = (length(p.b0) + length(p.b1) + length(p.b2)) / 3.0;
	vec3 x = normalize(p.b0);
	vec3 y = normalize(p.b1 - x * dot(x, p.b1));
	vec3 z = cross(x, y);
	return Pose(x * scale, y * scale, z * scale, p.origin);
}

void write_collider_pose(uint at, Pose p) {
	colliders[at] = vec4(p.b0, 0.0);
	colliders[at + 1u] = vec4(p.b1, 0.0);
	colliders[at + 2u] = vec4(p.b2, 0.0);
	colliders[at + 3u] = vec4(p.origin, 0.0);
}

void main() {
	uint id = NEDO_GLOBAL_INDEX;
	uint m = params.vertex_count;
	uint n = params.first_vertex;
	if (params.mode == MODE_BEGIN) {
		if (id < m) {
			uint body = uint(body_index[id]);
			// a: positions, b: candidate, c: target, d: inertial, e: proposal.
			uint at = body * STATE_VEC4S;
			if (state[at + 8u].x >= 1.0) {
				Pose reached = load_pose(at + 4u);
				STORE3(a, n + id, pose_apply(reached.b0, reached.b1, reached.b2, reached.origin, LOAD3(body_local, id)));
			} else {
				STORE3(a, n + id, LOAD3(b, n + id));
			}
			Pose t = Pose(targets[4u * body].xyz, targets[4u * body + 1u].xyz, targets[4u * body + 2u].xyz,
					targets[4u * body + 3u].xyz);
			vec3 p = pose_apply(t.b0, t.b1, t.b2, t.origin, LOAD3(body_local, id));
			STORE3(c, n + id, p);
			STORE3(d, n + id, p);
			STORE3(e, n + id, p);
		} else if (id < m + params.body_count) {
			uint body = id - m;
			uint at = body * STATE_VEC4S;
			Pose start = lerp_pose(load_pose(at), load_pose(at + 4u), state[at + 8u].x);
			store_pose(at, start);
			for (uint k = 0u; k < 4u; ++k) {
				state[at + 4u + k] = vec4(targets[4u * body + k].xyz, 0.0);
			}
			state[at + 8u] = vec4(0.0);
		}
	} else if (params.mode == MODE_RESET) {
		if (id < params.body_count) {
			scratch[2u * id] = floatBitsToUint(1.0);
			scratch[2u * id + 1u] = 0u;
		}
	} else if (params.mode == MODE_MIN) {
		if (id < m) {
			uint body = uint(body_index[id]);
			// a: DAT's step fractions (float bits), b: displacement. Fractions are >= 0, so their bits
			// order like the floats.
			atomicMin(scratch[2u * body], floatBitsToUint(a[n + id]));
			vec3 dv = LOAD3(b, n + id);
			if (dot(dv, dv) > 0.0) {
				atomicOr(scratch[2u * body + 1u], 1u);
			}
		}
	} else if (params.mode == MODE_APPLY) {
		if (id < m) {
			uint body = uint(body_index[id]);
			float t = uintBitsToFloat(scratch[2u * body]);
			// a: current, b: displacement, c: out, d: snapshot reference.
			vec3 moved = LOAD3(a, n + id) + LOAD3(b, n + id) * t;
			STORE3(c, n + id, moved);
			if (length(moved - LOAD3(d, n + id)) >= params.refresh_radius) {
				atomicOr(flags[0], 1u);
			}
		} else if (id < m + params.body_count) {
			uint body = id - m;
			float t = uintBitsToFloat(scratch[2u * body]);
			bool moving = scratch[2u * body + 1u] != 0u;
			uint at = body * STATE_VEC4S + 8u;
			float reached = state[at].x;
			if (moving && t > 0.0) {
				reached = t >= 1.0 ? 1.0 : reached + t * (1.0 - reached);
				atomicOr(flags[2], 1u);
			}
			if (!moving) {
				reached = 1.0;
			}
			state[at].x = reached;
		}
	} else if (params.mode == MODE_POSE) {
		if (id < params.collider_count) {
			int body = collider_body[id];
			if (body >= 0) {
				uint at = uint(body) * STATE_VEC4S;
				Pose start = load_pose(at);
				Pose now = lerp_pose(start, load_pose(at + 4u), state[at + 8u].x);
				uint base = id * NEDO_COLLIDER_VEC4S;
				write_collider_pose(base + 3u, rigid_part(now));
				write_collider_pose(base + 7u, rigid_part(start));
			}
		}
	} else if (params.mode == MODE_STATS) {
		if (id < m && length(LOAD3(b, n + id) - LOAD3(c, n + id)) > HELD_DISTANCE) {
			atomicOr(scratch[2u * uint(body_index[id]) + 1u], 2u);
		}
	} else if (params.mode == MODE_STATS_COUNT) {
		if (id < params.body_count && (scratch[2u * id + 1u] & 2u) != 0u) {
			atomicAdd(flags[6], 1u);
		}
	}
}
