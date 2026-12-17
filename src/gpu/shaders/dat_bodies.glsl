#version 450
// Colliders' triangles in DAT (GPU counterpart of the DAT-body parts of nedo::ClothSolver, see
// src/core/dat_bodies.h). The body vertices are the vertices past `first_vertex` (the simulated
// count) of the solver's position buffers; body vertex i belongs to body body_index[i].
//
// Per body, `state` holds 9 vec4: the copy's start pose (3 basis columns, origin), the collider's
// target pose, then (reached, 0, 0, 0): the copy is at lerp(start, target, reached). `targets` holds
// 5 vec4 per body: the collider's pose at the end of the step, then (motion_end, deforming, mesh
// pool header as bits, first body vertex as bits). A body vertex is at body_local (from) to body_local_to (to) over the tick,
// motion_end of the way at the end of the step (a rigid body has from = to).
//
// A deforming body (a skinned collider; its vertices come first) is truncated vertex by vertex: DAT
// itself moves its vertices and decides refreshes for them; reached is 1 once caught up, else 0. Its
// contact planes are built against the copy, which is written into the collider's MeshPool entry:
// its vertices (from: the copy at the step's start, to: the copy now) and node bounds refitted once
// per step around every vertex's path from its start to its target (`nodes`: an ivec4 per node of
// every deforming body: (node vec4 in the pool, first face vec4 in the pool of the faces under it,
// their count, the body's first body vertex)).
//
//   mode 0 BEGIN  (body vertices, then bodies) a new step: the copy carries over (positions <-
//                 candidate; a copy that had reached its collider is placed there exactly (a deforming
//                 one at its last target, kept in the proposal buffer), so a still collider proposes
//                 no motion at all), the colliders' new poses (`targets`) give the vertices'
//                 proposals (target, inertial and proposal buffers); each body starts where it ended.
//   mode 1 RESET  (bodies) scratch = (1.0, 0) before a projection.
//   mode 2 MIN    (body vertices) after DAT: the smallest step fraction of each body, and whether it
//                 proposed any motion.
//   mode 3 APPLY  (body vertices, then bodies) every vertex of a rigid body takes its body's
//                 fraction (result[0] set when one ends at the edge of its motion budget, around the
//                 snapshot reference in d); reached accumulates; result[2] is set when a copy moved.
//   mode 4 POSE   (colliders) the contact planes' poses of colliders tied to a body: the rigid part
//                 of the copy now (current) and at the start of the step (previous); a deforming
//                 one gets identity poses, its pool entry's bounds and its whole motion (0 to 1).
//   mode 5 STATS  (body vertices) marks the bodies with a vertex over 1 mm from its target (b:
//                 candidate, c: target); mode 6 STATS_COUNT (bodies) counts them in stats[6].
//   mode 7 NODES_FIT (node entries) bounds each node around its faces' vertices at the step's
//                 start (a: positions) and their targets (b: proposal), into the pool.
//   mode 8 COPY   (body vertices) writes the deforming copies into their pool entries (a: the copy
//                 at the step's start, b: the copy now).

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
layout(set = 0, binding = 13, std430) restrict buffer MeshData { vec4 mesh_data[]; };
layout(set = 0, binding = 14, std430) restrict readonly buffer BodyLocalTo { float body_local_to[]; };
layout(set = 0, binding = 15, std430) restrict readonly buffer Nodes { ivec4 nodes[]; };

layout(push_constant, std430) uniform Params {
	uint mode;
	uint body_count;
	uint vertex_count; // body vertices
	uint first_vertex; // simulated vertices
	uint collider_count;
	float refresh_radius;
	uint node_count; // refit node entries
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
#define MODE_NODES_FIT 7u
#define MODE_COPY 8u
#define HELD_DISTANCE 0.001
#define STATE_VEC4S 9u
#define TARGET_VEC4S 5u
#define MOVED_ANY 4u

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

bool is_deforming(uint body) { return targets[TARGET_VEC4S * body + 4u].y != 0.0; }

uint pool_header(uint body) { return floatBitsToUint(targets[TARGET_VEC4S * body + 4u].z); }


void main() {
	uint id = NEDO_GLOBAL_INDEX;
	uint m = params.vertex_count;
	uint n = params.first_vertex;
	if (params.mode == MODE_BEGIN) {
		if (id < m) {
			uint body = uint(body_index[id]);
			// a: positions, b: candidate, c: target, d: inertial, e: proposal.
			uint at = body * STATE_VEC4S;
			bool deforming = is_deforming(body);
			if (state[at + 8u].x >= 1.0) {
				if (deforming) {
					STORE3(a, n + id, LOAD3(e, n + id)); // its last target
				} else {
					Pose reached = load_pose(at + 4u);
					STORE3(a, n + id,
							pose_apply(reached.b0, reached.b1, reached.b2, reached.origin, LOAD3(body_local, id)));
				}
			} else {
				STORE3(a, n + id, LOAD3(b, n + id));
			}
			uint tb = TARGET_VEC4S * body;
			Pose t = Pose(targets[tb].xyz, targets[tb + 1u].xyz, targets[tb + 2u].xyz, targets[tb + 3u].xyz);
			vec3 local = LOAD3(body_local, id);
			if (deforming) {
				local = local + (LOAD3(body_local_to, id) - local) * targets[tb + 4u].x;
			}
			vec3 p = pose_apply(t.b0, t.b1, t.b2, t.origin, local);
			STORE3(c, n + id, p);
			STORE3(d, n + id, p);
			STORE3(e, n + id, p);
		} else if (id < m + params.body_count) {
			uint body = id - m;
			uint at = body * STATE_VEC4S;
			Pose start = lerp_pose(load_pose(at), load_pose(at + 4u), state[at + 8u].x);
			store_pose(at, start);
			for (uint k = 0u; k < 4u; ++k) {
				state[at + 4u + k] = vec4(targets[TARGET_VEC4S * body + k].xyz, 0.0);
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
			float step = a[n + id];
			atomicMin(scratch[2u * body], floatBitsToUint(step));
			vec3 dv = LOAD3(b, n + id);
			if (dot(dv, dv) > 0.0) {
				atomicOr(scratch[2u * body + 1u], step > 0.0 ? 1u | MOVED_ANY : 1u);
			}
		}
	} else if (params.mode == MODE_APPLY) {
		if (id < m) {
			uint body = uint(body_index[id]);
			if (is_deforming(body)) {
				return; // DAT moved it by its own fraction
			}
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
			if (is_deforming(body)) {
				state[at].x = !moving || t >= 1.0 ? 1.0 : 0.0;
				if ((scratch[2u * body + 1u] & MOVED_ANY) != 0u) {
					atomicOr(flags[2], 1u);
				}
				return;
			}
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
			if (body >= 0 && is_deforming(uint(body))) {
				uint base = id * NEDO_COLLIDER_VEC4S;
				Pose identity = Pose(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0));
				write_collider_pose(base + 3u, identity);
				write_collider_pose(base + 7u, identity);
				uint header = pool_header(uint(body));
				uint root = uint(floatBitsToInt(mesh_data[header].x));
				colliders[base + 1u].xyz = mesh_data[root].xyz;
				colliders[base + 2u].xyz = mesh_data[root + 1u].xyz;
				colliders[base + 11u] = vec4(1.0, uintBitsToFloat(header), 0.0, 1.0);
			} else if (body >= 0) {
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
	} else if (params.mode == MODE_NODES_FIT) {
		if (id < params.node_count) {
			ivec4 node = nodes[id];
			uint first = n + uint(node.w);
			vec3 lo = vec3(1e30);
			vec3 hi = vec3(-1e30);
			for (int f = 0; f < node.z; ++f) {
				ivec3 corners = floatBitsToInt(mesh_data[uint(node.y) + 2u * uint(f)].xyz);
				for (int k = 0; k < 3; ++k) {
					uint v = first + uint(corners[k]);
					vec3 p = LOAD3(a, v);
					vec3 q = LOAD3(b, v);
					lo = min(lo, min(p, q));
					hi = max(hi, max(p, q));
				}
			}
			mesh_data[uint(node.x)].xyz = lo;
			mesh_data[uint(node.x) + 1u].xyz = hi;
		}
	} else if (params.mode == MODE_COPY) {
		if (id < m) {
			uint body = uint(body_index[id]);
			if (is_deforming(body)) {
				uint header = pool_header(body);
				uint vertices = uint(floatBitsToInt(mesh_data[header].z));
				uint count = uint(floatBitsToInt(mesh_data[header].w));
				uint v = id - floatBitsToUint(targets[TARGET_VEC4S * body + 4u].w); // its mesh vertex
				mesh_data[vertices + v] = vec4(LOAD3(a, n + id), 0.0);
				mesh_data[vertices + count + v] = vec4(LOAD3(b, n + id), 0.0);
			}
		}
	}
}
