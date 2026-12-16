// Closest point on a mesh collider: GPU port of nedo::closest_on_mesh (src/core/collider_mesh.cpp),
// same traversal order and arithmetic. Requires a `mesh_data` vec4 array (MeshPool in
// cloth_buffers.h): per mesh, BVH nodes of 2 vec4 (lo.xyz + index bits, hi.xyz + count bits), then
// faces of 10 vec4 (corners a, b, c, face normal, edge normals 0-2, vertex normals 0-2).

#define NEDO_MESH_NODE_VEC4S 2u
#define NEDO_MESH_FACE_VEC4S 10u
#define NEDO_MESH_MAX_DEPTH 32
const float NEDO_MESH_ON_SURFACE = 1e-7;

float mesh_box_distance_sq(uint node, vec3 q) {
	vec3 lo = mesh_data[node].xyz;
	vec3 hi = mesh_data[node + 1u].xyz;
	float d = 0.0;
	for (int k = 0; k < 3; ++k) {
		float e = q[k] < lo[k] ? lo[k] - q[k] : (q[k] > hi[k] ? q[k] - hi[k] : 0.0);
		d += e * e;
	}
	return d;
}

// nedo triangle_closest (upstream triangle_closest_point).
void mesh_triangle_closest(vec3 a, vec3 b, vec3 c, vec3 p, out vec3 closest, out vec3 bary) {
	vec3 ab = b - a;
	vec3 ac = c - a;
	vec3 normal = cross(ab, ac);
	float area_sq = dot(normal, normal);
	if (area_sq > 0.0) {
		float v = dot(cross(p - a, ac), normal) / area_sq;
		float w = dot(cross(ab, p - a), normal) / area_sq;
		float u = 1.0 - v - w;
		if (min(min(u, v), w) >= 0.0) {
			closest = a + v * ab + w * ac;
			bary = vec3(u, v, w);
			return;
		}
	}
	vec3 corners[3] = vec3[3](a, b, c);
	closest = a;
	bary = vec3(1.0, 0.0, 0.0);
	vec3 d0 = p - a;
	float best = dot(d0, d0);
	for (int i = 0; i < 3; ++i) {
		int j = (i + 1) % 3;
		vec3 edge = corners[j] - corners[i];
		float len_sq = dot(edge, edge);
		if (len_sq > 0.0) {
			float t = clamp(dot(p - corners[i], edge) / len_sq, 0.0, 1.0);
			vec3 point = corners[i] + t * edge;
			vec3 d = p - point;
			float distance = dot(d, d);
			if (distance < best) {
				best = distance;
				closest = point;
				bary = vec3(0.0);
				bary[i] = 1.0 - t;
				bary[j] = t;
			}
		}
	}
}

// Closest point (local) and outward normal of the mesh whose nodes start at vec4 `node_base` and
// faces at `face_base`.
void mesh_closest(uint node_base, uint face_base, vec3 q, out vec3 point, out vec3 normal) {
	float best = 1.0 / 0.0;
	int best_face = -1;
	vec3 best_point = vec3(0.0);
	vec3 best_bary = vec3(0.0);
	int stack[NEDO_MESH_MAX_DEPTH];
	int top = 0;
	stack[top++] = 0;
	while (top > 0) {
		int node_index = stack[--top];
		uint node = node_base + uint(node_index) * NEDO_MESH_NODE_VEC4S;
		if (mesh_box_distance_sq(node, q) >= best) {
			continue;
		}
		int index = floatBitsToInt(mesh_data[node].w);
		int count = floatBitsToInt(mesh_data[node + 1u].w);
		if (count > 0) {
			for (int f = index; f < index + count; ++f) {
				uint face = face_base + uint(f) * NEDO_MESH_FACE_VEC4S;
				vec3 candidate;
				vec3 bary;
				mesh_triangle_closest(mesh_data[face].xyz, mesh_data[face + 1u].xyz, mesh_data[face + 2u].xyz, q,
						candidate, bary);
				vec3 d = q - candidate;
				float distance = dot(d, d);
				if (distance < best) {
					best = distance;
					best_face = f;
					best_point = candidate;
					best_bary = bary;
				}
			}
			continue;
		}
		int left = node_index + 1;
		int right = index;
		float dl = mesh_box_distance_sq(node_base + uint(left) * NEDO_MESH_NODE_VEC4S, q);
		float dr = mesh_box_distance_sq(node_base + uint(right) * NEDO_MESH_NODE_VEC4S, q);
		if (top + 2 > NEDO_MESH_MAX_DEPTH) {
			break;
		}
		if (dl <= dr) {
			stack[top++] = right;
			stack[top++] = left;
		} else {
			stack[top++] = left;
			stack[top++] = right;
		}
	}
	point = best_point;
	if (best_face < 0) {
		normal = vec3(0.0, 1.0, 0.0);
		return;
	}
	uint face = face_base + uint(best_face) * NEDO_MESH_FACE_VEC4S;
	vec3 pseudo = mesh_data[face + 3u].xyz;
	int nonzero = (best_bary.x != 0.0 ? 1 : 0) + (best_bary.y != 0.0 ? 1 : 0) + (best_bary.z != 0.0 ? 1 : 0);
	if (nonzero == 1) {
		uint k = best_bary.x != 0.0 ? 0u : (best_bary.y != 0.0 ? 1u : 2u);
		pseudo = mesh_data[face + 7u + k].xyz;
	} else if (nonzero == 2) {
		uint k = best_bary.z == 0.0 ? 0u : (best_bary.x == 0.0 ? 1u : 2u);
		pseudo = mesh_data[face + 4u + k].xyz;
	}
	vec3 relative = q - best_point;
	float len = length(relative);
	if (len > NEDO_MESH_ON_SURFACE) {
		float sign_ = dot(relative, pseudo) >= 0.0 ? 1.0 : -1.0;
		normal = relative * (sign_ / len);
	} else {
		vec3 a = mesh_data[face].xyz;
		vec3 n = cross(mesh_data[face + 1u].xyz - a, mesh_data[face + 2u].xyz - a);
		float n_len = length(n);
		normal = n_len > 0.0 ? n / n_len : vec3(0.0);
	}
}

// ---- Deforming meshes (nedo::closest_on_moving_mesh) -------------------------------------------
// A MeshPool deforming entry: header vec4 h (node base, face base, vertex base, vertex count) and
// h + 1 (edge-offset, edge-face, vertex-offset, vertex-corner int bases); vertices `from` at the
// vertex base, `to` after them; faces of 2 vec4 (corner ids, edge ids). Normals are computed from
// the vertices at time t, as the CPU does.

struct MovingMesh {
	uint nodes;
	uint faces;
	uint vertices;
	uint vertex_count;
	int edge_offsets;
	int edge_faces;
	int vertex_offsets;
	int vertex_corners;
	float t;
};

MovingMesh moving_mesh(uint header, float t) {
	MovingMesh m;
	m.nodes = uint(floatBitsToInt(mesh_data[header].x));
	m.faces = uint(floatBitsToInt(mesh_data[header].y));
	m.vertices = uint(floatBitsToInt(mesh_data[header].z));
	m.vertex_count = uint(floatBitsToInt(mesh_data[header].w));
	m.edge_offsets = floatBitsToInt(mesh_data[header + 1u].x);
	m.edge_faces = floatBitsToInt(mesh_data[header + 1u].y);
	m.vertex_offsets = floatBitsToInt(mesh_data[header + 1u].z);
	m.vertex_corners = floatBitsToInt(mesh_data[header + 1u].w);
	m.t = t;
	return m;
}

int mesh_int(int i) {
	return floatBitsToInt(mesh_data[uint(i) >> 2u][uint(i) & 3u]);
}

vec3 moving_vertex(MovingMesh m, int v, float t) {
	vec3 a = mesh_data[m.vertices + uint(v)].xyz;
	vec3 b = mesh_data[m.vertices + m.vertex_count + uint(v)].xyz;
	return a + (b - a) * t;
}

ivec3 moving_face(MovingMesh m, int f) {
	return floatBitsToInt(mesh_data[m.faces + 2u * uint(f)].xyz);
}

vec3 safe_normalize(vec3 v) {
	float len = length(v);
	return len > 0.0 ? v / len : vec3(0.0);
}

vec3 moving_face_normal(MovingMesh m, int f) {
	ivec3 c = moving_face(m, f);
	vec3 a = moving_vertex(m, c.x, m.t);
	return safe_normalize(cross(moving_vertex(m, c.y, m.t) - a, moving_vertex(m, c.z, m.t) - a));
}

float moving_corner_angle(vec3 at, vec3 b, vec3 c) {
	return acos(clamp(dot(safe_normalize(b - at), safe_normalize(c - at)), -1.0, 1.0));
}

void moving_mesh_closest(MovingMesh m, vec3 q, out vec3 point, out vec3 normal, out int face_out, out vec3 bary_out) {
	float best = 1.0 / 0.0;
	int best_face = -1;
	vec3 best_point = vec3(0.0);
	vec3 best_bary = vec3(0.0);
	int stack[NEDO_MESH_MAX_DEPTH];
	int top = 0;
	stack[top++] = 0;
	while (top > 0) {
		int node_index = stack[--top];
		uint node = m.nodes + uint(node_index) * NEDO_MESH_NODE_VEC4S;
		if (mesh_box_distance_sq(node, q) >= best) {
			continue;
		}
		int index = floatBitsToInt(mesh_data[node].w);
		int count = floatBitsToInt(mesh_data[node + 1u].w);
		if (count > 0) {
			for (int f = index; f < index + count; ++f) {
				ivec3 c = moving_face(m, f);
				vec3 candidate;
				vec3 bary;
				mesh_triangle_closest(moving_vertex(m, c.x, m.t), moving_vertex(m, c.y, m.t), moving_vertex(m, c.z, m.t),
						q, candidate, bary);
				vec3 d = q - candidate;
				float distance = dot(d, d);
				if (distance < best) {
					best = distance;
					best_face = f;
					best_point = candidate;
					best_bary = bary;
				}
			}
			continue;
		}
		int left = node_index + 1;
		int right = index;
		float dl = mesh_box_distance_sq(m.nodes + uint(left) * NEDO_MESH_NODE_VEC4S, q);
		float dr = mesh_box_distance_sq(m.nodes + uint(right) * NEDO_MESH_NODE_VEC4S, q);
		if (top + 2 > NEDO_MESH_MAX_DEPTH) {
			break;
		}
		if (dl <= dr) {
			stack[top++] = right;
			stack[top++] = left;
		} else {
			stack[top++] = left;
			stack[top++] = right;
		}
	}
	point = best_point;
	face_out = best_face;
	bary_out = best_bary;
	if (best_face < 0) {
		normal = vec3(0.0, 1.0, 0.0);
		return;
	}
	// Pseudo-normal of the closest feature, from the topology (sums in the CPU's order).
	vec3 pseudo;
	int nonzero = (best_bary.x != 0.0 ? 1 : 0) + (best_bary.y != 0.0 ? 1 : 0) + (best_bary.z != 0.0 ? 1 : 0);
	ivec3 corners = moving_face(m, best_face);
	if (nonzero == 1) {
		int k = best_bary.x != 0.0 ? 0 : (best_bary.y != 0.0 ? 1 : 2);
		int v = corners[k];
		vec3 sum = vec3(0.0);
		for (int i = mesh_int(m.vertex_offsets + v); i < mesh_int(m.vertex_offsets + v + 1); ++i) {
			int corner = mesh_int(m.vertex_corners + i);
			int g = corner / 3;
			int ck = corner - 3 * g;
			ivec3 gc = moving_face(m, g);
			vec3 at = moving_vertex(m, gc[ck], m.t);
			vec3 next = moving_vertex(m, gc[(ck + 1) % 3], m.t);
			vec3 after = moving_vertex(m, gc[(ck + 2) % 3], m.t);
			sum += moving_face_normal(m, g) * moving_corner_angle(at, next, after);
		}
		pseudo = safe_normalize(sum);
	} else if (nonzero == 2) {
		int k = best_bary.z == 0.0 ? 0 : (best_bary.x == 0.0 ? 1 : 2);
		int e = floatBitsToInt(mesh_data[m.faces + 2u * uint(best_face) + 1u][k]);
		vec3 sum = vec3(0.0);
		for (int i = mesh_int(m.edge_offsets + e); i < mesh_int(m.edge_offsets + e + 1); ++i) {
			sum += moving_face_normal(m, mesh_int(m.edge_faces + i));
		}
		pseudo = safe_normalize(sum);
	} else {
		pseudo = moving_face_normal(m, best_face);
	}
	vec3 relative = q - best_point;
	float len = length(relative);
	if (len > NEDO_MESH_ON_SURFACE) {
		float sign_ = dot(relative, pseudo) >= 0.0 ? 1.0 : -1.0;
		normal = relative * (sign_ / len);
	} else {
		normal = moving_face_normal(m, best_face);
	}
}

// The point with weights `bary` on face f at time t (nedo::moving_mesh_point).
vec3 moving_mesh_point(MovingMesh m, int f, vec3 bary, float t) {
	if (f < 0) {
		return vec3(0.0);
	}
	ivec3 c = moving_face(m, f);
	return moving_vertex(m, c.x, t) * bary.x + moving_vertex(m, c.y, t) * bary.y + moving_vertex(m, c.z, t) * bary.z;
}
