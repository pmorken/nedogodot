// Geometric primitives shared by contact detection, contact energy and DAT. Line-by-line ports of
// src/core/geometry.h, keeping the CPU's operation order.

// Closest point on triangle (a, b, c) to p, with barycentric weights of (a, b, c).
void triangle_closest_point(vec3 a, vec3 b, vec3 c, vec3 p, out vec3 point, out vec3 bary) {
	vec3 ab = b - a;
	vec3 ac = c - a;
	vec3 normal = cross(ab, ac);
	float area_sq = dot(normal, normal);
	if (area_sq > 0.0) {
		float v = dot(cross(p - a, ac), normal) / area_sq;
		float w = dot(cross(ab, p - a), normal) / area_sq;
		float u = 1.0 - v - w;
		if (min(u, min(v, w)) >= 0.0) {
			point = a + v * ab + w * ac;
			bary = vec3(u, v, w);
			return;
		}
	}
	vec3 vertices[3] = vec3[3](a, b, c);
	point = a;
	bary = vec3(1.0, 0.0, 0.0);
	vec3 to_a = p - a;
	float best_dist = dot(to_a, to_a);
	for (int i = 0; i < 3; ++i) {
		int j = (i + 1) % 3;
		vec3 edge = vertices[j] - vertices[i];
		float len_sq = dot(edge, edge);
		if (len_sq > 0.0) {
			float t = clamp(dot(p - vertices[i], edge) / len_sq, 0.0, 1.0);
			vec3 candidate = vertices[i] + t * edge;
			vec3 offset = p - candidate;
			float dist = dot(offset, offset);
			if (dist < best_dist) {
				best_dist = dist;
				point = candidate;
				bary = vec3(0.0);
				bary[i] = 1.0 - t;
				bary[j] = t;
			}
		}
	}
}

// a*b - c*d with one rounding error (Kahan's FMA trick). `precise` keeps the driver from
// contracting or reordering the products, which the trick depends on.
float diff_product(float a, float b, float c, float d) {
	precise float cd = c * d;
	precise float err = fma(-c, d, cd);
	precise float dop = fma(a, b, -cd);
	precise float result = dop + err;
	return result;
}

// Closest points between segments [p1, q1] and [p2, q2] (warp::closest_point_edge_edge).
// Returns (s, t, distance); `epsilon` is compared against squared edge lengths.
vec3 closest_point_edge_edge(vec3 p1, vec3 q1, vec3 p2, vec3 q2, float epsilon) {
	vec3 d1 = q1 - p1;
	vec3 d2 = q2 - p2;
	vec3 r = p1 - p2;
	float a = dot(d1, d1);
	float e = dot(d2, d2);
	float f = dot(d2, r);
	float s = 0.0;
	float t = 0.0;
	bool degen1 = a <= epsilon;
	bool degen2 = e <= epsilon;
	if (degen1 && degen2) {
		// both points
	} else if (degen1) {
		t = clamp(f / e, 0.0, 1.0);
	} else if (degen2) {
		s = clamp(-dot(d1, r) / a, 0.0, 1.0);
	} else {
		float c = dot(d1, r);
		float b = dot(d1, d2);
		float denom = diff_product(a, e, b, b);
		float s_init = denom > 0.0 ? clamp(diff_product(b, f, c, e) / denom, 0.0, 1.0) : 0.0;
		float t_init = (b * s_init + f) / e;
		if (t_init < 0.0) {
			s = clamp(-c / a, 0.0, 1.0);
		} else if (t_init > 1.0) {
			s = clamp((b - c) / a, 0.0, 1.0);
			t = 1.0;
		} else {
			s = s_init;
			t = t_init;
		}
	}
	return vec3(s, t, length((p2 + t * d2) - (p1 + s * d1)));
}

// Separation tolerance at coordinate magnitude `scale` (upstream separators.separation_eps).
float separation_eps(float scale) {
	return max(1.0e-6, 4.0 * 1.1920929e-7 * scale);
}

float max_abs3(vec3 v) {
	return max(abs(v.x), max(abs(v.y), abs(v.z)));
}
