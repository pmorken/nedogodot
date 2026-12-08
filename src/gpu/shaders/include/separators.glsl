// DAT separators: certified separating planes between a vertex and a triangle or two edges, and the
// division plane between them. Line-by-line port of the separators namespace in src/core/dat.cpp
// (NeDO collision/separators.py, adapted from Newton;
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers, SPDX-License-Identifier: Apache-2.0).
// Requires geometry.glsl.
//
// Safety does not depend on matching the CPU bit for bit: a plane is only used when its gap is
// certified positive by this very arithmetic.

const float SEP_SMALL_LEN_EPS = 1.0e-9;
const float SEP_MARGIN_SCALE = 1.0 / 0.94; // slack for division_point's 5% minimum ratio

struct Certified {
	bool valid;
	vec3 n;
	vec3 support;
	float gap;
};

// Is `raw_n` a separating axis with all `pos` points strictly on its positive side of all `neg`?
Certified certify(vec3 raw_n, vec3 pos[3], int pos_n, vec3 neg[3], int neg_n) {
	Certified out_c;
	float len = length(raw_n);
	if (len <= SEP_SMALL_LEN_EPS) {
		out_c.valid = false;
		out_c.n = vec3(0.0);
		out_c.support = neg[0];
		out_c.gap = 0.0;
		return out_c;
	}
	vec3 n = raw_n / len;
	vec3 origin = neg[0];
	float pos_min = dot(n, pos[0] - origin);
	for (int i = 1; i < pos_n; ++i) {
		pos_min = min(pos_min, dot(n, pos[i] - origin));
	}
	vec3 neg_support = neg[0];
	float neg_max = 0.0;
	for (int i = 1; i < neg_n; ++i) {
		float proj = dot(n, neg[i] - origin);
		if (proj > neg_max) {
			neg_max = proj;
			neg_support = neg[i];
		}
	}
	float gap = pos_min - neg_max;
	out_c.valid = gap > 0.0;
	out_c.n = n;
	out_c.support = neg_support;
	out_c.gap = gap;
	return out_c;
}

Certified certify_unoriented(vec3 axis, vec3 pos[3], int pos_n, vec3 neg[3], int neg_n) {
	Certified first = certify(axis, pos, pos_n, neg, neg_n);
	if (first.valid) {
		return first;
	}
	return certify(-axis, pos, pos_n, neg, neg_n);
}

vec3 feature_cross(vec3 u, vec3 v) {
	float u2 = dot(u, u);
	float v2 = dot(v, v);
	if (u2 <= SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS || v2 <= SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS) {
		return vec3(0.0);
	}
	vec3 c = cross(u, v);
	float c2 = dot(c, c);
	if (c2 <= 1.0e-8 * u2 * v2) {
		return vec3(0.0);
	}
	return c / sqrt(c2);
}

vec3 closest_on_segment(vec3 p, vec3 a, vec3 b) {
	vec3 d = b - a;
	float d2 = dot(d, d);
	if (d2 <= SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS) {
		return a;
	}
	vec3 pa = p - a;
	vec3 pb = p - b;
	if (dot(pa, pa) <= dot(pb, pb)) {
		float t = clamp(dot(pa, d) / d2, 0.0, 1.0);
		return a + t * d;
	}
	float t = clamp(dot(pb, -d) / d2, 0.0, 1.0);
	return b - t * d;
}

Certified vt_separator(vec3 v, vec3 a, vec3 b, vec3 c, float eps) {
	vec3 pv[3] = vec3[3](v, v, v);
	vec3 tri[3] = vec3[3](a, b, c);
	vec3 closest;
	vec3 bary;
	triangle_closest_point(a, b, c, v, closest, bary);
	Certified best = certify_unoriented(v - closest, pv, 1, tri, 3);
	if (best.valid && best.gap >= 2.0 * eps) {
		return best;
	}
	if (!best.valid) {
		best.valid = false;
		best.n = vec3(0.0);
		best.support = a;
		best.gap = 0.0;
	}
	vec3 face_n = feature_cross(b - a, c - a);
	vec3 axes[4] = vec3[4](face_n, cross(face_n, b - a), cross(face_n, c - a), cross(face_n, c - b));
	for (int k = 0; k < 4; ++k) {
		Certified candidate = certify_unoriented(axes[k], pv, 1, tri, 3);
		if (candidate.valid && candidate.gap > best.gap) {
			best = candidate;
		}
	}
	return best;
}

Certified ee_separator(vec3 a0, vec3 a1, vec3 b0, vec3 b1, float eps) {
	vec3 ea[3] = vec3[3](a0, a1, a1);
	vec3 eb[3] = vec3[3](b0, b1, b1);
	vec3 da = a1 - a0;
	vec3 db = b1 - b0;
	vec3 st = closest_point_edge_edge(a0, a1, b0, b1, SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS);
	vec3 axis0 = a0 + st.x * da - b0 - st.y * db;

	Certified best = certify_unoriented(axis0, ea, 2, eb, 2);
	if (best.valid && best.gap >= 2.0 * eps) {
		return best;
	}
	if (!best.valid) {
		best.gap = 0.0; // keep n / support as upstream does; only a positive gap can win below
	}
	float da2 = dot(da, da);
	float db2 = dot(db, db);
	float tiny = SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS;
	vec3 axes[7] = vec3[7](feature_cross(db, da), a0 - closest_on_segment(a0, b0, b1),
			a1 - closest_on_segment(a1, b0, b1), closest_on_segment(b0, a0, a1) - b0,
			closest_on_segment(b1, a0, a1) - b1, da2 > tiny ? axis0 - (dot(axis0, da) / da2) * da : vec3(0.0),
			db2 > tiny ? axis0 - (dot(axis0, db) / db2) * db : vec3(0.0));
	for (int k = 0; k < 7; ++k) {
		Certified candidate = certify_unoriented(axes[k], ea, 2, eb, 2);
		if (candidate.valid && candidate.gap > best.gap) {
			best = candidate;
		}
	}
	return best;
}

vec3 division_point(vec3 n, vec3 neg_support, float gap, float pos_approach, float neg_approach, float eps) {
	float ratio = 0.5;
	if (gap >= 2.0 * eps) {
		float total = pos_approach + neg_approach;
		if (total > 0.0) {
			ratio = neg_approach / total;
		}
		float lo = max(0.05, eps / gap);
		ratio = clamp(ratio, lo, 1.0 - lo);
	}
	return neg_support + (ratio * gap) * n;
}

float pair_eps(vec3 a, vec3 b, vec3 c, vec3 d) {
	float first = max(max_abs3(a), max_abs3(b));
	float second = max(max_abs3(c), max_abs3(d));
	return separation_eps(max(1.0, max(first, second)));
}

// A division plane: valid, normal, a point on it, and the separation tolerance.
struct DivisionPlane {
	bool valid;
	vec3 normal;
	vec3 point;
	float eps;
};

DivisionPlane vt_division_plane(vec3 v, vec3 dv, vec3 t0, vec3 dt0, vec3 t1, vec3 dt1, vec3 t2, vec3 dt2) {
	DivisionPlane plane;
	plane.eps = pair_eps(v, t0, t1, t2);
	Certified sep = vt_separator(v, t0, t1, t2, plane.eps);
	if (sep.gap <= 0.0) {
		plane.valid = false;
		plane.normal = vec3(0.0);
		plane.point = v;
		return plane;
	}
	float v_approach = max(-dot(sep.n, dv), 0.0);
	float t_approach = max(max(dot(sep.n, dt0), dot(sep.n, dt1)), max(dot(sep.n, dt2), 0.0));
	plane.valid = true;
	plane.normal = sep.n;
	plane.point = division_point(sep.n, sep.support, sep.gap, v_approach, t_approach, plane.eps);
	return plane;
}

DivisionPlane ee_division_plane(vec3 a0, vec3 da0, vec3 a1, vec3 da1, vec3 b0, vec3 db0, vec3 b1, vec3 db1) {
	DivisionPlane plane;
	plane.eps = pair_eps(a0, a1, b0, b1);
	Certified sep = ee_separator(a0, a1, b0, b1, plane.eps);
	if (sep.gap <= 0.0) {
		plane.valid = false;
		plane.normal = vec3(0.0);
		plane.point = a0;
		return plane;
	}
	float a_approach = max(max(-dot(sep.n, da0), -dot(sep.n, da1)), 0.0);
	float b_approach = max(max(dot(sep.n, db0), dot(sep.n, db1)), 0.0);
	plane.valid = true;
	plane.normal = sep.n;
	plane.point = division_point(sep.n, sep.support, sep.gap, a_approach, b_approach, plane.eps);
	return plane;
}

float plane_truncation_t(vec3 v, vec3 dv, vec3 n, vec3 d, float gamma, float min_dist) {
	float s0 = dot(n, v - d) - min_dist;
	float s1 = s0 + dot(n, dv);
	if (s0 < 0.0) {
		return s1 >= s0 ? 1.0 : 0.0;
	}
	if (s1 >= 0.0) {
		return 1.0;
	}
	return clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0);
}

// Swept bounds of a primitive with box [lo, hi] moving at most `motion`, padded for rounding.
void expand_box(vec3 lo, vec3 hi, float motion, out vec3 out_lo, out vec3 out_hi) {
	float scale = max(1.0, max(max_abs3(lo), max_abs3(hi)));
	vec3 span = hi - lo;
	float extent = max(span.x, max(span.y, span.z));
	float pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * SEP_MARGIN_SCALE + 1.0e-5 * scale;
	out_lo = lo - vec3(pad);
	out_hi = hi + vec3(pad);
}
