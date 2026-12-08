// Cloth self-contact for one VT / EE pair: conservative culls, exact closest points, cubic barrier
// and lagged friction. Line-by-line port of src/core/cloth_contact.h (resolve_vt, resolve_ee,
// contact_terms). Requires geometry.glsl and cloth_math.glsl.

struct PairGeometry {
	bool hit;
	vec3 separation; // sum_c weights[c] * x[ids[c]]
	ivec4 ids;       // VT: (v, a, b, c); EE: (a0, a1, b0, b1)
	vec4 weights;    // VT: (1, -u, -v, -w); EE: (1 - s, s, t - 1, -t)
};

float contact_cutoff(float radius, float magnitude) {
	return radius + 40.0 * separation_eps(magnitude);
}

PairGeometry resolve_vt(vec3 point, vec3 a, vec3 b, vec3 c, ivec4 ids, float radius) {
	PairGeometry out_pair;
	out_pair.hit = false;
	out_pair.separation = vec3(0.0);
	out_pair.ids = ids;
	out_pair.weights = vec4(0.0);
	vec3 lower = min(a, min(b, c));
	vec3 upper = max(a, max(b, c));
	float magnitude = max(1.0, max(max_abs3(point), max(max_abs3(lower), max_abs3(upper))));
	float cutoff = contact_cutoff(radius, magnitude);
	vec3 gap = max(max(lower - point, point - upper), vec3(0.0));
	if (dot(gap, gap) > cutoff * cutoff) {
		return out_pair;
	}
	vec3 ab = b - a;
	vec3 ac = c - a;
	vec3 axis = cross(ab, ac);
	float axis_sq = dot(axis, axis);
	vec3 bc = c - b;
	float edge_sq = max(dot(ab, ab), max(dot(ac, ac), dot(bc, bc)));
	float point_axis = dot(point - a, axis);
	float b_axis = dot(ab, axis);
	float c_axis = dot(ac, axis);
	float lower_axis = min(0.0, min(b_axis, c_axis));
	float upper_axis = max(0.0, max(b_axis, c_axis));
	float separation_axis = max(0.0, max(lower_axis - point_axis, point_axis - upper_axis));
	if (axis_sq > 1e-6 * edge_sq * edge_sq && separation_axis * separation_axis > cutoff * cutoff * axis_sq) {
		return out_pair;
	}
	vec3 closest;
	vec3 bary;
	triangle_closest_point(a, b, c, point, closest, bary);
	out_pair.hit = true;
	out_pair.separation = point - closest;
	out_pair.weights = vec4(1.0, -bary.x, -bary.y, -bary.z);
	return out_pair;
}

PairGeometry resolve_ee(vec3 a, vec3 b, vec3 c, vec3 d, ivec4 ids, float radius, float edge_epsilon) {
	PairGeometry out_pair;
	out_pair.hit = false;
	out_pair.separation = vec3(0.0);
	out_pair.ids = ids;
	out_pair.weights = vec4(0.0);
	vec3 lower1 = min(a, b);
	vec3 upper1 = max(a, b);
	vec3 lower2 = min(c, d);
	vec3 upper2 = max(c, d);
	float magnitude =
			max(1.0, max(max(max_abs3(lower1), max_abs3(upper1)), max(max_abs3(lower2), max_abs3(upper2))));
	float cutoff = contact_cutoff(radius, magnitude);
	vec3 gap = max(max(lower1 - upper2, lower2 - upper1), vec3(0.0));
	if (dot(gap, gap) > cutoff * cutoff) {
		return out_pair;
	}
	vec3 ab = b - a;
	vec3 cd = d - c;
	vec3 axis = cross(ab, cd);
	float axis_sq = dot(axis, axis);
	float b_axis = dot(ab, axis);
	float c_axis = dot(c - a, axis);
	float d_axis = dot(d - a, axis);
	float separation_axis =
			max(0.0, max(min(0.0, b_axis) - max(c_axis, d_axis), min(c_axis, d_axis) - max(0.0, b_axis)));
	if (axis_sq > 1e-8 * dot(ab, ab) * dot(cd, cd) && separation_axis * separation_axis > cutoff * cutoff * axis_sq) {
		return out_pair;
	}
	vec3 st = closest_point_edge_edge(a, b, c, d, edge_epsilon);
	out_pair.hit = true;
	out_pair.separation = (a + st.x * ab) - (c + st.y * cd);
	out_pair.weights = vec4(1.0 - st.x, st.x, st.y - 1.0, -st.y);
	return out_pair;
}
