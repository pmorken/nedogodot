// Cloth energy terms in GLSL. Line-by-line ports of src/core/cloth_elements.h (stretching,
// bending), src/core/contact_potential.h (contact barrier, friction) and src/core/colliders.cpp
// (closest surface points), keeping the CPU's operation order so results differ only by rounding.

// ---- Stretching (StVK-like, C^1 extension below det = 1e-20) ----------------------------------

const float NEDO_DET_FLOOR = 1e-20;

// Gradients w.r.t. edge vectors a = x_j - x_i and b = x_k - x_i. dm is the row-major Dm^-1.
void stretching_gradient(vec3 a, vec3 b, vec4 dm, float area, float mu, float bulk, float slope, out vec3 g1,
		out vec3 g2) {
	vec3 f0 = a * dm.x + b * dm.z;
	vec3 f1 = a * dm.y + b * dm.w;
	vec3 c = cross(f0, f1);
	float det = dot(c, c);
	float ratio = sqrt(max(det, NEDO_DET_FLOOR));
	float derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);
	if (det < NEDO_DET_FLOOR) {
		derivative = slope;
	}
	vec3 p0 = area * (mu * f0 + 2.0 * derivative * cross(f1, c));
	vec3 p1 = area * (mu * f1 + 2.0 * derivative * cross(c, f0));
	g1 = p0 * dm.x + p1 * dm.y;
	g2 = p0 * dm.z + p1 * dm.w;
}

// ---- Bending (dihedral angle on hinge x0, x1 opposite; x2-x3 shared edge) ----------------------

vec3 normal_derivative(vec3 n, float len, vec3 g) {
	return (g - n * dot(n, g)) / len;
}

// Writes the four corner gradients; all zero for degenerate hinges (as the CPU).
void bending_gradient(vec3 x0, vec3 x1, vec3 x2, vec3 x3, float weight, out vec3 g0, out vec3 g1, out vec3 g2,
		out vec3 g3) {
	g0 = vec3(0.0);
	g1 = vec3(0.0);
	g2 = vec3(0.0);
	g3 = vec3(0.0);
	vec3 a = x2 - x0;
	vec3 b = x3 - x0;
	vec3 c = x3 - x1;
	vec3 d = x2 - x1;
	vec3 first = cross(a, b);
	vec3 second = cross(c, d);
	vec3 edge = x3 - x2;
	float al = length(first);
	float bl = length(second);
	float el = length(edge);
	const float tiny = 1e-6;
	if (!(al >= tiny && bl >= tiny && el >= tiny)) {
		return;
	}
	vec3 n1 = first / al;
	vec3 n2 = second / bl;
	vec3 tangent = edge / el;
	vec3 nc = cross(n1, n2);
	float cosine = dot(n1, n2);
	float sine = dot(tangent, nc);
	float angle = atan(sine, cosine);
	float scale = weight * angle / (cosine * cosine + sine * sine);
	float dc = -sine * scale;
	float ds = cosine * scale;
	vec3 gn1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
	vec3 gn2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
	vec3 ge = normal_derivative(tangent, el, ds * nc);
	vec3 ga = cross(b, gn1);
	vec3 gb = cross(gn1, a);
	vec3 gc = cross(d, gn2);
	vec3 gd = cross(gn2, c);
	g0 = -ga - gb;
	g1 = -gc - gd;
	g2 = ga + gd - ge;
	g3 = gb + gc + ge;
}

// ---- Contact barrier and lagged smoothed friction ----------------------------------------------

// Normal force magnitude k * p^2 / r of the cubic barrier on penetration p = max(r - distance, 0).
float contact_load(float distance, float radius, float stiffness) {
	float penetration = max(radius - distance, 0.0);
	return stiffness * (penetration / radius) * penetration;
}

vec3 friction_gradient(vec3 relative, vec3 normal, float load, float epsilon) {
	vec3 tangent = relative - dot(relative, normal) * normal;
	float distance = length(tangent);
	float ratio = min(distance / epsilon, 1.0);
	float derivative = load;
	if (distance < epsilon) {
		derivative = load * ratio * (2.0 - ratio);
	}
	vec3 gradient = vec3(0.0);
	if (distance > 0.0) {
		gradient = derivative * (tangent / distance);
		gradient -= dot(gradient, normal) * normal;
	}
	return gradient;
}

// ---- Analytic colliders (matches nedo::Collider; 12 vec4 per collider) -------------------------
//
//   [0] shape, radius, half_height, margin      shape: 0 plane, 1 sphere, 2 capsule, 3 box, 4 mesh
//   [1] half_extents.xyz, plane_d
//   [2] plane_normal.xyz, unused
//   [3..6] current pose:  basis columns 0..2 (xyz), origin (xyz)
//   [7..10] previous pose: basis columns 0..2, origin
//   [11] mesh only: deforming (1.0) or not, header of its MeshPool entry (bits), the substep's
//        start and end fractions of the tick

#define NEDO_COLLIDER_VEC4S 12u

const float NEDO_COLLIDER_TINY = 1e-12;

vec3 normalized_or(vec3 v, vec3 fallback) {
	float len = length(v);
	return len > NEDO_COLLIDER_TINY ? v / len : fallback;
}

vec3 pose_apply(vec3 b0, vec3 b1, vec3 b2, vec3 origin, vec3 p) {
	return b0 * p.x + b1 * p.y + b2 * p.z + origin;
}

vec3 pose_apply_vector(vec3 b0, vec3 b1, vec3 b2, vec3 v) {
	return b0 * v.x + b1 * v.y + b2 * v.z;
}

vec3 pose_inverse_apply(vec3 b0, vec3 b1, vec3 b2, vec3 origin, vec3 p) {
	vec3 d = p - origin;
	float s2 = max(dot(b0, b0), NEDO_COLLIDER_TINY);
	return vec3(dot(b0, d), dot(b1, d), dot(b2, d)) / s2;
}

// Closest surface point and outward normal in collider-local space.
void local_closest(int shape, float radius, float half_height, vec3 half_extents, vec3 plane_normal, float plane_d,
		vec3 q, out vec3 point, out vec3 normal) {
	if (shape == 0) {
		vec3 n = normalized_or(plane_normal, vec3(0.0, 1.0, 0.0));
		point = q - (dot(n, q) - plane_d) * n;
		normal = n;
	} else if (shape == 1) {
		vec3 n = normalized_or(q, vec3(0.0, 1.0, 0.0));
		point = n * radius;
		normal = n;
	} else if (shape == 2) {
		vec3 core = vec3(0.0, clamp(q.y, -half_height, half_height), 0.0);
		vec3 n = normalized_or(q - core, vec3(1.0, 0.0, 0.0));
		point = core + n * radius;
		normal = n;
	} else {
		vec3 e = half_extents;
		vec3 clamped = clamp(q, -e, e);
		vec3 outside = q - clamped;
		if (dot(outside, outside) > NEDO_COLLIDER_TINY) {
			point = clamped;
			normal = normalized_or(outside, vec3(0.0, 1.0, 0.0));
			return;
		}
		int axis = 0;
		float best = e.x - abs(q.x);
		for (int k = 1; k < 3; ++k) {
			float depth = e[k] - abs(q[k]);
			if (depth < best) {
				best = depth;
				axis = k;
			}
		}
		point = q;
		normal = vec3(0.0);
		float side = q[axis] >= 0.0 ? 1.0 : -1.0;
		point[axis] = side * e[axis];
		normal[axis] = side;
	}
}
