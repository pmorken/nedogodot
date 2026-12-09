#version 450
// Writes the simulated cloth into the textures a material's vertex shader reads, one thread per
// render vertex (render vertex r is texel (r % width, r / width)):
//   positions image: world position of the simulated vertex the render vertex is welded to;
//   normals image:   area-weighted vertex normal, the sum of cross(a - c, a - b) over the vertex's
//                    faces in ascending face order (as NedoCloth3D's CPU path), normalised; negated
//                    with `flip` (faces wound counter-clockwise seen from outside: tet boundaries).
// Also folds every position into `bounds` (uint[6]: order-preserving keys, min xyz then the
// complement of max xyz, so both use atomicMin; initialise to 0xFFFFFFFF).

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float x[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer RenderToSim { int render_to_sim[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer GatherOffsets { int gather_offsets[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer GatherSlots { int gather_slots[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer Faces { int faces[]; };
layout(set = 0, binding = 5, std430) restrict buffer Bounds { uint bounds[]; };
layout(set = 0, binding = 6, rgba32f) uniform restrict writeonly image2D positions_image;
layout(set = 0, binding = 7, rgba32f) uniform restrict writeonly image2D normals_image;

layout(push_constant, std430) uniform Params {
	uint render_count;
	uint width;
	uint face_slots;
	uint flip;
}
params;

uint order_key(float f) {
	uint bits = floatBitsToUint(f);
	return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

void main() {
	uint r = NEDO_GLOBAL_INDEX;
	if (r >= params.render_count) {
		return;
	}
	uint s = uint(render_to_sim[r]);
	vec3 p = LOAD3(x, s);
	vec3 n = vec3(0.0);
	int end = gather_offsets[s + 1u];
	for (int k = gather_offsets[s]; k < end; ++k) {
		uint slot = uint(gather_slots[k]);
		if (slot >= params.face_slots) {
			break; // slots ascend: hinge slots follow the face slots
		}
		uint f = slot / 3u;
		vec3 a = LOAD3(x, uint(faces[3u * f]));
		vec3 b = LOAD3(x, uint(faces[3u * f + 1u]));
		vec3 c = LOAD3(x, uint(faces[3u * f + 2u]));
		n += cross(a - c, a - b);
	}
	if (params.flip != 0u) {
		n = -n;
	}
	float len = length(n);
	n = len > 0.0 ? n / len : vec3(0.0, 1.0, 0.0);
	ivec2 texel = ivec2(int(r % params.width), int(r / params.width));
	imageStore(positions_image, texel, vec4(p, 1.0));
	imageStore(normals_image, texel, vec4(n, 0.0));
	for (uint axis = 0u; axis < 3u; ++axis) {
		uint key = order_key(p[axis]);
		atomicMin(bounds[axis], key);
		atomicMin(bounds[3u + axis], ~key);
	}
}
