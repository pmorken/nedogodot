#version 450
// Start-of-step prediction. GPU port of nedo::predict (src/core/predict.cpp):
//   inertial = x + velocity_scale * v
//   target   = inertial with y lowered by the initialisation (gravity / adaptive)
// Pinned vertices (pin_slot >= 0) are placed at pin_targets[pin_slot] in both outputs.
// `target` is always written; with Inertial initialisation it equals `inertial`.

#include "common.glsl"

layout(local_size_x = NEDO_GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Positions { float positions[]; };
layout(set = 0, binding = 1, std430) restrict readonly buffer Velocity { float velocity[]; };
layout(set = 0, binding = 2, std430) restrict readonly buffer PreviousVelocity { float previous_velocity[]; };
layout(set = 0, binding = 3, std430) restrict readonly buffer PinSlot { int pin_slot[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer PinTargets { float pin_targets[]; };
layout(set = 0, binding = 5, std430) restrict writeonly buffer Inertial { float inertial[]; };
layout(set = 0, binding = 6, std430) restrict writeonly buffer Target { float target[]; };

layout(push_constant, std430) uniform Params {
	uint vertex_count;
	float dt;
	float velocity_scale;
	float gravity_step;
	int initialization;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= params.vertex_count) {
		return;
	}
	vec3 v = LOAD3(velocity, i);
	vec3 x_inertial = LOAD3(positions, i) + params.velocity_scale * v;
	vec3 x_target = x_inertial;
	if (params.initialization == NEDO_INIT_GRAVITY) {
		x_target.y -= params.gravity_step;
	} else if (params.initialization == NEDO_INIT_ADAPTIVE) {
		float drop = (LOAD3(previous_velocity, i).y - v.y) * params.dt;
		x_target.y -= clamp(drop, 0.0, params.gravity_step);
	}
	int slot = pin_slot[i];
	if (slot >= 0) {
		x_inertial = LOAD3(pin_targets, uint(slot));
		x_target = x_inertial;
	}
	STORE3(inertial, i, x_inertial);
	STORE3(target, i, x_target);
}
