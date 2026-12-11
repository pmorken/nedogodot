#include "nedo_grabber.h"

#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/input_event_mouse_button.hpp>
#include <godot_cpp/classes/input_event_mouse_motion.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include "nedo_deformable_3d.h"

namespace godot {

NedoGrabber::NedoGrabber() {
  set_process_unhandled_input(true);
  set_physics_process(true);
  set_physics_process_priority(-1); // drag before the bodies step
}

void NedoGrabber::set_enabled(bool enabled) {
  enabled_ = enabled;
  if (!enabled_) {
    release();
  }
}

Camera3D *NedoGrabber::camera() const {
  Viewport *viewport = is_inside_tree() ? get_viewport() : nullptr;
  return viewport != nullptr ? viewport->get_camera_3d() : nullptr;
}

NedoDeformable3D *NedoGrabber::body_of(ObjectID id) {
  return Object::cast_to<NedoDeformable3D>(ObjectDB::get_instance(id));
}

NedoDeformable3D *NedoGrabber::get_grabbed_body() const {
  NedoDeformable3D *body = body_of(active_);
  return body != nullptr && body->is_grabbed() ? body : nullptr;
}

void NedoGrabber::_unhandled_input(const Ref<InputEvent> &event) {
  if (!enabled_ || Engine::get_singleton()->is_editor_hint()) {
    return;
  }
  const Ref<InputEventMouseButton> button = event;
  if (button.is_valid() && static_cast<int>(button->get_button_index()) == button_) {
    if (button->is_pressed()) {
      grab_at(button->get_position());
    } else {
      release();
    }
    get_viewport()->set_input_as_handled();
    return;
  }
  const Ref<InputEventMouseMotion> motion = event;
  if (motion.is_valid() && holding_) {
    mouse_ = motion->get_position();
  }
}

void NedoGrabber::grab_at(const Vector2 &screen_point) {
  release();
  Camera3D *cam = camera();
  if (cam == nullptr) {
    return;
  }
  holding_ = true;
  mouse_ = screen_point;
  const Vector3 origin = cam->project_ray_origin(screen_point);
  const Vector3 direction = cam->project_ray_normal(screen_point);
  const TypedArray<Node> bodies = get_tree()->get_root()->find_children("*", "NedoDeformable3D", true, false);
  for (int64_t i = 0; i < bodies.size(); ++i) {
    auto *body = Object::cast_to<NedoDeformable3D>(bodies[i]);
    if (body != nullptr && body->is_simulating() && body->is_visible_in_tree()) {
      body->grab(origin, direction);
      pending_.emplace_back(body->get_instance_id());
    }
  }
}

void NedoGrabber::release() {
  holding_ = false;
  for (const ObjectID id : pending_) {
    if (NedoDeformable3D *body = body_of(id)) {
      body->release();
    }
  }
  pending_.clear();
  if (NedoDeformable3D *body = body_of(active_)) {
    body->release();
  }
  active_ = ObjectID();
}

void NedoGrabber::finish_pending() {
  // Every asked body has answered: keep the nearest hit, release the others.
  NedoDeformable3D *nearest = nullptr;
  for (const ObjectID id : pending_) {
    NedoDeformable3D *body = body_of(id);
    if (body == nullptr) {
      continue;
    }
    if (body->is_grab_pending()) {
      return; // still waiting
    }
  }
  for (const ObjectID id : pending_) {
    NedoDeformable3D *body = body_of(id);
    if (body != nullptr && body->is_grabbed() &&
        (nearest == nullptr || body->get_grab_distance() < nearest->get_grab_distance())) {
      nearest = body;
    }
  }
  for (const ObjectID id : pending_) {
    NedoDeformable3D *body = body_of(id);
    if (body != nullptr && body != nearest) {
      body->release();
    }
  }
  pending_.clear();
  if (nearest != nullptr) {
    active_ = ObjectID(nearest->get_instance_id());
    distance_ = nearest->get_grab_distance();
    emit_signal("body_grabbed", nearest, nearest->get_grab_point());
  }
}

void NedoGrabber::_physics_process(double /*delta*/) {
  if (!Engine::get_singleton()->is_editor_hint()) {
    update_grab();
  }
}

void NedoGrabber::update_grab() {
  if (!holding_) {
    return;
  }
  if (!pending_.empty()) {
    finish_pending();
  }
  NedoDeformable3D *body = get_grabbed_body();
  Camera3D *cam = camera();
  if (body == nullptr || cam == nullptr) {
    return;
  }
  const Vector3 origin = cam->project_ray_origin(mouse_);
  const Vector3 direction = cam->project_ray_normal(mouse_);
  body->drag_to(origin + direction * distance_);
}

void NedoGrabber::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_enabled", "enabled"), &NedoGrabber::set_enabled);
  ClassDB::bind_method(D_METHOD("is_enabled"), &NedoGrabber::is_enabled);
  ClassDB::bind_method(D_METHOD("set_button", "button"), &NedoGrabber::set_button);
  ClassDB::bind_method(D_METHOD("get_button"), &NedoGrabber::get_button);
  ClassDB::bind_method(D_METHOD("get_grabbed_body"), &NedoGrabber::get_grabbed_body);
  ClassDB::bind_method(D_METHOD("grab_at", "screen_point"), &NedoGrabber::grab_at);
  ClassDB::bind_method(D_METHOD("drag_at", "screen_point"), &NedoGrabber::drag_at);
  ClassDB::bind_method(D_METHOD("release"), &NedoGrabber::release);
  ClassDB::bind_method(D_METHOD("update_grab"), &NedoGrabber::update_grab);
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enabled"), "set_enabled", "is_enabled");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "button", PROPERTY_HINT_ENUM, "Left:1,Right:2,Middle:3"), "set_button",
               "get_button");
  ADD_SIGNAL(MethodInfo("body_grabbed",
                        PropertyInfo(Variant::OBJECT, "body", PROPERTY_HINT_NODE_TYPE, "NedoDeformable3D"),
                        PropertyInfo(Variant::VECTOR3, "point")));
}

} // namespace godot
