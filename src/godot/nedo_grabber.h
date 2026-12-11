// NedoGrabber: grab and drag NedoCloth3D / NedoSoftBody3D bodies with the mouse. Add it anywhere
// in the scene: pressing the button (left by default) casts a ray from the viewport's camera
// through the mouse and grabs the nearest body it hits (NedoDeformable3D.grab, so the hit arrives
// a frame or two later on the GPU); moving the mouse drags the grabbed vertices at the same depth
// along the camera ray; releasing the button lets go.
#pragma once

#include <vector>

#include <godot_cpp/classes/input_event.hpp>
#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/core/object_id.hpp>
#include <godot_cpp/variant/vector2.hpp>
#include <godot_cpp/variant/vector3.hpp>

namespace godot {

class Camera3D;
class NedoDeformable3D;

class NedoGrabber : public Node {
  GDCLASS(NedoGrabber, Node)

public:
  NedoGrabber();

  void _unhandled_input(const Ref<InputEvent> &event) override;
  void _physics_process(double delta) override;

  void set_enabled(bool enabled);
  [[nodiscard]] bool is_enabled() const { return enabled_; }
  // The mouse button that grabs (MouseButton; 1 = left).
  void set_button(int button) { button_ = button; }
  [[nodiscard]] int get_button() const { return button_; }

  // The body held now, or null (also while the hit is on its way).
  [[nodiscard]] NedoDeformable3D *get_grabbed_body() const;
  // Grabs along the ray through `screen_point` (viewport coordinates), as a button press does.
  void grab_at(const Vector2 &screen_point);
  void drag_at(const Vector2 &screen_point) { mouse_ = screen_point; }
  void release();
  // Called every physics frame: once the asked bodies have their hits, keeps the nearest; then
  // drags the held body to the mouse at the grab's depth.
  void update_grab();

protected:
  static void _bind_methods();

private:
  [[nodiscard]] Camera3D *camera() const;
  [[nodiscard]] static NedoDeformable3D *body_of(ObjectID id);
  void finish_pending();

  bool enabled_ = true;
  int button_ = 1;
  bool holding_ = false; // between press and release
  Vector2 mouse_;
  std::vector<ObjectID> pending_; // bodies asked to grab, waiting for their hits
  ObjectID active_;
  float distance_ = 0.0F;
};

} // namespace godot
