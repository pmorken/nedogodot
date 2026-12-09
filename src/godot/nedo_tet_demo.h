// NedoTetDemo: runs the CPU solver on preset volumetric scenes, for the Phase 3 chunk 2 manual rig
// (rigs/soft_lab.tscn) and tests, before NedoSoftBody3D exists (chunk 3). Not part of the API.
//
// Scenes (upstream configurations where they exist):
//   "beam_stiffness"  upstream beam-stiffness-ratio: 40 cm cantilever, bands of 10 kPa / 1 MPa
//   "beam_mass"       upstream beam-mass-ratio: hanging beam, bands of 10 / 1000 kg/m^3
//   "ball_drop"       upstream squishy-ball: 30 cm ball dropped from 50 cm onto the ground (DAT on)
//   "flat_recover"    upstream teapot-flat: a ball flattened to zero volume, no gravity
//   "jitter_recover"  a ball with every vertex jittered by up to 40% of its radius (upstream
//                     teapot-random scatters vertices over the whole bounds; from such a start the
//                     ball, upstream's step included, collapses into Stable Neo-Hookean's F = 0 minimum)
//   "hanging"         a 20 cm column pinned at the top; reports its stretch against theory
#pragma once

#include <memory>

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/string.hpp>

namespace godot {

class NedoTetDemo : public RefCounted {
  GDCLASS(NedoTetDemo, RefCounted)

protected:
  static void _bind_methods();

public:
  NedoTetDemo();
  ~NedoTetDemo() override;

  // `resolution`: cells across the ball (rounded up to even; ignored by the beams and the column).
  // `young_modulus` <= 0 keeps the scene's own. Returns false (see get_last_error) on bad input.
  bool setup(const String &scene, int resolution, double young_modulus);
  // Advances `steps` solver steps. Returns {positions, normals: PackedVector3Array, time: float
  // (simulated seconds), step_ms, detections, vt_pairs, ee_pairs, truncated, intersections,
  // inverted (tets with negative volume), min_volume_ratio, max_speed, stretch_mm / analytic_mm
  // (hanging only)}.
  Dictionary step(int steps);
  // Boundary triangles (3 indices each, wound for Godot's clockwise front faces).
  [[nodiscard]] PackedInt32Array get_faces() const;
  // Per-vertex colour: the bands of the beams, one colour otherwise.
  [[nodiscard]] PackedColorArray get_colors() const;
  // {scene, description, vertices, surface_vertices, tets, dt, iterations, steps_per_frame, dat,
  //  young_modulus, poisson_ratio, lame_shift}
  [[nodiscard]] Dictionary get_info() const;
  [[nodiscard]] String get_last_error() const { return last_error_; }

private:
  struct State;
  std::unique_ptr<State> state_;
  String last_error_;
};

} // namespace godot
