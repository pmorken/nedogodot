// NedoGpuDatDemo: drives GPU contact detection and DAT directly on stacked cloth layers, for the
// Phase 2 chunk 4 manual rig and GPU tests. Each step proposes a random jolt per vertex (plus a pull
// back towards the rest shape), projects it with GPU DAT (re-detecting on the GPU when DAT asks),
// and reports the new positions and the self-intersection count. Not part of the solver.
#pragma once

#include <memory>

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/string.hpp>

namespace godot {

class NedoGpuDatDemo : public RefCounted {
  GDCLASS(NedoGpuDatDemo, RefCounted)

protected:
  static void _bind_methods();

public:
  NedoGpuDatDemo();
  ~NedoGpuDatDemo() override;

  // `layers` n x n sheets (1.6 cm spacing) stacked `spacing` metres apart. Returns false (see
  // get_last_error) without a RenderingDevice.
  bool setup(int grid_size, int layers, float spacing);
  // Back to the rest shape.
  void reset();
  // One jolt of up to `amplitude` metres per vertex. With use_dat = false the proposal is applied
  // as is (to show what DAT prevents). Returns {positions, normals: PackedVector3Array, pairs: int,
  // truncated: int, refreshed: bool, intersections: int, step_ms: float}.
  Dictionary step(float amplitude, bool use_dat);
  [[nodiscard]] PackedInt32Array get_faces() const;
  [[nodiscard]] int get_vertex_count() const;
  [[nodiscard]] String get_last_error() const { return last_error_; }

private:
  struct State;
  std::unique_ptr<State> state_;
  String last_error_;
};

} // namespace godot
