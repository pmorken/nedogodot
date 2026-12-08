// GPU backend of NedoCloth3D: the GpuClothSolver on the main RenderingDevice (shared by every cloth),
// the textures and material that draw it without reading it back, and asynchronous readback of
// the step statistics and world bounds (which arrive a frame or two late).
//
// Needs a RenderingDevice-based renderer (Forward+ / Mobile) rendering on the main thread (the
// default thread model); create() fails with an explanation otherwise.
#pragma once

#include <memory>
#include <vector>

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/texture2drd.hpp>
#include <godot_cpp/variant/aabb.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/string.hpp>

#include "cloth_render.h"
#include "gpu_solver.h"

namespace godot {

class GpuClothBackend {
public:
  struct Mailbox; // receives one asynchronous buffer readback

  static std::unique_ptr<GpuClothBackend> create(const nedo::ClothModel &model, const nedo::NetworkWeights &weights,
                                                 const nedo::PhysicsParams &physics, const nedo::SolverConfig &config,
                                                 const std::vector<int32_t> &render_to_sim, String &error);
  GpuClothBackend(const GpuClothBackend &) = delete;
  GpuClothBackend &operator=(const GpuClothBackend &) = delete;
  ~GpuClothBackend();

  nedo::gpu::GpuClothSolver &solver() { return *solver_; }

  // Records one substep (see GpuClothSolver::step).
  bool step(const nedo::StepControl &control, String &error);
  // After the tick's substeps: records render_output and requests the statistics and bounds.
  bool finish_tick(String &error);

  // Merges the newest statistics into `stats` (vt_pairs, ee_pairs, detections, truncated_vertices,
  // contact_overflow, contact_capacity_mb, gpu_ms when the driver reports timestamps). Enlarges the
  // contact capacity when the last readback reported overflow; returns false with `warning` set if
  // the capacity limit is reached.
  bool poll(Dictionary &stats, String &warning);
  // World bounds of the last rendered positions, if any have been read back yet.
  bool world_bounds(AABB &out) const;

  // The material that draws the cloth: `source` itself if it is a ShaderMaterial that declares the
  // nedo_positions / nedo_normals uniforms (see nedo_cloth.gdshaderinc), else a copy of the main
  // BaseMaterial3D settings in the built-in GPU cloth shader. Cached per source.
  Ref<Material> material_for(const Ref<Material> &source);
  [[nodiscard]] bool is_gpu_material(const Ref<Material> &material) const;

private:
  GpuClothBackend() = default;
  void request_readbacks();
  void read_timestamps();

  std::shared_ptr<nedo::gpu::Device> device_;
  std::unique_ptr<nedo::gpu::GpuClothSolver> solver_;
  std::unique_ptr<nedo::gpu::RenderTarget> target_;
  std::shared_ptr<Mailbox> stats_box_;
  std::shared_ptr<Mailbox> bounds_box_;
  Ref<Texture2DRD> positions_texture_;
  Ref<Texture2DRD> normals_texture_;
  Ref<Material> material_source_;
  Ref<Material> material_;
  String timestamp_begin_;
  String timestamp_end_;
  double gpu_ms_ = -1.0;
  bool timestamps_open_ = false;
};

} // namespace godot
