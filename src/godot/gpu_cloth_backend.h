// GPU backend of NedoDeformable3D (cloth and soft bodies): the GpuClothSolver on the main
// RenderingDevice (shared by every body), the textures and materials that draw it without reading
// it back, and asynchronous readback of the step statistics and world bounds (which arrive a frame
// or two late).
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

  // What the render textures show: render vertices welded to simulated vertices (render_to_sim,
  // with the winding of the model's faces), or, when `embedding` is set, a mesh embedded in the
  // model's tets (rest normals in the world rest frame).
  struct RenderSource {
    const std::vector<int32_t> *render_to_sim = nullptr;
    bool faces_clockwise = true;
    const nedo::TetEmbedding *embedding = nullptr;
    const std::vector<nedo::Vec3> *rest_normals = nullptr;
  };

  static std::unique_ptr<GpuClothBackend> create(const nedo::ClothModel &model, const nedo::NetworkWeights &weights,
                                                 const nedo::PhysicsParams &physics, const nedo::SolverConfig &config,
                                                 const RenderSource &render, String &error);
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
  // The render textures' contents: world position and normal of every render vertex (stalls).
  [[nodiscard]] std::vector<nedo::Vec3> rendered_positions() const;
  [[nodiscard]] std::vector<nedo::Vec3> rendered_normals() const;

  // The material that draws a surface whose first vertex is render vertex `vertex_offset` (each
  // surface's VERTEX_ID starts at 0): `source` itself if it is a ShaderMaterial that declares the
  // nedo_positions / nedo_normals uniforms (see nedo_cloth.gdshaderinc; a copy of it for a non-zero
  // offset), else a copy of the main BaseMaterial3D settings in the built-in GPU shader. Cached per
  // source and offset.
  Ref<Material> material_for(const Ref<Material> &source, int64_t vertex_offset = 0);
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
  struct CachedMaterial {
    Ref<Material> source;
    int64_t offset = 0;
    Ref<Material> material;
  };
  void bind_textures(ShaderMaterial &material, int64_t vertex_offset) const;

  std::vector<CachedMaterial> materials_;
  String timestamp_begin_;
  String timestamp_end_;
  double gpu_ms_ = -1.0;
  bool timestamps_open_ = false;
};

} // namespace godot
