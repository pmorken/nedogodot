// GPU backend of NedoDeformable3D (cloth and soft bodies): GpuSimulation runs a body group's
// GpuClothSolver on the main RenderingDevice (shared by every group), and GpuBodyRender draws one
// body of it without reading it back.
//
// Needs a RenderingDevice-based renderer (Forward+ / Mobile) rendering on the main thread (the
// default thread model); create() fails with an explanation otherwise.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/shader_material.hpp>
#include <godot_cpp/classes/texture2drd.hpp>
#include <godot_cpp/variant/aabb.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/string.hpp>

#include "cloth_render.h"
#include "gpu_solver.h"
#include "ray_pick.h"

namespace godot {

struct GpuReadbackMailbox; // receives one asynchronous buffer readback

// The GPU solver of a body group (one or several bodies merged into one model), on the main
// RenderingDevice, with the asynchronous readback of its step statistics and its GPU time per tick.
class GpuSimulation {
public:
  static std::unique_ptr<GpuSimulation> create(const nedo::ClothModel &model, const nedo::NetworkWeights &weights,
                                               const nedo::PhysicsParams &physics, const nedo::SolverConfig &config,
                                               String &error);
  GpuSimulation(const GpuSimulation &) = delete;
  GpuSimulation &operator=(const GpuSimulation &) = delete;
  ~GpuSimulation();

  nedo::gpu::GpuClothSolver &solver() { return *solver_; }
  [[nodiscard]] const nedo::gpu::GpuClothSolver &solver() const { return *solver_; }
  [[nodiscard]] nedo::gpu::Device &device() const { return *device_; }
  [[nodiscard]] const std::shared_ptr<nedo::gpu::Device> &shared_device() const { return device_; }

  // Records one substep (see GpuClothSolver::step); the first one of a tick opens its timestamp
  // (and, with stage profiling on, is the one profiled), within the timestamps a frame allows
  // (ticks past them in one frame go untimed: gpu_ms keeps the last tick timed).
  bool step(const nedo::StepControl &control, String &error);
  // Stage profiling (every simulation, for measures): the first substep of a tick records a
  // timestamp after each solver stage (GpuClothSolver::set_profiling), and poll() adds gpu_stages:
  // {stage: GPU ms of one substep, the newest profiled}. One substep a frame across all
  // simulations (about 80 timestamps at 8 iterations, within Godot's 256 a frame): with several
  // simulations, or several ticks a frame, the first to step in a frame is the one profiled.
  static void set_stage_profiling(bool enabled);
  [[nodiscard]] static bool stage_profiling();
  // Dispatch profiling (with stage profiling on): the profiled substep times a window of up to 200
  // dispatches one by one instead of its stages, the next window each frame, round the whole
  // substep; once every window has been timed, poll() adds gpu_dispatches {kernel: GPU ms of one
  // substep} and gpu_dispatch_calls {kernel: dispatches a substep}, each window's mean summed.
  // Turning it on starts the averages afresh. Ending each dispatch's compute list serialises
  // kernels that would overlap, so the sum exceeds the substep's unprofiled time.
  static void set_dispatch_profiling(bool enabled);
  [[nodiscard]] static bool dispatch_profiling();
  // After the tick's substeps and the bodies' render_output: closes the timestamp and requests the
  // statistics.
  void finish_tick();
  // Merges the newest statistics into `stats` (vt_pairs, ee_pairs, detections, truncated_vertices,
  // contact_overflow, contact_capacity_mb, gpu_ms when the driver reports timestamps). Enlarges the
  // contact capacity when the last readback reported overflow; returns false with `warning` set if
  // the capacity limit is reached.
  bool poll(Dictionary &stats, String &warning);

  // Contact signals: after the tick's last substep, counts the vertices of each member touching
  // each collider (GpuClothSolver::record_collider_contacts) and requests the counts' readback,
  // tagged with `sequence` (skipped while an earlier readback is in flight).
  void request_contacts(const std::vector<int32_t> &member_of_vertex, uint32_t members, float distance,
                        uint32_t sequence);
  // The newest counts read back: [sequence, member x collider counts]; false if none arrived since
  // the last call.
  bool poll_contacts(std::vector<uint32_t> &words);

  // Per-member sleep: after the tick, records each member's largest vertex speed
  // (GpuClothSolver::record_member_speeds) and requests its readback, tagged with `sequence`
  // (skipped while an earlier readback is in flight).
  void request_member_speeds(const std::vector<int32_t> &member_of_vertex, uint32_t members, uint32_t sequence);
  // The newest speeds read back: [sequence, float bits per member]; false if none arrived since the
  // last call.
  bool poll_member_speeds(std::vector<uint32_t> &words);

private:
  GpuSimulation() = default;
  // Uploads `member_of_vertex` into member_buffer_ if it changed.
  void ensure_member_buffer(const std::vector<int32_t> &member_of_vertex);

  // The GPU time of the newest tick among the frame's captured timestamps (those of the frame the
  // RenderingDevice just finished). Every live simulation reads after each drawn frame
  // (RenderingServer.frame_post_draw): when frames outnumber physics ticks, most frames hold no
  // tick, and reading only when stepping would miss the ones that do.
  void read_timestamps();
  static void read_all_timestamps();

  std::shared_ptr<nedo::gpu::Device> device_;
  std::unique_ptr<nedo::gpu::GpuClothSolver> solver_;
  std::shared_ptr<GpuReadbackMailbox> stats_box_;
  std::vector<int32_t> contact_members_; // what member_buffer_ holds
  nedo::gpu::Buffer member_buffer_;
  nedo::gpu::Buffer contact_counts_;
  std::shared_ptr<GpuReadbackMailbox> contacts_box_;
  nedo::gpu::Buffer member_speeds_;
  std::shared_ptr<GpuReadbackMailbox> speeds_box_;
  String timestamp_begin_;
  String timestamp_end_;
  double gpu_ms_ = -1.0;
  bool timestamps_open_ = false;
  bool tick_open_ = false;                               // a substep stepped since the last finish_tick
  std::vector<std::pair<std::string, double>> stage_ms_; // per profiled substep, newest frame
  // Dispatch profiling: the next window's first dispatch, and per window (by its first dispatch)
  // the summed kernel times and marks over `profiled` substeps.
  struct DispatchWindow {
    int profiled = 0;
    std::vector<std::pair<std::string, double>> ms;
    std::vector<int> calls;
  };
  uint32_t window_next_ = 0;
  uint32_t window_dispatches_ = 0; // the substep's dispatches when the windows were laid out
  int dispatch_generation_ = -1;
  std::map<uint32_t, DispatchWindow> windows_;
};

// Frees the shared render shaders and the main device's kernels (at module unload: they must not
// outlive the engine).
void release_shared_gpu_resources();

// Draws one body of a GpuSimulation without reading it back: the textures render_output writes,
// the materials that read them, and the asynchronous readback of the body's world bounds (which
// arrive a frame or two late).
class GpuBodyRender {
public:
  // What the render textures show: render vertices welded to simulated vertices (render_to_sim,
  // with the winding of the model's faces), or, when `embedding` is set, a mesh embedded in the
  // model's tets (rest normals in the world rest frame). Indices are the body's own; the body's
  // vertices start at `vertex_offset` in the simulation's model.
  struct RenderSource {
    const std::vector<int32_t> *render_to_sim = nullptr;
    bool faces_clockwise = true;
    const nedo::TetEmbedding *embedding = nullptr;
    const std::vector<nedo::Vec3> *rest_normals = nullptr;
    size_t vertex_offset = 0;
  };

  static std::unique_ptr<GpuBodyRender> create(GpuSimulation &simulation, const RenderSource &render);
  GpuBodyRender(const GpuBodyRender &) = delete;
  GpuBodyRender &operator=(const GpuBodyRender &) = delete;
  ~GpuBodyRender();

  // Records render_output for the simulation's current positions and requests the bounds.
  bool record(GpuSimulation &simulation, String &error);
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
  GpuBodyRender() = default;

  std::shared_ptr<nedo::gpu::Device> device_; // declared first: outlives the target's images
  std::unique_ptr<nedo::gpu::RenderTarget> target_;
  std::shared_ptr<GpuReadbackMailbox> bounds_box_;
  Ref<Texture2DRD> positions_texture_;
  Ref<Texture2DRD> normals_texture_;
  struct CachedMaterial {
    Ref<Material> source;
    int64_t offset = 0;
    Ref<Material> material;
  };
  void bind_textures(ShaderMaterial &material, int64_t vertex_offset) const;

  std::vector<CachedMaterial> materials_;
};

// The ray pick of one body of a GpuSimulation (grabbing): recorded on the GPU and read back
// asynchronously, so the result arrives a frame or two later.
class GpuPick {
public:
  // `faces` are the body's own (indices into its vertices, which start at `vertex_offset`).
  static std::unique_ptr<GpuPick> create(GpuSimulation &simulation, const std::vector<std::array<int32_t, 3>> &faces,
                                         size_t vertex_offset, size_t vertex_count);
  GpuPick(const GpuPick &) = delete;
  GpuPick &operator=(const GpuPick &) = delete;
  ~GpuPick();

  // Records the pick at the simulation's current positions and requests its readback.
  bool request(GpuSimulation &simulation, const nedo::Vec3 &origin, const nedo::Vec3 &direction, float radius,
               String &error);
  // True once the requested pick has arrived; `out` then holds it (vertices relative to the body).
  bool poll(nedo::PickResult &out);
  [[nodiscard]] bool waiting() const;

  static constexpr uint32_t kCapacity = 128; // vertices held by one grab at most

private:
  GpuPick() = default;

  std::shared_ptr<nedo::gpu::Device> device_; // declared first: outlives the buffers
  nedo::gpu::Buffer faces_;
  nedo::gpu::Buffer result_;
  std::shared_ptr<GpuReadbackMailbox> box_;
  uint32_t face_count_ = 0;
  uint32_t vertex_offset_ = 0;
  uint32_t vertex_count_ = 0;
  nedo::Vec3 origin_;
  nedo::Vec3 direction_;
  bool requested_ = false;
};

} // namespace godot
