#include "gpu_cloth_backend.h"

#include <algorithm>
#include <array>
#include <cstring>

#include <godot_cpp/classes/base_material3d.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/shader.hpp>
#include <godot_cpp/classes/texture2d.hpp>
#include <godot_cpp/core/memory.hpp>
#include <godot_cpp/variant/callable.hpp>
#include <godot_cpp/variant/callable_custom.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>

namespace godot {

struct GpuReadbackMailbox {
  std::vector<uint32_t> words;
  bool pending = false; // a readback is in flight
  bool fresh = false;   // words arrived since the last poll
};

namespace {

// The live simulations whose timestamps are read after each drawn frame.
std::vector<GpuSimulation *> &timed_simulations() {
  static std::vector<GpuSimulation *> list;
  return list;
}

// The body's vertex shader: positions and normals come from the textures written by
// render_output (world space, hence world_vertex_coords); a surface's vertices start at render
// vertex nedo_vertex_offset. The fragment part mirrors the common BaseMaterial3D settings. %CULL%
// is replaced by the cull mode.
constexpr const char *kShaderCode = R"(shader_type spatial;
render_mode world_vertex_coords, %CULL%;

uniform sampler2D nedo_positions : filter_nearest, repeat_disable;
uniform sampler2D nedo_normals : filter_nearest, repeat_disable;
uniform int nedo_texture_width = 1024;
uniform int nedo_vertex_offset = 0;

uniform vec4 albedo : source_color = vec4(1.0);
uniform sampler2D albedo_texture : source_color, filter_linear_mipmap, repeat_enable, hint_default_white;
uniform bool albedo_from_vertex_color = false;
uniform float roughness : hint_range(0.0, 1.0) = 1.0;
uniform float metallic : hint_range(0.0, 1.0) = 0.0;
uniform vec3 uv1_scale = vec3(1.0);
uniform vec3 uv1_offset = vec3(0.0);

void vertex() {
	int index = VERTEX_ID + nedo_vertex_offset;
	ivec2 texel = ivec2(index % nedo_texture_width, index / nedo_texture_width);
	VERTEX = texelFetch(nedo_positions, texel, 0).xyz;
	NORMAL = texelFetch(nedo_normals, texel, 0).xyz;
	UV = UV * uv1_scale.xy + uv1_offset.xy;
}

void fragment() {
	vec4 color = albedo * texture(albedo_texture, UV);
	if (albedo_from_vertex_color) {
		color *= COLOR;
	}
	ALBEDO = color.rgb;
	ROUGHNESS = roughness;
	METALLIC = metallic;
}
)";

// Copies one asynchronous readback into a mailbox. Holds the mailbox, not the backend, so a
// readback that completes after the cloth is gone writes into a mailbox nobody reads.
class ReadbackCallable : public CallableCustom {
public:
  explicit ReadbackCallable(std::shared_ptr<GpuReadbackMailbox> box) : box_(std::move(box)) {}

  uint32_t hash() const override { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(box_.get())); }
  String get_as_text() const override { return "NedoGpuReadback"; }
  CompareEqualFunc get_compare_equal_func() const override {
    return [](const CallableCustom *a, const CallableCustom *b) { return a == b; };
  }
  CompareLessFunc get_compare_less_func() const override {
    return [](const CallableCustom *a, const CallableCustom *b) { return a < b; };
  }
  bool is_valid() const override { return true; }
  ObjectID get_object() const override { return {}; }
  void call(const Variant **arguments, int argument_count, Variant & /*result*/,
            GDExtensionCallError &call_error) const override {
    call_error.error = GDEXTENSION_CALL_OK;
    if (argument_count < 1) {
      return;
    }
    const PackedByteArray data = *arguments[0];
    const size_t bytes = std::min(box_->words.size() * sizeof(uint32_t), static_cast<size_t>(data.size()));
    std::memcpy(box_->words.data(), data.ptr(), bytes);
    box_->pending = false;
    box_->fresh = true;
  }

private:
  std::shared_ptr<GpuReadbackMailbox> box_;
};

// The main device and its compiled kernels, kept until module unload: freed with the last solver,
// a group rebuilding alone compiled its kernels again each time (about 18 ms).
std::shared_ptr<nedo::gpu::Device> &main_device_cache() {
  static std::shared_ptr<nedo::gpu::Device> cache;
  return cache;
}

std::shared_ptr<nedo::gpu::Device> shared_main_device(String &error) {
  std::shared_ptr<nedo::gpu::Device> &cache = main_device_cache();
  if (!cache) {
    cache = nedo::gpu::Device::main_device(error);
  }
  return cache;
}

// One compiled shader per cull mode, shared by every body's materials: a new Shader per material
// is parsed and compiled again (about 12 ms each), which every rebuild of a shared group paid once
// per member.
std::array<Ref<Shader>, 3> &render_shaders() {
  static std::array<Ref<Shader>, 3> shaders;
  return shaders;
}

Ref<Shader> render_shader(const char *cull) {
  const size_t index = std::strcmp(cull, "cull_disabled") == 0 ? 1 : std::strcmp(cull, "cull_front") == 0 ? 2 : 0;
  Ref<Shader> &shader = render_shaders()[index];
  if (shader.is_null()) {
    shader.instantiate();
    shader->set_code(String(kShaderCode).replace("%CULL%", cull));
  }
  return shader;
}

void request(nedo::gpu::Device &device, const nedo::gpu::Buffer &buffer,
             const std::shared_ptr<GpuReadbackMailbox> &box) {
  if (box->pending) {
    return; // one readback in flight at a time
  }
  box->pending = true;
  const Error result = device.rd()->buffer_get_data_async(buffer.rid(), Callable(memnew(ReadbackCallable(box))), 0,
                                                          static_cast<uint32_t>(box->words.size() * sizeof(uint32_t)));
  if (result != OK) {
    box->pending = false;
  }
}

} // namespace

void release_shared_gpu_resources() {
  for (Ref<Shader> &shader : render_shaders()) {
    shader.unref();
  }
  main_device_cache().reset();
}

static bool check_renderer(String &error) {
  RenderingServer *rs = RenderingServer::get_singleton();
  if (rs == nullptr || rs->get_rendering_device() == nullptr) {
    error = "no RenderingDevice (the GPU backend needs the Forward+ or Mobile renderer, and a window)";
    return false;
  }
  if (!rs->is_on_render_thread()) {
    error = "rendering runs on a separate thread (rendering/driver/threads/thread_model); the GPU backend "
            "needs the default thread model";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------
// GpuSimulation
// ------------------------------------------------------------------------------------------------

std::unique_ptr<GpuSimulation> GpuSimulation::create(const nedo::ClothModel &model, const nedo::NetworkWeights &weights,
                                                     const nedo::PhysicsParams &physics,
                                                     const nedo::SolverConfig &config, String &error) {
  if (!check_renderer(error)) {
    return nullptr;
  }
  std::unique_ptr<GpuSimulation> s(new GpuSimulation());
  s->device_ = shared_main_device(error);
  if (!s->device_) {
    return nullptr;
  }
  s->solver_ = nedo::gpu::GpuClothSolver::create(s->device_, model, weights, physics, config, error);
  if (!s->solver_) {
    return nullptr;
  }
  s->stats_box_ = std::make_shared<GpuReadbackMailbox>();
  s->contacts_box_ = std::make_shared<GpuReadbackMailbox>();
  s->speeds_box_ = std::make_shared<GpuReadbackMailbox>();
  s->stats_box_->words.assign(nedo::gpu::GpuClothSolver::kStatsWords, 0);
  const String id = String::num_uint64(reinterpret_cast<uintptr_t>(s.get()), 16);
  s->timestamp_begin_ = "nedo_cloth_" + id + "_begin";
  s->timestamp_end_ = "nedo_cloth_" + id + "_end";
  if (timed_simulations().empty()) {
    RenderingServer::get_singleton()->connect("frame_post_draw",
                                              callable_mp_static(&GpuSimulation::read_all_timestamps));
  }
  timed_simulations().push_back(s.get());
  return s;
}

GpuSimulation::~GpuSimulation() {
  std::vector<GpuSimulation *> &list = timed_simulations();
  const auto it = std::find(list.begin(), list.end(), this);
  if (it == list.end()) {
    return; // create() failed before registering
  }
  list.erase(it);
  RenderingServer *server = RenderingServer::get_singleton();
  const Callable reader = callable_mp_static(&GpuSimulation::read_all_timestamps);
  if (list.empty() && server != nullptr && server->is_connected("frame_post_draw", reader)) {
    server->disconnect("frame_post_draw", reader);
  }
}

namespace {
bool &stage_profiling_flag() {
  static bool enabled = false;
  return enabled;
}

// Godot records at most 256 timestamps a frame (debug/settings/profiler/max_timestamp_query_elements,
// by default) and reports an error for each past that. Ticks stepped without drawing a frame (tests,
// measures, bakes) all fall in one; the simulations share this budget, so the timestamps stop
// rather than overflow.
constexpr int kTimestampBudget = 240;
int &timestamps_this_frame() {
  static int count = 0;
  return count;
}

bool &dispatch_profiling_flag() {
  static bool enabled = false;
  return enabled;
}

// Bumped when dispatch profiling is turned on: simulations drop their windows' averages.
int &dispatch_generation() {
  static int generation = 0;
  return generation;
}

constexpr uint32_t kDispatchWindow = 200;

// A substep has been profiled since the last drawn frame (one a frame at most).
bool &profiled_this_frame() {
  static bool profiled = false;
  return profiled;
}

// The timestamps a profiled substep of `iterations` iterations records (GpuClothSolver::mark and
// the detections' marks), generously.
int profile_timestamps(int iterations) { return 16 + 12 * iterations; }
} // namespace

void GpuSimulation::read_all_timestamps() {
  for (GpuSimulation *simulation : timed_simulations()) {
    simulation->read_timestamps();
  }
  profiled_this_frame() = false;
  timestamps_this_frame() = 0;
}

void GpuSimulation::set_stage_profiling(bool enabled) { stage_profiling_flag() = enabled; }

bool GpuSimulation::stage_profiling() { return stage_profiling_flag(); }

void GpuSimulation::set_dispatch_profiling(bool enabled) {
  dispatch_generation() += enabled && !dispatch_profiling_flag() ? 1 : 0;
  dispatch_profiling_flag() = enabled;
}

bool GpuSimulation::dispatch_profiling() { return dispatch_profiling_flag(); }

bool GpuSimulation::step(const nedo::StepControl &control, String &error) {
  const bool first = !tick_open_;
  tick_open_ = true;
  if (first && timestamps_this_frame() + 2 <= kTimestampBudget) {
    device_->rd()->capture_timestamp(timestamp_begin_);
    timestamps_open_ = true;
    timestamps_this_frame() += 2; // and the end's, at finish_tick
  }
  const bool by_dispatch = dispatch_profiling();
  if (by_dispatch && dispatch_generation_ != dispatch_generation()) {
    dispatch_generation_ = dispatch_generation();
    windows_.clear();
    window_next_ = 0;
    window_dispatches_ = 0;
  }
  // Until a profiled substep has counted its dispatches, the first window is timed.
  const uint32_t window = !by_dispatch              ? 0
                          : window_dispatches_ == 0 ? kDispatchWindow
                                                    : std::min(kDispatchWindow, window_dispatches_ - window_next_);
  const int marks = by_dispatch ? static_cast<int>(window) + 1 : profile_timestamps(solver_->config().iterations);
  const bool profile =
      first && stage_profiling() && !profiled_this_frame() && timestamps_this_frame() + marks <= kTimestampBudget;
  if (profile) {
    profiled_this_frame() = true;
    timestamps_this_frame() += marks;
  }
  solver_->set_profiling(profile, window_next_, window);
  const bool ok = solver_->step(control, error);
  solver_->set_profiling(false);
  if (profile && by_dispatch) {
    const uint32_t dispatches = solver_->last_step_dispatches();
    if (dispatches != window_dispatches_) {
      if (window_dispatches_ != 0) {
        windows_.clear(); // the profiled substep's sequence changed (a rebuild): lay the windows out again
      }
      window_dispatches_ = dispatches;
      window_next_ = 0;
    }
    window_next_ = window_next_ + window >= window_dispatches_ ? 0 : window_next_ + window;
  }
  return ok;
}

void GpuSimulation::finish_tick() {
  tick_open_ = false;
  if (timestamps_open_) {
    device_->rd()->capture_timestamp(timestamp_end_);
    timestamps_open_ = false;
  }
  request(*device_, solver_->stats_buffer(), stats_box_);
}

void GpuSimulation::read_timestamps() {
  RenderingDevice *rd = device_->rd();
  const uint32_t count = rd->get_captured_timestamps_count();
  int64_t begin = -1;
  int64_t end = -1;
  for (uint32_t i = 0; i < count; ++i) {
    const String name = rd->get_captured_timestamp_name(i);
    if (name == timestamp_begin_) {
      begin = static_cast<int64_t>(rd->get_captured_timestamp_gpu_time(i));
    } else if (name == timestamp_end_) {
      end = static_cast<int64_t>(rd->get_captured_timestamp_gpu_time(i));
    }
  }
  if (begin >= 0 && end >= begin) {
    gpu_ms_ = static_cast<double>(end - begin) / 1.0e6; // nanoseconds
  }
  if (stage_profiling() && dispatch_profiling()) {
    int profiled = 0;
    int window = -1;
    std::vector<int> calls;
    std::vector<std::pair<std::string, double>> kernels = solver_->read_stage_times(&profiled, &window, &calls);
    if (profiled == 1 && window >= 0) {
      DispatchWindow &w = windows_[static_cast<uint32_t>(window)];
      ++w.profiled;
      for (size_t i = 0; i < kernels.size(); ++i) {
        auto found = std::find_if(w.ms.begin(), w.ms.end(), [&](const auto &k) { return k.first == kernels[i].first; });
        if (found == w.ms.end()) {
          w.ms.push_back(kernels[i]);
          w.calls.push_back(calls[i]);
        } else {
          found->second += kernels[i].second;
          w.calls[found - w.ms.begin()] += calls[i];
        }
      }
    }
  } else if (stage_profiling()) {
    int profiled = 0;
    std::vector<std::pair<std::string, double>> stages = solver_->read_stage_times(&profiled);
    if (profiled > 0) {
      for (auto &stage : stages) {
        stage.second /= profiled;
      }
      stage_ms_ = std::move(stages);
    }
  }
}

void GpuSimulation::request_contacts(const std::vector<int32_t> &member_of_vertex, uint32_t members, float distance,
                                     uint32_t sequence) {
  if (contacts_box_->pending || contacts_box_->fresh) {
    return; // one in flight, or one arrived and not read yet (the words would be overwritten)
  }
  ensure_member_buffer(member_of_vertex);
  String error;
  const uint32_t colliders =
      solver_->record_collider_contacts(member_buffer_, members, distance, sequence, contact_counts_, error);
  if (colliders == 0) {
    // No colliders: report empty counts for this sequence at once.
    contacts_box_->words.assign(1, sequence);
    contacts_box_->fresh = true;
    return;
  }
  contacts_box_->words.assign((1 + static_cast<size_t>(members) * colliders + 3) / 4 * 4, 0);
  request(*device_, contact_counts_, contacts_box_);
}

void GpuSimulation::ensure_member_buffer(const std::vector<int32_t> &member_of_vertex) {
  if (member_of_vertex != contact_members_ || !member_buffer_.valid()) {
    contact_members_ = member_of_vertex;
    device_->retire(std::move(member_buffer_));
    member_buffer_ = nedo::gpu::Buffer::from_ints(*device_, member_of_vertex);
  }
}

void GpuSimulation::request_member_speeds(const std::vector<int32_t> &member_of_vertex, uint32_t members,
                                          uint32_t sequence) {
  if (speeds_box_->pending || speeds_box_->fresh) {
    return; // one in flight, or one arrived and not read yet
  }
  ensure_member_buffer(member_of_vertex);
  String error;
  if (!solver_->record_member_speeds(member_buffer_, members, sequence, member_speeds_, error)) {
    return;
  }
  speeds_box_->words.assign((1 + static_cast<size_t>(members) + 3) / 4 * 4, 0);
  request(*device_, member_speeds_, speeds_box_);
}

bool GpuSimulation::poll_member_speeds(std::vector<uint32_t> &words) {
  if (!speeds_box_->fresh) {
    return false;
  }
  speeds_box_->fresh = false;
  words = speeds_box_->words;
  return true;
}

bool GpuSimulation::poll_contacts(std::vector<uint32_t> &words) {
  if (!contacts_box_->fresh) {
    return false;
  }
  contacts_box_->fresh = false;
  words = contacts_box_->words;
  return true;
}

bool GpuSimulation::poll(Dictionary &stats, String &warning) {
  if (gpu_ms_ >= 0.0) {
    stats["gpu_ms"] = gpu_ms_;
  }
  if (!stage_ms_.empty()) {
    Dictionary stages;
    for (const auto &[name, ms] : stage_ms_) {
      stages[String(name.c_str())] = ms;
    }
    stats["gpu_stages"] = stages;
  }
  // Every window timed: each kernel's mean per substep, summed over the windows.
  uint32_t covered = 0;
  for (const auto &[first, w] : windows_) {
    covered = first == covered ? std::min(first + kDispatchWindow, window_dispatches_) : covered;
  }
  if (dispatch_profiling() && window_dispatches_ > 0 && covered >= window_dispatches_) {
    Dictionary kernels;
    Dictionary calls;
    for (const auto &[first, w] : windows_) {
      for (size_t i = 0; i < w.ms.size(); ++i) {
        const String name(w.ms[i].first.c_str());
        kernels[name] = static_cast<double>(kernels.get(name, 0.0)) + w.ms[i].second / w.profiled;
        calls[name] = static_cast<double>(calls.get(name, 0.0)) + static_cast<double>(w.calls[i]) / w.profiled;
      }
    }
    stats["gpu_dispatches"] = kernels;
    stats["gpu_dispatch_calls"] = calls;
    stats["gpu_dispatch_count"] = static_cast<int64_t>(window_dispatches_);
  }
  bool ok = true;
  if (stats_box_->fresh) {
    stats_box_->fresh = false;
    const nedo::gpu::GpuStepStats s = nedo::gpu::GpuStepStats::from_words(stats_box_->words.data());
    stats["vt_pairs"] = static_cast<int64_t>(s.vt_pairs);
    stats["ee_pairs"] = static_cast<int64_t>(s.ee_pairs);
    stats["detections"] = static_cast<int64_t>(s.detections);
    stats["truncated_vertices"] = static_cast<int64_t>(s.truncated_vertices);
    stats["held_colliders"] = static_cast<int64_t>(s.held_bodies);
    // Of the last substep read back (counted on the GPU only with the convergence gate).
    stats["iterations_run"] = nedo::convergence_threshold(solver_->config(), solver_->physics()) > 0.0F
                                  ? static_cast<int64_t>(s.iterations_run)
                                  : static_cast<int64_t>(solver_->config().iterations);
    stats["max_speed"] = s.max_speed;
    stats["contact_overflow"] = s.overflow;
    if (s.overflow) {
      ok = solver_->grow_contacts(s);
      if (!ok) {
        warning = "NeDO: the contact pair capacity limit is reached; the bodies are held still while the "
                  "snapshot overflows (reduce query_radius or the mesh resolution)";
      }
    }
  }
  stats["contact_capacity_mb"] = static_cast<double>(solver_->contact_bytes()) / (1024.0 * 1024.0);
  stats["dat_set_changes"] = static_cast<int64_t>(solver_->body_set_changes());
  return ok;
}

// ------------------------------------------------------------------------------------------------
// GpuBodyRender
// ------------------------------------------------------------------------------------------------

std::unique_ptr<GpuBodyRender> GpuBodyRender::create(GpuSimulation &simulation, const RenderSource &render) {
  nedo::gpu::Device &device = simulation.device();
  const nedo::ClothModel &model = simulation.solver().model();
  const auto shift = static_cast<int32_t>(render.vertex_offset);
  std::unique_ptr<GpuBodyRender> b(new GpuBodyRender());
  b->device_ = simulation.shared_device();
  if (render.embedding != nullptr) {
    static const std::vector<nedo::Vec3> kNoNormals;
    nedo::TetEmbedding embedding = *render.embedding;
    for (auto &corners : embedding.vertices) {
      for (int32_t &v : corners) {
        v += shift;
      }
    }
    b->target_ = std::make_unique<nedo::gpu::RenderTarget>(nedo::gpu::RenderTarget::create_skinned(
        device, model, embedding, render.rest_normals != nullptr ? *render.rest_normals : kNoNormals));
  } else {
    std::vector<int32_t> render_to_sim;
    if (render.render_to_sim != nullptr) {
      render_to_sim = *render.render_to_sim;
    }
    for (int32_t &v : render_to_sim) {
      v += shift;
    }
    b->target_ = std::make_unique<nedo::gpu::RenderTarget>(
        nedo::gpu::RenderTarget::create(device, render_to_sim, render.faces_clockwise));
  }
  b->bounds_box_ = std::make_shared<GpuReadbackMailbox>();
  b->bounds_box_->words.assign(nedo::gpu::RenderTarget::kBoundsWords, ~0U);
  b->positions_texture_.instantiate();
  b->positions_texture_->set_texture_rd_rid(b->target_->positions.rid());
  b->normals_texture_.instantiate();
  b->normals_texture_->set_texture_rd_rid(b->target_->normals.rid());
  return b;
}

GpuBodyRender::~GpuBodyRender() {
  // Detach the textures from the RD images before those are freed.
  for (const CachedMaterial &entry : materials_) {
    auto *shader_material = Object::cast_to<ShaderMaterial>(entry.material.ptr());
    if (shader_material != nullptr) {
      shader_material->set_shader_parameter("nedo_positions", Variant());
      shader_material->set_shader_parameter("nedo_normals", Variant());
    }
  }
  if (positions_texture_.is_valid()) {
    positions_texture_->set_texture_rd_rid(RID());
  }
  if (normals_texture_.is_valid()) {
    normals_texture_->set_texture_rd_rid(RID());
  }
}

bool GpuBodyRender::record(GpuSimulation &simulation, String &error) {
  nedo::gpu::Device &device = simulation.device();
  bool ok = false;
  {
    nedo::gpu::Commands commands(device);
    ok = render_output(device, commands, simulation.solver().cloth(), simulation.solver().positions_buffer(), *target_,
                       error);
  }
  request(device, target_->bounds, bounds_box_);
  return ok;
}

bool GpuBodyRender::world_bounds(AABB &out) const {
  if (bounds_box_->words.empty()) {
    return false;
  }
  const nedo::gpu::WorldBounds b = nedo::gpu::decode_bounds(bounds_box_->words.data());
  if (!b.valid) {
    return false;
  }
  out = AABB(Vector3(b.lo.x, b.lo.y, b.lo.z), Vector3(b.hi.x - b.lo.x, b.hi.y - b.lo.y, b.hi.z - b.lo.z));
  return true;
}

std::vector<nedo::Vec3> GpuBodyRender::rendered_positions() const {
  return target_->positions.download_xyz(target_->render_count);
}

std::vector<nedo::Vec3> GpuBodyRender::rendered_normals() const {
  return target_->normals.download_xyz(target_->render_count);
}

bool GpuBodyRender::is_gpu_material(const Ref<Material> &material) const {
  return material.is_valid() && std::any_of(materials_.begin(), materials_.end(),
                                            [&](const CachedMaterial &entry) { return entry.material == material; });
}

void GpuBodyRender::bind_textures(ShaderMaterial &material, int64_t vertex_offset) const {
  material.set_shader_parameter("nedo_positions", positions_texture_);
  material.set_shader_parameter("nedo_normals", normals_texture_);
  material.set_shader_parameter("nedo_texture_width", static_cast<int64_t>(nedo::gpu::RenderTarget::kWidth));
  material.set_shader_parameter("nedo_vertex_offset", vertex_offset);
}

Ref<Material> GpuBodyRender::material_for(const Ref<Material> &source, int64_t vertex_offset) {
  for (const CachedMaterial &entry : materials_) {
    if (entry.source == source && entry.offset == vertex_offset) {
      return entry.material;
    }
  }
  constexpr size_t kMaxCached = 32; // materials swapped at runtime leave stale entries
  if (materials_.size() >= kMaxCached) {
    materials_.clear();
  }
  auto *shader_source = Object::cast_to<ShaderMaterial>(source.ptr());
  if (shader_source != nullptr && shader_source->get_shader().is_valid()) {
    const Array uniforms = shader_source->get_shader()->get_shader_uniform_list();
    bool declares = false;
    for (int64_t i = 0; i < uniforms.size(); ++i) {
      const Dictionary uniform = uniforms[i];
      declares = declares || String(uniform["name"]) == String("nedo_positions");
    }
    if (declares) {
      // The source itself for the first surface; other surfaces need their own offset.
      Ref<ShaderMaterial> material(shader_source);
      if (vertex_offset != 0) {
        material = source->duplicate();
      }
      bind_textures(*material.ptr(), vertex_offset);
      materials_.push_back({source, vertex_offset, material});
      return material;
    }
  }
  const auto *base = Object::cast_to<BaseMaterial3D>(source.ptr());
  const char *cull = "cull_back";
  if (base != nullptr && base->get_cull_mode() == BaseMaterial3D::CULL_DISABLED) {
    cull = "cull_disabled";
  } else if (base != nullptr && base->get_cull_mode() == BaseMaterial3D::CULL_FRONT) {
    cull = "cull_front";
  }
  Ref<ShaderMaterial> material;
  material.instantiate();
  material->set_shader(render_shader(cull));
  bind_textures(*material.ptr(), vertex_offset);
  if (base != nullptr) {
    material->set_shader_parameter("albedo", base->get_albedo());
    const Ref<Texture2D> albedo_texture = base->get_texture(BaseMaterial3D::TEXTURE_ALBEDO);
    if (albedo_texture.is_valid()) {
      material->set_shader_parameter("albedo_texture", albedo_texture);
    }
    material->set_shader_parameter("albedo_from_vertex_color",
                                   base->get_flag(BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR));
    material->set_shader_parameter("roughness", base->get_roughness());
    material->set_shader_parameter("metallic", base->get_metallic());
    material->set_shader_parameter("uv1_scale", base->get_uv1_scale());
    material->set_shader_parameter("uv1_offset", base->get_uv1_offset());
  }
  materials_.push_back({source, vertex_offset, material});
  return material;
}

// ------------------------------------------------------------------------------------------------
// GpuPick
// ------------------------------------------------------------------------------------------------

std::unique_ptr<GpuPick> GpuPick::create(GpuSimulation &simulation, const std::vector<std::array<int32_t, 3>> &faces,
                                         size_t vertex_offset, size_t vertex_count) {
  std::unique_ptr<GpuPick> p(new GpuPick());
  p->device_ = simulation.shared_device();
  std::vector<int32_t> flat;
  flat.reserve(3 * faces.size());
  for (const auto &f : faces) {
    for (const int32_t v : f) {
      flat.push_back(v + static_cast<int32_t>(vertex_offset));
    }
  }
  if (flat.empty()) {
    flat.assign(3, static_cast<int32_t>(vertex_offset)); // a degenerate face: never hit
  }
  p->faces_ = nedo::gpu::Buffer::from_ints(*p->device_, flat);
  p->face_count_ = static_cast<uint32_t>(faces.size());
  p->vertex_offset_ = static_cast<uint32_t>(vertex_offset);
  p->vertex_count_ = static_cast<uint32_t>(vertex_count);
  const uint32_t words = nedo::gpu::pick_result_words(kCapacity);
  p->result_ = nedo::gpu::Buffer(*p->device_, words * static_cast<uint32_t>(sizeof(uint32_t)));
  p->box_ = std::make_shared<GpuReadbackMailbox>();
  p->box_->words.assign(words, 0U);
  return p;
}

GpuPick::~GpuPick() = default;

bool GpuPick::request(GpuSimulation &simulation, const nedo::Vec3 &origin, const nedo::Vec3 &direction, float radius,
                      String &error) {
  if (box_->pending) {
    return true; // the previous pick is still on its way and answers this one (clicks a frame apart)
  }
  bool ok = false;
  {
    nedo::gpu::Commands commands(*device_);
    ok = nedo::gpu::ray_pick(*device_, commands, simulation.solver().positions_buffer(), faces_, face_count_,
                             vertex_offset_, vertex_count_, origin, direction, radius, result_, kCapacity, error);
  }
  if (!ok) {
    return false;
  }
  origin_ = origin;
  direction_ = direction;
  box_->fresh = false;
  godot::request(*device_, result_, box_);
  requested_ = true;
  return true;
}

bool GpuPick::poll(nedo::PickResult &out) {
  if (!requested_ || box_->pending || !box_->fresh) {
    return false;
  }
  box_->fresh = false;
  requested_ = false;
  out = nedo::gpu::decode_pick(box_->words.data(), box_->words.size(), origin_, direction_);
  return true;
}

bool GpuPick::waiting() const { return requested_; }

} // namespace godot
