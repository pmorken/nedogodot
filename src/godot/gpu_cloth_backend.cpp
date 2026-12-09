#include "gpu_cloth_backend.h"

#include <algorithm>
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

struct GpuClothBackend::Mailbox {
  std::vector<uint32_t> words;
  bool pending = false; // a readback is in flight
  bool fresh = false;   // words arrived since the last poll
};

namespace {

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
  explicit ReadbackCallable(std::shared_ptr<GpuClothBackend::Mailbox> box) : box_(std::move(box)) {}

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
  std::shared_ptr<GpuClothBackend::Mailbox> box_;
};

std::shared_ptr<nedo::gpu::Device> shared_main_device(String &error) {
  static std::weak_ptr<nedo::gpu::Device> cache;
  if (auto device = cache.lock()) {
    return device;
  }
  std::shared_ptr<nedo::gpu::Device> device = nedo::gpu::Device::main_device(error);
  cache = device;
  return device;
}

void request(nedo::gpu::Device &device, const nedo::gpu::Buffer &buffer,
             const std::shared_ptr<GpuClothBackend::Mailbox> &box) {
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

std::unique_ptr<GpuClothBackend> GpuClothBackend::create(const nedo::ClothModel &model,
                                                         const nedo::NetworkWeights &weights,
                                                         const nedo::PhysicsParams &physics,
                                                         const nedo::SolverConfig &config, const RenderSource &render,
                                                         String &error) {
  RenderingServer *rs = RenderingServer::get_singleton();
  if (rs == nullptr || rs->get_rendering_device() == nullptr) {
    error = "no RenderingDevice (the GPU backend needs the Forward+ or Mobile renderer, and a window)";
    return nullptr;
  }
  if (!rs->is_on_render_thread()) {
    error = "rendering runs on a separate thread (rendering/driver/threads/thread_model); the GPU backend "
            "needs the default thread model";
    return nullptr;
  }
  std::unique_ptr<GpuClothBackend> b(new GpuClothBackend());
  b->device_ = shared_main_device(error);
  if (!b->device_) {
    return nullptr;
  }
  b->solver_ = nedo::gpu::GpuClothSolver::create(b->device_, model, weights, physics, config, error);
  if (!b->solver_) {
    return nullptr;
  }
  if (render.embedding != nullptr) {
    static const std::vector<nedo::Vec3> kNoNormals;
    b->target_ = std::make_unique<nedo::gpu::RenderTarget>(nedo::gpu::RenderTarget::create_skinned(
        *b->device_, model, *render.embedding, render.rest_normals != nullptr ? *render.rest_normals : kNoNormals));
  } else {
    static const std::vector<int32_t> kNoVertices;
    b->target_ = std::make_unique<nedo::gpu::RenderTarget>(nedo::gpu::RenderTarget::create(
        *b->device_, render.render_to_sim != nullptr ? *render.render_to_sim : kNoVertices, render.faces_clockwise));
  }
  b->stats_box_ = std::make_shared<Mailbox>();
  b->stats_box_->words.assign(nedo::gpu::GpuClothSolver::kStatsWords, 0);
  b->bounds_box_ = std::make_shared<Mailbox>();
  b->bounds_box_->words.assign(nedo::gpu::RenderTarget::kBoundsWords, ~0U);
  b->positions_texture_.instantiate();
  b->positions_texture_->set_texture_rd_rid(b->target_->positions.rid());
  b->normals_texture_.instantiate();
  b->normals_texture_->set_texture_rd_rid(b->target_->normals.rid());
  const String id = String::num_uint64(reinterpret_cast<uintptr_t>(b.get()), 16);
  b->timestamp_begin_ = "nedo_cloth_" + id + "_begin";
  b->timestamp_end_ = "nedo_cloth_" + id + "_end";
  return b;
}

GpuClothBackend::~GpuClothBackend() {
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

bool GpuClothBackend::step(const nedo::StepControl &control, String &error) {
  if (!timestamps_open_) {
    device_->rd()->capture_timestamp(timestamp_begin_);
    timestamps_open_ = true;
  }
  return solver_->step(control, error);
}

bool GpuClothBackend::finish_tick(String &error) {
  bool ok = false;
  {
    nedo::gpu::Commands commands(*device_);
    ok = render_output(*device_, commands, solver_->cloth(), solver_->positions_buffer(), *target_, error);
  }
  if (timestamps_open_) {
    device_->rd()->capture_timestamp(timestamp_end_);
    timestamps_open_ = false;
  }
  request(*device_, solver_->stats_buffer(), stats_box_);
  request(*device_, target_->bounds, bounds_box_);
  return ok;
}

void GpuClothBackend::read_timestamps() {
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
}

bool GpuClothBackend::poll(Dictionary &stats, String &warning) {
  read_timestamps();
  if (gpu_ms_ >= 0.0) {
    stats["gpu_ms"] = gpu_ms_;
  }
  bool ok = true;
  if (stats_box_->fresh) {
    stats_box_->fresh = false;
    const nedo::gpu::GpuStepStats s = nedo::gpu::GpuStepStats::from_words(stats_box_->words.data());
    stats["vt_pairs"] = static_cast<int64_t>(s.vt_pairs);
    stats["ee_pairs"] = static_cast<int64_t>(s.ee_pairs);
    stats["detections"] = static_cast<int64_t>(s.detections);
    stats["truncated_vertices"] = static_cast<int64_t>(s.truncated_vertices);
    stats["contact_overflow"] = s.overflow;
    if (s.overflow) {
      ok = solver_->grow_contacts(s);
      if (!ok) {
        warning = "NedoCloth3D: the contact pair capacity limit is reached; the cloth is held still while "
                  "the snapshot overflows (reduce query_radius or the mesh resolution)";
      }
    }
  }
  stats["contact_capacity_mb"] = static_cast<double>(solver_->contact_bytes()) / (1024.0 * 1024.0);
  return ok;
}

bool GpuClothBackend::world_bounds(AABB &out) const {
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

std::vector<nedo::Vec3> GpuClothBackend::rendered_positions() const {
  return target_->positions.download_xyz(target_->render_count);
}

std::vector<nedo::Vec3> GpuClothBackend::rendered_normals() const {
  return target_->normals.download_xyz(target_->render_count);
}

bool GpuClothBackend::is_gpu_material(const Ref<Material> &material) const {
  return material.is_valid() && std::any_of(materials_.begin(), materials_.end(),
                                            [&](const CachedMaterial &entry) { return entry.material == material; });
}

void GpuClothBackend::bind_textures(ShaderMaterial &material, int64_t vertex_offset) const {
  material.set_shader_parameter("nedo_positions", positions_texture_);
  material.set_shader_parameter("nedo_normals", normals_texture_);
  material.set_shader_parameter("nedo_texture_width", static_cast<int64_t>(nedo::gpu::RenderTarget::kWidth));
  material.set_shader_parameter("nedo_vertex_offset", vertex_offset);
}

Ref<Material> GpuClothBackend::material_for(const Ref<Material> &source, int64_t vertex_offset) {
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
  Ref<Shader> shader;
  shader.instantiate();
  shader->set_code(String(kShaderCode).replace("%CULL%", cull));
  Ref<ShaderMaterial> material;
  material.instantiate();
  material->set_shader(shader);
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

} // namespace godot
