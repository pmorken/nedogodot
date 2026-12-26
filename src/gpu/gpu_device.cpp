#include "gpu_device.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/rd_shader_source.hpp>
#include <godot_cpp/classes/rd_shader_spirv.hpp>
#include <godot_cpp/classes/rd_texture_format.hpp>
#include <godot_cpp/classes/rd_texture_view.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/core/memory.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include "nedo_shaders.gen.h"

using godot::PackedByteArray;
using godot::RenderingDevice;
using godot::RID;
using godot::String;

namespace nedo::gpu {

static_assert(sizeof(Vec3) == 3 * sizeof(float), "Vec3 arrays must match the shaders' packed float layout");

namespace {

constexpr uint32_t kMinBufferBytes = 16;
constexpr size_t kUniformSetCachePurge = 256;
constexpr uint32_t kMaxGroupsPerDimension = 65535; // Vulkan guarantees at least this

PackedByteArray to_bytes(const void *data, uint32_t bytes) {
  PackedByteArray out;
  out.resize(bytes);
  if (data != nullptr && bytes > 0) {
    std::memcpy(out.ptrw(), data, bytes);
  }
  return out;
}

} // namespace

// ------------------------------------------------------------------------------------------------
// Device
// ------------------------------------------------------------------------------------------------

std::unique_ptr<Device> Device::create_local(String &error) {
  godot::RenderingServer *rs = godot::RenderingServer::get_singleton();
  RenderingDevice *rd = rs != nullptr ? rs->create_local_rendering_device() : nullptr;
  if (rd == nullptr) {
    error = "No RenderingDevice available (headless, or a non-RenderingDevice renderer such as Compatibility).";
    return nullptr;
  }
  return std::unique_ptr<Device>(new Device(rd, true));
}

std::unique_ptr<Device> Device::main_device(String &error) {
  godot::RenderingServer *rs = godot::RenderingServer::get_singleton();
  RenderingDevice *rd = rs != nullptr ? rs->get_rendering_device() : nullptr;
  if (rd == nullptr) {
    error = "The renderer has no RenderingDevice (use Forward+ or Mobile).";
    return nullptr;
  }
  return std::unique_ptr<Device>(new Device(rd, false));
}

Device::~Device() {
  retired_.clear();
  placeholder_.reset();
  for (auto &[key, set] : uniform_sets_) {
    if (rd_->uniform_set_is_valid(set)) {
      rd_->free_rid(set);
    }
  }
  for (auto &[name, kernel] : kernels_) {
    if (rd_->compute_pipeline_is_valid(kernel->pipeline)) {
      rd_->free_rid(kernel->pipeline);
    }
    if (kernel->shader.is_valid()) {
      rd_->free_rid(kernel->shader);
    }
  }
  if (owned_) {
    godot::memdelete(rd_);
  }
}

String Device::device_name() const { return rd_->get_device_name(); }

String Device::vendor_name() const { return rd_->get_device_vendor_name(); }

const Kernel *Device::kernel(const std::string &name, String &error) {
  const auto found = kernels_.find(name);
  if (found != kernels_.end()) {
    return found->second.get();
  }
  for (const shaders::EmbeddedShader &shader : shaders::kAll) {
    if (name == shader.name) {
      return compile(name, String::utf8(shader.source), error);
    }
  }
  error = String("Unknown kernel: ") + String::utf8(name.c_str());
  return nullptr;
}

const Kernel *Device::compile(const std::string &name, const String &source, String &error) {
  godot::Ref<godot::RDShaderSource> shader_source;
  shader_source.instantiate();
  shader_source->set_language(RenderingDevice::SHADER_LANGUAGE_GLSL);
  shader_source->set_stage_source(RenderingDevice::SHADER_STAGE_COMPUTE, source);
  const godot::Ref<godot::RDShaderSPIRV> spirv = rd_->shader_compile_spirv_from_source(shader_source);
  const String label = String::utf8(name.c_str());
  if (spirv.is_null()) {
    error = "Kernel " + label + ": SPIR-V compilation returned nothing.";
    return nullptr;
  }
  const String compile_error = spirv->get_stage_compile_error(RenderingDevice::SHADER_STAGE_COMPUTE);
  if (!compile_error.is_empty()) {
    error = "Kernel " + label + " failed to compile:\n" + compile_error;
    return nullptr;
  }
  auto kernel = std::make_unique<Kernel>();
  kernel->name = name;
  kernel->shader = rd_->shader_create_from_spirv(spirv, label);
  if (!kernel->shader.is_valid()) {
    error = "Kernel " + label + ": shader creation failed.";
    return nullptr;
  }
  kernel->pipeline = rd_->compute_pipeline_create(kernel->shader);
  if (!kernel->pipeline.is_valid()) {
    rd_->free_rid(kernel->shader);
    error = "Kernel " + label + ": compute pipeline creation failed.";
    return nullptr;
  }
  auto &slot = kernels_[name];
  if (slot) { // recompiling under an existing name: release the old objects
    rd_->free_rid(slot->shader);
  }
  slot = std::move(kernel);
  return slot.get();
}

const Buffer &Device::placeholder() {
  if (!placeholder_) {
    placeholder_ = std::make_unique<Buffer>(*this, kMinBufferBytes);
  }
  return *placeholder_;
}

void Device::wait() {
  if (owned_) {
    rd_->submit();
    rd_->sync();
    retired_.clear(); // everything recorded has run
  }
}

namespace {

// Main device: frames after which retired resources are no longer used (Godot keeps up to three
// frames in flight).
constexpr uint64_t kRetireFrames = 4;

uint64_t frames_drawn() {
  godot::Engine *engine = godot::Engine::get_singleton();
  return engine != nullptr ? static_cast<uint64_t>(engine->get_frames_drawn()) : 0;
}

} // namespace

void Device::retire_any(std::shared_ptr<void> resource) {
  release_retired();
  retired_.push_back({frames_drawn(), std::move(resource)});
}

void Device::stalled() {
  if (!owned_) {
    retired_.clear();
  }
}

void Device::release_retired() {
  if (owned_ || retired_.empty()) {
    return; // a local device releases in wait()
  }
  const uint64_t now = frames_drawn();
  retired_.erase(std::remove_if(retired_.begin(), retired_.end(),
                                [now](const Retired &r) { return now >= r.frame + kRetireFrames; }),
                 retired_.end());
}

RID Device::uniform_set(const Kernel &kernel, const std::vector<const Buffer *> &buffers,
                        const std::vector<const Texture *> &images) {
  std::vector<int64_t> key;
  key.reserve(buffers.size() + images.size() + 1);
  key.push_back(kernel.shader.get_id());
  for (const Buffer *buffer : buffers) {
    key.push_back(buffer->rid().get_id());
  }
  for (const Texture *image : images) {
    key.push_back(image->rid().get_id());
  }
  const auto found = uniform_sets_.find(key);
  if (found != uniform_sets_.end() && rd_->uniform_set_is_valid(found->second)) {
    return found->second;
  }
  if (uniform_sets_.size() >= kUniformSetCachePurge) {
    for (auto it = uniform_sets_.begin(); it != uniform_sets_.end();) {
      it = rd_->uniform_set_is_valid(it->second) ? std::next(it) : uniform_sets_.erase(it);
    }
  }
  godot::TypedArray<godot::Ref<godot::RDUniform>> uniforms;
  for (size_t binding = 0; binding < buffers.size(); ++binding) {
    godot::Ref<godot::RDUniform> uniform;
    uniform.instantiate();
    uniform->set_uniform_type(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER);
    uniform->set_binding(static_cast<int32_t>(binding));
    uniform->add_id(buffers[binding]->rid());
    uniforms.push_back(uniform);
  }
  for (size_t i = 0; i < images.size(); ++i) {
    godot::Ref<godot::RDUniform> uniform;
    uniform.instantiate();
    uniform->set_uniform_type(RenderingDevice::UNIFORM_TYPE_IMAGE);
    uniform->set_binding(static_cast<int32_t>(buffers.size() + i));
    uniform->add_id(images[i]->rid());
    uniforms.push_back(uniform);
  }
  const RID set = rd_->uniform_set_create(uniforms, kernel.shader, 0);
  uniform_sets_[key] = set;
  return set;
}

// ------------------------------------------------------------------------------------------------
// Buffer
// ------------------------------------------------------------------------------------------------

Buffer::Buffer(Device &device, uint32_t bytes, const void *data, bool indirect_args)
    : device_(&device), size_((std::max(bytes, kMinBufferBytes) + 3U) & ~3U) {
  const uint64_t usage = indirect_args ? RenderingDevice::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT : 0;
  if ((data == nullptr || bytes == 0) && !device.in_compute_list()) {
    // Zeroed on the device (a solver's buffers run to tens of MB: no zeros built and uploaded).
    rid_ = device.rd()->storage_buffer_create(size_, PackedByteArray(), usage);
    device.rd()->buffer_clear(rid_, 0, size_);
    return;
  }
  PackedByteArray initial = to_bytes(nullptr, size_);
  if (data != nullptr && bytes > 0) {
    std::memcpy(initial.ptrw(), data, bytes);
  }
  rid_ = device.rd()->storage_buffer_create(size_, initial, usage);
}

Buffer::Buffer(Buffer &&other) noexcept
    : device_(std::exchange(other.device_, nullptr)), rid_(std::exchange(other.rid_, RID())),
      size_(std::exchange(other.size_, 0)) {}

Buffer &Buffer::operator=(Buffer &&other) noexcept {
  if (this != &other) {
    release();
    device_ = std::exchange(other.device_, nullptr);
    rid_ = std::exchange(other.rid_, RID());
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}

Buffer::~Buffer() { release(); }

void Buffer::release() {
  if (device_ != nullptr && rid_.is_valid()) {
    device_->rd()->free_rid(rid_);
  }
  device_ = nullptr;
  rid_ = RID();
  size_ = 0;
}

Buffer Buffer::from_vec3(Device &device, const std::vector<Vec3> &values) {
  return {device, static_cast<uint32_t>(values.size() * sizeof(Vec3)), values.data()};
}

Buffer Buffer::from_floats(Device &device, const std::vector<float> &values) {
  return {device, static_cast<uint32_t>(values.size() * sizeof(float)), values.data()};
}

Buffer Buffer::from_ints(Device &device, const std::vector<int32_t> &values) {
  return {device, static_cast<uint32_t>(values.size() * sizeof(int32_t)), values.data()};
}

void Buffer::upload(const void *data, uint32_t bytes, uint32_t offset) {
  device_->rd()->buffer_update(rid_, offset, bytes, to_bytes(data, bytes));
}

void Buffer::download(void *out, uint32_t bytes, uint32_t offset) const {
  const PackedByteArray data = device_->rd()->buffer_get_data(rid_, offset, bytes);
  device_->stalled();
  std::memcpy(out, data.ptr(), std::min<size_t>(bytes, static_cast<size_t>(data.size())));
}

std::vector<Vec3> Buffer::download_vec3(size_t count) const {
  std::vector<Vec3> out(count);
  if (count > 0) {
    download(out.data(), static_cast<uint32_t>(count * sizeof(Vec3)));
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
// Texture
// ------------------------------------------------------------------------------------------------

Texture::Texture(Device &device, uint32_t width, uint32_t height)
    : device_(&device), width_(std::max(width, 1U)), height_(std::max(height, 1U)) {
  godot::Ref<godot::RDTextureFormat> format;
  format.instantiate();
  format->set_format(RenderingDevice::DATA_FORMAT_R32G32B32A32_SFLOAT);
  format->set_width(width_);
  format->set_height(height_);
  format->set_usage_bits(RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice::TEXTURE_USAGE_STORAGE_BIT |
                         RenderingDevice::TEXTURE_USAGE_CAN_UPDATE_BIT |
                         RenderingDevice::TEXTURE_USAGE_CAN_COPY_FROM_BIT);
  godot::Ref<godot::RDTextureView> view;
  view.instantiate();
  rid_ = device.rd()->texture_create(format, view);
}

std::vector<Vec3> Texture::download_xyz(size_t count) const {
  const PackedByteArray data = device_->rd()->texture_get_data(rid_, 0);
  device_->stalled();
  const size_t texels = std::min(count, static_cast<size_t>(data.size()) / (4 * sizeof(float)));
  std::vector<Vec3> out(texels);
  const auto *floats = reinterpret_cast<const float *>(data.ptr());
  for (size_t i = 0; i < texels; ++i) {
    out[i] = Vec3{floats[4 * i], floats[4 * i + 1], floats[4 * i + 2]};
  }
  return out;
}

Texture::Texture(Texture &&other) noexcept
    : device_(std::exchange(other.device_, nullptr)), rid_(std::exchange(other.rid_, RID())),
      width_(std::exchange(other.width_, 0)), height_(std::exchange(other.height_, 0)) {}

Texture &Texture::operator=(Texture &&other) noexcept {
  if (this != &other) {
    release();
    device_ = std::exchange(other.device_, nullptr);
    rid_ = std::exchange(other.rid_, RID());
    width_ = std::exchange(other.width_, 0);
    height_ = std::exchange(other.height_, 0);
  }
  return *this;
}

Texture::~Texture() { release(); }

void Texture::release() {
  if (device_ != nullptr && rid_.is_valid()) {
    device_->rd()->free_rid(rid_);
  }
  device_ = nullptr;
  rid_ = RID();
}

// ------------------------------------------------------------------------------------------------
// Commands
// ------------------------------------------------------------------------------------------------

Commands::Commands(Device &device) : device_(device), list_(device.rd()->compute_list_begin()) {
  device.list_opened();
  device.release_retired();
}

Commands::Commands(Device &device, std::vector<uint32_t> *grids) : device_(device), grids_(grids) {}

Commands::~Commands() {
  if (grids_ == nullptr) {
    device_.rd()->compute_list_end();
    device_.list_closed();
  }
}

void Commands::dispatch(const Kernel &kernel, std::initializer_list<const Buffer *> buffers, const void *push,
                        uint32_t push_bytes, uint32_t elements) {
  record(kernel, buffers, {}, push, push_bytes, (elements + kGroupSize - 1) / kGroupSize);
}

void Commands::dispatch(const Kernel &kernel, const std::vector<const Buffer *> &buffers, const void *push,
                        uint32_t push_bytes, uint32_t elements) {
  record(kernel, buffers, {}, push, push_bytes, (elements + kGroupSize - 1) / kGroupSize);
}

void Commands::dispatch_images(const Kernel &kernel, std::initializer_list<const Buffer *> buffers,
                               std::initializer_list<const Texture *> images, const void *push, uint32_t push_bytes,
                               uint32_t elements) {
  record(kernel, buffers, images, push, push_bytes, (elements + kGroupSize - 1) / kGroupSize);
}

void Commands::dispatch_groups(const Kernel &kernel, std::initializer_list<const Buffer *> buffers, const void *push,
                               uint32_t push_bytes, uint32_t groups) {
  record(kernel, buffers, {}, push, push_bytes, groups);
}

void Commands::record(const Kernel &kernel, const std::vector<const Buffer *> &buffers,
                      const std::vector<const Texture *> &images, const void *push, uint32_t push_bytes,
                      uint32_t groups) {
  if (groups == 0) {
    return;
  }
  const uint32_t rows = (groups + kMaxGroupsPerDimension - 1) / kMaxGroupsPerDimension;
  const uint32_t columns = (groups + rows - 1) / rows;
  if (grids_ != nullptr) {
    if (gate_args_ != nullptr) {
      grids_->insert(grids_->end(), {columns, rows, 1, 0});
      ++gate_used_;
    }
    return;
  }
  device_.count_dispatch();
  const bool timed = stage_marks_ && window_count_ > 0 && dispatch_index_ >= window_first_ &&
                     dispatch_index_ - window_first_ < window_count_;
  if (timed && dispatch_index_ == window_first_) {
    mark(godot::String("begin@") + godot::String::num_uint64(window_first_));
  }
  ++dispatch_index_;
  RenderingDevice *rd = device_.rd();
  const RID set = device_.uniform_set(kernel, buffers, images);
  rd->compute_list_bind_compute_pipeline(list_, kernel.pipeline);
  rd->compute_list_bind_uniform_set(list_, set, 0);
  if (push_bytes > 0) {
    rd->compute_list_set_push_constant(list_, to_bytes(push, push_bytes), push_bytes);
  }
  if (gate_args_ != nullptr) {
    rd->compute_list_dispatch_indirect(list_, gate_args_->rid(), (gate_first_ + gate_used_) * kIndirectSlotBytes);
    ++gate_used_;
  } else {
    rd->compute_list_dispatch(list_, columns, rows, 1);
  }
  if (timed) {
    mark(godot::String(kernel.name.c_str()));
  }
}

void Commands::barrier() {
  if (grids_ == nullptr) {
    device_.rd()->compute_list_add_barrier(list_);
  }
}

void Commands::timestamp(const godot::String &name) {
  if (grids_ != nullptr) {
    return;
  }
  RenderingDevice *rd = device_.rd();
  rd->compute_list_end();
  rd->capture_timestamp(name);
  list_ = rd->compute_list_begin();
}

void Commands::stage(const char *name) {
  if (std::strcmp(name, "begin") == 0) {
    dispatch_index_ = 0;
  }
  if (stage_marks_ && window_count_ == 0) {
    mark(godot::String(name));
  }
}

void Commands::mark(const godot::String &name) {
  static uint32_t sequence = 0;
  timestamp(godot::String("nedo_stage:") + stage_tag_ + ":" + godot::String::num_uint64(sequence++) + ":" + name);
}

void Commands::begin_gate(const Buffer &args, uint32_t first_slot) {
  gate_args_ = &args;
  gate_first_ = first_slot;
  gate_used_ = 0;
}

uint32_t Commands::end_gate() {
  gate_args_ = nullptr;
  return std::exchange(gate_used_, 0);
}

} // namespace nedo::gpu
