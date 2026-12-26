// Thin RAII layer over Godot's RenderingDevice for compute work.
//
//   Device   - a RenderingDevice (a private local one, or the main renderer's) plus a cache of
//              compiled kernels (shader + compute pipeline) built from the embedded GLSL.
//   Buffer   - a storage buffer owned by a Device, freed on destruction; byte or Vec3 upload and download.
//   Texture  - an RGBA32F 2D image that kernels write and materials sample (through Texture2DRD).
//   Commands - one compute list: dispatch(kernel, buffers, push constants, element count), barrier().
//              Dispatches inside a gated region are indirect, so a kernel can switch them off.
//
// Kernels bind their storage buffers at set 0, bindings 0..N-1, in the order given to dispatch(),
// followed by any images.
// Uniform sets are cached per (kernel, buffer list) and rebuilt when Godot invalidates them (it
// does when a member buffer is freed).
//
// Threading: a local device may be used from any single thread. The main device must be used on
// the rendering thread (or the main thread with the single-threaded rendering model).
#pragma once

#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string.hpp>

#include "vec3.h"

namespace nedo::gpu {

constexpr uint32_t kGroupSize = 64; // NEDO_GROUP_SIZE in shaders/include/common.glsl

struct Kernel {
  std::string name;
  godot::RID shader;
  godot::RID pipeline;
};

class Buffer;
class Texture;

class Device {
public:
  // A private RenderingDevice: work is submitted and waited on explicitly (wait()). Fails when the
  // renderer is not RenderingDevice-based (e.g. --headless or the Compatibility renderer).
  static std::unique_ptr<Device> create_local(godot::String &error);
  // The main renderer's device (shares resources with rendering; submitted at frame end).
  static std::unique_ptr<Device> main_device(godot::String &error);

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
  ~Device();

  [[nodiscard]] godot::RenderingDevice *rd() const { return rd_; }
  [[nodiscard]] bool is_local() const { return owned_; }
  [[nodiscard]] godot::String device_name() const;
  [[nodiscard]] godot::String vendor_name() const;

  // Compiles (once) and returns the embedded kernel `name` (file stem in src/gpu/shaders), or null
  // with `error` set.
  const Kernel *kernel(const std::string &name, godot::String &error);
  // Compiles arbitrary GLSL compute source (for tests of the error path). Returns a kernel owned
  // by the device, or null with `error` set.
  const Kernel *compile(const std::string &name, const godot::String &source, godot::String &error);

  // Local device: submit recorded work and block until it completes. Main device: no-op (reads
  // through Buffer::download synchronise implicitly).
  void wait();

  godot::RID uniform_set(const Kernel &kernel, const std::vector<const Buffer *> &buffers,
                         const std::vector<const Texture *> &images = {});

  // A small zeroed buffer to bind where a kernel's optional input is absent (e.g. no colliders).
  const Buffer &placeholder();

  // Keeps `resource` (buffers being replaced, or an object holding them) alive until the work
  // recorded so far has run: on a local device until the next wait(), on the main device for a few
  // frames (its work runs at the end of the frame, after the caller has moved on). Freeing a buffer
  // that recorded work still uses loses the device.
  template <typename T> void retire(T &&resource) {
    retire_any(std::make_shared<std::decay_t<T>>(std::forward<T>(resource)));
  }
  void retire_any(std::shared_ptr<void> resource);
  // Frees what retire() kept once it is safe (also called by wait() and Commands).
  void release_retired();
  // A synchronous read just returned: on the main device RenderingDevice stalls until every frame's
  // work has run, so everything retired so far is free to go (Godot 4.7.2: buffer_get_data and
  // texture_get_data, unless the texture is CPU_READ, call _flush_and_stall_for_all_frames, which
  // waits on every frame's fence, submits the current frame and waits on its fence too; free_rid
  // also defers the actual free to that frame's next turn). Without it, ticks stepped without
  // frames (tests, probes) never free what they retire (each change of the colliders in DAT
  // retires the contact buffers: over 3 GB a character, until the GPU runs out; Phase 8 chunk 1).
  void stalled();

  // Dispatches recorded so far (including gated ones), for benchmarks.
  [[nodiscard]] uint64_t dispatch_count() const { return dispatch_count_; }
  void count_dispatch() { ++dispatch_count_; }

  // Compute lists open (Commands): buffers cannot be updated or cleared meanwhile.
  [[nodiscard]] bool in_compute_list() const { return open_lists_ > 0; }
  void list_opened() { ++open_lists_; }
  void list_closed() { --open_lists_; }

private:
  Device(godot::RenderingDevice *rd, bool owned) : rd_(rd), owned_(owned) {}

  godot::RenderingDevice *rd_;
  bool owned_;
  std::map<std::string, std::unique_ptr<Kernel>> kernels_;
  std::map<std::vector<int64_t>, godot::RID> uniform_sets_;
  std::unique_ptr<Buffer> placeholder_;
  uint64_t dispatch_count_ = 0;
  int open_lists_ = 0;
  struct Retired {
    uint64_t frame = 0; // Engine frames drawn when retired
    std::shared_ptr<void> resource;
  };
  std::vector<Retired> retired_;
};

class Buffer {
public:
  Buffer() = default;
  // A storage buffer of `bytes` (at least 16), optionally initialised from `data`. With
  // `indirect_args` it can also hold indirect dispatch arguments.
  Buffer(Device &device, uint32_t bytes, const void *data = nullptr, bool indirect_args = false);
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  Buffer(Buffer &&other) noexcept;
  Buffer &operator=(Buffer &&other) noexcept;
  ~Buffer();

  static Buffer from_vec3(Device &device, const std::vector<Vec3> &values);
  static Buffer from_floats(Device &device, const std::vector<float> &values);
  static Buffer from_ints(Device &device, const std::vector<int32_t> &values);

  [[nodiscard]] bool valid() const { return device_ != nullptr && rid_.is_valid(); }
  [[nodiscard]] const godot::RID &rid() const { return rid_; }
  [[nodiscard]] uint32_t size() const { return size_; }

  void upload(const void *data, uint32_t bytes, uint32_t offset = 0);
  void download(void *out, uint32_t bytes, uint32_t offset = 0) const;
  [[nodiscard]] std::vector<Vec3> download_vec3(size_t count) const;

private:
  void release();

  Device *device_ = nullptr;
  godot::RID rid_;
  uint32_t size_ = 0;
};

// An RGBA32F 2D image usable as a storage image in kernels and as a sampled texture.
class Texture {
public:
  Texture() = default;
  Texture(Device &device, uint32_t width, uint32_t height);
  Texture(const Texture &) = delete;
  Texture &operator=(const Texture &) = delete;
  Texture(Texture &&other) noexcept;
  Texture &operator=(Texture &&other) noexcept;
  ~Texture();

  [[nodiscard]] bool valid() const { return device_ != nullptr && rid_.is_valid(); }
  [[nodiscard]] const godot::RID &rid() const { return rid_; }
  [[nodiscard]] uint32_t width() const { return width_; }
  [[nodiscard]] uint32_t height() const { return height_; }
  // The first `count` texels' xyz, row by row (stalls).
  [[nodiscard]] std::vector<Vec3> download_xyz(size_t count) const;

private:
  void release();

  Device *device_ = nullptr;
  godot::RID rid_;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
};

// Size of one indirect dispatch slot in an arguments buffer: uint x, y, z and padding.
constexpr uint32_t kIndirectSlotBytes = 16;

class Commands {
public:
  explicit Commands(Device &device);
  // Dry run: records no GPU work. Each dispatch inside a gated region appends its full group grid
  // (x, y, 1, 0) to `grids` instead, which is how a gate's base arguments are built.
  Commands(Device &device, std::vector<uint32_t> *grids);
  Commands(const Commands &) = delete;
  Commands &operator=(const Commands &) = delete;
  ~Commands(); // ends the compute list

  // Dispatches ceil(elements / kGroupSize) groups. `push` (push_bytes, a multiple of 16) must match
  // the kernel's push constant block. Nothing is dispatched for elements == 0.
  void dispatch(const Kernel &kernel, std::initializer_list<const Buffer *> buffers, const void *push,
                uint32_t push_bytes, uint32_t elements);
  void dispatch(const Kernel &kernel, const std::vector<const Buffer *> &buffers, const void *push, uint32_t push_bytes,
                uint32_t elements);
  // As dispatch(), with storage images bound after the buffers.
  void dispatch_images(const Kernel &kernel, std::initializer_list<const Buffer *> buffers,
                       std::initializer_list<const Texture *> images, const void *push, uint32_t push_bytes,
                       uint32_t elements);
  // Dispatches exactly `groups` workgroups (split over x and y as needed); for kernels that use one
  // workgroup per item. Nothing is dispatched for groups == 0.
  void dispatch_groups(const Kernel &kernel, std::initializer_list<const Buffer *> buffers, const void *push,
                       uint32_t push_bytes, uint32_t groups);
  // Makes writes from earlier dispatches visible to later ones.
  void barrier();
  // Ends the compute list, records a GPU timestamp named `name` (RenderingDevice::capture_timestamp)
  // and begins a new list. For profiling: read the times after the work has completed.
  void timestamp(const godot::String &name);
  // Stage marks (GpuClothSolver::read_stage_times): while on, stage() records a timestamp named
  // "nedo_stage:<tag>:<sequence>:<name>", ending the stage `name` (`tag`, without colons, tells
  // whose marks they are); off (the default), it does nothing.
  void set_stage_marks(bool on, const godot::String &tag) {
    stage_marks_ = on;
    stage_tag_ = tag;
  }
  void stage(const char *name);
  // Dispatch marks (profiling one kernel at a time): with stage marks on and `count` > 0, the
  // dispatches numbered [first, first + count) since the last "begin" stage are each ended by a mark
  // named after their kernel, the first opened by a mark "begin@<first>", and no stage is marked.
  void set_dispatch_window(uint32_t first, uint32_t count) {
    window_first_ = first;
    window_count_ = count;
  }
  // Dispatches recorded since the last "begin" stage (counted whether marking or not).
  [[nodiscard]] uint32_t dispatches_since_begin() const { return dispatch_index_; }

  // Gated region: until end_gate(), each dispatch is indirect and reads its group counts from the
  // next slot of `args` (an indirect-arguments buffer), starting at slot `first_slot`. A kernel
  // that writes either the full grid or zero groups into those slots switches the region on or off
  // on the GPU. Returns the number of slots used.
  void begin_gate(const Buffer &args, uint32_t first_slot);
  uint32_t end_gate();

  [[nodiscard]] bool is_dry_run() const { return grids_ != nullptr; }

private:
  void record(const Kernel &kernel, const std::vector<const Buffer *> &buffers,
              const std::vector<const Texture *> &images, const void *push, uint32_t push_bytes, uint32_t groups);

  Device &device_;
  int64_t list_ = -1;
  std::vector<uint32_t> *grids_ = nullptr;
  const Buffer *gate_args_ = nullptr;
  uint32_t gate_first_ = 0;
  uint32_t gate_used_ = 0;
  bool stage_marks_ = false;
  godot::String stage_tag_;
  uint32_t window_first_ = 0;
  uint32_t window_count_ = 0;
  uint32_t dispatch_index_ = 0;

  void mark(const godot::String &name);
};

} // namespace nedo::gpu
