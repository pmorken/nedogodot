#include "nedo_gpu_dat_demo.h"

#include <chrono>
#include <random>
#include <vector>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include "cloth_buffers.h"
#include "contact_buffers.h"
#include "contact_detection.h"
#include "dat_buffers.h"
#include "gpu_device.h"
#include "mesh_builders.h"

namespace godot {

struct NedoGpuDatDemo::State {
  nedo::ClothModel model;
  nedo::ContactFilter filter;
  nedo::DatParams params;
  std::unique_ptr<nedo::gpu::Device> device;
  // Device-owned buffers: destroyed before the device (declared after it).
  std::unique_ptr<nedo::gpu::ClothBuffers> cloth;
  std::unique_ptr<nedo::gpu::ContactBuffers> contacts;
  std::unique_ptr<nedo::gpu::DatBuffers> dat;
  std::unique_ptr<nedo::gpu::Buffer> current;
  std::unique_ptr<nedo::gpu::Buffer> next;
  std::unique_ptr<nedo::gpu::Buffer> proposed;
  std::vector<nedo::Vec3> positions;
  bool refresh = true;
  std::mt19937 rng{11};

  ~State() {
    proposed.reset();
    next.reset();
    current.reset();
    dat.reset();
    contacts.reset();
    cloth.reset();
  }
};

NedoGpuDatDemo::NedoGpuDatDemo() = default;
NedoGpuDatDemo::~NedoGpuDatDemo() = default;

void NedoGpuDatDemo::_bind_methods() {
  ClassDB::bind_method(D_METHOD("setup", "grid_size", "layers", "spacing"), &NedoGpuDatDemo::setup);
  ClassDB::bind_method(D_METHOD("reset"), &NedoGpuDatDemo::reset);
  ClassDB::bind_method(D_METHOD("step", "amplitude", "use_dat"), &NedoGpuDatDemo::step);
  ClassDB::bind_method(D_METHOD("get_faces"), &NedoGpuDatDemo::get_faces);
  ClassDB::bind_method(D_METHOD("get_vertex_count"), &NedoGpuDatDemo::get_vertex_count);
  ClassDB::bind_method(D_METHOD("get_last_error"), &NedoGpuDatDemo::get_last_error);
}

bool NedoGpuDatDemo::setup(int grid_size, int layers, float spacing) {
  state_.reset();
  if (grid_size < 3 || grid_size > 256 || layers < 1 || layers > 8 || !(spacing > 0.0F)) {
    last_error_ = "grid_size must be in [3, 256], layers in [1, 8] and spacing > 0";
    return false;
  }
  auto state = std::make_unique<State>();
  const nedo::Status status = nedo::make_layered_cloth(grid_size, 0.016F * static_cast<float>(grid_size - 1), layers,
                                                       spacing, 0.0F, 1, nedo::ClothMaterial{}, state->model);
  if (!status.ok()) {
    last_error_ = String::utf8(status.message().c_str());
    return false;
  }
  String error;
  state->device = nedo::gpu::Device::create_local(error);
  if (!state->device) {
    last_error_ = error;
    return false;
  }
  const nedo::ClothModel &model = state->model;
  const size_t n = model.vertex_count();
  state->filter = nedo::ContactFilter::build(model.faces, model.edges, n, 1);
  nedo::gpu::Device &device = *state->device;
  state->cloth = std::make_unique<nedo::gpu::ClothBuffers>(nedo::gpu::ClothBuffers::upload(device, model));
  state->contacts = std::make_unique<nedo::gpu::ContactBuffers>(
      nedo::gpu::ContactBuffers::create(device, model, &state->filter, state->params.query_radius, 1e-5F));
  state->dat = std::make_unique<nedo::gpu::DatBuffers>(nedo::gpu::DatBuffers::create(device, model));
  const auto bytes = static_cast<uint32_t>(n * sizeof(nedo::Vec3));
  state->current = std::make_unique<nedo::gpu::Buffer>(device, bytes);
  state->next = std::make_unique<nedo::gpu::Buffer>(device, bytes);
  state->proposed = std::make_unique<nedo::gpu::Buffer>(device, bytes);
  state_ = std::move(state);
  reset();
  last_error_ = String();
  return true;
}

void NedoGpuDatDemo::reset() {
  if (!state_) {
    return;
  }
  state_->positions = state_->model.rest;
  state_->current->upload(state_->positions.data(),
                          static_cast<uint32_t>(state_->positions.size() * sizeof(nedo::Vec3)));
  state_->refresh = true;
}

Dictionary NedoGpuDatDemo::step(float amplitude, bool use_dat) {
  Dictionary out;
  if (!state_) {
    last_error_ = "call setup() first";
    return out;
  }
  State &s = *state_;
  const size_t n = s.positions.size();
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::vector<nedo::Vec3> proposal = s.positions;
  for (size_t v = 0; v < n; ++v) {
    proposal[v] += amplitude * nedo::Vec3{unit(s.rng), unit(s.rng), unit(s.rng)} +
                   0.1F * (s.model.rest[v] - s.positions[v]); // keep the stack from drifting apart
  }
  const auto start = std::chrono::steady_clock::now();
  bool refreshed = false;
  if (use_dat) {
    s.proposed->upload(proposal.data(), static_cast<uint32_t>(n * sizeof(nedo::Vec3)));
    String error;
    bool ok = true;
    {
      nedo::gpu::Commands commands(*s.device);
      if (s.refresh) {
        ok = nedo::gpu::detect_contacts(*s.device, commands, *s.cloth, *s.contacts, *s.current, error);
        commands.barrier();
        refreshed = true;
      }
      ok = ok && nedo::gpu::dat_project(*s.device, commands, *s.cloth, *s.contacts, *s.dat, s.params, *s.proposed,
                                        *s.current, *s.next, error);
    }
    s.device->wait();
    if (!ok) {
      last_error_ = error;
      return out;
    }
    const nedo::DatResult result = s.dat->read_result();
    s.refresh = result.needs_refresh;
    s.positions = s.next->download_vec3(n);
    std::swap(s.current, s.next);
    uint32_t totals[2] = {};
    s.contacts->vt_offsets.download(&totals[0], sizeof(uint32_t), s.contacts->vertex_count * sizeof(uint32_t));
    s.contacts->ee_offsets.download(&totals[1], sizeof(uint32_t), s.contacts->edge_count * sizeof(uint32_t));
    out["pairs"] = static_cast<int64_t>(totals[0]) + static_cast<int64_t>(totals[1]);
    out["truncated"] = static_cast<int64_t>(result.truncated_vertices);
  } else {
    s.positions = proposal;
    s.current->upload(proposal.data(), static_cast<uint32_t>(n * sizeof(nedo::Vec3)));
    s.refresh = true; // DAT needs a fresh snapshot once it is back on
    out["pairs"] = 0;
    out["truncated"] = 0;
  }
  out["step_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  out["refreshed"] = refreshed;
  out["intersections"] = static_cast<int64_t>(nedo::count_intersections(s.positions, s.model.faces, s.model.edges));
  PackedVector3Array positions;
  positions.resize(static_cast<int64_t>(n));
  for (size_t v = 0; v < n; ++v) {
    positions.set(static_cast<int64_t>(v), Vector3(s.positions[v].x, s.positions[v].y, s.positions[v].z));
  }
  out["positions"] = positions;
  // Area-weighted vertex normals for shading (cross(a - c, a - b) as NedoCloth3D, matching Godot's
  // clockwise front faces).
  std::vector<nedo::Vec3> normals(n);
  for (const auto &f : s.model.faces) {
    const nedo::Vec3 &a = s.positions[static_cast<size_t>(f[0])];
    const nedo::Vec3 face_normal =
        nedo::cross(a - s.positions[static_cast<size_t>(f[2])], a - s.positions[static_cast<size_t>(f[1])]);
    for (const int32_t v : f) {
      normals[static_cast<size_t>(v)] += face_normal;
    }
  }
  PackedVector3Array normal_array;
  normal_array.resize(static_cast<int64_t>(n));
  for (size_t v = 0; v < n; ++v) {
    const nedo::Vec3 direction = nedo::normalized(normals[v]);
    normal_array.set(static_cast<int64_t>(v), Vector3(direction.x, direction.y, direction.z));
  }
  out["normals"] = normal_array;
  return out;
}

PackedInt32Array NedoGpuDatDemo::get_faces() const {
  PackedInt32Array faces;
  if (state_) {
    for (const auto &f : state_->model.faces) {
      faces.push_back(f[0]);
      faces.push_back(f[1]);
      faces.push_back(f[2]);
    }
  }
  return faces;
}

int NedoGpuDatDemo::get_vertex_count() const { return state_ ? static_cast<int>(state_->model.vertex_count()) : 0; }

} // namespace godot
