#include "gpu_solver.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels.h"

namespace nedo::gpu {

namespace {

constexpr int kMaxInitialProjections = 8;         // as ClothSolver (upstream Solver.prepare)
constexpr uint64_t kMaxContactBytes = 1ULL << 30; // pair capacity memory limit per cloth
constexpr uint64_t kBytesPerPair = 72;            // rows (8) + incidence (16) + contact slots (48)

enum GateMode : uint32_t {
  kForce = 0,
  kAfterProject = 1,
  kFirstAttempt = 2,
  kNextAttempt = 3,
  kStats = 4,
  kClear = 5,
};

struct GatePush {
  uint32_t mode;
  uint32_t refresh_first;
  uint32_t refresh_count;
  uint32_t project_first;
  uint32_t project_count;
  uint32_t vertex_count;
  uint32_t edge_count;
  uint32_t planes_first;
  uint32_t planes_count;
  uint32_t pad[3];
};
static_assert(sizeof(GatePush) == 48, "must match solver_gate.glsl");

enum BodiesMode : uint32_t {
  kBodiesBegin = 0,
  kBodiesReset = 1,
  kBodiesMin = 2,
  kBodiesApply = 3,
  kBodiesPose = 4,
  kBodiesStats = 5,
  kBodiesStatsCount = 6,
  kBodiesNodesFit = 7,
  kBodiesCopy = 8,
};

struct BodiesPush {
  uint32_t mode;
  uint32_t body_count;
  uint32_t vertex_count;
  uint32_t first_vertex;
  uint32_t collider_count;
  float refresh_radius;
  uint32_t node_count;
  uint32_t pad;
};
static_assert(sizeof(BodiesPush) == 32, "must match dat_bodies.glsl");

constexpr uint32_t kBodyStateFloats = 36;  // 9 vec4
constexpr uint32_t kBodyTargetFloats = 20; // 5 vec4
constexpr uint32_t kAdmissionInterval = 5; // steps between checks of a collider waiting to join DAT

void put_pose(std::vector<float> &out, size_t at, const RigidTransform &pose) {
  for (size_t k = 0; k < 3; ++k) {
    out[at + 4 * k] = pose.basis[k].x;
    out[at + 4 * k + 1] = pose.basis[k].y;
    out[at + 4 * k + 2] = pose.basis[k].z;
  }
  out[at + 12] = pose.origin.x;
  out[at + 13] = pose.origin.y;
  out[at + 14] = pose.origin.z;
}

RigidTransform get_pose(const std::vector<float> &in, size_t at) {
  RigidTransform pose;
  for (size_t k = 0; k < 3; ++k) {
    pose.basis[k] = {in[at + 4 * k], in[at + 4 * k + 1], in[at + 4 * k + 2]};
  }
  pose.origin = {in[at + 12], in[at + 13], in[at + 14]};
  return pose;
}

struct CountPush {
  uint32_t count;
  uint32_t value;
  uint32_t pad[2];
};

struct FinishPush {
  uint32_t vertex_count;
  float dt;
  uint32_t pad[2];
};

Buffer vec3_buffer(Device &device, uint32_t count) { return {device, static_cast<uint32_t>(count * sizeof(Vec3))}; }

} // namespace

GpuStepStats GpuStepStats::from_words(const uint32_t *words) {
  GpuStepStats s;
  s.detections = words[0];
  s.truncated_vertices = words[1];
  s.vt_pairs = words[2];
  s.ee_pairs = words[3];
  s.overflow = words[4] != 0;
  s.total_detections = words[5];
  s.held_bodies = words[6];
  s.iterations_run = words[7];
  std::memcpy(&s.max_speed, &words[8], sizeof(float));
  return s;
}

GpuClothSolver::GpuClothSolver(std::shared_ptr<Device> device, const ClothModel &model, const PhysicsParams &physics,
                               const SolverConfig &config)
    : device_(std::move(device)), model_(model), physics_(physics), config_(config),
      filter_(build_contact_filter(model, config, physics)), query_vertices_(contact_query_vertices(model)),
      n_(static_cast<uint32_t>(model.vertex_count())) {
  for (size_t v = 0; v < model_.pinned.size(); ++v) {
    if (model_.pinned[v] != 0) {
      pin_indices_.push_back(static_cast<int32_t>(v));
    }
  }
}

GpuClothSolver::~GpuClothSolver() = default;

std::unique_ptr<GpuClothSolver> GpuClothSolver::create(std::shared_ptr<Device> device, const ClothModel &model,
                                                       const NetworkWeights &weights, const PhysicsParams &physics,
                                                       const SolverConfig &config, godot::String &error,
                                                       uint32_t pairs_per_owner) {
  if (!device) {
    error = "GpuClothSolver: no device";
    return nullptr;
  }
  std::unique_ptr<GpuClothSolver> s(new GpuClothSolver(std::move(device), model, physics, config));
  s->pairs_per_owner_ = std::max<uint32_t>(pairs_per_owner, 1);
  Device &d = *s->device_;
  if (!Network::upload(d, weights, s->network_, error)) {
    return nullptr;
  }
  const uint32_t n = s->n_;
  s->network_state_ = std::make_unique<NetworkState>(NetworkState::create(d, s->network_, n));
  s->cloth_ = std::make_unique<ClothBuffers>(ClothBuffers::upload(d, model));
  s->dat_ = std::make_unique<DatBuffers>(DatBuffers::create(d, model));

  const MeshGraph graph = MeshGraph::from_edges(model.network_edges(), model.vertex_count());
  s->row_ptr_ = Buffer::from_ints(d, graph.row_ptr);
  s->neighbors_ = Buffer::from_ints(d, graph.neighbors);
  s->pinned_ = Buffer::from_ints(d, std::vector<int32_t>(model.pinned.begin(), model.pinned.end()));
  std::vector<int32_t> slots(n, -1);
  for (size_t p = 0; p < s->pin_indices_.size(); ++p) {
    slots[static_cast<size_t>(s->pin_indices_[p])] = static_cast<int32_t>(p);
  }
  s->pin_slot_ = Buffer::from_ints(d, slots);
  s->no_pin_slot_ = Buffer::from_ints(d, std::vector<int32_t>(n, -1));
  s->pin_targets_ = vec3_buffer(d, static_cast<uint32_t>(s->pin_indices_.size()));

  for (Buffer *b : {&s->positions_, &s->velocity_, &s->previous_velocity_, &s->inertial_, &s->target_, &s->candidate_,
                    &s->proposal_, &s->projected_, &s->gradient_, &s->update_, &s->snapshot_source_}) {
    *b = vec3_buffer(d, n);
  }
  s->vertex_capacity_ = n;
  s->body_scratch_ = Buffer(d, 2 * sizeof(uint32_t));
  s->control_ = Buffer(d, 4 * sizeof(uint32_t));
  s->stats_ = Buffer(d, kStatsWords * sizeof(uint32_t));
  if (!s->allocate_contacts(error)) {
    return nullptr;
  }
  s->reset(model.rest, std::vector<Vec3>(model.vertex_count()));
  return s;
}

bool GpuClothSolver::allocate_contacts(godot::String &error) {
  device_->retire(std::move(contacts_));
  device_->retire(std::move(dat_));
  if (bodies_.empty()) {
    contacts_ = std::make_unique<ContactBuffers>(
        ContactBuffers::create(*device_, model_, &filter_, config_.dat.query_radius, physics_.edge_epsilon,
                               pairs_per_owner_, model_.is_volumetric() ? &query_vertices_ : nullptr));
    dat_ = std::make_unique<DatBuffers>(DatBuffers::create(*device_, model_));
  } else {
    // Counts only: the contact buffers read the contact mesh's faces and edges.
    ClothModel shape;
    shape.rest.resize(contact_mesh_.vertex_count);
    shape.faces = contact_mesh_.faces;
    shape.edges = contact_mesh_.edges;
    contacts_ = std::make_unique<ContactBuffers>(ContactBuffers::create(*device_, shape, &filter_,
                                                                        config_.dat.query_radius, physics_.edge_epsilon,
                                                                        pairs_per_owner_, nullptr, &contact_mesh_));
    dat_ = std::make_unique<DatBuffers>(DatBuffers::create(*device_, shape));
  }
  return build_gates(error);
}

uint64_t GpuClothSolver::contact_bytes() const {
  return contacts_ ? kBytesPerPair * (static_cast<uint64_t>(contacts_->vt_capacity) + contacts_->ee_capacity) : 0;
}

bool GpuClothSolver::grow_contacts(const GpuStepStats &stats) {
  const auto needed = [](uint32_t pairs, uint32_t owners) {
    return owners == 0 ? 0U : static_cast<uint32_t>(std::ceil(1.25 * pairs / owners));
  };
  const uint32_t next = std::max({2 * pairs_per_owner_, needed(stats.vt_pairs, contacts_->vertex_count),
                                  needed(stats.ee_pairs, contacts_->edge_count)});
  const uint64_t bytes =
      kBytesPerPair * next * (static_cast<uint64_t>(contacts_->vertex_count) + contacts_->edge_count);
  if (bytes > kMaxContactBytes) {
    return false;
  }
  pairs_per_owner_ = next;
  godot::String error;
  if (!allocate_contacts(error)) {
    return false;
  }
  force_detect_ = true;
  return true;
}

// The gated regions' full grids come from a dry run of the same recording functions.
bool GpuClothSolver::build_gates(godot::String &error) {
  std::vector<uint32_t> grids;
  {
    Commands dry(*device_, &grids);
    dry.begin_gate(device_->placeholder(), 0);
    if (!detect_contacts(*device_, dry, contact_cloth(), *contacts_, candidate_, error)) {
      return false;
    }
    refresh_slots_ = dry.end_gate();
    dry.begin_gate(device_->placeholder(), refresh_slots_);
    if (!project(dry, target_, error) || !accept(dry, projected_, false, error)) {
      return false;
    }
    project_slots_ = dry.end_gate();
    planes_slots_ = 0;
    gated_planes_shapes_ = 0;
    if (!bodies_.empty() && collider_count_ > 0) {
      BodyPlaneBuffers body;
      body.shapes = collider_count_;
      body.points = &body_points_;
      body.displacement = &body_displacement_;
      body.normals = &body_normals_;
      dry.begin_gate(device_->placeholder(), refresh_slots_ + project_slots_);
      if (!body_planes(*device_, dry, n_, candidate_, colliders_, body, error, &mesh_data_)) {
        return false;
      }
      planes_slots_ = dry.end_gate();
      gated_planes_shapes_ = collider_count_;
    }
  }
  replace(gate_base_, Buffer(*device_, static_cast<uint32_t>(grids.size() * sizeof(uint32_t)), grids.data()));
  replace(gate_args_, Buffer(*device_, static_cast<uint32_t>(grids.size() * sizeof(uint32_t)), nullptr, true));
  return true;
}

void GpuClothSolver::reset(const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity) {
  const auto bytes = static_cast<uint32_t>(n_ * sizeof(Vec3));
  bodies_.clear(); // the copies start over (the next step rebuilds the contact buffers)
  deforming_vertices_ = 0;
  body_nodes_for_.clear();
  bodies_changed_ = body_vertices_ > 0; // the contact layout has their vertices: rebuild it
  pending_reference_.clear();
  positions_.upload(positions.data(), bytes);
  velocity_.upload(velocity.data(), bytes);
  previous_velocity_.upload(velocity.data(), bytes);
  network_state_->set_history(History::zeros(n_, network_.initial_scale));
  has_snapshot_ = false;
  force_detect_ = false;
  detect_from_source_ = false;
}

void GpuClothSolver::set_model(const ClothModel &model) {
  model_ = model;
  replace(cloth_, std::make_unique<ClothBuffers>(ClothBuffers::upload(*device_, model)));
}

SolverState GpuClothSolver::state() const {
  SolverState s;
  s.positions = positions_.download_vec3(n_);
  s.velocity = velocity_.download_vec3(n_);
  s.previous_velocity = previous_velocity_.download_vec3(n_);
  s.history = network_state_->history();
  if (has_snapshot_ && !force_detect_) {
    s.snapshot_reference = contacts_->reference.download_vec3(contact_vertex_count());
  }
  return s;
}

std::vector<Vec3> GpuClothSolver::positions() const { return positions_.download_vec3(n_); }

std::vector<Vec3> GpuClothSolver::dat_body_positions() const {
  std::vector<Vec3> out(body_vertices_);
  if (!out.empty()) {
    candidate_.download(out.data(), static_cast<uint32_t>(out.size() * sizeof(Vec3)),
                        static_cast<uint32_t>(n_ * sizeof(Vec3)));
  }
  return out;
}

GpuStepStats GpuClothSolver::read_stats() const {
  uint32_t words[kStatsWords] = {};
  stats_.download(words, sizeof(words));
  return GpuStepStats::from_words(words);
}

void GpuClothSolver::set_state(const SolverState &state) {
  const auto bytes = static_cast<uint32_t>(n_ * sizeof(Vec3));
  bodies_.clear(); // as ClothSolver::set_state: the copies start over
  deforming_vertices_ = 0;
  body_nodes_for_.clear();
  bodies_changed_ = body_vertices_ > 0; // the contact layout has their vertices: rebuild it
  pending_reference_.clear();
  positions_.upload(state.positions.data(), bytes);
  velocity_.upload(state.velocity.data(), bytes);
  const std::vector<Vec3> &previous = state.previous_velocity.empty() ? state.velocity : state.previous_velocity;
  previous_velocity_.upload(previous.data(), bytes);
  network_state_->set_history(state.history.last_gradient.empty() ? History::zeros(n_, network_.initial_scale)
                                                                  : state.history);
  if (state.snapshot_reference.size() > n_) {
    pending_reference_ = state.snapshot_reference; // restored if the next step has the same bodies
    has_snapshot_ = false;
    force_detect_ = false;
    detect_from_source_ = false;
  } else if (state.snapshot_reference.empty()) {
    has_snapshot_ = false;
    force_detect_ = false;
    detect_from_source_ = false;
  } else {
    snapshot_source_.upload(state.snapshot_reference.data(), bytes);
    force_detect_ = true;
    detect_from_source_ = true;
  }
}

void GpuClothSolver::ensure_colliders(const StepControl &control) {
  const std::vector<Collider> *colliders = control.colliders;
  collider_count_ = colliders != nullptr ? static_cast<uint32_t>(colliders->size()) : 0;
  if (collider_count_ == 0) {
    return;
  }
  if (collider_count_ > collider_capacity_) {
    collider_capacity_ = collider_count_;
    replace(colliders_, Buffer(*device_, static_cast<uint32_t>(collider_capacity_ * kColliderFloats * sizeof(float))));
    replace(body_points_, vec3_buffer(*device_, n_ * collider_capacity_));
    replace(body_displacement_, vec3_buffer(*device_, n_ * collider_capacity_));
    replace(body_normals_, vec3_buffer(*device_, n_ * collider_capacity_));
  }
  if (!mesh_pool_.matches(*colliders)) {
    mesh_pool_ = MeshPool::build(*colliders);
    replace(mesh_data_, mesh_pool_.data.empty() ? Buffer() : Buffer::from_floats(*device_, mesh_pool_.data));
  } else {
    // Deforming meshes: a new tick's motion refreshes only their nodes and vertices.
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    mesh_pool_.update_motions(*colliders, ranges);
    for (const auto &[begin, end] : ranges) {
      constexpr uint32_t kVec4 = 4 * sizeof(float);
      mesh_data_.upload(&mesh_pool_.data[4 * static_cast<size_t>(begin)], (end - begin) * kVec4, begin * kVec4);
    }
  }
  // Colliders waiting to join DAT (they cross the cloth) exert no contact until they do.
  const std::vector<Collider> *posed = colliders;
  std::vector<Collider> inert;
  for (size_t c = 0; c < colliders->size(); ++c) {
    const int body = (*colliders)[c].dat_body;
    if (body >= 0 && (static_cast<size_t>(body) >= body_slots_.size() || body_slots_[static_cast<size_t>(body)] < 0)) {
      if (inert.empty()) {
        inert = *colliders;
        posed = &inert;
      }
      make_inert(inert[c]);
    }
  }
  const std::vector<float> packed = pack_colliders(*posed, &mesh_pool_);
  colliders_.upload(packed.data(), static_cast<uint32_t>(packed.size() * sizeof(float)));
  std::vector<int32_t> links(collider_count_, -1);
  for (size_t c = 0; c < colliders->size(); ++c) {
    const int body = (*colliders)[c].dat_body;
    links[c] =
        body >= 0 && static_cast<size_t>(body) < body_slots_.size() ? body_slots_[static_cast<size_t>(body)] : -1;
  }
  if (collider_body_.size() < links.size() * sizeof(int32_t)) {
    replace(collider_body_, Buffer::from_ints(*device_, links));
  } else {
    collider_body_.upload(links.data(), static_cast<uint32_t>(links.size() * sizeof(int32_t)));
  }
  layout_body_refit(*colliders, links);
}

void GpuClothSolver::layout_body_refit(const std::vector<Collider> &colliders, const std::vector<int32_t> &links) {
  // Each deforming body's pool entry (that of its collider, whose mesh is the body's surface).
  body_headers_.assign(bodies_.size(), -1);
  std::vector<const MeshPool::Moving *> entries(bodies_.size(), nullptr);
  for (size_t c = 0; c < colliders.size(); ++c) {
    const int32_t b = links[c];
    if (b < 0 || !bodies_[static_cast<size_t>(b)].motion ||
        colliders[c].mesh != bodies_[static_cast<size_t>(b)].surface) {
      continue;
    }
    const int64_t header = mesh_pool_.moving_header(colliders[c]);
    for (const MeshPool::Moving &m : mesh_pool_.moving) {
      if (static_cast<int64_t>(m.header) == header) {
        body_headers_[static_cast<size_t>(b)] = header;
        entries[static_cast<size_t>(b)] = &m;
      }
    }
  }
  std::vector<std::pair<int64_t, const ColliderMesh *>> layout;
  for (size_t b = 0; b < bodies_.size(); ++b) {
    layout.emplace_back(body_headers_[b], entries[b] != nullptr ? entries[b]->mesh.get() : nullptr);
  }
  if (layout == body_nodes_for_) {
    return;
  }
  body_nodes_for_ = layout;
  // The refit's node entries: every deforming body's BVH nodes with the faces under each (faces are
  // in leaf order and nodes depth-first, so a node's faces are a contiguous range).
  std::vector<int32_t> rows;
  for (size_t b = 0; b < bodies_.size(); ++b) {
    if (entries[b] == nullptr) {
      continue;
    }
    const MeshPool::Moving &m = *entries[b];
    const ColliderMesh &mesh = *m.mesh;
    std::vector<std::pair<int32_t, int32_t>> range(mesh.nodes.size()); // [first, end) faces
    for (size_t i = mesh.nodes.size(); i-- > 0;) {
      const ColliderMesh::Node &node = mesh.nodes[i];
      if (node.count > 0) {
        range[i] = {node.index, node.index + node.count};
      } else {
        const auto &left = range[i + 1];
        const auto &right = range[static_cast<size_t>(node.index)];
        range[i] = {std::min(left.first, right.first), std::max(left.second, right.second)};
      }
    }
    for (size_t i = 0; i < mesh.nodes.size(); ++i) {
      rows.insert(rows.end(), {static_cast<int32_t>(m.dynamic_begin + 2 * i),
                               static_cast<int32_t>(m.dynamic_end) + 2 * range[i].first,
                               range[i].second - range[i].first, static_cast<int32_t>(bodies_[b].first)});
    }
  }
  node_count_ = static_cast<uint32_t>(rows.size() / 4);
  replace(body_nodes_, node_count_ == 0 ? Buffer() : Buffer::from_ints(*device_, rows));
}

void GpuClothSolver::ensure_vertex_capacity(uint32_t count) {
  if (count <= vertex_capacity_) {
    return;
  }
  const uint32_t capacity = std::max(count, vertex_capacity_ + vertex_capacity_ / 2);
  godot::String error;
  const Kernel *copy = device_->kernel("copy_uint", error);
  {
    Commands commands(*device_);
    for (Buffer *b : {&positions_, &candidate_, &projected_, &proposal_, &target_, &inertial_, &snapshot_source_}) {
      Buffer grown = vec3_buffer(*device_, capacity);
      const CountPush push{3 * vertex_capacity_, 0, {0, 0}};
      if (copy != nullptr) {
        commands.dispatch(*copy, {b, &grown}, &push, sizeof(push), 3 * vertex_capacity_);
      }
      replace(*b, std::move(grown));
    }
  }
  vertex_capacity_ = capacity;
}

bool GpuClothSolver::sync_bodies(const std::vector<DatBody> *bodies, godot::String &error) {
  // A new collider is checked against the cloth's positions (read back: a stall, while one waits).
  std::vector<Vec3> cloth_positions;
  bool have_positions = false;
  waiting_bodies_ = 0;
  admitted_ = admit_dat_bodies(
      bodies,
      [&](const DatBody &in) {
        return std::any_of(bodies_.begin(), bodies_.end(),
                           [&](const BodySlot &o) { return o.key == in.key && o.mesh == in.mesh; });
      },
      [&]() -> const std::vector<Vec3> & {
        if (!have_positions) {
          cloth_positions = positions_.download_vec3(n_);
          have_positions = true;
        }
        return cloth_positions;
      },
      model_, body_slots_, waiting_bodies_, admission_countdown_ == 0);
  // While a collider waits, check again every kAdmissionInterval steps (each check reads back).
  if (waiting_bodies_ == 0) {
    admission_countdown_ = 0;
  } else {
    admission_countdown_ = admission_countdown_ == 0 ? kAdmissionInterval - 1 : admission_countdown_ - 1;
  }
  const size_t count = admitted_.size();
  bool same = !bodies_changed_ && count == bodies_.size();
  bodies_changed_ = false;
  for (size_t b = 0; same && b < count; ++b) {
    same = admitted_[b]->key == bodies_[b].key && admitted_[b]->mesh == bodies_[b].mesh;
  }
  if (!same) {
    ++body_set_changes_;
    // Where each remaining copy is (a stall: the set changes rarely). A deforming copy's vertices:
    // where it is (candidate) and its last target (proposal).
    std::vector<float> old_state;
    std::vector<Vec3> old_copies;
    std::vector<Vec3> old_targets;
    if (!bodies_.empty()) {
      old_state.resize(bodies_.size() * kBodyStateFloats);
      body_state_.download(old_state.data(), static_cast<uint32_t>(old_state.size() * sizeof(float)));
      if (deforming_vertices_ > 0) {
        old_copies.resize(deforming_vertices_);
        old_targets.resize(deforming_vertices_);
        const auto bytes = static_cast<uint32_t>(deforming_vertices_ * sizeof(Vec3));
        const auto offset = static_cast<uint32_t>(n_ * sizeof(Vec3));
        candidate_.download(old_copies.data(), bytes, offset);
        proposal_.download(old_targets.data(), bytes, offset);
      }
    }
    std::vector<BodySlot> next(count);
    std::vector<DatBodyState> states(count);
    std::vector<float> state(std::max<size_t>(count, 1) * kBodyStateFloats, 0.0F);
    std::vector<Vec3> local;
    std::vector<Vec3> local_to;
    std::vector<int32_t> index;
    std::vector<Vec3> world;
    uint32_t first = 0;
    deforming_vertices_ = 0;
    for (size_t b = 0; b < count; ++b) {
      const DatBody &in = *admitted_[b];
      next[b] = {in.key, in.mesh, first, in.motion, in.surface};
      const size_t vertex_count = in.mesh->vertices.size();
      int old = -1;
      for (size_t o = 0; o < bodies_.size(); ++o) {
        if (bodies_[o].key == in.key && bodies_[o].mesh == in.mesh) {
          old = static_cast<int>(o);
        }
      }
      if (in.deforming()) {
        // Placed where it is with reached = 1: BEGIN then takes it from the proposal buffer.
        state[b * kBodyStateFloats + 32] = 1.0F;
        for (size_t v = 0; v < vertex_count; ++v) {
          local.push_back(in.motion->from[v]);
          local_to.push_back(in.motion->to[v]);
          index.push_back(static_cast<int32_t>(b));
          if (old >= 0) {
            const BodySlot &o = bodies_[static_cast<size_t>(old)];
            const bool reached = old_state[static_cast<size_t>(old) * kBodyStateFloats + 32] >= 1.0F;
            world.push_back((reached ? old_targets : old_copies)[o.first + v]);
          } else {
            world.push_back(in.start_vertex(v));
          }
        }
        deforming_vertices_ += static_cast<uint32_t>(vertex_count);
      } else {
        RigidTransform start = in.start;
        RigidTransform target = in.start;
        float reached = 1.0F;
        if (old >= 0) {
          start = get_pose(old_state, static_cast<size_t>(old) * kBodyStateFloats);
          target = get_pose(old_state, static_cast<size_t>(old) * kBodyStateFloats + 16);
          reached = old_state[static_cast<size_t>(old) * kBodyStateFloats + 32];
        }
        put_pose(state, b * kBodyStateFloats, start);
        put_pose(state, b * kBodyStateFloats + 16, target);
        state[b * kBodyStateFloats + 32] = reached;
        const RigidTransform now = lerp_pose(start, target, reached);
        for (const Vec3 &p : in.mesh->vertices) {
          local.push_back(p);
          local_to.push_back(p);
          index.push_back(static_cast<int32_t>(b));
          world.push_back(now.apply(p));
        }
      }
      states[b].mesh = in.mesh;
      states[b].target = in.target;
      states[b].first_vertex = first;
      first += static_cast<uint32_t>(vertex_count);
    }
    bodies_ = std::move(next);
    body_vertices_ = first;
    body_nodes_for_.clear(); // ensure_colliders lays out the refit again
    if (!bodies_.empty()) {
      contact_mesh_ = ContactMesh::build(model_.rest, model_.faces, model_.edges,
                                         model_.is_volumetric() ? &query_vertices_ : nullptr, states);
      ensure_vertex_capacity(contact_vertex_count());
      const auto vec3_bytes = [](size_t n) { return static_cast<uint32_t>(n * sizeof(Vec3)); };
      positions_.upload(world.data(), vec3_bytes(world.size()), vec3_bytes(n_));
      candidate_.upload(world.data(), vec3_bytes(world.size()), vec3_bytes(n_));
      proposal_.upload(world.data(), vec3_bytes(world.size()), vec3_bytes(n_));
      replace(body_local_, Buffer(*device_, vec3_bytes(local.size()), local.data()));
      replace(body_local_to_, Buffer(*device_, vec3_bytes(local_to.size()), local_to.data()));
      replace(body_index_, Buffer::from_ints(*device_, index));
      replace(body_state_, Buffer::from_floats(*device_, state));
      replace(body_targets_,
              Buffer(*device_, static_cast<uint32_t>(bodies_.size() * kBodyTargetFloats * sizeof(float))));
      replace(body_scratch_, Buffer(*device_, static_cast<uint32_t>(bodies_.size() * 2 * sizeof(uint32_t))));
      replace(contact_cloth_, std::make_unique<ClothBuffers>());
      contact_cloth_->vertex_count = contact_vertex_count();
      contact_cloth_->face_count = static_cast<uint32_t>(contact_mesh_.faces.size());
      std::vector<int32_t> flat_faces;
      for (const auto &f : contact_mesh_.faces) {
        flat_faces.insert(flat_faces.end(), f.begin(), f.end());
      }
      std::vector<int32_t> flat_edges;
      for (const auto &e : contact_mesh_.edges) {
        flat_edges.insert(flat_edges.end(), e.begin(), e.end());
      }
      contact_cloth_->faces = Buffer::from_ints(*device_, flat_faces);
      contact_cloth_->edges = Buffer::from_ints(*device_, flat_edges);
    } else {
      contact_mesh_ = ContactMesh{};
      device_->retire(std::move(contact_cloth_));
    }
    if (!allocate_contacts(error)) {
      return false;
    }
    has_snapshot_ = false;
    force_detect_ = false;
    detect_from_source_ = false;
    if (!pending_reference_.empty() && pending_reference_.size() == contact_vertex_count()) {
      snapshot_source_.upload(pending_reference_.data(),
                              static_cast<uint32_t>(pending_reference_.size() * sizeof(Vec3)));
      has_snapshot_ = true;
      force_detect_ = true;
      detect_from_source_ = true;
    }
    pending_reference_.clear();
  }
  return true;
}

bool GpuClothSolver::upload_body_targets(godot::String &error) {
  if (bodies_.empty()) {
    return true;
  }
  if (gated_planes_shapes_ != collider_count_ && !build_gates(error)) { // the planes region's grid
    return false;
  }
  body_targets_data_.assign(bodies_.size() * kBodyTargetFloats, 0.0F);
  for (size_t b = 0; b < bodies_.size(); ++b) {
    const DatBody &in = *admitted_[b];
    BodySlot &slot = bodies_[b];
    const size_t at = b * kBodyTargetFloats;
    put_pose(body_targets_data_, at, in.target);
    const int64_t header = b < body_headers_.size() ? body_headers_[b] : -1;
    if (!in.deforming() || header < 0) {
      continue;
    }
    body_targets_data_[at + 16] = in.motion_end;
    body_targets_data_[at + 17] = 1.0F;
    const auto bits = [](uint32_t u) {
      float f = 0.0F;
      std::memcpy(&f, &u, sizeof(f));
      return f;
    };
    body_targets_data_[at + 18] = bits(static_cast<uint32_t>(header));
    body_targets_data_[at + 19] = bits(slot.first);
    if (slot.motion != in.motion) {
      // A new tick's motion: its vertices' start and end (local).
      slot.motion = in.motion;
      const auto bytes = static_cast<uint32_t>(in.motion->from.size() * sizeof(Vec3));
      const auto offset = static_cast<uint32_t>(slot.first * sizeof(Vec3));
      body_local_.upload(in.motion->from.data(), bytes, offset);
      body_local_to_.upload(in.motion->to.data(), bytes, offset);
    }
  }
  body_targets_.upload(body_targets_data_.data(), static_cast<uint32_t>(body_targets_data_.size() * sizeof(float)));
  return true;
}

bool GpuClothSolver::bodies_kernel(Commands &commands, uint32_t mode, const std::vector<const Buffer *> &buffers,
                                   uint32_t elements, godot::String &error) {
  const Kernel *kernel = device_->kernel("dat_bodies", error);
  if (kernel == nullptr) {
    return false;
  }
  // Bindings 0-4 are the bodies' own buffers; `buffers` fills 5-12 (placeholders for the rest);
  // 13-16 are the mesh pool and the deforming bodies' buffers.
  const Buffer &none = device_->placeholder();
  std::vector<const Buffer *> all = {&body_local_, &body_index_, &body_targets_, &body_state_, &body_scratch_};
  for (size_t i = 0; i < 8; ++i) {
    all.push_back(i < buffers.size() && buffers[i] != nullptr ? buffers[i] : &none);
  }
  for (const Buffer *b : {&mesh_data_, &body_local_to_, &body_nodes_}) {
    all.push_back(b->valid() && b->size() > 0 ? b : &none);
  }
  const BodiesPush push{mode,
                        static_cast<uint32_t>(bodies_.size()),
                        body_vertices_,
                        n_,
                        collider_count_,
                        config_.dat.budget_radius() * (1.0F - 1e-6F),
                        node_count_,
                        0};
  commands.dispatch(*kernel, all, &push, sizeof(push), elements);
  return true;
}

bool GpuClothSolver::upload_attachments(const StepControl &control) {
  const Attachments *springs = control.attachments;
  if (springs == nullptr || springs->empty()) {
    return false;
  }
  if (attach_scratch_.size() != n_) {
    attach_scratch_.assign(n_, -1);
    replace(attach_slot_, Buffer::from_ints(*device_, attach_scratch_));
    attach_uploaded_.clear();
  }
  pack_attachments(*springs, attach_scratch_, attach_vertices_, attach_packed_);
  if (attach_vertices_ != attach_uploaded_) {
    // Clear the old slots, set the new ones (a grab or release: rare).
    std::vector<int32_t> slots(n_, -1);
    for (size_t i = 0; i < attach_vertices_.size(); ++i) {
      slots[static_cast<size_t>(attach_vertices_[i])] = static_cast<int32_t>(i);
    }
    attach_slot_.upload(slots.data(), static_cast<uint32_t>(slots.size() * sizeof(int32_t)));
    attach_uploaded_ = attach_vertices_;
  }
  const auto count = static_cast<uint32_t>(attach_vertices_.size());
  if (count > attach_capacity_) {
    attach_capacity_ = std::max(count, 2 * attach_capacity_);
    replace(attach_data_, Buffer(*device_, attach_capacity_ * 8 * static_cast<uint32_t>(sizeof(float))));
  }
  attach_data_.upload(attach_packed_.data(), static_cast<uint32_t>(attach_packed_.size() * sizeof(float)));
  return true;
}

bool GpuClothSolver::gate(Commands &commands, uint32_t mode, godot::String &error) {
  const Kernel *kernel = device_->kernel("solver_gate", error);
  if (kernel == nullptr) {
    return false;
  }
  const GatePush push{mode,
                      0,
                      refresh_slots_,
                      refresh_slots_,
                      project_slots_,
                      contacts_->vertex_count,
                      contacts_->edge_count,
                      refresh_slots_ + project_slots_,
                      planes_slots_,
                      {0, 0, 0}};
  commands.dispatch_groups(*kernel,
                           {&dat_->result, &control_, &stats_, &contacts_->status, &contacts_->vt_offsets,
                            &contacts_->ee_offsets, &gate_base_, &gate_args_},
                           &push, sizeof(push), 1);
  return true;
}

void GpuClothSolver::mark(Commands &commands, const char *stage) {
  if (stage_tag_.is_empty()) {
    stage_tag_ = godot::String::num_uint64(reinterpret_cast<uintptr_t>(this), 16);
  }
  commands.set_stage_marks(profiling_, stage_tag_);
  commands.set_dispatch_window(window_first_, profiling_ ? window_count_ : 0);
  commands.stage(stage);
}

std::vector<std::pair<std::string, double>> GpuClothSolver::read_stage_times(int *steps, int *window,
                                                                             std::vector<int> *calls) const {
  godot::RenderingDevice *rd = device_->rd();
  std::vector<std::pair<std::string, double>> totals;
  bool have_previous = false;
  uint64_t previous = 0;
  int begun = 0;
  const godot::String prefix = godot::String("nedo_stage:") + stage_tag_ + ":";
  const uint32_t count = rd->get_captured_timestamps_count();
  for (uint32_t i = 0; i < count; ++i) {
    const godot::String name = rd->get_captured_timestamp_name(i);
    if (stage_tag_.is_empty() || !name.begins_with(prefix)) {
      continue;
    }
    const uint64_t time = rd->get_captured_timestamp_gpu_time(i);
    const std::string stage = name.get_slice(":", 3).utf8().get_data();
    const bool begin = stage.rfind("begin", 0) == 0;
    begun += begin ? 1 : 0;
    if (begin && window != nullptr) {
      *window = stage.size() > 6 ? std::stoi(stage.substr(6)) : -1; // "begin@<first>"
    }
    if (have_previous && !begin) {
      const double ms = static_cast<double>(time - previous) / 1.0e6; // nanoseconds
      auto found = std::find_if(totals.begin(), totals.end(), [&](const auto &t) { return t.first == stage; });
      if (found == totals.end()) {
        totals.emplace_back(stage, ms);
        if (calls != nullptr) {
          calls->push_back(1);
        }
      } else {
        found->second += ms;
        if (calls != nullptr) {
          ++(*calls)[found - totals.begin()];
        }
      }
    }
    previous = time;
    have_previous = true;
  }
  if (steps != nullptr) {
    *steps = begun;
  }
  return totals;
}

bool GpuClothSolver::detect_gated(Commands &commands, const Buffer &x, godot::String &error) {
  commands.begin_gate(gate_args_, 0);
  const bool ok = detect_contacts(*device_, commands, contact_cloth(), *contacts_, x, error);
  commands.end_gate();
  return ok;
}

bool GpuClothSolver::project_from(Commands &commands, const Buffer &proposed, const Buffer &current,
                                  godot::String &error) {
  const bool bodies = !bodies_.empty();
  const auto body_count = static_cast<uint32_t>(bodies_.size());
  if (bodies && !bodies_kernel(commands, kBodiesReset, {}, body_count, error)) {
    return false;
  }
  // The deforming copies' vertices come first after the simulated ones: DAT moves them and decides
  // refreshes for them as for those.
  if (!dat_project(*device_, commands, contact_cloth(), *contacts_, *dat_, config_.dat, proposed, current, projected_,
                   error, n_ + deforming_vertices_)) {
    return false;
  }
  commands.barrier();
  if (bodies) {
    // Each copy moves as a whole, by the smallest fraction of any of its vertices.
    if (!bodies_kernel(commands, kBodiesMin, {&dat_->steps, &dat_->displacement}, body_vertices_, error)) {
      return false;
    }
    commands.barrier();
    if (!bodies_kernel(commands, kBodiesApply,
                       {&current, &dat_->displacement, &projected_, &contacts_->reference, nullptr, &dat_->result},
                       body_vertices_ + body_count, error)) {
      return false;
    }
    commands.barrier();
  }
  return true;
}

bool GpuClothSolver::pose_bodies(Commands &commands, godot::String &error) {
  if (deforming_vertices_ > 0) {
    if (!bodies_kernel(commands, kBodiesCopy, {&positions_, &candidate_}, body_vertices_, error)) {
      return false;
    }
    commands.barrier();
  }
  return bodies_kernel(commands, kBodiesPose,
                       {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &colliders_, &collider_body_},
                       collider_count_, error);
}

bool GpuClothSolver::refit_bodies(Commands &commands, godot::String &error) {
  if (node_count_ == 0) {
    return true;
  }
  return bodies_kernel(commands, kBodiesNodesFit, {&positions_, &proposal_}, node_count_, error);
}

bool GpuClothSolver::build_planes(Commands &commands, const BodyPlaneBuffers &body, godot::String &error) {
  if (!pose_bodies(commands, error)) {
    return false;
  }
  commands.barrier();
  return body_planes(*device_, commands, n_, candidate_, colliders_, body, error, &mesh_data_);
}

bool GpuClothSolver::accept(Commands &commands, const Buffer &projected, bool write_update, godot::String &error) {
  const Kernel *kernel = device_->kernel("solver_accept", error);
  if (kernel == nullptr) {
    return false;
  }
  const uint32_t count = contact_vertex_count();
  const CountPush push{count, write_update ? 1U : 0U, {n_, 0}};
  commands.dispatch(*kernel, {&projected, &candidate_, &network_state_->last_update}, &push, sizeof(push), count);
  return true;
}

uint32_t GpuClothSolver::record_collider_contacts(const Buffer &member_of_vertex, uint32_t members, float distance,
                                                  uint32_t sequence, Buffer &counts, godot::String &error) {
  const Kernel *fill = device_->kernel("fill_uint", error);
  const Kernel *kernel = fill != nullptr ? device_->kernel("collider_contacts", error) : nullptr;
  if (kernel == nullptr || collider_count_ == 0 || members == 0) {
    return 0;
  }
  const uint32_t words = 1 + members * collider_count_;
  const uint32_t padded = (words + 3) / 4 * 4; // readbacks of whole 16-byte blocks
  if (counts.size() < padded * sizeof(uint32_t)) {
    replace(counts, Buffer(*device_, padded * static_cast<uint32_t>(sizeof(uint32_t))));
  }
  struct ContactsPush {
    uint32_t vertex_count;
    uint32_t collider_count;
    uint32_t member_count;
    uint32_t sequence;
    float distance;
    uint32_t pad[3];
  };
  const ContactsPush push{n_, collider_count_, members, sequence, distance, {0, 0, 0}};
  const CountPush zero{words, 0, {0, 0}};
  Commands commands(*device_);
  commands.dispatch(*fill, {&counts}, &zero, sizeof(zero), words);
  commands.barrier();
  commands.dispatch(*kernel, {&positions_, &body_points_, &body_normals_, &member_of_vertex, &counts}, &push,
                    sizeof(push), std::max<uint32_t>(n_ * collider_count_, 1));
  return collider_count_;
}

bool GpuClothSolver::record_member_speeds(const Buffer &member_of_vertex, uint32_t members, uint32_t sequence,
                                          Buffer &speeds, godot::String &error) {
  const Kernel *fill = device_->kernel("fill_uint", error);
  const Kernel *kernel = fill != nullptr ? device_->kernel("member_speeds", error) : nullptr;
  if (kernel == nullptr || members == 0) {
    return false;
  }
  const uint32_t words = 1 + members;
  const uint32_t padded = (words + 3) / 4 * 4; // readbacks of whole 16-byte blocks
  if (speeds.size() < padded * sizeof(uint32_t)) {
    replace(speeds, Buffer(*device_, padded * static_cast<uint32_t>(sizeof(uint32_t))));
  }
  const CountPush zero{words, 0, {0, 0}};
  const CountPush push{n_, members, {sequence, 0}};
  Commands commands(*device_);
  commands.dispatch(*fill, {&speeds}, &zero, sizeof(zero), words);
  commands.barrier();
  commands.dispatch(*kernel, {&velocity_, &member_of_vertex, &speeds}, &push, sizeof(push), std::max<uint32_t>(n_, 1));
  return true;
}

bool GpuClothSolver::step(const StepControl &control, godot::String &error) {
  const bool with_bodies = config_.self_collision && control.dat_bodies != nullptr && !control.dat_bodies->empty();
  if (!sync_bodies(with_bodies ? control.dat_bodies : nullptr, error)) {
    return false;
  }
  ensure_colliders(control); // after sync_bodies: colliders link to the admitted bodies
  if (!upload_body_targets(error)) {
    return false;
  }
  const bool has_attachments = upload_attachments(control);
  const bool has_pins = !pin_indices_.empty() && control.pin_targets != nullptr;
  if (has_pins) {
    pin_targets_.upload(control.pin_targets->data(), static_cast<uint32_t>(pin_indices_.size() * sizeof(Vec3)));
  }
  contacts_->radius = config_.dat.query_radius;
  contacts_->edge_epsilon = physics_.edge_epsilon;

  const float dt = physics_.dt;
  PredictParams predict_params;
  predict_params.dt = dt;
  predict_params.velocity_scale = dt * (config_.damping_rate != 0.0F ? std::exp(-config_.damping_rate * dt) : 1.0F);
  predict_params.gravity_step = physics_.gravity * (dt * dt);
  predict_params.initialization = config_.initialization;
  const bool separate_target = has_separate_target(predict_params);

  BodyPlaneBuffers body;
  if (collider_count_ > 0) {
    body.shapes = collider_count_;
    body.points = &body_points_;
    body.displacement = &body_displacement_;
    body.normals = &body_normals_;
  }
  if (convergence_threshold(config_, physics_) > 0.0F && !ensure_iterate_gate(body, has_pins, has_attachments, error)) {
    return false;
  }
  bool ok = false;
  {
    Commands commands(*device_);
    ok = record_step(commands, separate_target, predict_params, body, has_pins, has_attachments, error);
  }
  return ok;
}

GradientInputs GpuClothSolver::gradient_inputs(const BodyPlaneBuffers &body, bool has_attachments) const {
  GradientInputs inputs;
  inputs.x = &candidate_;
  inputs.inertial = &inertial_;
  inputs.current = &positions_;
  inputs.body = body;
  inputs.contacts = config_.self_collision ? contacts_.get() : nullptr;
  inputs.contact_mesh = contact_cloth_.get();
  if (has_attachments) {
    inputs.attach_slot = &attach_slot_;
    inputs.attach_data = &attach_data_;
  }
  return inputs;
}

bool GpuClothSolver::record_solve(Commands &commands, bool has_pins, godot::String &error) {
  Device &d = *device_;
  const Kernel *propose = d.kernel("solver_propose", error);
  if (propose == nullptr || !network_forward(d, commands, network_, *network_state_, gradient_, pinned_, row_ptr_,
                                             neighbors_, update_, error)) {
    return false;
  }
  commands.barrier();
  mark(commands, "network");
  const CountPush propose_push{n_, 0, {0, 0}};
  commands.dispatch(*propose,
                    {&candidate_, &update_, has_pins ? &pin_slot_ : &no_pin_slot_,
                     has_pins ? &pin_targets_ : &d.placeholder(), &proposal_},
                    &propose_push, sizeof(propose_push), n_);
  commands.barrier();
  mark(commands, "propose");
  if (config_.self_collision) {
    return project(commands, proposal_, error) && accept(commands, projected_, true, error);
  }
  return accept(commands, proposal_, true, error);
}

bool GpuClothSolver::ensure_iterate_gate(const BodyPlaneBuffers &body, bool has_pins, bool has_attachments,
                                         godot::String &error) {
  std::vector<uint32_t> grids;
  {
    Commands dry(*device_, &grids);
    dry.begin_gate(device_->placeholder(), 0);
    if (!record_solve(dry, has_pins, error)) {
      return false;
    }
    solve_slots_ = dry.end_gate();
    dry.begin_gate(device_->placeholder(), solve_slots_);
    if (!cloth_gradient(*device_, dry, *cloth_, physics_, gradient_inputs(body, has_attachments), gradient_, error)) {
      return false;
    }
    gradient_slots_ = dry.end_gate();
  }
  if (grids != iterate_grids_ || iterate_grids_.empty()) {
    replace(iterate_base_, Buffer(*device_, static_cast<uint32_t>(grids.size() * sizeof(uint32_t)), grids.data()));
    replace(iterate_args_, Buffer(*device_, static_cast<uint32_t>(grids.size() * sizeof(uint32_t)), nullptr, true));
    iterate_grids_ = std::move(grids);
  }
  return true;
}

bool GpuClothSolver::converge(Commands &commands, godot::String &error) {
  const Kernel *kernel = device_->kernel("solver_converge", error);
  if (kernel == nullptr) {
    return false;
  }
  struct ConvergePush {
    uint32_t vertex_count;
    uint32_t slot_count;
    float tolerance;
    float dt_squared;
  };
  static_assert(sizeof(ConvergePush) == 16, "must match solver_converge.glsl");
  const ConvergePush push{n_, solve_slots_ + gradient_slots_, convergence_threshold(config_, physics_),
                          physics_.dt * physics_.dt};
  commands.dispatch_groups(
      *kernel, {&gradient_, &cloth_->vertex_mass, &pinned_, &control_, &stats_, &iterate_base_, &iterate_args_}, &push,
      sizeof(push), 1);
  return true;
}

bool GpuClothSolver::record_step(Commands &commands, bool separate_target, const PredictParams &predict_params,
                                 const BodyPlaneBuffers &body, bool has_pins, bool has_attachments,
                                 godot::String &error) {
  Device &d = *device_;
  const Kernel *copy = d.kernel("copy_uint", error);
  const Kernel *finish = copy != nullptr ? d.kernel("solver_finish", error) : nullptr;
  if (finish == nullptr || !gate(commands, kClear, error)) {
    return false;
  }
  const Buffer &pin_slot = has_pins ? pin_slot_ : no_pin_slot_;
  const uint32_t contact_n = contact_vertex_count();
  const CountPush copy_push{3 * contact_n, 0, {0, 0}};
  const bool bodies = !bodies_.empty();
  const auto body_count = static_cast<uint32_t>(bodies_.size());
  mark(commands, "begin");

  // --- prepare -----------------------------------------------------------------------------------
  if (bodies) {
    // The copies carry over; the colliders' new poses become their vertices' proposals.
    if (!bodies_kernel(commands, kBodiesBegin, {&positions_, &candidate_, &target_, &inertial_, &proposal_},
                       body_vertices_ + body_count, error)) {
      return false;
    }
    commands.barrier();
    // Deforming copies: bounds that hold every vertex's path from its start to its target.
    if (!refit_bodies(commands, error)) {
      return false;
    }
    commands.barrier();
    mark(commands, "bodies");
  } else if (body.shapes > 0 && !body_planes(d, commands, n_, positions_, colliders_, body, error, &mesh_data_)) {
    return false;
  }
  PredictBuffers predict_buffers;
  predict_buffers.positions = &positions_;
  predict_buffers.velocity = &velocity_;
  predict_buffers.previous_velocity = &previous_velocity_;
  predict_buffers.pin_slot = &pin_slot;
  predict_buffers.pin_targets = has_pins ? &pin_targets_ : &d.placeholder();
  predict_buffers.inertial = &inertial_;
  predict_buffers.target = &target_;
  if (!predict(d, commands, predict_params, n_, predict_buffers, error)) {
    return false;
  }
  commands.barrier();
  mark(commands, "predict");

  const bool self_collision = config_.self_collision;
  if (self_collision) {
    if (!config_.reuse_contacts || !has_snapshot_ || force_detect_) {
      if (!gate(commands, kForce, error)) {
        return false;
      }
      commands.barrier();
      if (!detect_gated(commands, detect_from_source_ ? snapshot_source_ : positions_, error)) {
        return false;
      }
      commands.barrier();
      has_snapshot_ = true;
      force_detect_ = false;
      detect_from_source_ = false;
      mark(commands, "detect");
    }
    if (separate_target) {
      commands.dispatch(*copy, {&positions_, &candidate_}, &copy_push, sizeof(copy_push), 3 * contact_n);
      commands.barrier();
      for (int attempt = 0; attempt < kMaxInitialProjections; ++attempt) {
        if (attempt > 0) {
          commands.begin_gate(gate_args_, refresh_slots_);
        }
        const bool ran = project(commands, target_, error) && accept(commands, projected_, false, error);
        if (attempt > 0) {
          commands.end_gate();
        }
        commands.barrier(); // the gate rewrites the arguments this attempt's dispatches read
        if (!ran || !gate(commands, attempt == 0 ? kFirstAttempt : kNextAttempt, error)) {
          return false;
        }
        commands.barrier();
        mark(commands, "project");
        if (!detect_gated(commands, candidate_, error)) {
          return false;
        }
        commands.barrier();
        mark(commands, "redetect");
      }
    } else {
      if (!project_from(commands, inertial_, positions_, error)) {
        return false;
      }
      if (!accept(commands, projected_, false, error) || !gate(commands, kAfterProject, error)) {
        return false;
      }
      commands.barrier();
      mark(commands, "project");
      if (!detect_gated(commands, candidate_, error)) {
        return false;
      }
      commands.barrier();
      mark(commands, "redetect");
    }
  } else {
    const CountPush simulated_copy{3 * n_, 0, {0, 0}};
    commands.dispatch(*copy, {separate_target ? &target_ : &inertial_, &candidate_}, &simulated_copy,
                      sizeof(simulated_copy), 3 * n_);
    commands.barrier();
  }
  if (bodies && body.shapes > 0) {
    // Contact planes against the copies, from the candidate (upstream JointBody).
    if (!build_planes(commands, body, error)) {
      return false;
    }
    commands.barrier();
  }
  mark(commands, "planes");

  // --- iterate -----------------------------------------------------------------------------------
  const GradientInputs inputs = gradient_inputs(body, has_attachments);
  network_state_->max_log_scale = max_log_scale(config_);
  const bool gated = convergence_threshold(config_, physics_) > 0.0F;
  for (int it = 0; it < config_.iterations; ++it) {
    if (gated && it > 0) {
      commands.begin_gate(iterate_args_, solve_slots_);
    }
    const bool computed = cloth_gradient(d, commands, *cloth_, physics_, inputs, gradient_, error);
    if (gated && it > 0) {
      commands.end_gate();
    }
    if (!computed) {
      return false;
    }
    commands.barrier();
    mark(commands, "gradient");
    if (gated) {
      if (!converge(commands, error)) {
        return false;
      }
      commands.barrier(); // the region's arguments
      commands.begin_gate(iterate_args_, 0);
    }
    const bool solved = record_solve(commands, has_pins, error);
    if (gated) {
      commands.end_gate();
    }
    if (!solved) {
      return false;
    }
    if (self_collision) {
      if (!gate(commands, kAfterProject, error)) {
        return false;
      }
      commands.barrier();
      mark(commands, "dat");
      if (!detect_gated(commands, candidate_, error)) {
        return false;
      }
      commands.barrier();
      mark(commands, "iteration_detect");
      if (planes_slots_ > 0) {
        // Again, after an iteration in which a copy moved (gated on DAT's result[2]).
        commands.barrier();
        if (!pose_bodies(commands, error)) {
          return false;
        }
        commands.barrier();
        commands.begin_gate(gate_args_, refresh_slots_ + project_slots_);
        const bool ok = body_planes(d, commands, n_, candidate_, colliders_, body, error, &mesh_data_);
        commands.end_gate();
        if (!ok) {
          return false;
        }
      }
    }
    commands.barrier();
    mark(commands, "refresh");
  }

  // --- finish ------------------------------------------------------------------------------------
  const FinishPush finish_push{n_, predict_params.dt, {0, 0}};
  commands.dispatch(*finish, {&candidate_, &positions_, &velocity_, &previous_velocity_, &stats_}, &finish_push,
                    sizeof(finish_push), n_);
  if (!gate(commands, kStats, error)) {
    return false;
  }
  if (bodies) {
    // Copies over 1 mm behind their collider (the scratch is reset before the next projection).
    if (!bodies_kernel(commands, kBodiesStats, {nullptr, &candidate_, &target_}, body_vertices_, error)) {
      return false;
    }
    commands.barrier();
    if (!bodies_kernel(commands, kBodiesStatsCount, {nullptr, nullptr, nullptr, nullptr, nullptr, &stats_}, body_count,
                       error)) {
      return false;
    }
  }
  commands.barrier();
  mark(commands, "finish");
  last_step_dispatches_ = commands.dispatches_since_begin();
  if (!config_.reuse_contacts) {
    has_snapshot_ = false;
  }
  return true;
}

} // namespace nedo::gpu
