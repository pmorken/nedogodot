#include "gpu_solver.h"

#include <algorithm>
#include <cmath>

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
  uint32_t pad;
};
static_assert(sizeof(GatePush) == 32, "must match solver_gate.glsl");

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
  s->control_ = Buffer(d, 4 * sizeof(uint32_t));
  s->stats_ = Buffer(d, kStatsWords * sizeof(uint32_t));
  if (!s->allocate_contacts(error)) {
    return nullptr;
  }
  s->reset(model.rest, std::vector<Vec3>(model.vertex_count()));
  return s;
}

bool GpuClothSolver::allocate_contacts(godot::String &error) {
  contacts_.reset();
  contacts_ = std::make_unique<ContactBuffers>(
      ContactBuffers::create(*device_, model_, &filter_, config_.dat.query_radius, physics_.edge_epsilon,
                             pairs_per_owner_, model_.is_volumetric() ? &query_vertices_ : nullptr));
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
    if (!detect_contacts(*device_, dry, *cloth_, *contacts_, candidate_, error)) {
      return false;
    }
    refresh_slots_ = dry.end_gate();
    dry.begin_gate(device_->placeholder(), refresh_slots_);
    if (!project(dry, target_, error) || !accept(dry, projected_, false, error)) {
      return false;
    }
    project_slots_ = dry.end_gate();
  }
  gate_base_ = Buffer(*device_, static_cast<uint32_t>(grids.size() * sizeof(uint32_t)), grids.data());
  gate_args_ = Buffer(*device_, static_cast<uint32_t>(grids.size() * sizeof(uint32_t)), nullptr, true);
  return true;
}

void GpuClothSolver::reset(const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity) {
  const auto bytes = static_cast<uint32_t>(n_ * sizeof(Vec3));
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
  cloth_ = std::make_unique<ClothBuffers>(ClothBuffers::upload(*device_, model));
}

SolverState GpuClothSolver::state() const {
  SolverState s;
  s.positions = positions_.download_vec3(n_);
  s.velocity = velocity_.download_vec3(n_);
  s.previous_velocity = previous_velocity_.download_vec3(n_);
  s.history = network_state_->history();
  if (has_snapshot_ && !force_detect_) {
    s.snapshot_reference = contacts_->reference.download_vec3(n_);
  }
  return s;
}

std::vector<Vec3> GpuClothSolver::positions() const { return positions_.download_vec3(n_); }

GpuStepStats GpuClothSolver::read_stats() const {
  uint32_t words[kStatsWords] = {};
  stats_.download(words, sizeof(words));
  return GpuStepStats::from_words(words);
}

void GpuClothSolver::set_state(const SolverState &state) {
  const auto bytes = static_cast<uint32_t>(n_ * sizeof(Vec3));
  positions_.upload(state.positions.data(), bytes);
  velocity_.upload(state.velocity.data(), bytes);
  const std::vector<Vec3> &previous = state.previous_velocity.empty() ? state.velocity : state.previous_velocity;
  previous_velocity_.upload(previous.data(), bytes);
  network_state_->set_history(state.history.last_gradient.empty() ? History::zeros(n_, network_.initial_scale)
                                                                  : state.history);
  if (state.snapshot_reference.empty()) {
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
    colliders_ = Buffer(*device_, static_cast<uint32_t>(collider_capacity_ * kColliderFloats * sizeof(float)));
    body_points_ = vec3_buffer(*device_, n_ * collider_capacity_);
    body_displacement_ = vec3_buffer(*device_, n_ * collider_capacity_);
    body_normals_ = vec3_buffer(*device_, n_ * collider_capacity_);
  }
  if (!mesh_pool_.matches(*colliders)) {
    mesh_pool_ = MeshPool::build(*colliders);
    mesh_data_ = mesh_pool_.data.empty() ? Buffer() : Buffer::from_floats(*device_, mesh_pool_.data);
  }
  const std::vector<float> packed = pack_colliders(*colliders, &mesh_pool_);
  colliders_.upload(packed.data(), static_cast<uint32_t>(packed.size() * sizeof(float)));
}

bool GpuClothSolver::upload_attachments(const StepControl &control) {
  const Attachments *springs = control.attachments;
  if (springs == nullptr || springs->empty()) {
    return false;
  }
  if (attach_scratch_.size() != n_) {
    attach_scratch_.assign(n_, -1);
    attach_slot_ = Buffer::from_ints(*device_, attach_scratch_);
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
    attach_data_ = Buffer(*device_, attach_capacity_ * 4 * static_cast<uint32_t>(sizeof(float)));
  }
  attach_data_.upload(attach_packed_.data(), static_cast<uint32_t>(attach_packed_.size() * sizeof(float)));
  return true;
}

bool GpuClothSolver::gate(Commands &commands, uint32_t mode, godot::String &error) {
  const Kernel *kernel = device_->kernel("solver_gate", error);
  if (kernel == nullptr) {
    return false;
  }
  const GatePush push{
      mode, 0, refresh_slots_, refresh_slots_, project_slots_, contacts_->vertex_count, contacts_->edge_count, 0};
  commands.dispatch_groups(*kernel,
                           {&dat_->result, &control_, &stats_, &contacts_->status, &contacts_->vt_offsets,
                            &contacts_->ee_offsets, &gate_base_, &gate_args_},
                           &push, sizeof(push), 1);
  return true;
}

void GpuClothSolver::mark(Commands &commands, const char *stage) {
  if (profiling_) {
    commands.timestamp(godot::String("nedo_stage:") + godot::String::num_uint64(mark_sequence_++) + ":" + stage);
  }
}

std::vector<std::pair<std::string, double>> GpuClothSolver::read_stage_times() const {
  godot::RenderingDevice *rd = device_->rd();
  std::vector<std::pair<std::string, double>> totals;
  bool have_previous = false;
  uint64_t previous = 0;
  const uint32_t count = rd->get_captured_timestamps_count();
  for (uint32_t i = 0; i < count; ++i) {
    const godot::String name = rd->get_captured_timestamp_name(i);
    if (!name.begins_with("nedo_stage:")) {
      continue;
    }
    const uint64_t time = rd->get_captured_timestamp_gpu_time(i);
    const std::string stage = name.get_slice(":", 2).utf8().get_data();
    if (have_previous && stage != "begin") {
      const double ms = static_cast<double>(time - previous) / 1.0e6; // nanoseconds
      auto found = std::find_if(totals.begin(), totals.end(), [&](const auto &t) { return t.first == stage; });
      if (found == totals.end()) {
        totals.emplace_back(stage, ms);
      } else {
        found->second += ms;
      }
    }
    previous = time;
    have_previous = true;
  }
  return totals;
}

bool GpuClothSolver::detect_gated(Commands &commands, const Buffer &x, godot::String &error) {
  commands.begin_gate(gate_args_, 0);
  const bool ok = detect_contacts(*device_, commands, *cloth_, *contacts_, x, error);
  commands.end_gate();
  return ok;
}

bool GpuClothSolver::project(Commands &commands, const Buffer &proposed, godot::String &error) {
  if (!dat_project(*device_, commands, *cloth_, *contacts_, *dat_, config_.dat, proposed, candidate_, projected_,
                   error)) {
    return false;
  }
  commands.barrier();
  return true;
}

bool GpuClothSolver::accept(Commands &commands, const Buffer &projected, bool write_update, godot::String &error) {
  const Kernel *kernel = device_->kernel("solver_accept", error);
  if (kernel == nullptr) {
    return false;
  }
  const CountPush push{n_, write_update ? 1U : 0U, {0, 0}};
  commands.dispatch(*kernel, {&projected, &candidate_, &network_state_->last_update}, &push, sizeof(push), n_);
  return true;
}

bool GpuClothSolver::step(const StepControl &control, godot::String &error) {
  ensure_colliders(control);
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
  bool ok = false;
  {
    Commands commands(*device_);
    ok = record_step(commands, separate_target, predict_params, body, has_pins, has_attachments, error);
  }
  return ok;
}

bool GpuClothSolver::record_step(Commands &commands, bool separate_target, const PredictParams &predict_params,
                                 const BodyPlaneBuffers &body, bool has_pins, bool has_attachments,
                                 godot::String &error) {
  Device &d = *device_;
  const Kernel *copy = d.kernel("copy_uint", error);
  const Kernel *propose = copy != nullptr ? d.kernel("solver_propose", error) : nullptr;
  const Kernel *finish = propose != nullptr ? d.kernel("solver_finish", error) : nullptr;
  if (finish == nullptr || !gate(commands, kClear, error)) {
    return false;
  }
  const Buffer &pin_slot = has_pins ? pin_slot_ : no_pin_slot_;
  const CountPush copy_push{3 * n_, 0, {0, 0}};
  mark(commands, "begin");

  // --- prepare -----------------------------------------------------------------------------------
  if (body.shapes > 0 && !body_planes(d, commands, n_, positions_, colliders_, body, error, &mesh_data_)) {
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
      commands.dispatch(*copy, {&positions_, &candidate_}, &copy_push, sizeof(copy_push), 3 * n_);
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
        if (!detect_gated(commands, candidate_, error)) {
          return false;
        }
        commands.barrier();
      }
    } else {
      if (!dat_project(d, commands, *cloth_, *contacts_, *dat_, config_.dat, inertial_, positions_, projected_,
                       error)) {
        return false;
      }
      commands.barrier();
      if (!accept(commands, projected_, false, error) || !gate(commands, kAfterProject, error)) {
        return false;
      }
      commands.barrier();
      if (!detect_gated(commands, candidate_, error)) {
        return false;
      }
      commands.barrier();
    }
  } else {
    commands.dispatch(*copy, {separate_target ? &target_ : &inertial_, &candidate_}, &copy_push, sizeof(copy_push),
                      3 * n_);
    commands.barrier();
  }
  mark(commands, "start_projection");

  // --- iterate -----------------------------------------------------------------------------------
  GradientInputs inputs;
  inputs.x = &candidate_;
  inputs.inertial = &inertial_;
  inputs.current = &positions_;
  inputs.body = body;
  inputs.contacts = self_collision ? contacts_.get() : nullptr;
  if (has_attachments) {
    inputs.attach_slot = &attach_slot_;
    inputs.attach_data = &attach_data_;
  }
  const CountPush propose_push{n_, 0, {0, 0}};
  network_state_->max_log_scale = max_log_scale(config_);
  for (int it = 0; it < config_.iterations; ++it) {
    if (!cloth_gradient(d, commands, *cloth_, physics_, inputs, gradient_, error)) {
      return false;
    }
    commands.barrier();
    mark(commands, "gradient");
    if (!network_forward(d, commands, network_, *network_state_, gradient_, pinned_, row_ptr_, neighbors_, update_,
                         error)) {
      return false;
    }
    commands.barrier();
    mark(commands, "network");
    commands.dispatch(*propose,
                      {&candidate_, &update_, &pin_slot, has_pins ? &pin_targets_ : &d.placeholder(), &proposal_},
                      &propose_push, sizeof(propose_push), n_);
    commands.barrier();
    mark(commands, "propose");
    if (self_collision) {
      if (!project(commands, proposal_, error) || !accept(commands, projected_, true, error) ||
          !gate(commands, kAfterProject, error)) {
        return false;
      }
      commands.barrier();
      mark(commands, "dat");
      if (!detect_gated(commands, candidate_, error)) {
        return false;
      }
    } else if (!accept(commands, proposal_, true, error)) {
      return false;
    }
    commands.barrier();
    mark(commands, "refresh");
  }

  // --- finish ------------------------------------------------------------------------------------
  const FinishPush finish_push{n_, predict_params.dt, {0, 0}};
  commands.dispatch(*finish, {&candidate_, &positions_, &velocity_, &previous_velocity_}, &finish_push,
                    sizeof(finish_push), n_);
  if (!gate(commands, kStats, error)) {
    return false;
  }
  commands.barrier();
  mark(commands, "finish");
  if (!config_.reuse_contacts) {
    has_snapshot_ = false;
  }
  return true;
}

} // namespace nedo::gpu
