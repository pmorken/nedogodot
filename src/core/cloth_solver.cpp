#include "cloth_solver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>

namespace nedo {

namespace {

constexpr int kMaxInitialProjections = 8; // upstream Solver.prepare
constexpr float kHeldDistance = 0.001F;   // a DAT copy this far behind its collider counts as held

} // namespace

float max_log_scale(const SolverConfig &config) {
  if (!config.self_collision) {
    return std::numeric_limits<float>::infinity();
  }
  // Upstream computes this in double (math.log) and hands it to float32 kernels.
  return static_cast<float>(
      std::log(0.5 * static_cast<double>(config.dat.gamma) * static_cast<double>(config.dat.query_radius)));
}

std::vector<int32_t> contact_query_vertices(const ClothModel &model) {
  std::vector<int32_t> out;
  if (!model.is_volumetric()) {
    return out;
  }
  std::vector<uint8_t> on_surface(model.vertex_count(), 0);
  for (const auto &f : model.faces) {
    for (const int32_t v : f) {
      on_surface[static_cast<size_t>(v)] = 1;
    }
  }
  for (size_t v = 0; v < on_surface.size(); ++v) {
    if (on_surface[v] != 0) {
      out.push_back(static_cast<int32_t>(v));
    }
  }
  return out;
}

namespace {

// One body's filter: its faces, edges and rest positions numbered from 0.
struct FilterPart {
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  std::vector<std::array<int32_t, 2>> edges;
  std::vector<std::array<int32_t, 3>> stitches;
  std::vector<float> stitch_ratio;
  bool volumetric = false;
  int rings = 0;
  float radius = 0.0F;
  float edge_epsilon = 0.0F;

  bool operator==(const FilterPart &other) const {
    return volumetric == other.volumetric && rings == other.rings && radius == other.radius &&
           edge_epsilon == other.edge_epsilon && faces == other.faces && edges == other.edges &&
           stitches == other.stitches && stitch_ratio == other.stitch_ratio && rest.size() == other.rest.size() &&
           std::memcmp(rest.data(), other.rest.data(), rest.size() * sizeof(Vec3)) == 0;
  }
};

uint64_t fnv1a(uint64_t hash, const void *data, size_t bytes) {
  const auto *p = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < bytes; ++i) {
    hash = (hash ^ p[i]) * 1099511628211ULL;
  }
  return hash;
}

uint64_t part_hash(const FilterPart &part) {
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a(h, part.rest.data(), part.rest.size() * sizeof(Vec3));
  h = fnv1a(h, part.faces.data(), part.faces.size() * sizeof(part.faces[0]));
  h = fnv1a(h, part.edges.data(), part.edges.size() * sizeof(part.edges[0]));
  h = fnv1a(h, part.stitches.data(), part.stitches.size() * sizeof(part.stitches[0]));
  h = fnv1a(h, part.stitch_ratio.data(), part.stitch_ratio.size() * sizeof(float));
  const std::array<float, 4> params{part.volumetric ? 1.0F : 0.0F, static_cast<float>(part.rings), part.radius,
                                    part.edge_epsilon};
  return fnv1a(h, params.data(), sizeof(params));
}

ContactFilter build_part_filter(const FilterPart &part) {
  ContactFilter filter =
      ContactFilter::build(part.faces, part.edges, part.rest.size(), part.rings, &part.stitches, &part.stitch_ratio);
  if (part.volumetric && part.radius > 0.0F) {
    // Vertices of the boundary faces query (contact_query_vertices).
    std::vector<uint8_t> on_surface(part.rest.size(), 0);
    for (const auto &f : part.faces) {
      for (const int32_t v : f) {
        on_surface[static_cast<size_t>(v)] = 1;
      }
    }
    std::vector<int32_t> queries;
    for (size_t v = 0; v < on_surface.size(); ++v) {
      if (on_surface[v] != 0) {
        queries.push_back(static_cast<int32_t>(v));
      }
    }
    DetectionInput in;
    in.positions = &part.rest;
    in.faces = &part.faces;
    in.edges = &part.edges;
    in.filter = &filter;
    in.query_vertices = &queries;
    in.radius = part.radius;
    in.edge_epsilon = part.edge_epsilon;
    ContactPairs at_rest;
    detect_contacts(in, at_rest);
    filter.exclude(at_rest);
  }
  return filter;
}

// Bodies keep their filters across rebuilds of a shared solver (a body joining or leaving rebuilds
// it): the filters of recent bodies, the oldest dropped first past kFilterCacheBytes. Locked, since
// solvers may be built off the main thread.
constexpr size_t kFilterCacheBytes = size_t{64} << 20U;

class FilterCache {
public:
  std::shared_ptr<const ContactFilter> get(const FilterPart &part) {
    const uint64_t hash = part_hash(part);
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      for (const Entry &entry : entries_) {
        if (entry.hash == hash && entry.part == part) {
          return entry.filter;
        }
      }
    }
    auto filter = std::make_shared<const ContactFilter>(build_part_filter(part));
    const size_t bytes = entry_bytes(part, *filter);
    const std::lock_guard<std::mutex> lock(mutex_);
    entries_.push_back({hash, part, filter, bytes});
    bytes_ += bytes;
    while (bytes_ > kFilterCacheBytes && entries_.size() > 1) {
      bytes_ -= entries_.front().bytes;
      entries_.pop_front();
    }
    return filter;
  }

private:
  struct Entry {
    uint64_t hash;
    FilterPart part;
    std::shared_ptr<const ContactFilter> filter;
    size_t bytes;
  };

  static size_t entry_bytes(const FilterPart &part, const ContactFilter &filter) {
    return part.rest.size() * sizeof(Vec3) + part.faces.size() * sizeof(part.faces[0]) +
           part.edges.size() * sizeof(part.edges[0]) + part.stitches.size() * (sizeof(part.stitches[0]) + 4) +
           (filter.vt_keys.size() + filter.ee_keys.size()) * sizeof(int64_t);
  }

  std::mutex mutex_;
  std::deque<Entry> entries_;
  size_t bytes_ = 0;
};

FilterCache &filter_cache() {
  static FilterCache cache;
  return cache;
}

// The bodies of a model (merge_models lays each out as contiguous runs of vertices, faces, edges and
// stitches), renumbered from 0, with each one's first vertex, face and edge. False if the model is
// not laid out that way.
bool split_parts(const ClothModel &model, const FilterPart &settings, std::vector<FilterPart> &parts,
                 std::vector<std::array<size_t, 3>> &offsets) {
  const size_t n = model.vertex_count();
  size_t face = 0;
  size_t edge = 0;
  size_t stitch = 0;
  for (size_t begin = 0; begin < n;) {
    size_t end = n;
    if (!model.component.empty()) {
      end = begin + 1;
      while (end < n && model.component[end] == model.component[begin]) {
        ++end;
      }
    }
    FilterPart part = settings;
    part.rest.assign(model.rest.begin() + static_cast<ptrdiff_t>(begin),
                     model.rest.begin() + static_cast<ptrdiff_t>(end));
    const auto lo = static_cast<int32_t>(begin);
    const auto hi = static_cast<int32_t>(end);
    offsets.push_back({begin, face, edge});
    for (; face < model.faces.size() && model.faces[face][0] >= lo && model.faces[face][0] < hi; ++face) {
      std::array<int32_t, 3> f = model.faces[face];
      for (int32_t &v : f) {
        if (v < lo || v >= hi) {
          return false;
        }
        v -= lo;
      }
      part.faces.push_back(f);
    }
    for (; edge < model.edges.size() && model.edges[edge][0] >= lo && model.edges[edge][0] < hi; ++edge) {
      const std::array<int32_t, 2> &e = model.edges[edge];
      if (e[1] < lo || e[1] >= hi) {
        return false;
      }
      part.edges.push_back({e[0] - lo, e[1] - lo});
    }
    for (; stitch < model.stitches.size() && model.stitches[stitch][0] >= lo && model.stitches[stitch][0] < hi;
         ++stitch) {
      std::array<int32_t, 3> s = model.stitches[stitch];
      for (int32_t &v : s) {
        if (v < lo || v >= hi) {
          return false;
        }
        v -= lo;
      }
      part.stitches.push_back(s);
      part.stitch_ratio.push_back(model.stitch_ratio[stitch]);
    }
    parts.push_back(std::move(part));
    begin = end;
  }
  return face == model.faces.size() && edge == model.edges.size() && stitch == model.stitches.size();
}

} // namespace

ContactFilter build_contact_filter(const ClothModel &model, const SolverConfig &config, const PhysicsParams &physics) {
  // Pairs of different bodies are never excluded: the filter is each body's own (cached), shifted.
  FilterPart settings;
  settings.volumetric = model.is_volumetric();
  settings.rings = config.filter_rings;
  settings.radius = settings.volumetric ? config.rest_exclusion_radius : 0.0F;
  settings.edge_epsilon = settings.radius > 0.0F ? physics.edge_epsilon : 0.0F;
  std::vector<FilterPart> parts;
  std::vector<std::array<size_t, 3>> offsets;
  if (!split_parts(model, settings, parts, offsets)) {
    parts.clear();
    offsets.clear();
    FilterPart whole = settings;
    whole.rest = model.rest;
    whole.faces = model.faces;
    whole.edges = model.edges;
    whole.stitches = model.stitches;
    whole.stitch_ratio = model.stitch_ratio;
    parts.push_back(std::move(whole));
    offsets.push_back({0, 0, 0});
  }
  if (parts.size() == 1) {
    return *filter_cache().get(parts[0]);
  }
  ContactFilter filter;
  filter.face_count = model.faces.size();
  filter.edge_count = model.edges.size();
  const auto faces = static_cast<int64_t>(filter.face_count);
  const auto edges = static_cast<int64_t>(filter.edge_count);
  // The parts follow each other in vertices, faces and edges, so the shifted keys stay sorted.
  for (size_t k = 0; k < parts.size(); ++k) {
    const std::shared_ptr<const ContactFilter> part = filter_cache().get(parts[k]);
    const auto vertex0 = static_cast<int64_t>(offsets[k][0]);
    const auto face0 = static_cast<int64_t>(offsets[k][1]);
    const auto edge0 = static_cast<int64_t>(offsets[k][2]);
    const auto part_faces = static_cast<int64_t>(part->face_count);
    const auto part_edges = static_cast<int64_t>(part->edge_count);
    for (const int64_t key : part->vt_keys) {
      filter.vt_keys.push_back((vertex0 + key / part_faces) * faces + face0 + key % part_faces);
    }
    for (const int64_t key : part->ee_keys) {
      filter.ee_keys.push_back((edge0 + key / part_edges) * edges + edge0 + key % part_edges);
    }
  }
  return filter;
}

ClothSolver::ClothSolver(const ClothModel &model, const NetworkWeights &weights, PhysicsParams physics,
                         SolverConfig config)
    : model_(model), weights_(weights), physics_(physics), config_(config),
      graph_(MeshGraph::from_edges(model.network_edges(), model.vertex_count())), optimizer_(weights_),
      dat_(config.dat), filter_(build_contact_filter(model, config, physics)),
      surface_vertices_(contact_query_vertices(model)) {
  for (size_t v = 0; v < model_.pinned.size(); ++v) {
    if (model_.pinned[v] != 0) {
      pin_indices_.push_back(static_cast<int32_t>(v));
    }
  }
  detector_ = [this](const std::vector<Vec3> &positions, ContactPairs &out) {
    DetectionInput in;
    in.positions = &positions;
    in.faces = &model_.faces;
    in.edges = &model_.edges;
    in.filter = &filter_;
    in.query_vertices = contact_vertices();
    in.radius = config_.dat.query_radius;
    in.edge_epsilon = physics_.edge_epsilon;
    if (!bodies_.empty()) {
      in.faces = &contact_mesh_.faces;
      in.edges = &contact_mesh_.edges;
      in.query_vertices = &contact_mesh_.query_vertices;
      in.simulated_vertices = contact_mesh_.simulated_vertices;
      in.simulated_faces = contact_mesh_.simulated_faces;
      in.simulated_edges = contact_mesh_.simulated_edges;
      in.large_faces = &contact_mesh_.large_faces;
      in.large_edges = &contact_mesh_.large_edges;
    }
    detect_contacts(in, out, parallel_);
  };
  reset(model_.rest, std::vector<Vec3>(model_.vertex_count()));
}

void ClothSolver::reset(const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity) {
  positions_ = positions;
  velocity_ = velocity;
  previous_velocity_.clear();
  has_previous_velocity_ = false;
  has_history_ = false;
  has_snapshot_ = false;
  bodies_.clear();
  body_current_.clear();
  pending_reference_.clear();
}

SolverState ClothSolver::state() const {
  SolverState s;
  s.positions = positions_;
  s.velocity = velocity_;
  if (has_previous_velocity_) {
    s.previous_velocity = previous_velocity_;
  }
  if (has_history_) {
    s.history = history_;
  }
  if (has_snapshot_) {
    s.snapshot_reference = snapshot_.reference;
  }
  return s;
}

void ClothSolver::set_state(const SolverState &state) {
  positions_ = state.positions;
  velocity_ = state.velocity;
  has_previous_velocity_ = !state.previous_velocity.empty();
  previous_velocity_ = state.previous_velocity;
  has_history_ = !state.history.last_gradient.empty();
  history_ = state.history;
  has_snapshot_ = false;
  bodies_.clear();
  body_current_.clear();
  pending_reference_.clear();
  if (state.snapshot_reference.size() > positions_.size()) {
    pending_reference_ = state.snapshot_reference;
  } else if (!state.snapshot_reference.empty()) {
    take_snapshot(state.snapshot_reference);
  }
}

void ClothSolver::take_snapshot(const std::vector<Vec3> &positions) {
  if (bodies_.empty()) {
    take_extended_snapshot(positions);
    return;
  }
  ext_current_ = positions;
  ext_current_.insert(ext_current_.end(), body_current_.begin(), body_current_.end());
  take_extended_snapshot(ext_current_);
}

void ClothSolver::take_extended_snapshot(const std::vector<Vec3> &extended) {
  snapshot_.reference = extended;
  detector_(extended, snapshot_.pairs);
  if (!bodies_.empty()) {
    // The energy takes only pairs of simulated primitives (upstream BodyDAT.cloth_snapshot); the
    // colliders act through their contact planes.
    const ContactPairs &all = snapshot_.pairs;
    energy_pairs_.clear();
    for (size_t p = 0; p < all.vt_count(); ++p) {
      if (static_cast<size_t>(all.vt_vertex[p]) < contact_mesh_.simulated_vertices &&
          static_cast<size_t>(all.vt_face[p]) < contact_mesh_.simulated_faces) {
        energy_pairs_.vt_vertex.push_back(all.vt_vertex[p]);
        energy_pairs_.vt_face.push_back(all.vt_face[p]);
      }
    }
    for (size_t p = 0; p < all.ee_count(); ++p) {
      if (static_cast<size_t>(all.ee_b[p]) < contact_mesh_.simulated_edges) {
        energy_pairs_.ee_a.push_back(all.ee_a[p]);
        energy_pairs_.ee_b.push_back(all.ee_b[p]);
      }
    }
    cross_pairs_ = CrossContactPairs::select(all, contact_mesh_.simulated_vertices, contact_mesh_.simulated_faces,
                                             contact_mesh_.simulated_edges);
  }
  has_snapshot_ = true;
  ++stats_.detections;
}

DatResult ClothSolver::project(const std::vector<Vec3> &proposed, const std::vector<Vec3> &current,
                               std::vector<Vec3> &out) {
  bodies_moved_ = false;
  if (bodies_.empty()) {
    return dat_.project(model_, snapshot_, proposed, current, out);
  }
  const size_t n = current.size();
  ext_current_ = current;
  ext_current_.insert(ext_current_.end(), body_current_.begin(), body_current_.end());
  ext_proposed_ = proposed;
  ext_proposed_.insert(ext_proposed_.end(), body_target_.begin(), body_target_.end());
  // The deforming copies' vertices (first after the simulated ones) move by their own fractions and
  // decide refreshes as the simulated vertices do.
  DatResult result = dat_.project(contact_mesh_.faces, contact_mesh_.edges, snapshot_, ext_proposed_, ext_current_,
                                  ext_out_, n + deforming_vertices_);
  const std::vector<float> &steps = dat_.steps();
  const std::vector<Vec3> &displacement = dat_.displacement();
  for (DatBodyState &body : bodies_) {
    const size_t first = n + body.first_vertex;
    const size_t count = body.mesh->vertices.size();
    float t = 1.0F;
    bool moving = false;
    bool moved = false;
    for (size_t i = first; i < first + count; ++i) {
      t = std::min(t, steps[i]);
      const bool proposes = length_sq(displacement[i]) > 0.0F;
      moving = moving || proposes;
      moved = moved || (proposes && steps[i] > 0.0F);
    }
    if (body.deforming()) {
      // Caught up once no vertex is held back (it is then placed at its target exactly next step).
      body.reached = !moving || t >= 1.0F ? 1.0F : 0.0F;
      bodies_moved_ = bodies_moved_ || moved;
      continue;
    }
    // A rigid copy moves as a whole: every vertex takes the smallest fraction of any of its vertices.
    // A vertex at the edge of its motion budget asks for a new snapshot (as Dat::project does for
    // the simulated vertices, but after the group step: a held copy's free vertices stay inside).
    const float refresh_radius = config_.dat.budget_radius() * (1.0F - 1e-6F);
    for (size_t i = first; i < first + count; ++i) {
      ext_out_[i] = ext_current_[i] + displacement[i] * t;
      if (length(ext_out_[i] - snapshot_.reference[i]) >= refresh_radius) {
        result.needs_refresh = true;
      }
    }
    if (moving && t > 0.0F) {
      body.reached = t >= 1.0F ? 1.0F : body.reached + t * (1.0F - body.reached);
      bodies_moved_ = true;
    }
    if (!moving) {
      body.reached = 1.0F;
    }
  }
  out.assign(ext_out_.begin(), ext_out_.begin() + static_cast<std::ptrdiff_t>(n));
  body_current_.assign(ext_out_.begin() + static_cast<std::ptrdiff_t>(n), ext_out_.end());
  return result;
}

void ClothSolver::truncate(const std::vector<Vec3> &proposed, const std::vector<Vec3> &current,
                           std::vector<Vec3> &out) {
  const DatResult result = project(proposed, current, out);
  stats_.truncated_vertices += result.truncated_vertices;
  if (result.needs_refresh) {
    take_snapshot(out);
  }
}

void ClothSolver::sync_bodies(const std::vector<DatBody> *bodies) {
  const std::vector<const DatBody *> admitted = admit_dat_bodies(
      bodies,
      [&](const DatBody &in) {
        return std::any_of(bodies_.begin(), bodies_.end(),
                           [&](const DatBodyState &o) { return o.key == in.key && o.mesh == in.mesh; });
      },
      [&]() -> const std::vector<Vec3> & { return positions_; }, model_, body_slots_, stats_.waiting_bodies);
  const size_t count = admitted.size();
  bool same = count == bodies_.size();
  for (size_t b = 0; same && b < count; ++b) {
    same = admitted[b]->key == bodies_[b].key && admitted[b]->mesh == bodies_[b].mesh;
  }
  std::vector<DatBodyState> next(count);
  std::vector<Vec3> vertices;
  size_t first = 0;
  deforming_vertices_ = 0;
  for (size_t b = 0; b < count; ++b) {
    const DatBody &in = *admitted[b];
    DatBodyState &state = next[b];
    state.key = in.key;
    state.mesh = in.mesh;
    state.target = in.target;
    state.reached = 0.0F;
    state.first_vertex = first;
    if (in.deforming()) {
      state.surface = in.surface;
      state.copy = std::make_shared<MeshMotion>();
      deforming_vertices_ += in.mesh->vertices.size();
    }
    const auto old = std::find_if(bodies_.begin(), bodies_.end(),
                                  [&](const DatBodyState &o) { return o.key == in.key && o.mesh == in.mesh; });
    if (old != bodies_.end()) {
      // The copy starts where it ended (behind the collider if it was held back). One that reached
      // its collider is placed there exactly, so a still collider proposes no motion at all.
      state.start = old->pose();
      const std::vector<Vec3> &from = old->reached >= 1.0F ? body_target_ : body_current_;
      const auto at = from.begin() + static_cast<std::ptrdiff_t>(old->first_vertex);
      vertices.insert(vertices.end(), at, at + static_cast<std::ptrdiff_t>(old->mesh->vertices.size()));
    } else {
      state.start = in.start;
      for (size_t v = 0; v < in.mesh->vertices.size(); ++v) {
        vertices.push_back(in.start_vertex(v));
      }
    }
    first += in.mesh->vertices.size();
  }
  bodies_ = std::move(next);
  body_current_ = std::move(vertices);
  body_target_.clear();
  for (size_t b = 0; b < count; ++b) {
    for (size_t v = 0; v < admitted[b]->mesh->vertices.size(); ++v) {
      body_target_.push_back(admitted[b]->target_vertex(v));
    }
  }
  if (!same) {
    contact_mesh_ = bodies_.empty()
                        ? ContactMesh{}
                        : ContactMesh::build(model_.rest, model_.faces, model_.edges, contact_vertices(), bodies_);
    has_snapshot_ = false;
  }
}

void ClothSolver::refit_copies() {
  for (const DatBodyState &body : bodies_) {
    if (body.deforming()) {
      // Every vertex moves straight from its start towards its target, so bounds around both ends
      // hold the copy all step.
      const auto start = body_start_.begin() + static_cast<std::ptrdiff_t>(body.first_vertex);
      const auto target = body_target_.begin() + static_cast<std::ptrdiff_t>(body.first_vertex);
      const auto count = static_cast<std::ptrdiff_t>(body.mesh->vertices.size());
      (void)MeshMotion::make(*body.surface, std::vector<Vec3>(start, start + count),
                             std::vector<Vec3>(target, target + count), *body.copy);
    }
  }
}

void ClothSolver::build_planes(const StepControl &control, const std::vector<Vec3> &at) {
  posed_colliders_ = *control.colliders;
  for (Collider &c : posed_colliders_) {
    if (c.dat_body < 0) {
      continue;
    }
    const int slot =
        static_cast<size_t>(c.dat_body) < body_slots_.size() ? body_slots_[static_cast<size_t>(c.dat_body)] : -1;
    if (slot < 0) {
      make_inert(c); // waiting to join DAT (it crosses the cloth)
    } else if (const DatBodyState &body = bodies_[static_cast<size_t>(slot)]; body.deforming()) {
      // The copy's vertices (world): from where they started the step to where they are now.
      const auto copy_at = body_current_.begin() + static_cast<std::ptrdiff_t>(body.first_vertex);
      std::copy(copy_at, copy_at + static_cast<std::ptrdiff_t>(body.copy->to.size()), body.copy->to.begin());
      c.motion = body.copy;
      c.motion_start = 0.0F;
      c.motion_end = 1.0F;
      c.previous = RigidTransform{};
      c.current = RigidTransform{};
    } else {
      c.previous = rigid_part(body.start);
      c.current = rigid_part(body.pose());
    }
  }
  build_body_planes(posed_colliders_, at, collider_planes_);
}

size_t ClothSolver::count_collider_contacts(const std::vector<int32_t> &member_of_vertex, size_t members,
                                            float distance, std::vector<uint32_t> &counts) const {
  const size_t shapes = collider_planes_used_ ? collider_planes_.shapes : 0;
  counts.assign(members * shapes, 0);
  for (size_t v = 0; v < positions_.size() && v < member_of_vertex.size(); ++v) {
    const int32_t member = member_of_vertex[v];
    if (member < 0 || static_cast<size_t>(member) >= members) {
      continue;
    }
    for (size_t c = 0; c < shapes; ++c) {
      const size_t idx = v * shapes + c;
      if (dot(positions_[v] - collider_planes_.points[idx], collider_planes_.normals[idx]) < distance) {
        ++counts[static_cast<size_t>(member) * shapes + c];
      }
    }
  }
  return shapes;
}

void ClothSolver::apply_pins(std::vector<Vec3> &x, const StepControl &control) const {
  if (pin_indices_.empty() || control.pin_targets == nullptr) {
    return;
  }
  for (size_t p = 0; p < pin_indices_.size(); ++p) {
    x[static_cast<size_t>(pin_indices_[p])] = (*control.pin_targets)[p];
  }
}

void ClothSolver::record_update(const std::vector<Vec3> &update) {
  double sum_squares = 0.0;
  float largest_squared = 0.0F;
  size_t free_vertices = 0;
  for (size_t i = 0; i < update.size(); ++i) {
    if (model_.pinned.empty() || model_.pinned[i] == 0) {
      const float squared = length_sq(update[i]);
      sum_squares += squared;
      largest_squared = std::max(largest_squared, squared);
      ++free_vertices;
    }
  }
  stats_.update_rms.push_back(
      free_vertices > 0 ? static_cast<float>(std::sqrt(sum_squares / static_cast<double>(free_vertices))) : 0.0F);
  stats_.update_max.push_back(std::sqrt(largest_squared));
}

float ClothSolver::record_residual(const std::vector<Vec3> &gradient) {
  const float dt_squared = physics_.dt * physics_.dt;
  double sum_squares = 0.0;
  float largest = 0.0F;
  size_t free_vertices = 0;
  for (size_t i = 0; i < gradient.size(); ++i) {
    if ((model_.pinned.empty() || model_.pinned[i] == 0) && model_.vertex_mass[i] > 0.0F) {
      const float residual = length(gradient[i]) * dt_squared / model_.vertex_mass[i];
      sum_squares += static_cast<double>(residual) * residual;
      largest = std::max(largest, residual);
      ++free_vertices;
    }
  }
  stats_.residual_rms.push_back(
      free_vertices > 0 ? static_cast<float>(std::sqrt(sum_squares / static_cast<double>(free_vertices))) : 0.0F);
  stats_.residual_max.push_back(largest);
  return largest;
}

void ClothSolver::update_velocity(const std::vector<Vec3> &candidate) {
  previous_velocity_ = velocity_;
  float max_speed_squared = 0.0F;
  for (size_t i = 0; i < candidate.size(); ++i) {
    velocity_[i] = (candidate[i] - positions_[i]) / physics_.dt;
    max_speed_squared = std::max(max_speed_squared, length_sq(velocity_[i]));
  }
  stats_.max_speed = std::sqrt(max_speed_squared);
}

float convergence_threshold(const SolverConfig &config, const PhysicsParams &physics) {
  const Vec3 acceleration = Vec3{0.0F, -physics.gravity, 0.0F} + physics.external_acceleration;
  return config.convergence_tolerance * length(acceleration) * physics.dt * physics.dt;
}

StepStats ClothSolver::step(const StepControl &control) {
  stats_ = StepStats{};
  dat_ = Dat(config_.dat);
  const size_t n = positions_.size();
  const float dt = physics_.dt;

  // --- prepare ---------------------------------------------------------------------------------
  const bool with_bodies = config_.self_collision && control.dat_bodies != nullptr && !control.dat_bodies->empty();
  sync_bodies(with_bodies ? control.dat_bodies : nullptr);
  body_start_ = body_current_;
  refit_copies();
  if (!pending_reference_.empty()) {
    if (pending_reference_.size() == n + body_current_.size()) {
      take_extended_snapshot(pending_reference_);
    }
    pending_reference_.clear();
  }
  const bool has_colliders = control.colliders != nullptr && !control.colliders->empty();
  collider_planes_used_ = has_colliders;
  const BodyPlanes *body = control.body;
  if (has_colliders) {
    if (bodies_.empty()) {
      if (with_bodies) {
        build_planes(control, positions_); // every DAT collider waits: inert
      } else {
        build_body_planes(*control.colliders, positions_, collider_planes_);
      }
    }
    body = &collider_planes_;
  }
  if (!has_previous_velocity_) {
    previous_velocity_ = velocity_;
    has_previous_velocity_ = true;
  }
  PredictParams predict_params;
  predict_params.dt = dt;
  predict_params.velocity_scale = dt * (config_.damping_rate != 0.0F ? std::exp(-config_.damping_rate * dt) : 1.0F);
  predict_params.gravity_step = physics_.gravity * (dt * dt);
  predict_params.initialization = config_.initialization;
  const bool separate_target = has_separate_target(predict_params);
  std::vector<Vec3> inertial;
  std::vector<Vec3> target;
  predict(predict_params, positions_, velocity_, previous_velocity_, pin_indices_, control.pin_targets, inertial,
          target);

  std::vector<Vec3> candidate;
  if (config_.self_collision) {
    if (!config_.reuse_contacts || !has_snapshot_) {
      take_snapshot(positions_);
    }
    if (separate_target) {
      candidate = positions_;
      std::vector<Vec3> projected;
      for (int attempt = 0; attempt < kMaxInitialProjections; ++attempt) {
        const DatResult result = project(target, candidate, projected);
        stats_.truncated_vertices += result.truncated_vertices;
        candidate.swap(projected);
        if (!result.needs_refresh) {
          break;
        }
        take_snapshot(candidate);
      }
    } else {
      truncate(inertial, positions_, candidate);
    }
  } else {
    candidate = separate_target ? target : inertial;
  }
  if (has_colliders && !bodies_.empty()) {
    build_planes(control, candidate);
  }
  if (!has_history_) {
    history_ = History::zeros(n, weights_.initial_scale);
    has_history_ = true;
  }

  // --- iterate ---------------------------------------------------------------------------------
  const ContactPairs *pairs = config_.self_collision ? &energy_pairs() : nullptr;
  std::vector<Vec3> gradient;
  std::vector<Vec3> update;
  std::vector<Vec3> proposal(n);
  std::vector<Vec3> projected;
  History next;
  const float threshold = convergence_threshold(config_, physics_);
  for (int it = 0; it < config_.iterations; ++it) {
    cloth_gradient(model_, physics_, candidate, inertial, positions_, body, gradient, pairs, control.attachments);
    if (!bodies_.empty() && !cross_pairs_.empty()) {
      ext_x_ = candidate;
      ext_x_.insert(ext_x_.end(), body_current_.begin(), body_current_.end());
      ext_previous_ = positions_;
      ext_previous_.insert(ext_previous_.end(), body_start_.begin(), body_start_.end());
      CrossContactParams cross;
      cross.radius = physics_.body_contact_radius;
      cross.stiffness = physics_.body_contact_stiffness;
      cross.friction = model_.material.friction;
      cross.friction_epsilon = physics_.friction_eps * physics_.dt;
      cross.edge_epsilon = physics_.edge_epsilon;
      cross_contact_gradient(cross_pairs_, contact_mesh_.faces, contact_mesh_.edges, ext_x_, ext_previous_, cross,
                             gradient);
    }
    if (record_residual(gradient) < threshold) {
      break; // converged: the remaining iterations would barely move it
    }
    ++stats_.iterations;
    optimizer_.forward(gradient, history_, model_.pinned, graph_, update, next, parallel_);
    for (size_t i = 0; i < n; ++i) {
      proposal[i] = candidate[i] + update[i];
    }
    apply_pins(proposal, control);
    if (config_.self_collision) {
      truncate(proposal, candidate, projected);
    } else {
      projected = proposal;
    }
    // History keeps the network's raw gradient and log scale, but the *applied* update.
    for (size_t i = 0; i < n; ++i) {
      next.last_update[i] = projected[i] - candidate[i];
    }
    record_update(next.last_update);
    const float cap = max_log_scale(config_);
    for (int k = 0; k < 3; ++k) {
      next.log_scale[k] = std::min(next.log_scale[k], cap);
    }
    history_ = next;
    candidate.swap(projected);
    pairs = config_.self_collision ? &energy_pairs() : nullptr; // snapshot may have been refreshed
    if (has_colliders && bodies_moved_) {
      build_planes(control, candidate);
    }
  }

  // --- finish ----------------------------------------------------------------------------------
  update_velocity(candidate);
  positions_.swap(candidate);
  if (!config_.reuse_contacts) {
    has_snapshot_ = false;
  }
  for (const DatBodyState &b : bodies_) {
    float behind = 0.0F;
    for (size_t v = b.first_vertex; v < b.first_vertex + b.mesh->vertices.size(); ++v) {
      behind = std::max(behind, length(body_current_[v] - body_target_[v]));
    }
    stats_.held_bodies += behind > kHeldDistance ? 1 : 0;
  }
  stats_.vt_pairs = snapshot_.pairs.vt_count();
  stats_.ee_pairs = snapshot_.pairs.ee_count();
  return stats_;
}

} // namespace nedo
