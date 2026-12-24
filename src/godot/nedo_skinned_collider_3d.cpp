#include "nedo_skinned_collider_3d.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <utility>

#include <godot_cpp/classes/animation_mixer.hpp>
#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/skeleton3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include "godot_convert.h"
#include "godot_parallel.h"

namespace godot {

namespace {

// Below this many vertices skinning runs on the calling thread.
constexpr size_t kParallelChunk = 2048;

nedo::Affine to_affine(const Transform3D &t) {
  nedo::Affine a;
  a.basis = {to_nedo(t.basis.get_column(0)), to_nedo(t.basis.get_column(1)), to_nedo(t.basis.get_column(2))};
  a.origin = to_nedo(t.origin);
  return a;
}

bool same_affines(const std::vector<nedo::Affine> &a, const std::vector<nedo::Affine> &b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(nedo::Affine)) == 0);
}

bool same_points(const std::vector<nedo::Vec3> &a, const std::vector<nedo::Vec3> &b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(nedo::Vec3)) == 0);
}

// Welding key: a position's exact bits.
struct PointKey {
  float x, y, z;
  bool operator==(const PointKey &o) const { return std::memcmp(this, &o, sizeof(PointKey)) == 0; }
};
struct PointKeyHash {
  size_t operator()(const PointKey &k) const {
    uint32_t b[3];
    std::memcpy(b, &k, sizeof(b));
    return (static_cast<size_t>(b[0]) * 73856093U) ^ (static_cast<size_t>(b[1]) * 19349663U) ^
           (static_cast<size_t>(b[2]) * 83492791U);
  }
};

int32_t find_root(std::vector<int32_t> &parent, int32_t i) {
  while (parent[static_cast<size_t>(i)] != i) {
    parent[static_cast<size_t>(i)] = parent[static_cast<size_t>(parent[static_cast<size_t>(i)])];
    i = parent[static_cast<size_t>(i)];
  }
  return i;
}

// The first AnimationMixer under `node` that does not run in the physics process, or null.
const AnimationMixer *non_physics_mixer(const Node *node) {
  if (node == nullptr) {
    return nullptr;
  }
  if (const auto *mixer = Object::cast_to<AnimationMixer>(node)) {
    if (mixer->is_active() &&
        mixer->get_callback_mode_process() != AnimationMixer::ANIMATION_CALLBACK_MODE_PROCESS_PHYSICS) {
      return mixer;
    }
  }
  for (int32_t i = 0; i < node->get_child_count(); ++i) {
    if (const AnimationMixer *found = non_physics_mixer(node->get_child(i))) {
      return found;
    }
  }
  return nullptr;
}

} // namespace

void NedoSkinnedCollider3D::set_mesh_instance(const NodePath &path) {
  mesh_instance_path_ = path;
  dirty_ = true;
  update_configuration_warnings();
}

void NedoSkinnedCollider3D::set_excluded_bones(const PackedStringArray &bones) {
  excluded_bones_ = bones;
  dirty_ = true;
}

void NedoSkinnedCollider3D::reset() { reset_ = true; }

void NedoSkinnedCollider3D::begin_rest_blend() {
  rest_blend_ = 0.0F;
  reset_ = true;
}

void NedoSkinnedCollider3D::set_rest_blend(float live) { rest_blend_ = std::clamp(live, 0.0F, 1.0F); }

MeshInstance3D *NedoSkinnedCollider3D::mesh_instance_node() const {
  if (mesh_instance_path_.is_empty() || !is_inside_tree()) {
    return nullptr;
  }
  return Object::cast_to<MeshInstance3D>(get_node_or_null(mesh_instance_path_));
}

Skeleton3D *NedoSkinnedCollider3D::skeleton_node() const {
  MeshInstance3D *instance = mesh_instance_node();
  if (instance == nullptr || instance->get_skeleton_path().is_empty()) {
    return nullptr;
  }
  return Object::cast_to<Skeleton3D>(instance->get_node_or_null(instance->get_skeleton_path()));
}

void NedoSkinnedCollider3D::fail(const String &message) {
  error_ = message;
  source_.reset();
  moving_.clear();
  still_.clear();
  sampled_ = false;
  if (warned_ != message) {
    warned_ = message;
    UtilityFunctions::push_warning("NeDO: NedoSkinnedCollider3D \"" + String(get_name()) + "\": " + message);
  }
}

bool NedoSkinnedCollider3D::ensure_source() {
  MeshInstance3D *instance = mesh_instance_node();
  Skeleton3D *skeleton = skeleton_node();
  if (instance == nullptr) {
    fail("mesh_instance does not point at a MeshInstance3D.");
    built_instance_ = 0;
    return false;
  }
  const Ref<Mesh> mesh = instance->get_mesh();
  const Ref<Skin> skin = instance->get_skin();
  const uint64_t mesh_id = mesh.is_valid() ? static_cast<uint64_t>(mesh->get_instance_id()) : 0;
  const uint64_t skin_id = skin.is_valid() ? static_cast<uint64_t>(skin->get_instance_id()) : 0;
  const uint64_t skeleton_id = skeleton != nullptr ? static_cast<uint64_t>(skeleton->get_instance_id()) : 0;
  const int64_t bones = skeleton != nullptr ? skeleton->get_bone_count() : -1;
  const auto instance_id = static_cast<uint64_t>(instance->get_instance_id());
  if (!dirty_ && instance_id == built_instance_ && mesh_id == built_mesh_ && skin_id == built_skin_ &&
      skeleton_id == built_skeleton_ && bones == built_bones_) {
    return source_ != nullptr;
  }
  dirty_ = false;
  built_instance_ = instance_id;
  built_mesh_ = mesh_id;
  built_skin_ = skin_id;
  built_skeleton_ = skeleton_id;
  built_bones_ = bones;
  sampled_ = false;
  if (!build_source(instance, skeleton)) {
    return false;
  }
  error_ = "";
  warned_ = "";
  if (const AnimationMixer *mixer =
          non_physics_mixer(get_tree() != nullptr ? get_tree()->get_current_scene() : nullptr)) {
    UtilityFunctions::push_warning("NeDO: NedoSkinnedCollider3D \"" + String(get_name()) + "\": AnimationMixer \"" +
                                   String(mixer->get_name()) +
                                   "\" does not animate in the physics process (callback_mode_process), so the "
                                   "collider is read a tick away from the pose drawn.");
  }
  return true;
}

bool NedoSkinnedCollider3D::build_source(MeshInstance3D *instance, Skeleton3D *skeleton) {
  const Ref<Mesh> mesh = instance->get_mesh();
  if (mesh.is_null()) {
    fail("the MeshInstance3D has no mesh.");
    return false;
  }
  if (skeleton == nullptr) {
    fail("the MeshInstance3D has no Skeleton3D (skeleton).");
    return false;
  }
  auto source = std::make_unique<Source>();

  // Binds: the instance's Skin, or the skeleton's rest (what Godot uses without one).
  Ref<Skin> skin = instance->get_skin();
  if (skin.is_null()) {
    rest_skin_ = skeleton->create_skin_from_rest_transforms();
    skin = rest_skin_;
  }
  const int32_t binds = skin->get_bind_count();
  for (int32_t b = 0; b < binds; ++b) {
    int32_t bone = skin->get_bind_bone(b);
    if (bone < 0) {
      bone = skeleton->find_bone(skin->get_bind_name(b));
    }
    if (bone < 0 || bone >= skeleton->get_bone_count()) {
      fail(vformat("Skin bind %d names no bone of the skeleton.", b));
      return false;
    }
    source->bind_bones.push_back(bone);
    source->bind_poses.push_back(skin->get_bind_pose(b));
  }

  // Excluded bones and everything below them.
  std::vector<bool> excluded_bone(static_cast<size_t>(skeleton->get_bone_count()), false);
  for (const String &name : excluded_bones_) {
    const int32_t bone = skeleton->find_bone(name);
    if (bone < 0) {
      UtilityFunctions::push_warning("NeDO: NedoSkinnedCollider3D \"" + String(get_name()) + "\": excluded bone \"" +
                                     name + "\" is not in the skeleton.");
      continue;
    }
    excluded_bone[static_cast<size_t>(bone)] = true;
  }
  for (int32_t bone = 0; bone < skeleton->get_bone_count(); ++bone) {
    for (int32_t up = skeleton->get_bone_parent(bone); up >= 0 && !excluded_bone[static_cast<size_t>(bone)];
         up = skeleton->get_bone_parent(up)) {
      excluded_bone[static_cast<size_t>(bone)] = excluded_bone[static_cast<size_t>(up)];
    }
  }

  // Welded vertices and their weights (the first vertex at each position decides), over every
  // triangle surface with bone weights.
  std::unordered_map<PointKey, int32_t, PointKeyHash> welded;
  std::vector<std::vector<std::pair<int32_t, float>>> influences;
  std::vector<float> excluded_weight;
  std::vector<std::array<int32_t, 3>> triangles;
  const Ref<ArrayMesh> array_mesh = mesh;
  for (int32_t s = 0; s < mesh->get_surface_count(); ++s) {
    if (array_mesh.is_valid() && array_mesh->surface_get_primitive_type(s) != Mesh::PRIMITIVE_TRIANGLES) {
      continue;
    }
    const Array arrays = mesh->surface_get_arrays(s);
    const PackedVector3Array points = arrays[Mesh::ARRAY_VERTEX];
    const PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];
    const Variant bones_variant = arrays[Mesh::ARRAY_BONES];
    const PackedFloat32Array weights = arrays[Mesh::ARRAY_WEIGHTS];
    PackedInt32Array bones;
    if (bones_variant.get_type() == Variant::PACKED_INT32_ARRAY) {
      bones = bones_variant;
    } else if (bones_variant.get_type() == Variant::PACKED_FLOAT32_ARRAY) {
      for (const float b : PackedFloat32Array(bones_variant)) {
        bones.push_back(static_cast<int32_t>(b));
      }
    }
    const int64_t count = points.size();
    if (count == 0 || bones.is_empty() || bones.size() != weights.size() || bones.size() % count != 0) {
      continue;
    }
    const int64_t per_vertex = bones.size() / count;
    std::vector<int32_t> map(static_cast<size_t>(count));
    for (int64_t v = 0; v < count; ++v) {
      const Vector3 p = points[v];
      const PointKey key{static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
      const auto [it, inserted] = welded.try_emplace(key, static_cast<int32_t>(source->rest.size()));
      map[static_cast<size_t>(v)] = it->second;
      if (!inserted) {
        continue;
      }
      source->rest.push_back(to_nedo(p));
      std::vector<std::pair<int32_t, float>> list;
      float total = 0.0F;
      float off = 0.0F;
      for (int64_t i = v * per_vertex; i < (v + 1) * per_vertex; ++i) {
        const float w = weights[i];
        const int32_t bind = bones[i];
        if (w <= 0.0F) {
          continue;
        }
        if (bind < 0 || bind >= binds) {
          fail(vformat("surface %d has a bone weight for bind %d, but the Skin has %d binds.", s, bind, binds));
          return false;
        }
        list.emplace_back(bind, w);
        total += w;
        if (excluded_bone[static_cast<size_t>(source->bind_bones[static_cast<size_t>(bind)])]) {
          off += w;
        }
      }
      influences.push_back(std::move(list));
      excluded_weight.push_back(total > 0.0F ? off / total : 0.0F);
    }
    const auto corner = [&](int64_t i) { return map[static_cast<size_t>(indices.is_empty() ? i : indices[i])]; };
    const int64_t corners = indices.is_empty() ? count : indices.size();
    for (int64_t t = 0; t + 2 < corners; t += 3) {
      // Godot winds front faces clockwise; the core expects counter-clockwise.
      triangles.push_back({corner(t), corner(t + 2), corner(t + 1)});
    }
  }
  if (source->rest.empty()) {
    fail("the mesh has no triangle surface with bone weights (is it skinned?).");
    return false;
  }

  size_t width = 1;
  for (const auto &list : influences) {
    width = std::max(width, list.size());
  }
  source->weights.influences = width;
  source->weights.bones.assign(source->rest.size() * width, 0);
  source->weights.weights.assign(source->rest.size() * width, 0.0F);
  for (size_t v = 0; v < influences.size(); ++v) {
    for (size_t i = 0; i < influences[v].size(); ++i) {
      source->weights.bones[v * width + i] = influences[v][i].first;
      source->weights.weights[v * width + i] = influences[v][i].second;
    }
  }

  // Triangles kept: not degenerate, not mostly following excluded bones at every corner.
  for (const auto &t : triangles) {
    if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
      continue;
    }
    if (excluded_weight[static_cast<size_t>(t[0])] >= 0.5F && excluded_weight[static_cast<size_t>(t[1])] >= 0.5F &&
        excluded_weight[static_cast<size_t>(t[2])] >= 0.5F) {
      continue;
    }
    const nedo::Vec3 &a = source->rest[static_cast<size_t>(t[0])];
    const nedo::Vec3 n =
        nedo::cross(source->rest[static_cast<size_t>(t[1])] - a, source->rest[static_cast<size_t>(t[2])] - a);
    if (nedo::dot(n, n) == 0.0F) {
      continue;
    }
    source->triangles.push_back(t);
  }
  if (source->triangles.empty()) {
    fail("no triangle is left (every one degenerate or excluded).");
    return false;
  }

  // Connected parts, each its own mesh (one contact plane per part, as for polygon shapes).
  std::vector<int32_t> parent(source->rest.size());
  std::iota(parent.begin(), parent.end(), 0);
  for (const auto &t : source->triangles) {
    const int32_t a = find_root(parent, t[0]);
    for (int k = 1; k < 3; ++k) {
      const int32_t b = find_root(parent, t[static_cast<size_t>(k)]);
      if (a != b) {
        parent[static_cast<size_t>(b)] = a;
      }
    }
  }
  std::unordered_map<int32_t, size_t> part_of_root;
  std::vector<std::vector<std::array<int32_t, 3>>> part_faces;
  for (const auto &t : source->triangles) {
    const int32_t root = find_root(parent, t[0]);
    const auto [it, inserted] = part_of_root.try_emplace(root, part_faces.size());
    if (inserted) {
      part_faces.emplace_back();
    }
    part_faces[it->second].push_back(t);
  }
  std::vector<int32_t> local(source->rest.size(), -1);
  for (auto &faces : part_faces) {
    Source::PartSource part;
    std::vector<nedo::Vec3> rest;
    for (auto &t : faces) {
      for (int32_t &v : t) {
        if (local[static_cast<size_t>(v)] < 0) {
          local[static_cast<size_t>(v)] = static_cast<int32_t>(part.vertices.size());
          part.vertices.push_back(v);
          rest.push_back(source->rest[static_cast<size_t>(v)]);
        }
        v = local[static_cast<size_t>(v)];
      }
    }
    for (const int32_t v : part.vertices) {
      local[static_cast<size_t>(v)] = -1;
    }
    nedo::ColliderMesh built;
    const nedo::Status status = nedo::ColliderMesh::build(rest, faces, built);
    if (!status.ok()) {
      fail(String::utf8(status.message().c_str()));
      return false;
    }
    part.mesh = std::make_shared<const nedo::ColliderMesh>(std::move(built));
    part.dat = std::make_shared<const nedo::DatMesh>(nedo::DatMesh::concatenate({part.mesh.get()}));
    source->parts.push_back(std::move(part));
  }
  source_ = std::move(source);
  ++generation_;
  return true;
}

uint64_t NedoSkinnedCollider3D::sample() {
  if (!is_inside_tree() || !ensure_source()) {
    return 0;
  }
  MeshInstance3D *instance = mesh_instance_node();
  Skeleton3D *skeleton = skeleton_node();

  // Each bind's world matrix: the instance's transform, the bone's pose in the skeleton, the bind.
  std::vector<nedo::Affine> bones;
  bones.reserve(source_->bind_bones.size());
  const Transform3D base = instance->get_global_transform();
  if (rest_blend_ >= 1.0F) {
    for (size_t b = 0; b < source_->bind_bones.size(); ++b) {
      bones.push_back(
          to_affine(base * skeleton->get_bone_global_pose(source_->bind_bones[b]) * source_->bind_poses[b]));
    }
  } else {
    // Each bone's local pose blended from its rest (as an animation blends), down the hierarchy.
    const int32_t count = skeleton->get_bone_count();
    blend_poses_.assign(static_cast<size_t>(count), Transform3D());
    blend_done_.assign(static_cast<size_t>(count), 0);
    std::vector<int32_t> chain;
    for (int32_t bone = 0; bone < count; ++bone) {
      chain.clear();
      for (int32_t b = bone; b >= 0 && blend_done_[static_cast<size_t>(b)] == 0; b = skeleton->get_bone_parent(b)) {
        chain.push_back(b);
      }
      for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const int32_t b = *it;
        const int32_t parent = skeleton->get_bone_parent(b);
        const Transform3D local = skeleton->get_bone_rest(b).interpolate_with(skeleton->get_bone_pose(b), rest_blend_);
        blend_poses_[static_cast<size_t>(b)] = parent >= 0 ? blend_poses_[static_cast<size_t>(parent)] * local : local;
        blend_done_[static_cast<size_t>(b)] = 1;
      }
    }
    for (size_t b = 0; b < source_->bind_bones.size(); ++b) {
      const int32_t bone = source_->bind_bones[b];
      const Transform3D pose = bone >= 0 && bone < count ? blend_poses_[static_cast<size_t>(bone)] : Transform3D();
      bones.push_back(to_affine(base * pose * source_->bind_poses[b]));
    }
  }
  if (sampled_ && !reset_ && same_affines(bones, bones_)) {
    return sample_; // the pose has not changed
  }
  std::vector<nedo::Vec3> next;
  const nedo::Parallel parallel =
      source_->rest.size() > kParallelChunk ? make_worker_pool_parallel(kParallelChunk) : nedo::Parallel();
  nedo::skin_vertices(source_->rest, source_->weights, bones, next, parallel);
  // A jump (reset, rebuild, first sample) skips a number: no body has seen the one before.
  const bool jump = !sampled_ || reset_;
  sample_ += jump ? 2 : 1;
  last_ = jump ? next : std::move(current_);
  current_ = std::move(next);
  bones_ = std::move(bones);
  reset_ = false;
  sampled_ = true;
  moving_.clear();
  still_.clear();
  return sample_;
}

void NedoSkinnedCollider3D::build_parts(std::vector<Part> &out, const std::vector<nedo::Vec3> &from) const {
  const auto id = static_cast<uint64_t>(get_instance_id());
  out.clear();
  for (size_t p = 0; p < source_->parts.size(); ++p) {
    const Source::PartSource &part = source_->parts[p];
    std::vector<nedo::Vec3> start;
    std::vector<nedo::Vec3> end;
    start.reserve(part.vertices.size());
    end.reserve(part.vertices.size());
    for (const int32_t v : part.vertices) {
      start.push_back(from[static_cast<size_t>(v)]);
      end.push_back(current_[static_cast<size_t>(v)]);
    }
    auto motion = std::make_shared<nedo::MeshMotion>();
    motion->key = (id * 1000003ULL + p) | (1ULL << 63U); // never 0: the GPU keeps a slot per part
    if (nedo::MeshMotion::make(*part.mesh, std::move(start), std::move(end), *motion).ok()) {
      out.push_back({part.mesh, std::move(motion), part.dat});
    }
  }
}

const std::vector<NedoSkinnedCollider3D::Part> &NedoSkinnedCollider3D::tick_parts(uint64_t seen) {
  static const std::vector<Part> kNone;
  if (!enabled_ || !is_inside_tree() || !source_ || !sampled_) {
    return kNone;
  }
  if (seen + 1 == sample_) {
    if (moving_.empty()) {
      build_parts(moving_, last_);
    }
    return moving_;
  }
  if (still_.empty()) {
    build_parts(still_, current_);
  }
  return still_;
}

bool NedoSkinnedCollider3D::surface_at(uint64_t seen, float t, std::vector<nedo::Vec3> &out) const {
  if (!is_inside_tree() || !source_ || !sampled_) {
    return false;
  }
  if (seen + 1 != sample_) {
    out = current_;
    return true;
  }
  out.resize(current_.size());
  for (size_t v = 0; v < current_.size(); ++v) {
    out[v] = last_[v] + (current_[v] - last_[v]) * t;
  }
  return true;
}

const std::vector<std::array<int32_t, 3>> *NedoSkinnedCollider3D::surface_faces() const {
  return source_ ? &source_->triangles : nullptr;
}

PackedVector3Array NedoSkinnedCollider3D::get_skinned_vertices() {
  PackedVector3Array out;
  if (sample() == 0) {
    return out;
  }
  out.resize(static_cast<int64_t>(current_.size()));
  for (size_t i = 0; i < current_.size(); ++i) {
    out[static_cast<int64_t>(i)] = to_godot(current_[i]);
  }
  return out;
}

PackedInt32Array NedoSkinnedCollider3D::get_triangles() {
  PackedInt32Array out;
  if (!is_inside_tree() || !ensure_source()) {
    return out;
  }
  for (const auto &t : source_->triangles) {
    for (const int32_t v : t) {
      out.push_back(v);
    }
  }
  return out;
}

int64_t NedoSkinnedCollider3D::get_part_count() {
  if (!is_inside_tree() || !ensure_source()) {
    return 0;
  }
  return static_cast<int64_t>(source_->parts.size());
}

String NedoSkinnedCollider3D::get_error() {
  if (is_inside_tree()) {
    ensure_source();
  }
  return error_;
}

PackedStringArray NedoSkinnedCollider3D::_get_configuration_warnings() const {
  PackedStringArray warnings;
  MeshInstance3D *instance = mesh_instance_node();
  if (instance == nullptr) {
    warnings.push_back("Set mesh_instance to a skinned MeshInstance3D (or a proxy skinned to the same skeleton).");
  } else if (skeleton_node() == nullptr) {
    warnings.push_back("The MeshInstance3D has no Skeleton3D: the collider follows its skeleton's bones.");
  }
  const Node *root = get_owner() != nullptr ? get_owner() : this;
  if (const AnimationMixer *mixer = non_physics_mixer(root)) {
    warnings.push_back("AnimationMixer \"" + String(mixer->get_name()) +
                       "\" does not animate in the physics process: set its callback_mode_process to Physics, or "
                       "the collider is read a tick away from the pose drawn.");
  }
  return warnings;
}

void NedoSkinnedCollider3D::_notification(int what) {
  if (what == NOTIFICATION_ENTER_TREE) {
    sampled_ = false; // no motion from wherever it was before
  }
}

void NedoSkinnedCollider3D::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_mesh_instance", "path"), &NedoSkinnedCollider3D::set_mesh_instance);
  ClassDB::bind_method(D_METHOD("get_mesh_instance"), &NedoSkinnedCollider3D::get_mesh_instance);
  // How far the collider's pose has blended back to the live pose after a recovery (1: live).
  ClassDB::bind_method(D_METHOD("get_rest_blend"), &NedoSkinnedCollider3D::get_rest_blend);
  ClassDB::bind_method(D_METHOD("set_collision_layer", "layer"), &NedoSkinnedCollider3D::set_collision_layer);
  ClassDB::bind_method(D_METHOD("get_collision_layer"), &NedoSkinnedCollider3D::get_collision_layer);
  ClassDB::bind_method(D_METHOD("set_margin", "margin"), &NedoSkinnedCollider3D::set_margin);
  ClassDB::bind_method(D_METHOD("get_margin"), &NedoSkinnedCollider3D::get_margin);
  ClassDB::bind_method(D_METHOD("set_excluded_bones", "bones"), &NedoSkinnedCollider3D::set_excluded_bones);
  ClassDB::bind_method(D_METHOD("get_excluded_bones"), &NedoSkinnedCollider3D::get_excluded_bones);
  ClassDB::bind_method(D_METHOD("set_enabled", "enabled"), &NedoSkinnedCollider3D::set_enabled);
  ClassDB::bind_method(D_METHOD("is_enabled"), &NedoSkinnedCollider3D::is_enabled);
  ClassDB::bind_method(D_METHOD("reset"), &NedoSkinnedCollider3D::reset);
  ClassDB::bind_method(D_METHOD("get_skinned_vertices"), &NedoSkinnedCollider3D::get_skinned_vertices);
  ClassDB::bind_method(D_METHOD("get_triangles"), &NedoSkinnedCollider3D::get_triangles);
  ClassDB::bind_method(D_METHOD("get_part_count"), &NedoSkinnedCollider3D::get_part_count);
  ClassDB::bind_method(D_METHOD("get_error"), &NedoSkinnedCollider3D::get_error);

  ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "mesh_instance", PROPERTY_HINT_NODE_PATH_VALID_TYPES, "MeshInstance3D"),
               "set_mesh_instance", "get_mesh_instance");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "collision_layer", PROPERTY_HINT_LAYERS_3D_PHYSICS), "set_collision_layer",
               "get_collision_layer");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "margin", PROPERTY_HINT_RANGE, "0,0.1,0.001,or_greater,suffix:m"),
               "set_margin", "get_margin");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_STRING_ARRAY, "excluded_bones"), "set_excluded_bones",
               "get_excluded_bones");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "enabled"), "set_enabled", "is_enabled");
}

} // namespace godot
