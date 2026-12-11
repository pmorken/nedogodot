// Divide and Truncate (DAT): intersection-free position updates
// (upstream: nedo/collision/dat.py and collision/separators.py, adapted from Newton;
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers, Apache-2.0).
//
// Given positions `current` that are intersection-free and a proposed update, DAT
//   1. finds, for every snapshot pair (VT / EE) whose swept bounds may overlap, a certified
//      separating plane between the two primitives and places a division plane inside the gap,
//      biased by how fast each side approaches;
//   2. truncates each vertex's step (keeping the smallest fraction over its pairs) so no vertex
//      crosses its division planes;
//   3. limits every vertex to a ball of radius gamma * query_radius / 2 around the snapshot
//      reference, so pairs absent from the snapshot (farther than query_radius) cannot meet.
// It reports `needs_refresh` when a vertex hits that budget, i.e. the snapshot should be rebuilt.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cloth_model.h"
#include "contact_detection.h"
#include "parallel.h"
#include "vec3.h"

namespace nedo {

struct DatParams {
  float query_radius = 0.02F;
  float gamma = 0.85F;

  [[nodiscard]] float budget_radius() const { return gamma * query_radius * 0.5F; }
};

struct ContactSnapshot {
  std::vector<Vec3> reference; // positions the pairs were detected at
  ContactPairs pairs;
};

struct DatResult {
  bool needs_refresh = false;
  size_t truncated_vertices = 0; // vertices whose step was shortened by a division plane
};

class Dat {
public:
  explicit Dat(DatParams params = {}) : params_(params) {}

  [[nodiscard]] const DatParams &params() const { return params_; }

  // Writes the projected positions to `out` (may not alias `current`).
  DatResult project(const ClothModel &model, const ContactSnapshot &snapshot, const std::vector<Vec3> &proposed,
                    const std::vector<Vec3> &current, std::vector<Vec3> &out) {
    return project(model.faces, model.edges, snapshot, proposed, current, out);
  }
  // The same on a mesh given by its faces and edges (a contact mesh with collider triangles). Only
  // vertices below `refresh_vertices` decide needs_refresh (colliders' copies move as a whole, so
  // the caller decides for them after their group step).
  DatResult project(const std::vector<std::array<int32_t, 3>> &faces, const std::vector<std::array<int32_t, 2>> &edges,
                    const ContactSnapshot &snapshot, const std::vector<Vec3> &proposed,
                    const std::vector<Vec3> &current, std::vector<Vec3> &out, size_t refresh_vertices = SIZE_MAX);

  // Per-vertex step fractions from the last projection's division planes (1 = untruncated).
  [[nodiscard]] const std::vector<float> &fractions() const { return fractions_; }
  // The fraction of each vertex's step finally taken (division planes, then the motion budget).
  [[nodiscard]] const std::vector<float> &steps() const { return steps_; }
  // The displacement each vertex proposed in the last projection.
  [[nodiscard]] const std::vector<Vec3> &displacement() const { return displacement_; }

private:
  DatParams params_;
  std::vector<Vec3> displacement_;
  std::vector<std::array<Vec3, 2>> vertex_bounds_;
  std::vector<std::array<Vec3, 2>> face_bounds_;
  std::vector<std::array<Vec3, 2>> edge_bounds_;
  std::vector<float> fractions_;
  std::vector<float> steps_;
};

// Separator building blocks, exposed for unit tests.
namespace separators {

struct Plane {
  bool valid = false;
  Vec3 normal;
  Vec3 point; // division plane passes through `point` with normal `normal`
  float eps = 0.0F;
};

Plane vt_division_plane(const Vec3 &v, const Vec3 &dv, const Vec3 &t0, const Vec3 &dt0, const Vec3 &t1, const Vec3 &dt1,
                        const Vec3 &t2, const Vec3 &dt2);
Plane ee_division_plane(const Vec3 &a0, const Vec3 &da0, const Vec3 &a1, const Vec3 &da1, const Vec3 &b0,
                        const Vec3 &db0, const Vec3 &b1, const Vec3 &db1);
float plane_truncation_t(const Vec3 &v, const Vec3 &dv, const Vec3 &n, const Vec3 &d, float gamma, float min_dist);

} // namespace separators

} // namespace nedo
