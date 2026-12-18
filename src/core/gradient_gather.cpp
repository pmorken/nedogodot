#include "gradient_gather.h"

#include "cloth_elements.h"

namespace nedo {

GradientGather build_gradient_gather(const ClothModel &model) {
  const size_t n = model.vertex_count();
  GradientGather out;
  out.face_slots = 3 * model.faces.size();
  out.tet_slots = out.face_slots + 4 * model.hinges.size();
  out.stitch_slots = out.tet_slots + 4 * model.tets.size();
  out.slot_count = out.stitch_slots + 3 * model.stitches.size();
  std::vector<int32_t> count(n, 0);
  for (const auto &face : model.faces) {
    for (const int32_t v : face) {
      ++count[static_cast<size_t>(v)];
    }
  }
  for (const auto &hinge : model.hinges) {
    for (const int32_t v : hinge) {
      ++count[static_cast<size_t>(v)];
    }
  }
  for (const auto &tet : model.tets) {
    for (const int32_t v : tet) {
      ++count[static_cast<size_t>(v)];
    }
  }
  for (const auto &stitch : model.stitches) {
    for (const int32_t v : stitch) {
      ++count[static_cast<size_t>(v)];
    }
  }
  out.offsets.assign(n + 1, 0);
  for (size_t v = 0; v < n; ++v) {
    out.offsets[v + 1] = out.offsets[v] + count[v];
  }
  out.slots.resize(static_cast<size_t>(out.offsets[n]));
  std::vector<int32_t> cursor(out.offsets.begin(), out.offsets.end() - 1);
  // Slots are visited in ascending order, so each vertex's list is ascending.
  for (size_t f = 0; f < model.faces.size(); ++f) {
    for (size_t c = 0; c < 3; ++c) {
      const auto v = static_cast<size_t>(model.faces[f][c]);
      out.slots[static_cast<size_t>(cursor[v]++)] = static_cast<int32_t>(3 * f + c);
    }
  }
  for (size_t h = 0; h < model.hinges.size(); ++h) {
    for (size_t c = 0; c < 4; ++c) {
      const auto v = static_cast<size_t>(model.hinges[h][c]);
      out.slots[static_cast<size_t>(cursor[v]++)] = static_cast<int32_t>(out.face_slots + 4 * h + c);
    }
  }
  for (size_t t = 0; t < model.tets.size(); ++t) {
    for (size_t c = 0; c < 4; ++c) {
      const auto v = static_cast<size_t>(model.tets[t][c]);
      out.slots[static_cast<size_t>(cursor[v]++)] = static_cast<int32_t>(out.tet_slots + 4 * t + c);
    }
  }
  for (size_t s = 0; s < model.stitches.size(); ++s) {
    for (size_t c = 0; c < 3; ++c) {
      const auto v = static_cast<size_t>(model.stitches[s][c]);
      out.slots[static_cast<size_t>(cursor[v]++)] = static_cast<int32_t>(out.stitch_slots + 3 * s + c);
    }
  }
  return out;
}

void element_gradients(const ClothModel &model, const std::vector<Vec3> &x, std::vector<Vec3> &slots) {
  const size_t face_slots = 3 * model.faces.size();
  const size_t tet_slots = face_slots + 4 * model.hinges.size();
  const size_t stitch_slots = tet_slots + 4 * model.tets.size();
  slots.assign(stitch_slots + 3 * model.stitches.size(), Vec3{});
  // Tet boundary faces (zero area) have no cloth stretching: their slots stay zero.
  double bulk = 0.0;
  double slope = 0.0;
  elements::stretching_coefficients(model.material, bulk, slope);
  for (size_t f = 0; f < model.faces.size(); ++f) {
    if (model.face_area[f] == 0.0F) {
      continue;
    }
    const auto &face = model.faces[f];
    const Vec3 &xi = x[static_cast<size_t>(face[0])];
    const elements::Stretching<float> s = elements::stretching(
        x[static_cast<size_t>(face[1])] - xi, x[static_cast<size_t>(face[2])] - xi, model.dm_inverse[f],
        model.face_area[f], model.material.tri_ke, static_cast<float>(bulk), static_cast<float>(slope), false, true);
    slots[3 * f] = -(s.g1 + s.g2);
    slots[3 * f + 1] = s.g1;
    slots[3 * f + 2] = s.g2;
  }
  for (size_t h = 0; h < model.hinges.size(); ++h) {
    const auto &hinge = model.hinges[h];
    const elements::Bending<float> b = elements::bending(
        x[static_cast<size_t>(hinge[0])], x[static_cast<size_t>(hinge[1])], x[static_cast<size_t>(hinge[2])],
        x[static_cast<size_t>(hinge[3])], model.bending_weight[h], false, true);
    for (size_t c = 0; c < 4; ++c) {
      slots[face_slots + 4 * h + c] = b.g[c];
    }
  }
  for (size_t t = 0; t < model.tets.size(); ++t) {
    const auto &tet = model.tets[t];
    const elements::TetElasticity<float> e = elements::tet_elasticity(
        x[static_cast<size_t>(tet[0])], x[static_cast<size_t>(tet[1])], x[static_cast<size_t>(tet[2])],
        x[static_cast<size_t>(tet[3])], model.tet_dm_inverse[t], model.tet_weight[t], model.tet_mu, model.tet_lambda,
        false, true);
    for (size_t c = 0; c < 4; ++c) {
      slots[tet_slots + 4 * t + c] = e.g[c];
    }
  }
  for (size_t s = 0; s < model.stitches.size(); ++s) {
    const auto &[i, j, k] = model.stitches[s];
    const float r = model.stitch_ratio[s];
    const Vec3 force =
        model.stitch_stiffness[s] *
        elements::stitch_gap(x[static_cast<size_t>(i)], x[static_cast<size_t>(j)], x[static_cast<size_t>(k)], r);
    slots[stitch_slots + 3 * s] = force;
    slots[stitch_slots + 3 * s + 1] = -(1.0F - r) * force;
    slots[stitch_slots + 3 * s + 2] = -r * force;
  }
}

void gather_gradients(const GradientGather &gather, const std::vector<Vec3> &slots, std::vector<Vec3> &gradient) {
  for (size_t v = 0; v + 1 < gather.offsets.size(); ++v) {
    Vec3 sum = gradient[v];
    for (auto k = static_cast<size_t>(gather.offsets[v]); k < static_cast<size_t>(gather.offsets[v + 1]); ++k) {
      sum += slots[static_cast<size_t>(gather.slots[k])];
    }
    gradient[v] = sum;
  }
}

} // namespace nedo
