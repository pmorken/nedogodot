#include "gradient_gather.h"

#include "cloth_elements.h"

namespace nedo {

GradientGather build_gradient_gather(const ClothModel &model) {
  const size_t n = model.vertex_count();
  GradientGather out;
  out.face_slots = 3 * model.faces.size();
  out.slot_count = out.face_slots + 4 * model.hinges.size();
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
  return out;
}

void element_gradients(const ClothModel &model, const std::vector<Vec3> &x, std::vector<Vec3> &slots) {
  const size_t face_slots = 3 * model.faces.size();
  slots.assign(face_slots + 4 * model.hinges.size(), Vec3{});
  double bulk = 0.0;
  double slope = 0.0;
  elements::stretching_coefficients(model.material, bulk, slope);
  for (size_t f = 0; f < model.faces.size(); ++f) {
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
