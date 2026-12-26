#include "contact_buffers.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace nedo::gpu {

namespace {

uint32_t table_size_for(uint32_t count) {
  uint32_t size = 64;
  while (size < 2 * count) {
    size *= 2;
  }
  return size;
}

Buffer uints(Device &device, size_t count) { return {device, static_cast<uint32_t>(count * sizeof(uint32_t))}; }

struct FillPush {
  uint32_t count;
  uint32_t value;
  uint32_t pad[2];
};

struct ScanPush {
  uint32_t count;
  uint32_t capacity;
  uint32_t status_index;
  uint32_t pad;
};

struct CountPush {
  uint32_t face_count;
  uint32_t edge_count;
  uint32_t pad[2];
};

struct GridPush {
  uint32_t count;
  uint32_t mode;
  uint32_t table_size;
  uint32_t extent_index;
  float radius;
  float extent_factor;
  uint32_t mask_offset;
  uint32_t simulated; // primitives at or past this are colliders'
};
static_assert(sizeof(GridPush) == 32, "must match contact_grid.glsl");

struct PairsPush {
  uint32_t count;
  uint32_t kind;
  uint32_t mode;
  uint32_t table_size;
  float radius;
  float edge_epsilon;
  uint32_t capacity;
  uint32_t flags; // 1: filter, 2: query mask
  uint32_t simulated_vertices;
  uint32_t simulated_faces;
  uint32_t simulated_edges;
  uint32_t large_count;
};
static_assert(sizeof(PairsPush) == 48, "must match contact_pairs.glsl");

struct IncidencePush {
  uint32_t count;
  uint32_t kind;
  uint32_t mode;
  uint32_t pair_base;
  uint32_t capacity;
  uint32_t simulated_a;
  uint32_t simulated_b;
  uint32_t pad;
};
static_assert(sizeof(IncidencePush) == 32, "must match contact_incidence.glsl");

constexpr uint32_t kStatusScratch = 3; // status slot written by the bucket scans (never overflow)
constexpr size_t kMaxSpan = 64;        // GRID_MAX_SPAN in contact_grid.glsl

} // namespace

ContactBuffers ContactBuffers::create(Device &device, const ClothModel &model, const ContactFilter *filter,
                                      float radius, float edge_epsilon, uint32_t pairs_per_owner,
                                      const std::vector<int32_t> *query_vertices, const ContactMesh *contact_mesh) {
  ContactBuffers c;
  c.vertex_count = static_cast<uint32_t>(model.vertex_count());
  c.face_count = static_cast<uint32_t>(model.faces.size());
  c.edge_count = static_cast<uint32_t>(model.edges.size());
  c.simulated_vertices = c.vertex_count;
  c.simulated_faces = c.face_count;
  c.simulated_edges = c.edge_count;
  std::vector<int32_t> large_mask;
  if (contact_mesh != nullptr) {
    c.vertex_count = static_cast<uint32_t>(contact_mesh->vertex_count);
    c.face_count = static_cast<uint32_t>(contact_mesh->faces.size());
    c.edge_count = static_cast<uint32_t>(contact_mesh->edges.size());
    c.simulated_vertices = static_cast<uint32_t>(contact_mesh->simulated_vertices);
    c.simulated_faces = static_cast<uint32_t>(contact_mesh->simulated_faces);
    c.simulated_edges = static_cast<uint32_t>(contact_mesh->simulated_edges);
    query_vertices = &contact_mesh->query_vertices;
    c.large_face_count = static_cast<uint32_t>(contact_mesh->large_faces.size());
    c.large_edge_count = static_cast<uint32_t>(contact_mesh->large_edges.size());
    large_mask.assign(static_cast<size_t>(c.face_count) + c.edge_count, 0);
    for (const int32_t f : contact_mesh->large_faces) {
      large_mask[static_cast<size_t>(f)] = 1;
    }
    for (const int32_t e : contact_mesh->large_edges) {
      large_mask[c.face_count + static_cast<size_t>(e)] = 1;
    }
    c.large_faces = c.large_face_count > 0 ? Buffer::from_ints(device, contact_mesh->large_faces) : uints(device, 1);
    c.large_edges = c.large_edge_count > 0 ? Buffer::from_ints(device, contact_mesh->large_edges) : uints(device, 1);
  } else {
    large_mask.assign(static_cast<size_t>(c.face_count) + c.edge_count, 0);
    c.large_faces = uints(device, 1);
    c.large_edges = uints(device, 1);
  }
  c.large_mask = large_mask.empty() ? uints(device, 1) : Buffer::from_ints(device, large_mask);
  c.face_table = table_size_for(c.face_count);
  c.edge_table = table_size_for(c.edge_count);
  c.vt_capacity = std::max<uint32_t>(pairs_per_owner * c.vertex_count, 1024);
  c.ee_capacity = std::max<uint32_t>(pairs_per_owner * c.edge_count, 1024);
  c.radius = radius;
  c.edge_epsilon = edge_epsilon;
  c.use_filter = filter != nullptr;
  if (filter != nullptr) {
    const ContactFilter::Rows rows = filter->rows(c.vertex_count);
    c.filter_vt_offsets = Buffer::from_ints(device, rows.vt_offsets);
    c.filter_vt_faces = Buffer::from_ints(device, rows.vt_faces);
    c.filter_ee_offsets = Buffer::from_ints(device, rows.ee_offsets);
    c.filter_ee_others = Buffer::from_ints(device, rows.ee_others);
  } else {
    c.filter_vt_offsets = uints(device, 1);
    c.filter_vt_faces = uints(device, 1);
    c.filter_ee_offsets = uints(device, 1);
    c.filter_ee_others = uints(device, 1);
  }
  c.use_query = query_vertices != nullptr;
  if (query_vertices != nullptr) {
    std::vector<int32_t> mask(c.vertex_count, 0);
    for (const int32_t v : *query_vertices) {
      mask[static_cast<size_t>(v)] = 1;
    }
    c.query_mask = Buffer::from_ints(device, mask);
  } else {
    c.query_mask = uints(device, 1);
  }
  c.extents = uints(device, 4);
  c.face_bounds = Buffer(device, static_cast<uint32_t>(2 * c.face_count * sizeof(Vec3)));
  c.edge_bounds = Buffer(device, static_cast<uint32_t>(2 * c.edge_count * sizeof(Vec3)));
  c.face_bucket_count = uints(device, c.face_table);
  c.face_bucket_offsets = uints(device, c.face_table + 1);
  c.face_bucket_cursor = uints(device, c.face_table);
  // A spanning collider primitive takes up to kMaxSpan slots (contact_grid.glsl).
  const size_t face_slots = c.simulated_faces + kMaxSpan * static_cast<size_t>(c.face_count - c.simulated_faces);
  const size_t edge_slots = c.simulated_edges + kMaxSpan * static_cast<size_t>(c.edge_count - c.simulated_edges);
  c.face_items = uints(device, face_slots);
  c.face_slot_bounds = Buffer(device, static_cast<uint32_t>(2 * face_slots * sizeof(Vec3)));
  c.edge_bucket_count = uints(device, c.edge_table);
  c.edge_bucket_offsets = uints(device, c.edge_table + 1);
  c.edge_bucket_cursor = uints(device, c.edge_table);
  c.edge_items = uints(device, edge_slots);
  c.edge_slot_bounds = Buffer(device, static_cast<uint32_t>(2 * edge_slots * sizeof(Vec3)));
  c.vt_count = uints(device, c.vertex_count);
  c.vt_offsets = uints(device, c.vertex_count + 1);
  c.vt_faces = uints(device, c.vt_capacity);
  c.vt_owner = uints(device, c.vt_capacity);
  c.ee_count = uints(device, c.edge_count);
  c.ee_offsets = uints(device, c.edge_count + 1);
  c.ee_others = uints(device, c.ee_capacity);
  c.ee_owner = uints(device, c.ee_capacity);
  c.vt_scratch = uints(device, static_cast<size_t>(c.vertex_count) * kScratchWidth);
  c.ee_scratch = uints(device, static_cast<size_t>(c.edge_count) * kScratchWidth);
  c.status = uints(device, 4);
  c.reference = Buffer(device, static_cast<uint32_t>(c.vertex_count * sizeof(Vec3)));
  const size_t slots = 4 * (static_cast<size_t>(c.vt_capacity) + c.ee_capacity);
  c.inc_count = uints(device, c.vertex_count);
  c.inc_offsets = uints(device, c.vertex_count + 1);
  c.inc_cursor = uints(device, c.vertex_count);
  c.inc_slots = uints(device, slots);
  c.contact_slots = Buffer(device, static_cast<uint32_t>(slots * sizeof(Vec3)));
  c.contact_sum = Buffer(device, static_cast<uint32_t>(c.vertex_count * sizeof(Vec3)));
  return c;
}

ContactPairs ContactBuffers::download_pairs(bool *overflow) const {
  uint32_t flags[4] = {};
  status.download(flags, sizeof(flags));
  if (overflow != nullptr) {
    *overflow = flags[0] != 0 || flags[1] != 0;
  }
  uint32_t vt_total = 0;
  uint32_t ee_total = 0;
  vt_offsets.download(&vt_total, sizeof(uint32_t), vertex_count * static_cast<uint32_t>(sizeof(uint32_t)));
  ee_offsets.download(&ee_total, sizeof(uint32_t), edge_count * static_cast<uint32_t>(sizeof(uint32_t)));
  vt_total = std::min(vt_total, vt_capacity);
  ee_total = std::min(ee_total, ee_capacity);
  ContactPairs pairs;
  pairs.vt_vertex.resize(vt_total);
  pairs.vt_face.resize(vt_total);
  pairs.ee_a.resize(ee_total);
  pairs.ee_b.resize(ee_total);
  if (vt_total > 0) {
    vt_owner.download(pairs.vt_vertex.data(), vt_total * static_cast<uint32_t>(sizeof(int32_t)));
    vt_faces.download(pairs.vt_face.data(), vt_total * static_cast<uint32_t>(sizeof(int32_t)));
  }
  if (ee_total > 0) {
    ee_owner.download(pairs.ee_a.data(), ee_total * static_cast<uint32_t>(sizeof(int32_t)));
    ee_others.download(pairs.ee_b.data(), ee_total * static_cast<uint32_t>(sizeof(int32_t)));
  }
  return pairs;
}

bool ContactBuffers::upload_pairs(const ContactPairs &pairs, const std::vector<Vec3> &positions) {
  if (pairs.vt_count() > vt_capacity || pairs.ee_count() > ee_capacity) {
    return false;
  }
  auto offsets_of = [](const std::vector<int32_t> &owners, uint32_t owner_count) {
    std::vector<uint32_t> offsets(owner_count + 1, 0);
    for (const int32_t o : owners) {
      ++offsets[static_cast<size_t>(o) + 1];
    }
    for (size_t i = 0; i < owner_count; ++i) {
      offsets[i + 1] += offsets[i];
    }
    return offsets;
  };
  const std::vector<uint32_t> vt = offsets_of(pairs.vt_vertex, vertex_count);
  const std::vector<uint32_t> ee = offsets_of(pairs.ee_a, edge_count);
  vt_offsets.upload(vt.data(), static_cast<uint32_t>(vt.size() * sizeof(uint32_t)));
  ee_offsets.upload(ee.data(), static_cast<uint32_t>(ee.size() * sizeof(uint32_t)));
  const auto int_bytes = [](size_t n) { return static_cast<uint32_t>(n * sizeof(int32_t)); };
  if (pairs.vt_count() > 0) {
    vt_owner.upload(pairs.vt_vertex.data(), int_bytes(pairs.vt_count()));
    vt_faces.upload(pairs.vt_face.data(), int_bytes(pairs.vt_count()));
  }
  if (pairs.ee_count() > 0) {
    ee_owner.upload(pairs.ee_a.data(), int_bytes(pairs.ee_count()));
    ee_others.upload(pairs.ee_b.data(), int_bytes(pairs.ee_count()));
  }
  const uint32_t clear[4] = {0, 0, 0, 0};
  status.upload(clear, sizeof(clear));
  reference.upload(positions.data(), static_cast<uint32_t>(positions.size() * sizeof(Vec3)));
  return true;
}

bool build_contact_incidence(Device &device, Commands &commands, const ClothBuffers &cloth, ContactBuffers &c,
                             godot::String &error) {
  const Kernel *fill = device.kernel("fill_uint", error);
  const Kernel *scan = fill != nullptr ? device.kernel("scan", error) : nullptr;
  const Kernel *incidence = scan != nullptr ? device.kernel("contact_incidence", error) : nullptr;
  const Kernel *sort = incidence != nullptr ? device.kernel("contact_incidence_sort", error) : nullptr;
  if (sort == nullptr) {
    return false;
  }
  const FillPush zero_count{c.vertex_count, 0, {0, 0}};
  commands.dispatch(*fill, {&c.inc_count}, &zero_count, sizeof(zero_count), c.vertex_count);
  commands.dispatch(*fill, {&c.inc_cursor}, &zero_count, sizeof(zero_count), c.vertex_count);
  commands.barrier();
  const std::initializer_list<const Buffer *> vt_buffers = {&cloth.faces, &cloth.edges,   &c.vt_offsets, &c.vt_faces,
                                                            &c.inc_count, &c.inc_offsets, &c.inc_cursor, &c.inc_slots};
  const std::initializer_list<const Buffer *> ee_buffers = {&cloth.faces, &cloth.edges,   &c.ee_offsets, &c.ee_others,
                                                            &c.inc_count, &c.inc_offsets, &c.inc_cursor, &c.inc_slots};
  IncidencePush vt{c.vertex_count, 0, 0, 0, c.vt_capacity, c.simulated_vertices, c.simulated_faces, 0};
  IncidencePush ee{c.edge_count, 1, 0, c.vt_capacity, c.ee_capacity, c.simulated_edges, 0, 0};
  commands.dispatch(*incidence, vt_buffers, &vt, sizeof(vt), c.vertex_count);
  commands.dispatch(*incidence, ee_buffers, &ee, sizeof(ee), c.edge_count);
  commands.barrier();
  const ScanPush scan_push{c.vertex_count, std::numeric_limits<uint32_t>::max(), kStatusScratch, 0};
  commands.dispatch_groups(*scan, {&c.inc_count, &c.inc_offsets, &c.status}, &scan_push, sizeof(scan_push), 1);
  commands.barrier();
  vt.mode = 1;
  ee.mode = 1;
  commands.dispatch(*incidence, vt_buffers, &vt, sizeof(vt), c.vertex_count);
  commands.dispatch(*incidence, ee_buffers, &ee, sizeof(ee), c.edge_count);
  commands.barrier();
  const FillPush sort_push{c.vertex_count, 0, {0, 0}};
  commands.dispatch_groups(*sort, {&c.inc_offsets, &c.inc_slots}, &sort_push, sizeof(sort_push), c.vertex_count);
  return true;
}

bool detect_contacts(Device &device, Commands &commands, const ClothBuffers &cloth, ContactBuffers &c, const Buffer &x,
                     godot::String &error) {
  const Kernel *fill = device.kernel("fill_uint", error);
  const Kernel *scan = fill != nullptr ? device.kernel("scan", error) : nullptr;
  const Kernel *bounds = scan != nullptr ? device.kernel("contact_bounds", error) : nullptr;
  const Kernel *grid = bounds != nullptr ? device.kernel("contact_grid", error) : nullptr;
  const Kernel *pairs = grid != nullptr ? device.kernel("contact_pairs", error) : nullptr;
  const Kernel *copy = pairs != nullptr ? device.kernel("copy_uint", error) : nullptr;
  if (copy == nullptr) {
    return false;
  }
  const FillPush copy_push{3 * c.vertex_count, 0, {0, 0}};
  commands.dispatch(*copy, {&x, &c.reference}, &copy_push, sizeof(copy_push), 3 * c.vertex_count);
  auto zero = [&](const Buffer &buffer, uint32_t count) {
    const FillPush push{count, 0, {0, 0}};
    commands.dispatch(*fill, {&buffer}, &push, sizeof(push), count);
  };
  auto run_scan = [&](const Buffer &counts, const Buffer &offsets, uint32_t count, uint32_t capacity,
                      uint32_t status_index) {
    const ScanPush push{count, capacity, status_index, 0};
    commands.dispatch_groups(*scan, {&counts, &offsets, &c.status}, &push, sizeof(push), 1);
  };
  constexpr uint32_t kUnlimited = std::numeric_limits<uint32_t>::max();

  zero(c.extents, 4);
  zero(c.face_bucket_count, c.face_table);
  zero(c.face_bucket_cursor, c.face_table);
  zero(c.edge_bucket_count, c.edge_table);
  zero(c.edge_bucket_cursor, c.edge_table);
  commands.barrier();

  const CountPush bounds_push{c.face_count, c.edge_count, {c.simulated_faces, c.simulated_edges}};
  commands.dispatch(*bounds,
                    {&x, &cloth.faces, &cloth.edges, &c.face_bounds, &c.edge_bounds, &c.extents, &c.large_mask},
                    &bounds_push, sizeof(bounds_push), c.face_count + c.edge_count);
  commands.barrier();

  // Hash grids: count, scan, fill.
  GridPush face_grid{c.face_count, 0, c.face_table, 0, c.radius, 0.5F, 0, c.simulated_faces};
  GridPush edge_grid{c.edge_count, 0, c.edge_table, 1, c.radius, 1.0F, c.face_count, c.simulated_edges};
  const std::initializer_list<const Buffer *> face_grid_buffers = {
      &c.face_bounds,        &c.extents,    &c.face_bucket_count, &c.face_bucket_offsets,
      &c.face_bucket_cursor, &c.face_items, &c.face_slot_bounds,  &c.large_mask};
  const std::initializer_list<const Buffer *> edge_grid_buffers = {
      &c.edge_bounds,        &c.extents,    &c.edge_bucket_count, &c.edge_bucket_offsets,
      &c.edge_bucket_cursor, &c.edge_items, &c.edge_slot_bounds,  &c.large_mask};
  commands.dispatch(*grid, face_grid_buffers, &face_grid, sizeof(face_grid), c.face_count);
  commands.dispatch(*grid, edge_grid_buffers, &edge_grid, sizeof(edge_grid), c.edge_count);
  commands.barrier();
  run_scan(c.face_bucket_count, c.face_bucket_offsets, c.face_table, kUnlimited, kStatusScratch);
  run_scan(c.edge_bucket_count, c.edge_bucket_offsets, c.edge_table, kUnlimited, kStatusScratch);
  commands.barrier();
  face_grid.mode = 1;
  edge_grid.mode = 1;
  commands.dispatch(*grid, face_grid_buffers, &face_grid, sizeof(face_grid), c.face_count);
  commands.dispatch(*grid, edge_grid_buffers, &edge_grid, sizeof(edge_grid), c.edge_count);
  commands.barrier();

  commands.stage("detect_grid");

  // Pair rows: count, scan (with overflow check), fill + sort.
  const uint32_t filter = c.use_filter ? 1U : 0U;
  const uint32_t query = c.use_query ? 2U : 0U;
  PairsPush vt{c.vertex_count,
               0,
               0,
               c.face_table,
               c.radius,
               c.edge_epsilon,
               c.vt_capacity,
               filter | query,
               c.simulated_vertices,
               c.simulated_faces,
               c.simulated_edges,
               c.large_face_count};
  PairsPush ee{c.edge_count,
               1,
               0,
               c.edge_table,
               c.radius,
               c.edge_epsilon,
               c.ee_capacity,
               filter,
               c.simulated_vertices,
               c.simulated_faces,
               c.simulated_edges,
               c.large_edge_count};
  const std::initializer_list<const Buffer *> vt_buffers = {&x,
                                                            &cloth.faces,
                                                            &cloth.edges,
                                                            &c.face_bounds,
                                                            &c.edge_bounds,
                                                            &c.extents,
                                                            &c.face_bucket_offsets,
                                                            &c.face_items,
                                                            &c.filter_vt_offsets,
                                                            &c.filter_vt_faces,
                                                            &c.vt_count,
                                                            &c.vt_offsets,
                                                            &c.vt_faces,
                                                            &c.vt_owner,
                                                            &c.face_slot_bounds,
                                                            &c.vt_scratch,
                                                            &c.query_mask,
                                                            &c.large_faces};
  const std::initializer_list<const Buffer *> ee_buffers = {&x,
                                                            &cloth.faces,
                                                            &cloth.edges,
                                                            &c.face_bounds,
                                                            &c.edge_bounds,
                                                            &c.extents,
                                                            &c.edge_bucket_offsets,
                                                            &c.edge_items,
                                                            &c.filter_ee_offsets,
                                                            &c.filter_ee_others,
                                                            &c.ee_count,
                                                            &c.ee_offsets,
                                                            &c.ee_others,
                                                            &c.ee_owner,
                                                            &c.edge_slot_bounds,
                                                            &c.ee_scratch,
                                                            &c.query_mask,
                                                            &c.large_edges};
  commands.dispatch_groups(*pairs, vt_buffers, &vt, sizeof(vt), c.vertex_count); // a workgroup per row
  commands.dispatch_groups(*pairs, ee_buffers, &ee, sizeof(ee), c.edge_count);
  commands.barrier();
  run_scan(c.vt_count, c.vt_offsets, c.vertex_count, c.vt_capacity, 0);
  run_scan(c.ee_count, c.ee_offsets, c.edge_count, c.ee_capacity, 1);
  commands.barrier();
  vt.mode = 1;
  ee.mode = 1;
  commands.dispatch_groups(*pairs, vt_buffers, &vt, sizeof(vt), c.vertex_count); // a workgroup per row
  commands.dispatch_groups(*pairs, ee_buffers, &ee, sizeof(ee), c.edge_count);
  commands.barrier();
  commands.stage("detect_pairs");
  const bool ok = build_contact_incidence(device, commands, cloth, c, error);
  commands.barrier();
  commands.stage("detect_incidence");
  return ok;
}

} // namespace nedo::gpu
