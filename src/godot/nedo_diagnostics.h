// NedoDiagnostics: scriptable checks of the native core (weights loading, CPU benchmarks).
#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/string.hpp>

namespace godot {

class NedoDiagnostics : public RefCounted {
  GDCLASS(NedoDiagnostics, RefCounted)

protected:
  static void _bind_methods();

public:
  static String get_version();
  static String get_upstream_commit();

  // Returns {ok: bool, error: String, parameters: int, width: int, depth: int}.
  static Dictionary load_weights(const String &path);

  // Runs `iterations` network steps (optionally spread over WorkerThreadPool) on a grid cloth of grid_size x grid_size
  // vertices. Returns {ok, error, vertices, edges, ms_per_iteration, us_per_vertex}.
  static Dictionary benchmark_network(const String &weights_path, int grid_size, int iterations, bool threaded = false);

  // Times the cloth energy gradient on a grid_size x grid_size cloth.
  // Returns {ok, error, vertices, faces, ms_per_gradient}.
  static Dictionary benchmark_cloth_gradient(int grid_size, int iterations);

  // Builds a generated tet mesh ("box": resolution^3 cubic cells, edge `size`; "ball": diameter
  // `size`, resolution cells across, rounded up to even) as a tet model with the given material, and evaluates its
  // elastic energy squashed vertically by `squash` (0..0.9) about its lowest point.
  // Returns {ok, error, vertices: PackedVector3Array, tets: PackedInt32Array (4 per tet),
  // faces: PackedInt32Array (boundary, 3 per face, outward), surface_vertices, surface_edges,
  // graph_edges, volume, min_tet_volume, max_tet_volume, mass, mu, lambda, squashed:
  // PackedVector3Array, energy, max_force}.
  static Dictionary make_tet_mesh(const String &shape, int resolution, double size, double young_modulus,
                                  double poisson_ratio, bool lame_shift, double squash);
};

} // namespace godot
