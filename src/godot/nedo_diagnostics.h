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
};

} // namespace godot
