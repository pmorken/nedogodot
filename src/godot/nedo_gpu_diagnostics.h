// NedoGpuDiagnostics: scriptable checks of the GPU compute layer (device, kernel compilation,
// GPU-vs-CPU kernel comparisons). Every call uses a private local RenderingDevice, so it needs a
// RenderingDevice-based renderer (Forward+ / Mobile) and a window: under --headless every call
// reports available/ok = false with an explanation.
#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/string.hpp>

namespace godot {

class NedoGpuDiagnostics : public RefCounted {
  GDCLASS(NedoGpuDiagnostics, RefCounted)

protected:
  static void _bind_methods();

public:
  // {available: bool, error: String, device_name: String, vendor: String}
  static Dictionary get_device_info();

  // Runs every kernel and its CPU reference on `vertex_count` random elements.
  // {ok: bool (all passed), error: String, device_name: String,
  //  results: Array of {kernel, variant, max_error, max_reference, tolerance, gpu_ms, passed, error}}
  static Dictionary check_kernels(int vertex_count = 4096, int seed = 1);

  // Compiles GLSL compute source on a local device. {ok: bool, error: String}
  static Dictionary compile_glsl(const String &source);
};

} // namespace godot
