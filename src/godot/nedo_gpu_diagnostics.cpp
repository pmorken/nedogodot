#include "nedo_gpu_diagnostics.h"

#include <algorithm>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>

#include "gpu_device.h"
#include "kernel_checks.h"

namespace godot {

void NedoGpuDiagnostics::_bind_methods() {
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("get_device_info"), &NedoGpuDiagnostics::get_device_info);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("check_kernels", "vertex_count", "seed"),
                              &NedoGpuDiagnostics::check_kernels, DEFVAL(4096), DEFVAL(1));
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("compile_glsl", "source"),
                              &NedoGpuDiagnostics::compile_glsl);
}

Dictionary NedoGpuDiagnostics::get_device_info() {
  Dictionary info;
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  info["available"] = device != nullptr;
  info["error"] = error;
  info["device_name"] = device ? device->device_name() : String();
  info["vendor"] = device ? device->vendor_name() : String();
  return info;
}

Dictionary NedoGpuDiagnostics::check_kernels(int vertex_count, int seed) {
  Dictionary out;
  out["ok"] = false;
  out["results"] = Array();
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  out["device_name"] = device ? device->device_name() : String();
  if (!device) {
    out["error"] = error;
    return out;
  }
  const auto results = nedo::gpu::run_kernel_checks(*device, static_cast<uint32_t>(std::max(vertex_count, 0)),
                                                    static_cast<uint32_t>(seed));
  Array rows;
  bool all_passed = !results.empty();
  for (const nedo::gpu::CheckResult &r : results) {
    Dictionary row;
    row["kernel"] = String::utf8(r.kernel.c_str());
    row["variant"] = String::utf8(r.variant.c_str());
    row["max_error"] = r.max_error;
    row["max_reference"] = r.max_reference;
    row["tolerance"] = r.tolerance;
    row["gpu_ms"] = r.gpu_ms;
    row["passed"] = r.passed;
    row["error"] = String::utf8(r.error.c_str());
    rows.push_back(row);
    all_passed = all_passed && r.passed;
  }
  out["results"] = rows;
  out["ok"] = all_passed;
  out["error"] = String();
  return out;
}

Dictionary NedoGpuDiagnostics::compile_glsl(const String &source) {
  Dictionary out;
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  if (device) {
    device->compile("user_source", source, error);
  }
  out["ok"] = error.is_empty();
  out["error"] = error;
  return out;
}

} // namespace godot
