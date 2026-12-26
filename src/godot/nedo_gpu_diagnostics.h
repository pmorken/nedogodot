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

  // Runs every kernel and its CPU reference on `vertex_count` random elements; the network checks use
  // the weights at `weights_path`.
  // {ok: bool (all passed), error: String, device_name: String,
  //  results: Array of {kernel, variant, max_error, max_reference, tolerance, gpu_ms, passed, error}}
  static Dictionary check_kernels(int vertex_count, int seed, const String &weights_path);

  // Compares whole solver steps on the GPU with the CPU solver (a two-layer sheet falling onto a
  // sphere, at most 3200 vertices) and checks a free-running GPU simulation for intersections.
  // Same dictionary as check_kernels. `check` in [0, get_solver_check_count()) runs only that check
  // (callers show progress between them, since each takes a few seconds); -1 runs all.
  static Dictionary check_solver(int vertex_count, int seed, int check, const String &weights_path);
  static int get_solver_check_count();

  // GPU time per solver iteration on a grid_size x grid_size cloth: `iterations` repetitions in one
  // submission after a warm-up. {ok, error, vertices, gradient_ms, network_ms,
  // network_stage_ms: {stage name: ms}, and on two stacked layers of about the same size:
  // contact_vertices, contact_pairs, detect_ms, contact_gradient_ms, dat_ms}
  static Dictionary benchmark(int grid_size, int iterations, const String &weights_path);

  // Whole frames of the GPU solver: two stacked layers of about grid_size^2 vertices in total fall
  // onto a sphere, `substeps` steps of `iterations` iterations per frame, one submission per frame.
  // {ok, error, vertices, frame_ms, record_ms (CPU recording time), dispatches, detections (per
  // frame), contact_pairs, pairs_per_owner}
  // settle_frames untimed frames come first: a few time the cloth falling (frequent re-detection),
  // about 120 time it draped over the sphere.
  static Dictionary benchmark_solver(int grid_size, int iterations, int substeps, int frames, int settle_frames,
                                     const String &weights_path);
  // Whole frames of `bodies` soft balls in upstream's squishy-ball configuration dropped onto a
  // floor, in one shared solver or one each (nedo::gpu::benchmark_soft_bodies). {ok, error, vertices,
  // solvers, frame_ms, record_ms, dispatches, detections}
  static Dictionary benchmark_soft_bodies(int bodies, int resolution, bool shared, int iterations, int substeps,
                                          int frames, int settle_frames, const String &weights_path);

  // A skinned mesh collider's cost per tick (nedo::gpu::benchmark_deforming_collider): a tube of
  // about `triangles` triangles and `cloth_vertices` points near it. {ok, error, triangles,
  // vertices, cloth_vertices, skin_ms, skin_parallel_ms, refit_ms, pack_ms, upload_ms, upload_bytes,
  // planes_ms, rigid_planes_ms}
  static Dictionary benchmark_deforming_collider(int triangles, int cloth_vertices, int ticks);

  // Stage profiling of every GPU body group in the scene (GpuSimulation::set_stage_profiling): their
  // step statistics gain gpu_stages {stage: GPU ms of one substep}. For measures; slows the step.
  static void set_stage_profiling(bool enabled);
  static bool get_stage_profiling();
  // With stage profiling on, time each dispatch instead (GpuSimulation::set_dispatch_profiling): the
  // statistics gain gpu_dispatches {kernel: GPU ms of one substep}, gpu_dispatch_calls {kernel:
  // dispatches a substep} and gpu_dispatch_count, once a window of dispatches each frame has covered
  // the substep (a few frames).
  static void set_dispatch_profiling(bool enabled);
  static bool get_dispatch_profiling();

  // Compiles GLSL compute source on a local device. {ok: bool, error: String}
  static Dictionary compile_glsl(const String &source);
};

} // namespace godot
