# Phase 2 manual tests: GPU port

Phase 2 lands in chunks (see `docs/PLAN.md`). Each chunk adds its section here, and the phase is
signed off once every section passes.

**Build first:** `python -m SCons` from the repo root. Close the Godot editor before building: it
locks the extension DLL. Use the Forward+ renderer (the project default).

## Chunk 1: GPU infrastructure (`rigs/gpu_diagnostics.tscn`)

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run the project (F5). | The launcher also lists **Gpu Diagnostics**. | ✅ |
| 2 | Open Gpu Diagnostics. | A green "GPU OK" line names your GPU and vendor (for example "NVIDIA GeForce RTX 5070 Ti (NVIDIA)"). | ✅ |
| 3 | Press **Run kernel checks**. | One row per kernel and variant (`predict`: inertial, adaptive, gravity) at 1K, 100K and 1M elements, all **pass**. Max errors are about 1e-7, well under the tolerance of about 1e-6. The first row of each size also includes shader compilation, so it takes longer. | ✅ |
| 4 | Press **Run kernel checks** again. | Same results, with no errors in the Output panel. | ✅ |
| 5 | From a terminal in the repo root, run `python tools/check.py --skip tidy`. | A small Godot window opens briefly for the `gpu` step. The summary shows every step `ok`, including `gpu`. | ✅ |
| 6 | From the repo root, run `godot --path project --rendering-method gl_compatibility` (the OpenGL renderer, which has no RenderingDevice) and open Gpu Diagnostics. | A red "No GPU device" line explains that a RenderingDevice renderer is needed. There's no crash, and Run kernel checks is disabled. | ✅ |

## Chunk 2: per-vertex physics on the GPU

New kernels: `body_planes` (collider contact planes), `stretching`, `bending` and `cloth_gradient`
(inertia, gravity, wind, collider contact and friction, plus the summed element terms). Cloth
self-contact comes in chunk 4.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 7 | Open Gpu Diagnostics and press **Run kernel checks**. | Besides the three `predict` rows, each size now has `body_planes` (4 shapes) and `cloth_gradient` (elastic, body contact, body+friction, collapsed) rows, all **pass**. The 1M size takes about 10 s and the window stops responding meanwhile, because the CPU reference runs in double precision on the main thread. | ✅ |
| 8 | Read the `cloth_gradient` rows. | Max errors are around 1e-6 to 1e-5 on gradients of about 1 to 20. The tolerance is 4x the error of the CPU float code on the same input, so it varies per row. The `collapsed` row shows 0 errors: degenerate triangles produce finite values with no NaNs. | ✅ |
| 9 | Open Cloth Drop Sphere and watch for 10 s. | It drapes as before with 0 intersections. (The CPU solver and colliders were refactored to share code with the GPU, so this is a regression check.) | ✅ |

## Chunk 3: the network on the GPU

New kernels: `network_stats`, `network_encode`, `network_block`, `network_head`, `network_scale`
and `network_update`. Together they are the LearnedOptimizer step (features, encoder, graph block,
direction head, global step controller). The kernel-check sizes are now 1K, 10K and 100K: the
double-precision CPU network that the GPU is checked against is slow at 1M.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 10 | Open Gpu Diagnostics and press **Run kernel checks**. | Each size also has `network` rows (fresh history, warm history), all **pass**. Max errors are around 1e-9 on updates of about 3e-4 (about 1e-5 relative). The 100K size takes about 10 s. | ✅ |
| 11 | Press **Run GPU benchmark**. | One row per grid (16x16 to 316x316), each followed by a line of network stage times. At 55x55 (3025 vertices), the network takes about 0.16 ms and the gradient about 0.02 ms, and the 25-iteration estimate is green, about 4.4 ms. Compare with the Phase 0 CPU benchmark (`docs/manual-tests/phase0.md`). | ✅ |
| 12 | Press **Run GPU benchmark** again. | Similar numbers (within about 20%), with no errors in the Output panel. | ✅ |

## Reference numbers (dev machine: RTX 5070 Ti, debug build)

| Kernel | 1K elements (ms) | 100K (ms) | 1M (ms) |
|--------|------------------|-----------|---------|
| predict (adaptive) | 0.14 | 0.27 | 0.66 |
| body_planes (4 shapes) | 2.3 | 2.6 | 4.6 |
| cloth_gradient (body+friction) | 0.25 | 0.5 | 83 |

GPU benchmark (per solver iteration, 50 iterations per submission):

| Grid | Vertices | Gradient (ms) | Network (ms) | 25 iterations (ms) | CPU network, Phase 0 (ms, 1 thread) |
|------|----------|---------------|--------------|--------------------|-------------------------------------|
| 32x32 | 1024 | 0.016 | 0.080 | 2.4 | 29.8 |
| 55x55 | 3025 | 0.016 | 0.158 | 4.4 | 93.7 |
| 100x100 | 10000 | 0.022 | 0.369 | 9.8 | 287.5 |
| 316x316 | 99856 | 0.151 | 3.77 | 98 | not measured |

The Phase 0 CPU column is single-threaded and from before the Phase 1 optimisations; Phase 1's
multithreaded CPU network takes about 2.2 ms per 1K vertices. Network stages at 3025 vertices (ms): stats 0.012, encode 0.019, blocks 0.078, head 0.021,
scale 0.018, update 0.004.

Times are wall clock for one submit + wait on a local device. They include fixed submission
overhead and the upload of freshly created input buffers (which happens on the first submit), so at
1M elements they mostly measure the upload of about 100 MB. Kernel-only GPU timings come with the
benchmark in chunk 6.

## Sign-off

Tester: ________  Date: ________  Build (commit): ________  Notes:
