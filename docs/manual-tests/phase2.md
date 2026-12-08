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

## Reference numbers (dev machine: RTX 5070 Ti, debug build)

| Kernel | 1K elements (ms) | 100K (ms) | 1M (ms) |
|--------|------------------|-----------|---------|
| predict (adaptive) | 0.14 | 0.27 | 0.66 |

Times are wall clock for submit + wait on a local device (inputs already uploaded), so they include
fixed submission overhead. Kernel-only GPU timings come with the benchmark in chunk 6.

## Sign-off

Tester: ________  Date: ________  Build (commit): ________  Notes:
