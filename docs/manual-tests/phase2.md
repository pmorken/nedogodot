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

## Chunk 4: contact detection, self-contact and DAT on the GPU

New kernels: `contact_bounds`, `contact_grid`, `contact_pairs` (detection), `contact_incidence` and
`contact_incidence_sort` (which contact forces each vertex receives), `contact_terms` (self-contact
forces), `dat_prepare`, `dat_clip` and `dat_apply` (DAT), plus `fill_uint`, `scan` and `copy_uint`.
New rig: **Gpu Dat Shaker**. Three stacked layers get a random jolt every frame, and GPU DAT keeps
them apart. It is not a physics simulation; the solver moves to the GPU in chunk 5.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 13 | Open Gpu Diagnostics and press **Run kernel checks**. | New rows, all **pass**: `detect_contacts` (3 layers: 0 mismatches against the CPU, about 500K pairs at 3K vertices), `cloth_gradient` self-contact, `dat` vs cpu (positions within the tolerance shown) and `dat` 20 random rounds (0 intersections). | ✅ |
| 14 | Press **Run GPU benchmark**. | Each grid up to 100x100 has a "self-contact" line. At 55x55 (3042 vertices, about 345K pairs): detect about 1.1 ms, gradient about 0.18 ms, DAT about 0.06 ms, and the "25 iters + 5 detections" estimate is green (about 15 ms). The 316x316 grid has no self-contact line (skipped: too much memory). | ✅ |
| 15 | Open **Gpu Dat Shaker** and watch for 20 s. | The view is low at one corner of three layers (blue top, yellow middle, red bottom). They jitter and squeeze together but stay in order. "intersections 0" and "max seen 0" throughout; "truncated" is above 0 and "detections" keeps rising. | ✅ |
| 16 | Press Up three times (jolt about 6.8 mm, larger than the 6 mm layer gap) and watch for 10 s. | Still 0 intersections: DAT truncates the steps that would cross. The layers look more crumpled. | ✅ |
| 17 | Press D (DAT off). | Within a second the colours poke through each other and the intersection count rises above 0. This is what DAT prevents. | ✅ |
| 18 | Press R, then D if DAT shows OFF. | A clean restart with DAT on; intersections back to 0. | ✅ |

## Chunk 5: the whole step on the GPU, drawn without readback

`NedoCloth3D` has a new **backend** property (GPU by default, CPU). On the GPU the whole substep runs
in compute shaders on the main RenderingDevice: predict, the start-of-step projection, every
iteration (gradient, network, proposal, DAT) and the end of the step. DAT's requests for a fresh
contact snapshot are handled on the GPU (a small "gate" kernel switches the detection kernels on or
off through indirect dispatch), so nothing is read back. The cloth is drawn from two textures
(position and normal per vertex) by a vertex shader; statistics and the culling box arrive a frame
or two late through asynchronous readback. Every rig HUD shows the backend; **B** switches every cloth
between GPU and CPU, carrying the simulation over.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 19 | Open Gpu Diagnostics and press **Run solver checks** (takes about 15 s). | Five rows, all **pass**. The first three compare GPU and CPU steps (adaptive with self-contact; inertial with pins; gravity without self-contact): max error about 1e-6 to 3e-5 m, well under the tolerance, and the detection and truncation counts are equal for cpu and gpu. The fourth (90 GPU steps from rest) shows 0 intersections. The fifth (capacity 1 pair per owner) shows "overflow reported, held still (moved 0.000000 m)", growth to about 37 pairs per owner, then normal steps. | ✅ |
| 20 | Press **Run GPU benchmark**. | After the earlier tables, a "Whole frames on the GPU solver" table for grids up to 100x100. At 55x55 (3042 vertices) a frame takes about 21 ms (orange: over the 16.7 ms budget; this falling scene re-detects about 8 times per frame) with 2540 dispatches. Even 16x16 takes about 14 ms: the cost is per dispatch, not per vertex (see docs/PLAN.md; chunk 6 works on it). | ✅ |
| 21 | Open **Cloth Hanging** and watch for 10 s, then press W (wind) and C (capsule). | The HUD shows "Curtain [GPU]" with "GPU x ms per tick" (about 4 ms) and "CPU x ms" (about 1.3 ms). The curtain looks and behaves as on the CPU (Phase 1 steps 1-4): smooth shading on both sides, a shadow, 0 intersections. | ✅ |
| 22 | Press **B** several times, a few seconds apart. | The HUD alternates between [GPU] and [CPU] ("frame x ms" on the CPU). The curtain continues from where it was each time, with no jump or restart. | ✅ |
| 23 | Open **Cloth Self Fold**, **Cloth Layers** and **Cloth Drop Sphere** in turn, about 20 s each. | All show [GPU] and 0 intersections ("max self-intersections seen: 0"). Cloth Layers keeps its three layer colours; in Cloth Drop Sphere, I still cycles the iterations and restarts the drop. | ✅ |
| 24 | In any cloth rig, drag with the right mouse button (orbit) and the middle button (pan) until the cloth is partly off screen, at each edge in turn. | The cloth never disappears or flickers while any part of it is on screen (the culling box follows the GPU positions). | ✅ |
| 25 | Run `godot --path project --rendering-method gl_compatibility` from the repo root and open Cloth Hanging. | The Output (or terminal) shows one warning: "NedoCloth3D: GPU backend unavailable, using the CPU: ...". The HUD shows [CPU] and the rig works as in Phase 1. | ✅ |
| 26 | In the editor, open `rigs/cloth_drop_sphere.tscn` (the only rig whose cloth is saved in the scene; the others build theirs in script) and select the Cloth node. | The inspector shows **Backend** (GPU) under Simulating. Set it to CPU and run the scene (F6): the HUD shows "Cloth [CPU]". Set it back to GPU, or close the scene without saving. | ✅ |

## Chunk 6: performance, stress rig, CPU / GPU side by side, benchmark log

Detection, contact forces and DAT were sped up 3-6x (see docs/PLAN.md). New rigs: **Stress** (a 1 m
sheet dropped on a sphere at a chosen resolution, with a frame-time graph and a CSV log) and **Cpu Gpu
Side By Side**. Gpu Diagnostics' benchmark now times falling and settled cloth and appends every run
to a CSV file. Rig cameras now honour their configured angles (they used to keep the default view),
so Gpu Dat Shaker opens with the low view it was meant to have.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 27 | Open Gpu Diagnostics and press **Run solver checks**, then **Run kernel checks**. | A yellow line above the log says which check is running ("Running solver check 2 of 5..."); the window pauses for a few seconds per check but redraws between them, and the line ends with "... done." Everything **pass**, as in steps 13 and 19 (the faster kernels give the same pairs, and positions within the tolerances). | ✅ |
| 28 | Press **Run GPU benchmark** and wait for "Frame budget" at the end (about 30 s). | The "Whole frames" table has a falling and a settled row per grid. At 16x16 both are about 6 ms; at 55x55 about 16-18 ms (this two-layer scene keeps re-detecting about 8 times per frame); at 100x100 settled about 26 ms. The header names the CSV file the rows were appended to. | ✅ |
| 29 | Open that CSV file in a text editor or spreadsheet. Press **Run GPU benchmark** again and reopen it. | A header line, then one row per grid and state with date, device, frame ms, detections and pairs. The second run adds 8 more rows below the first. | ✅ |
| 30 | Open **Stress**. | A yellow 32 x 32 sheet (1024 vertices) drops onto an orange sphere. The HUD says [GPU]; a graph at the bottom shows the cloth's ms per tick (blue, about 3.6 ms), the frame time (white) and the 16.7 ms budget (red line). | ✅ |
| 31 | Press Up twice (55 x 55, 3025 vertices) and watch for 8 s. | The sheet drops again at the new resolution. The blue line peaks during the drop (about 15 ms), then stays around 6-8 ms from about 4 s on, well under the red line; intersections 0. | ✅ |
| 32 | Press Up until 100 x 100 (10,000 vertices), watch, then press Down back to 32 x 32. | At 10,000 vertices the blue line settles around 20 ms, above the red line (slower than real time on this GPU; expected), with 0 intersections. Back at 32 x 32 it is low again. | ✅ |
| 33 | Press B (CPU), watch for 5 s, press B again. | On the CPU the blue line (now CPU ms per tick) is several times higher, often off the top of the graph, and the frame rate drops. Back on the GPU it is low again. The cloth continues without a jump both times. | ✅ |
| 34 | Press L, wait about 5 s, press L again. | While logging the HUD shows the CSV path. After the second L the Output prints "stress log written: ..."; the file has a header and one row per frame (time, backend, vertices, cloth ms, detections, pairs, ...). | ✅ |
| 35 | Open **Cpu Gpu Side By Side** and watch for 10 s; then press Space. | Two sheets (red CPU on the left, blue GPU on the right) drape over identical spheres. The shapes are similar but not identical (rounding differences grow in the folds). The HUD lists both cloths with 0 intersections. Space drops both again. | ✅ |
| 36 | Press B. | The labels swap (left GPU, right CPU) and both cloths continue. | ✅ |
| 37 | Open **Gpu Dat Shaker**. | The camera is low, looking at the stacked layers from the side (blue on top, yellow, red at the bottom); everything else as in steps 15-18. | ✅ |
| 38 | Run `python tools/check.py`. | Every step ok, including `gpu` (which now also runs the Stress and side-by-side rigs on the GPU). | ✅ |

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
multithreaded CPU network takes about 2.2 ms per 1K vertices. Self-contact on two stacked layers, 6 mm apart (ms):

| Vertices | Pairs | Detect (incl. index) | Index alone | Gradient with contacts | DAT |
|----------|-------|----------------------|-------------|------------------------|-----|
| 1058 | 113K | 0.93 | 0.13 | 0.13 | 0.057 |
| 3042 | 345K | 1.06 | 0.19 | 0.18 | 0.059 |
| 10082 | 1.18M | 1.73 | 0.48 | 0.58 | 0.072 |

Network stages at 3025 vertices (ms): stats 0.012, encode 0.019, blocks 0.078, head 0.021,
scale 0.018, update 0.004.

Whole frames on the GPU solver (5 iterations x 5 substeps, two layers falling onto a sphere,
recorded, submitted and waited for one frame at a time; 2540 dispatches per frame):

| Grid | Vertices | Frame (ms) | Recording (CPU, ms) | Detections per frame | Pairs |
|------|----------|------------|---------------------|----------------------|-------|
| 16x16 | 242 | 14.2 | 1.15 | 5.7 | 20K |
| 32x32 | 1058 | 15.9 | 1.14 | 6.7 | 80K |
| 55x55 | 3042 | 20.9 | 1.15 | 8.3 | 204K |
| 100x100 | 10082 | 39.5 | 1.28 | 8.8 | 633K |

Times are wall clock for one submit + wait on a local device. They include fixed submission
overhead and the upload of freshly created input buffers (which happens on the first submit), so at
1M elements they mostly measure the upload of about 100 MB. Kernel-only GPU timings come with the
benchmark in chunk 6.

## Sign-off

Tester: project owner  Date: 2026-12-09  Build (commit): 657e99e  Notes: All 38 steps passed. Step 27: the solver checks pause the window for about 10 s; a status line now names the running check (657e99e).
