# nedogodot: development plan

Goal: bring the **Neural Deformable Optimizer** (NeDO; Zhou, Zhou, Cao, Macklin, Chen 2026,
<https://zhoujingyu.com/nedo/>, <https://github.com/zhojyu/nedo>) to Godot 4.7 as a C++ GDExtension.
The focus is on things Godot can't do today, or does far too slowly:

- cloth with robust **self-collision** and **multiple layers**, and no interpenetration
- **volumetric soft bodies** (Stable Neo-Hookean FEM)
- later: garments on animated characters, stitched panels, and editor drape/bake tools

Target: desktop, **Forward+ renderer** (Vulkan / D3D12), GPU compute through `RenderingDevice`.

## How NeDO works (summary)

Each time step solves implicit Euler as energy minimization. A predict step gives an inertial
target. Then *K* iterations each do:

1. Compute the gradient of the incremental potential (inertia + elasticity + bending + gravity +
   contact + friction).
2. A small graph network (about 114K parameters) maps per-vertex features (gradient, last
   gradient, last update) to an update direction per vertex and a global per-axis step size.
3. **DAT** (divide and truncate) clips the update so that no primitive pair can pass through each
   other. The state stays free of intersections after every iteration.

The physics is all hand-written energy kernels; only the step proposal is learned. So materials,
stitches and tet elasticity work with the pretrained weights and don't need retraining.

## Architecture

```
src/core/     Pure C++17 (namespace nedo; godot-cpp builds with C++17, exceptions off). No Godot dependency. All the simulation math.
              The CPU reference and source of truth that the GPU kernels are validated against.
src/godot/    GDExtension bindings: nodes, resources, editor plugins. Thin wrappers around core.
src/gpu/      (Phase 2+) GLSL compute shaders (src/gpu/shaders) + RenderingDevice orchestration.
tests/core/   doctest unit tests for src/core (native executable, no Godot needed).
tests/fixtures/ Golden data produced by tools/reference from the upstream Python implementation.
project/      Godot project: addons/nedogodot (the shippable addon), rigs/ (manual test rigs),
              tests/ (GDScript integration tests run headless).
tools/        check.py (quality gate), reference/ (weight conversion + fixture generation).
thirdparty/   doctest (vendored), nedo (upstream, git submodule pinned to a commit).
```

## Quality gates (each phase must pass these)

`python tools/check.py` runs the whole gate. It must pass before any merge to `main`:

| Check | Tool | Scope |
|---|---|---|
| C++ formatting | clang-format (`.clang-format`) | `src/`, `tests/` |
| C++ static analysis | clang-tidy (`.clang-tidy`) | `src/core/` |
| Compiler warnings | MSVC `/W4 /WX` | `src/core/`, `tests/` |
| Unit + golden tests | doctest (`bin/nedo_tests`) | `src/core/` |
| Integration tests | headless Godot + `project/tests/run_tests.gd` | bindings |
| Python lint | ruff | `tools/` |
| GDScript lint/format | gdlint / gdformat | `project/` (excluding `.godot/`) |

Workflow: one branch per phase (or per sizeable chunk of a phase), merged to `main` when its
gate passes and its manual-test checklist is signed off. Commits follow the "imperative summary +
body" style.

## Testing strategy

1. **Unit tests**: small, analytic checks. Examples: an energy is zero at rest; the gradient matches
   central finite differences; a contact potential is C¹; DAT never produces an intersection.
2. **Golden tests**: the upstream Python/Warp code (run on CPU) produces fixtures with given
   inputs and outputs. The C++ core must match within tolerances. This is how we know the port
   is faithful.
3. **GPU-vs-CPU tests** (Phase 2+): the same inputs go through the compute shaders and the C++
   core, and the outputs are compared. These need a GPU, so they run in a windowed Godot instance
   rather than headless.
4. **Integration tests**: GDScript tests run in headless Godot. They check nodes, properties,
   signals and resource loading.
5. **Manual tests**: each phase has a checklist in `docs/manual-tests/phaseN.md` and one or more
   rig scenes in `project/rigs/`, so a person can see the behaviour and judge it.

---

## Phase 0: Foundations

**Deliverables**
- Repo layout above, SConstruct targets: extension (default), `tests=yes` (test executable).
- Tooling: clang-format, clang-tidy, ruff, gdtoolkit, `tools/check.py`, `.editorconfig`.
- `tools/reference/convert_weights.py`: checkpoint → `nedo_default.nedow` (simple, documented
  binary format; loaded with `torch.load(weights_only=True)`, never the full pickle load).
- `tools/reference/make_fixtures.py`: golden fixtures for the network forward pass and the cloth
  energy and gradient. The network runs through upstream PyTorch; the energy through upstream
  Warp kernels on CPU.
- `src/core`: math types, weight loader, `LearnedOptimizer` forward pass, cloth model build
  (rest shape, `Dm⁻¹`, areas, masses, edges, bending hinges), cloth energy and gradient
  (inertia, gravity, StVK-like stretching with C¹ extension, dihedral bending).
- Godot: `NedoDiagnostics` class (version, weight load check, network benchmark).

**Automated tests**: network forward vs golden; model build vs golden; energy and gradient vs
golden; gradient vs finite differences; weight-file round trip and corruption handling.

**Manual tests** (`docs/manual-tests/phase0.md`, rig `project/rigs/phase0_diagnostics.tscn`):
open the rig in the editor and run it. It loads the weights, prints a version and parameter
count, and benchmarks the network on CPU at a few mesh sizes.

**Exit**: the gate is green, and the C++ network and energy match upstream to about 1e-5 relative.

## Phase 1: CPU solver and first cloth node

**Deliverables**
- `src/core`: full time step: predict (inertial/adaptive init), iterate (gradient → network →
  update → pins → DAT), finish (velocities). Contact: spatial hash broad phase for VT and EE
  pairs with topology filtering (n-ring), cloth contact energy and friction, DAT truncation.
  Analytic colliders (plane, sphere, capsule, box) as body contact planes.
- Godot: `NedoCloth3D` (MeshInstance3D-based). Takes a source mesh, pinned vertices (vertex
  group/colour or a list), material properties, iterations and substeps. Runs on CPU, multithreaded
  through `WorkerThreadPool`. `NedoCollider3D` reads a Godot `Shape3D` (plane, sphere, capsule,
  box).

**Automated tests**: step vs upstream golden trajectories (a few steps of a small sheet, with and
without self-contact); DAT invariants (no VT/EE crossing after any iteration, on randomized
cases); hash-grid pair sets vs brute force; collider SDFs vs analytic; integration tests for node
properties.

**Manual tests / rigs**: `rigs/cloth_hanging.tscn` (pinned flag, wind toggle), `rigs/cloth_drop_sphere.tscn`
(sheet onto a sphere and onto the floor), `rigs/cloth_self_fold.tscn` (a sheet dropped onto itself,
to check self-collision), `rigs/cloth_layers.tscn` (several sheets stacked). On-screen HUD shows
step time, iterations, contact counts and intersection count. Small meshes, so these may run below
real time on the CPU.

**Exit**: no intersections in any rig across a 60 s run; matches upstream golden trajectories.

**Status**: complete. Manual checklist signed off 2026-12-07 (`docs/manual-tests/phase1.md`). Deviations from the deliverables above:
- No separate `NedoCollider3D` node. `NedoCloth3D` reads ordinary `CollisionShape3D`s by
  `collision_mask`, which is more Godot-native. (Cylinder, convex and concave shapes come in Phase 4.)
- "Several sheets stacked" uses one `NedoCloth3D` whose mesh has disconnected layers. Contact between
  separate cloth nodes needs a shared solver domain (`NedoWorld3D`, Phase 4).

**Findings**
- *Golden comparison over many steps:* the dynamics amplify round-off. A 1e-7 m perturbation becomes
  about 1e-5 m within 4–5 steps once DAT truncation starts. So solver goldens compare each step from the
  reference's exact pre-step state ("teacher forcing"), and free-running comparisons cover only the
  first steps. The same approach will apply to GPU-vs-CPU tests in Phase 2.
- *Upstream's `filter_rings = 2` allows local fold-through:* pairs within two rings are never protected
  by DAT, so a coarse sheet draped over a sphere self-intersects after about 1/3 s. `NedoCloth3D`
  defaults to 1 ring, which protects every non-adjacent pair, and exposes `self_contact_filter_rings`.
  The core keeps upstream's default for the golden tests.
- *Bending has no rest angle upstream* (energy is measured from flat), so cloth with a curved rest
  shape relaxes towards flat. Revisited for garments in Phase 5: kept flat (a garment's pattern is
  flat; its 3D shape comes from the seams and the body).
- *CPU cost* is dominated by the network: about 2.2 ms per iteration per 1K vertices with
  WorkerThreadPool. Rigs with 400–500 vertices run at about 20–45 ms per frame at 5 substeps.

## Phase 2: GPU port (real time)

**Deliverables**
- Compute shaders: predict, energy gradient, network (encoder, graph mean, block, heads,
  global pooling), hash grid build/query, contact gradient, DAT. All of them run on the main
  `RenderingDevice`, so their buffers can feed rendering directly.
- Rendering without CPU readback: positions written to a texture, `Texture2DRD`, a vertex shader
  that moves the mesh, and normals computed on the GPU.
- `NedoCloth3D.backend = GPU | CPU` (CPU stays for debugging and for golden comparisons).

**Automated tests**: GPU-vs-CPU comparisons for every kernel and for a full step (windowed test
runner); performance regression benchmark logged to CSV.

**Manual tests / rigs**: all Phase 1 rigs switched to GPU; `rigs/stress.tscn` (scales mesh
resolution, shows a frame-time graph); visually compare CPU and GPU running side by side.

**Exit**: a 3K-vertex sheet runs at 60 fps with 5 iterations and 5 substeps on the dev GPU;
GPU matches CPU within tolerance.

**Chunks** (one checklist section each in `docs/manual-tests/phase2.md`)
1. Infrastructure: GLSL embedded at build time (`tools/build/embed_shaders.py`, includes expanded),
   `src/gpu` RAII layer over `RenderingDevice` (device, kernel cache, buffers, compute lists), first
   kernel (`predict`) with the CPU step refactored into `src/core/predict`, `NedoGpuDiagnostics`,
   windowed GPU test runner and a `gpu` gate step, `rigs/gpu_diagnostics.tscn`. *Done.*
2. Per-vertex physics: `body_planes`, `stretching`, `bending`, `cloth_gradient` (inertia, gravity,
   external acceleration, collider contact and friction). Element terms go into per-corner slots
   and each vertex sums its slots through a CSR index (`src/core/gradient_gather`), so there are no
   float atomics, results are deterministic, and the CPU mirror reproduces `cloth_gradient` bit for
   bit. *Done.*
3. The network: `network_stats` (gradient RMS), `network_encode`, `network_block`, `network_head`,
   `network_scale` (pooled step controller), `network_update`. Each workgroup handles a tile of 8
   vertices with activations in shared memory; per-vertex sums keep the CPU's order. A serial
   double-precision network (`src/core/network_reference`) is the reference. GLSL has no `erf`, so
   GELU uses a Chebyshev fit (`src/core/gpu_math.h`, unit tested). `NedoGpuDiagnostics.benchmark`
   times the gradient and each network stage. *Done.* 0.16 ms per iteration at 3K vertices
   (about 40x the multithreaded CPU).
4. Contact detection (hash grid by counting sort; VT / EE pair rows filled by one thread each and
   sorted, so pairs match the CPU exactly), self-contact forces (summed per vertex through an
   incidence index in pair order, so no float atomics), and DAT (per-vertex fraction by `atomicMin`
   on float bits, which is exact). Topology filter as int32 CSR rows. Rig `gpu_dat_shaker.tscn`.
   *Done.* About 1.1 ms per detection and 0.24 ms for gradient plus DAT per iteration at 3K vertices
   with 345K snapshot pairs.
5. Full step on the GPU without readback (`src/gpu/gpu_solver`): the CPU solver's control flow,
   including DAT's snapshot refreshes and the up-to-8 start-of-step projection attempts, decided on
   the GPU by `solver_gate` writing indirect dispatch arguments. Rendering through two RGBA32F
   textures (`render_output`: position and area-weighted normal per render vertex) read by
   VERTEX_ID in a `world_vertex_coords` vertex shader; BaseMaterial3D settings are copied into the
   built-in shader, and custom ShaderMaterials can include `addons/nedogodot/shaders/nedo_cloth.gdshaderinc`.
   `NedoCloth3D.backend` (GPU default, CPU fallback without a RenderingDevice; switching carries the
   state over), statistics and culling bounds by asynchronous readback, contact capacity growth on
   overflow. `NedoGpuDiagnostics.check_solver` / `benchmark_solver`; the GPU test folder reruns the
   cloth and rig tests on the GPU. *Done.* Matches the CPU step within its own rounding
   sensitivity, but a frame costs 14-21 ms from 242 to 3K vertices (latency-bound, see findings).
6. Performance, measured with per-stage GPU timestamps (`GpuClothSolver::set_profiling`): pair
   detection with one workgroup per row (shared-memory sort; the counting pass keeps short rows for
   the filling pass; bucket slots carry their bounds), contact forces and DAT clipping with one
   thread per pair, the per-vertex contact sum by a workgroup with a fixed-order reduction.
   `rigs/stress.tscn` (256 to 10,000 vertices, frame-time graph, per-tick CSV log),
   `rigs/cpu_gpu_side_by_side.tscn`, and the Gpu Diagnostics whole-frame benchmark (falling and
   settled) appended to `user://nedo_benchmarks.csv`. *Done.* A 3,025-vertex sheet draped on a
   sphere takes 6.3-7.7 ms of GPU time per tick at 5 iterations x 5 substeps (exit criterion met);
   two stacked 3K layers that keep re-detecting take about 16-17.5 ms per frame.

**Status**: complete. Manual checklist signed off 2026-12-09 (`docs/manual-tests/phase2.md`). Exit criterion: a 3,025-vertex sheet draped on a
sphere runs at 6.3-7.7 ms of GPU time per tick (5 iterations x 5 substeps); the solver checks match
the CPU within its rounding sensitivity.

**Findings**
- *GPU tolerances:* gradients and collider planes are compared against a double-precision CPU
  reference, with the tolerance set to 4x the CPU float error on the same inputs. A fixed tolerance
  is either too loose or fails on ill-conditioned inputs (normals near box edges, sphere centres).
- *Drivers reassociate float arithmetic unless told not to:* friction slip `(x - current) -
  displacement` lost about 3 digits on the GPU (2e-3 error) until the result was marked `precise`.
  Any GPU expression that relies on cancellation needs `precise`; this applies to cloth friction
  in chunk 4 too.
- *Network performance comes from data reuse, not just parallelism:* one workgroup per vertex took
  0.30 ms per iteration at 3K vertices. Tiles of 8 vertices (each weight loaded once per tile) and
  pooling per tile instead of over every vertex brought it to 0.16 ms. The graph block MLP is now
  half the cost; GEMM-style register tiling can reduce it further if chunk 6 needs it.
- *Snapshot pairs are dense:* at the 2 cm query radius, cloth lying on itself has about 100 pairs
  per vertex (345K at 3K vertices), at about 72 bytes of GPU memory each. Row capacity defaults to
  64 pairs per owner; overflow is detected and reported, and chunk 5 must grow the buffers and
  re-detect when it happens.
- *Sorting long rows serially is slow:* the per-vertex incidence lists (about 1000 entries) took
  9 ms to insertion-sort; a bitonic sort in shared memory takes 0.19 ms.
- *DAT stays safe without matching the CPU bit for bit:* a GPU division plane is used only when its
  own arithmetic certifies a positive gap. GPU and CPU positions agree within a few separation
  tolerances (4 ulps of the coordinate scale), and 20 rounds of random colliding steps produce no
  intersections.
- *Control flow without readback:* a one-workgroup gate kernel reads DAT's result and writes, for
  each dispatch of a gated region (detection; a start-of-step projection attempt), either its full
  grid or zero groups, read by `compute_list_dispatch_indirect`. The full grids come from a dry run
  of the same recording code, so the regions cannot drift apart. Detection and truncation counts
  match the CPU exactly in the solver checks.
- *Solver-step tolerance:* whole steps chain gradients, the network and DAT, which amplify rounding.
  The CPU's own sensitivity is measured by stepping it again from its start state with every
  coordinate moved by one ulp; the GPU differs from the CPU by 0.03-0.8x that, under the 4x
  tolerance (same factor as the kernel checks).
- *Overflowing snapshots are made safe on the GPU:* when a detection overflows its pair capacity,
  `dat_apply` holds every vertex still (incomplete pairs certify nothing) and the statistics report
  it; the node grows the capacity when the asynchronous readback arrives (a frame or two later) and
  the next step detects again.
- *The GPU solver is latency-bound:* a frame of 5 iterations x 5 substeps records about 2540
  dispatches (most of them gated off) and costs about 14 ms even at 242 vertices, 21 ms at 3K
  vertices while falling (8 detections per frame), against about 15 ms predicted from the stage
  benchmarks. Recording takes only about 1.2 ms of CPU. Detection costs about 0.75 ms even for tiny
  meshes: each pair row is filled by one thread and insertion-sorted in global memory. Chunk 6 needs
  one workgroup per row with a shared-memory sort, fused kernels (fewer barrier stages per
  iteration) and cheaper gated-off regions.
- *Profile before optimising (chunk 6):* timestamps between solver stages showed the start-of-step
  projection, which holds almost every detection, at 11.7 of 20.7 ms per frame. Gated-off regions
  cost only about 0.5 us per dispatch, so the many dispatches were not the problem; the work done
  one thread per contact row was. Detection, contact forces and DAT clipping went 3-6x faster by
  giving each row a workgroup or each pair a thread. The pair rows still match the CPU exactly.
- *Detection frequency dominates large, moving cloth:* any vertex reaching DAT's motion budget
  triggers a whole-cloth detection, so two stacked layers sliding over each other re-detect about 8
  times per frame even 2 s after landing, while a single draped sheet settles to about none. See
  `docs/user-notes.md`.
- *The edge-edge query is the bulk of a detection* at 3K vertices: about 400 candidate edges per
  edge in the 27 cells. The network (about 0.13 ms per iteration at 3K vertices) is the next largest
  cost per iteration; GEMM-style tiling of the graph blocks would reduce it.
- *Driver timestamps are in nanoseconds:* `get_captured_timestamp_gpu_time` differences divided by
  1e6 give milliseconds (the HUD's "GPU ms per tick").
- *The HUD's intersection count reads positions back* every 15 frames, which stalls the GPU pipeline
  briefly; it is a verification aid, not part of the solver.
- *Collapsed triangles are rounding-dominated by design* (upstream's C^1 extension has a slope of
  about 1e11), so the GPU check requires only finite output there; the CPU tests cover the branch.

## Upstream sync: training-code release (5f9e94f)

Upstream released its training code on 2026-12-08 (`train.py`, `nedo/train/`), with a second
checkpoint. Branch `upstream-sync`:

- The submodule moves from `df8f894` to `5f9e94f`. Apart from the training code, the only change to
  what the port computes: with DAT, the log step size the optimizer history carries to the next
  iteration is capped at `log(gamma * query_radius / 2)`, DAT's per-step motion budget ("prevents
  runaway scale feedback"). The iteration that produced a larger scale still applies it. Ported to
  the CPU solver (`max_log_scale` in `cloth_solver.h`), the GPU `network_scale` kernel and the
  reference step composition; the regenerated step fixtures reach the cap. The other upstream
  changes (per-term energy gradients, packed batches, normalised backward passes) serve training.
- `nedo_2026-12-08.nedow`: the new checkpoint (same architecture, retrained weights). Rigs switch
  weights with W; changing `NedoCloth3D.weights_path` now keeps the running simulation.
  Compared on the energy the optimizer minimises (upstream's step composed on the CPU, 16 x 16
  sheet, share of each step's reachable energy decrease left after K iterations, lower is better):

  | Scene | K | 2026-12-05 | 2026-12-08 |
  |-------|---|------------|------------|
  | Hanging, two corners pinned, 40 steps | 5 | 0.021 | 0.015 |
  | | 10 | 0.004 | 0.001 |
  | Dropped onto the ground, 90 steps | 5 | 0.007 | 0.061 |
  | | 10 | 0.017 | 0.075 |

  Neither is better everywhere, so 2026-12-05 stays the default.
- Training (for later phases): self-supervised, the loss is the incremental potential after an
  optimizer iteration, so new energies (tets, damping, plasticity) can be trained or fine-tuned
  against without simulated ground truth. Upstream trains with DAT off, on CUDA (Linux tested;
  WSL2 on Windows), about 50 minutes and 10 GB on an RTX 4090. Its garment data uses SMPL
  (non-commercial); soft-body training scenes would not need it.

**Status**: complete. Manual checklist signed off 2026-12-09 (`docs/manual-tests/upstream-sync.md`).

## Phase 3: Volumetric soft bodies

**Deliverables**
- `src/core` and GPU: tet model build, Stable Neo-Hookean energy and gradient (Lamé shift), the
  surface-only contact detector with rest-exclusion radius, tet-graph edges for the network.
- `NedoSoftBody3D`: imports tet meshes (`.msh` / `.node` / `.ele` and a simple JSON). The
  render mesh is the surface, or an embedded high-res mesh skinned to the tets with barycentric
  weights.

**Automated tests**: tet energy and gradient vs upstream golden data and finite differences; a
cube under gravity settles to the analytic sag within tolerance; inverted tets recover.

**Manual tests / rigs**: `rigs/soft_drop.tscn` (squishy ball, E = 30/100/300 kPa switchable),
`rigs/soft_beam.tscn` (cantilever beam, stiffness-ratio and mass-ratio variants matching upstream
demos), `rigs/soft_recover.tscn` (teapot recovering from flattened and randomized states).

**Exit**: upstream squishy-ball and beam scenes behave the same, in real time on the GPU.

**How upstream does it** (5f9e94f): a tet model reuses the cloth `Model`. Its faces are the
boundary triangles (outward winding, zero area, so no cloth stretching) and it has no hinges; the
network graph uses the tet edges. Stable Neo-Hookean energy with optional Lamé shift
(lambda -> lambda + mu), per-tet stiffness scale and per-tet density. Contact detection runs on the
surface vertices only, and pairs already within `rest_exclusion_radius` at rest are excluded.
The beam scenes are procedural (Kuhn-split cuboid), so golden trajectories can match them exactly.
The squishy-ball and teapot meshes are in upstream's example download, which the repo does not
include; the rigs use generated meshes with the same configurations instead.

**Chunks** (one checklist section each in `docs/manual-tests/phase3.md`)
1. Core tet model and energy: `TetMaterial` (Young's modulus, Poisson ratio, density, Lamé shift),
   `build_tet_model` (boundary faces, surface edges, graph edges, volumes, per-tet density and
   stiffness scale), Stable Neo-Hookean energy and gradient in `cloth_gradient` / `cloth_energy`,
   generated meshes (Kuhn-split box as upstream; a ball made by mapping a Kuhn-split cube onto it).
   Golden data from upstream's `TetModelBuilder` and `TetEnergy`, finite differences, rest and
   inversion tests. `rigs/tet_inspector.tscn` shows the generated meshes. *Done.*
2. CPU solver for tets: tet-graph network edges, surface-only detection with rest exclusion, golden
   step trajectories (upstream's beam scenes and a tet box dropped on the ground with DAT), analytic
   stretch of a hanging column, flattened and inverted tets recovering. `NedoTetDemo` and
   `rigs/soft_lab.tscn` run preset scenes before the node exists. *Done.*
3. `NedoSoftBody3D` on the CPU: tet mesh resource with importers (TetGen `.node` / `.ele`, Gmsh
   `.msh`, JSON) and generated shapes, material presets (including a gel), pins, colliders, the
   surface as render mesh. `rigs/soft_drop.tscn`, `rigs/soft_beam.tscn`. The node shares its base
   class `NedoDeformable3D` (backends, pins, colliders, ticking, stats, rendering) with
   `NedoCloth3D`; `NedoTetMesh` also carries per-tet density and stiffness and per-vertex colours;
   bodies gained `time_step`, `collider_stiffness` and `contact_stiffness`. Example meshes from
   `tools/examples/make_tet_examples.py` (`project/rigs/assets/tet`). *Done.*
4. Embedded render meshes: a voxel tet mesh built from any closed mesh, the original mesh skinned to
   it with barycentric weights. `rigs/soft_recover.tscn` (shape recovering from flattened and
   randomised states), a jelly rig. `NedoSoftBody3D` shape Mesh (`source_mesh`, `fit_surface`,
   `show_tets`), `NedoTetMesh.create_from_mesh`, `set_simulated_positions` on every body; core in
   `src/core/tet_embedding` and `make_tet_voxels`. Normals and tangents follow the volume-weighted
   deformation gradient around each tet vertex (cofactor for normals), so the mesh keeps its own
   normals and hard edges; every surface keeps its material. Rigs `soft_recover.tscn` and
   `soft_jelly.tscn`. *Done.*
5. GPU port: tet gradient kernel, tet graph, surface-only detection and rest exclusion, skinned
   rendering; tet variants in the solver checks. `GpuClothSolver` runs volumetric models with the
   cloth step unchanged: `tet_elasticity.glsl` writes 4 slots per tet after the hinge slots of the
   gradient gather (a volumetric model's face slots stay zero; the CPU mirror stays bit-exact), the
   network graph uses the tet edges, `contact_pairs` skips VT rows of vertices off the surface (a
   query mask), and rest exclusions come from the shared `build_contact_filter`. Rendering: the
   boundary surface through `render_output` with the normal sign of its winding, an embedded mesh
   through `tet_deformation` + `skin_output` (CPU mirror `vertex_deformation` / `skin_points`);
   each surface's material reads its range of the textures from `nedo_vertex_offset`.
   `NedoSoftBody3D` defaults to the GPU; `get_rendered_positions` / `get_rendered_normals` on every
   body. Kernel checks `cloth_gradient/tets` and `detect_contacts/tet surfaces`, solver checks with
   two soft balls in one body (two compared variants and a free run), `tests/gpu/test_soft_body_gpu.gd`
   (every soft body test on the GPU plus GPU-vs-CPU drawing). *Done.*
6. Performance and exit: soft bodies share solvers, a stress rig, CPU / GPU side by side,
   benchmarks. Bodies whose settings match share one solver (`src/godot/body_group`: their models
   are concatenated by `nedo::merge_tet_models`; Young's modulus and density may differ per body,
   Poisson's ratio, Lame shift and friction may not); a group costs about as much as one body on the
   GPU, and its bodies collide with each other. Rest exclusions stay within a body
   (`ClothModel::component`). Bodies that overlap when they join, bodies with
   `NedoSoftBody3D.share_solver = false` (the beam rig, matching upstream) and cloth are simulated
   alone. Each node keeps its own rendering (`GpuBodyRender`; the group's solver is `GpuSimulation`)
   and reports its group in the step statistics (`group_bodies`, `group_vertices`, `group_id`).
   Rigs `soft_stress.tscn` (1 to 64 balls in a tray, shared or separate, frame-time graph, CSV log)
   and `soft_side_by_side.tscn` (upstream's squishy ball on the CPU and the GPU); Gpu Diagnostics'
   soft body benchmark (`NedoGpuDiagnostics.benchmark_soft_bodies`, appended to
   `user://nedo_soft_benchmarks.csv`).

**Status**: complete. Manual checklist signed off 2026-12-10 (`docs/manual-tests/phase3.md`). Exit
criterion: upstream's squishy ball takes about 8.6 ms of GPU time per tick and each beam about 2 ms
(real time at 60 Hz on the dev GPU); several bodies share one solver.

**Findings**
- *Ball meshes need a mirrored split:* snapping a voxel ball's surface onto the sphere, or mapping a
  plain Kuhn-split cube onto it, flattens the tets whose four corners all end up on the surface
  (at the cube's corners), and they get thinner as the mesh gets finer (volume ratio 170 at 24
  cells). Mirroring the Kuhn split per octant keeps a vertex off the surface in every tet; tet
  volumes then stay within a factor of 1.4 at any resolution.
- *Golden steps of stiff scenes need a measured tolerance:* upstream's stiffness-ratio beam (bands of
  10 kPa and 1 MPa, 15 iterations) is far from converged, so a 1-ulp change of the start positions
  moves upstream's own first step by about 40 um and a free run by 0.7 mm after 12 steps. The tet
  fixtures record that 1-ulp sensitivity (the largest of three perturbations) per step; the C++
  must match within 4x it, as the GPU solver checks do.
- *Without the Lame shift, Stable Neo-Hookean is softer than its Young's modulus:* it linearises to
  Lame parameters (mu, lambda - mu), so with lame_shift = false (upstream's beam and teapot configs)
  the small-strain modulus is about 0.9 E at Poisson 0.3. A hanging column matches
  rho g L^2 / (2 E) to 0.1% with the shift and the softer modulus to 2% without.
- *Stable Neo-Hookean has a minimum at F = 0:* near a fully collapsed tet the energy behaves like
  mu / 2 |F|^2 (the cofactor term is cubic), so a body whose vertices are scattered over its bounds
  (upstream's teapot-random start) can collapse into a point and stay there. Upstream's own step
  does the same on a scattered box; strongly jittered (partly inverted) and flattened bodies recover.
- *Heavy bodies need a stiffer collider contact:* collider contact is a per-vertex penalty, and
  upstream's stiffness of 1000 (fine for cloth) lets a 4 kg ball resting on a few vertices sink
  3-5 mm into the floor. `NedoSoftBody3D` defaults to 10000 (within 0.5 mm); self-contact keeps
  upstream's 1000.
- *The intersection counter must ignore touching:* a voxel mesh (the example torus) is full of
  primitives that touch exactly without crossing. Tilted, rounding made the old closed
  edge-through-triangle test count 2 "intersections" at rest, depending on the order of the cross
  products. `count_intersections` now counts only strict crossings beyond float precision (a 1 um
  penetration at 1 m still counts).
- *Voxel cages need fitting:* a voxel cage sticks out of the mesh by up to a cell, and it is what
  collides, so a resolution-6 torus rested 25 mm above the floor. `fit_to_surface` pulls the
  boundary vertices towards the nearest surface point as far as no tet drops below a quarter of
  its volume (4 passes; on a sphere the mean gap falls from 0.64 to 0.17 cells, the rest at the
  staircase corners); the torus then rests within 3 mm. Surface points on convex parts end up just
  outside the fitted cage and extrapolate, which is exact at rest and for any affine motion.
- *A cell's surface on a grid plane is covered by its neighbour:* sampling the surface into cells
  added a spurious outer layer wherever a face lies on a grid plane (any box); a sample already on
  the boundary of an inside cell is now not marked.
- *Squashed bodies launch:* flattening a 100 kPa body to 30% of its height stores enough energy
  to throw it a metre on release (correct, but into the next body: bodies do not collide with
  each other yet, each being its own simulation). The recover rig flattens keeping the volume,
  uses gel and damping 10 (under 15 cm of travel).
- *Random jitter breaks fitted cages:* jittering every vertex by 40% of a cell can make the thin
  tets of a fitted cage cross at the start, which no solver undoes; the rig twists and warps with
  a one-to-one map instead.
- *Small soft bodies cost the same on the GPU whatever their size:* a 112-729 vertex body takes
  7.3-8.0 ms of GPU time per tick (5 substeps x 15 iterations, about 0.1 ms per iteration of
  dispatches and barriers) and 2.2 ms of CPU to record it, against 27-47 ms per tick on the CPU.
  Several bodies add up (four in Soft Recover: about 30 ms of GPU time); batching bodies is for
  chunk 6.
- *A readback every frame stalls the GPU path:* the rig HUD counted inverted tets every frame,
  which reads the positions back; besides the stall, Godot then reported no GPU timestamps. Counts
  now follow the intersection count's 15-frame interval.
- *Each surface restarts VERTEX_ID:* an embedded mesh with several surfaces is drawn from one
  texture range, so each surface's material carries its first render vertex (`nedo_vertex_offset`,
  a copy of a custom ShaderMaterial per surface); a `material_override` is applied the same way
  per surface while the GPU draws (and restored on the CPU).
- *Sharing a solver removes the per-body cost:* on the GPU a group pays the dispatch chain once.
  Soft Stress rig, resolution-4 balls, GPU ms per tick: 4 balls 30 (separate) -> 7.8 (shared),
  16 balls 119 -> 11.8, 32 balls 17.3 shared. Whole-frame benchmark (wall time, 30 cm squishy balls
  of 343 vertices, bouncing): 4 balls 35 -> 16 ms, 16 balls 130 -> 31 ms. Soft Recover (four
  bodies) went from about 30 to 8 ms per tick. The price is coupling: DAT re-detects the whole group
  when any vertex reaches its budget, and the network's pooled step size is shared, so a shared body
  does not move exactly as it would alone (the beam rig opts out to match upstream).
- *Beyond a few thousand vertices the network dominates:* per substep at 16 shared balls (5488
  vertices) the network takes 3.2 of about 4.8 ms of GPU time (0.21 ms per iteration) and detection
  refreshes 0.8 ms; for one ball (343 vertices) the network is 0.9 of 1.6 ms, mostly latency.
  GEMM-style tiling of the graph blocks (see Phase 2) is the next step for large groups. 64 balls
  piled four layers deep take about 72 ms per tick (12 FPS), 32 about 17.
- *A heavily loaded coarse ball can fold inside its filter rings:* 64 resolution-4 balls piled
  four layers deep in the tray squash a bottom ball to 73% of its height; for about 30 frames it
  folds where its own surface pairs are excluded from contact (5 crossings, 1 inverted tet), then
  recovers. Confirmed in Phase 4 chunk 1: reproducible with two filter rings, gone with one ring or
  with resolution-6 balls. Pairs within `self_contact_filter_rings` are never contacts, and at 4
  cells two rings cover a large part of a ball. Separate bodies are never crushed (they pass
  through each other), so sharing makes this reachable. The stress rig uses one ring.
- *Coarse balls resting on each other keep a few inverted tets:* in the same 64-ball pile with one
  ring, up to 12 tets stay inverted (29 of 40 samples over 20 s), in balls squashed to only 67-95%
  of their height. Contact between balls rests on single surface vertices of a 4-cell ball, and a
  vertex pushed in turns its thin surface tet inside out. A 10x stiffer material does not help
  (10 inverted), 30 iterations halve it (6), resolution 6 removes it (1, briefly, on impact). Not
  a solver fault: use finer meshes for bodies that rest on each other.
- *Phase 3 exit:* upstream's squishy ball (729 vertices, 15 iterations, 5 substeps) takes about
  8.6 ms of GPU time per tick in Soft Drop and the two beams (dt 1/120 s, 2 substeps) about 2 ms
  each, so both run in real time at 60 Hz on the dev GPU.
- *Free-running GPU and CPU drift apart by rounding:* a squashed ball springing back differs by
  about 20 um after 5 steps (15 network iterations per step amplify rounding), as much as the CPU
  moves when its start moves by an ulp; the tests compare against that sensitivity.

## Phase 4: Colliders and interaction

**Deliverables**
- Triangle-mesh colliders: `ConcavePolygonShape3D` and `ConvexPolygonShape3D` on a
  `CollisionShape3D`, static or moved through its node's transform (rigid). Meshes deformed per
  vertex (skinning) are Phase 5.
- Collider triangles in DAT (upstream `BodyDAT`): no simulated edge or vertex passes through a mesh
  collider's triangles, so cloth no longer dips into curved or thin colliders, and fast colliders
  cannot tunnel through it.
- Interaction: compliant pins (a stiffness per body; hard pins stay the default) and mouse grab /
  pull of cloth and soft bodies, built on the same per-vertex attachment springs.
- Contact signals: a body reports which colliders it touches.
- Cloth and soft bodies in one solver, so cloth drapes over soft bodies and both collide.
- The network fast enough for the five-layer rig (13K vertices): GEMM-style tiling of the graph
  blocks (Phase 2 and 3 findings).

Already in place since Phase 1: kinematic colliders and pins follow node transforms, interpolated
over the substeps of a tick.

**Automated tests**: closest points and inside / outside on mesh colliders against brute force and
upstream's `contact_point` (golden); GPU mesh queries against the CPU; collider-in-DAT steps against
upstream's `BodyDAT` (golden) and a sweep test (a thin plate moved through cloth leaves no
intersection); attachment springs (energy, gradient by finite differences, a grabbed vertex follows
its target); merged cloth and tet models (gradient equals the parts'); the tiled network matches the
reference network.

**Manual tests / rigs**: `rigs/rotating_sphere_layers.tscn` (five 51 x 51 sheets on an icosphere
mesh collider that turns once, matching upstream's `sphere` scene), `rigs/interactive_pull.tscn`
(grab and drag cloth and soft bodies with the mouse), `rigs/cloth_on_softbody.tscn` (a sheet
dropped onto soft balls), `rigs/collider_sweep.tscn` (a thin blade and a fast paddle through
hanging cloth).

**Exit**: upstream's rotating-sphere scene behaves the same (layers follow the sphere by friction,
no intersections), with its frame time measured and recorded (the network alone needs about 34 ms
per tick at 13K vertices and 15 x 5 iterations, so about 20 fps is expected; see chunk 1); mouse
pull stays at 60 fps on a 3K-vertex sheet; the sweep rig shows no penetration.

**How upstream does it** (5f9e94f)
- *Mesh colliders* (`nedo/collision/body.py`, adapted from Newton): for each simulated vertex, the
  closest point on the body mesh at the end-of-step pose (Warp BVH, `mesh_query_point_sign_parity`
  for inside / outside), the outward normal there, and the closest point's motion over the step:
  the same per-vertex contact planes as our analytic colliders (`BodyPlanes`). Disconnected parts
  of a body mesh are queried separately (one plane per vertex and part), with bounds culling and
  the previous step's face as a search-radius hint. Contact stays a per-vertex penalty.
- *Collider triangles in DAT* (`nedo/collision/joint.py` `BodyDAT`, `solver/joint_body.py`): the body
  mesh's vertices and faces are appended to the cloth's for detection and DAT, and the body's
  vertices take their prescribed motion as their "proposal", so DAT truncates cloth motion against
  the moving body exactly as against cloth (body-body pairs are excluded). Upstream uses it for its
  body-motion scenes (Franka, dancing); it refreshes the snapshot every iteration by default.
- *Grab*: not in the repository (the web demo is not released); we build it on attachment springs.
- *Cloth with tets*: one `Model` holds both (tet faces have zero area, so no stretching); materials
  are per model, so a merged model needs per-element scales for cloth too.

**Decision: no `NedoWorld3D` node.** Phase 3's `BodyGroup` already puts every body whose settings
match into one solver. Phase 4 extends it rather than adding an explicit world node: cloth joins
groups too (`share_solver` moves to `NedoDeformable3D`, default on), cloth and tet models merge, and
per-element material scales let bodies with different cloth materials share. A world node would add
a second way to say the same thing; it can come later if per-scene solver settings are wanted.

**Chunks** (one checklist section each in `docs/manual-tests/phase4.md`)
1. Faster network (attempted) and Phase 3 carry-over. GEMM-style tiling of the graph block gave
   nothing (see findings); a 1024-thread statistics reduction makes the network about 5% faster at
   10K-20K vertices. The 64-ball intersection is explained (filter rings on coarse balls, see the
   Phase 3 findings); the soft stress rig uses one ring. *Done.*
2. Mesh colliders: `ColliderShape::Mesh` with a per-collider BVH built on the CPU in the collider's
   local space (rigid motion moves the query point, not the BVH) and traversed on the GPU;
   closest point, sign parity for closed meshes and the face side for open ones, motion of the
   closest point for friction, parts queried separately as upstream. Godot sources:
   `ConcavePolygonShape3D`, `ConvexPolygonShape3D`. Golden data from upstream's `contact_point`.
   Rig `rotating_sphere_layers.tscn` (upstream's `sphere` scene). *Done:* `src/core/collider_mesh`
   (`ColliderMesh`: welded parts, median-split BVH, angle-weighted pseudo-normals for the inside /
   outside sign; `convex_hull` for convex shapes, whose Godot form is only points),
   `ColliderShape::Mesh` in `build_body_planes` and `body_planes.glsl` (`collider_mesh.glsl`, a
   `MeshPool` buffer re-packed when the set of meshes changes). Nearby-only: a vertex farther than
   10 cm outside a mesh's bounds gets upstream's far plane without a search, and each tick keeps only
   the colliders within 0.5 m of its group's bounds (`collider_near`). Godot polygon shapes are
   cached per shape by a fingerprint of their data. Golden test against `BodyContactQuery.query`
   (`tests/fixtures/mesh_contact.nta`), GPU check `body_planes / mesh colliders`,
   `tests/test_mesh_colliders.gd`.
3. Cloth and soft bodies together: cloth joins `BodyGroup`s (`share_solver` on every body), cloth
   and tet models merge (`merge_models`), per-face stretch / bend and per-tet scales carry each
   body's material, contact query vertices are the union of the parts'. Rig `cloth_on_softbody.tscn`;
   existing cloth rigs keep their behaviour or opt out where they compare against upstream. *Done:*
   `nedo::merge_models` takes cloth and tet parts (a cloth's stretch stiffness through its face
   areas, a soft body's through its tet weights; density and bending are per element already);
   stretching skips zero-area faces instead of whole volumetric models. `share_solver` is on every
   body (default on); bodies share when their solver settings match, which a cloth and a soft body
   do not by default (cloth: 8 iterations, 2 cm query radius, 1 filter ring, collider stiffness
   1000; soft: 15, 5 mm, 2, 10000). `copy_solver_settings(other)` copies them. When two bodies of
   different solvers touch, a warning (once per pair) names the settings that differ. The rest
   exclusion radius only has to match between soft bodies (the shared solver uses the largest).
4. Attachment springs: a per-vertex spring energy towards a target (CPU and GPU gradient terms,
   finite-difference tests), used for compliant pins (`pin_stiffness`; 0 keeps hard pins) and for
   grabbing: `grab(ray)` picks the nearest surface point by a small GPU ray query read back
   asynchronously (a frame late, no stall), `drag_to(point)` moves the target, `release()`. A
   `NedoGrabber` helper turns mouse input into these calls. Rig `interactive_pull.tscn`. Soft Recover
   holds its bodies flat while F is held (attachment targets on the flattened positions) and
   releases them on key-up: an instant flatten springs back in about 0.2 s, too fast to see.
   *Done:* `nedo::Attachments` (energy term `kAttachment`, 0.5 k |x - target|^2, in
   `cloth_gradient` / `cloth_energy` and `StepControl::attachments`); on the GPU one merged spring
   per vertex (`pack_attachments`) read by `cloth_gradient.glsl` through a slot buffer re-uploaded
   only when the set of attached vertices changes. `pin_stiffness` (0 keeps hard pins; above 0 the
   pins become springs and the vertices are free in the solver's model). Grabbing:
   `nedo::ray_pick` (nearest face hit from either side, then the vertices within `grab_radius` and
   the hit face's corners, at most 128) and its GPU port `ray_pick.glsl` (four passes, read back
   asynchronously by `GpuPick`); `grab(origin, direction)` -> signal `grabbed(point, distance)` or
   `grab_missed()`, `drag_to(point)` (interpolated over the substeps), `release()`. The grab's
   total stiffness is `grab_stiffness` per kilogram of the body (default 400 N/m/kg).
   `set_attachments(vertices, targets, stiffness)` / `clear_attachments()` for springs from
   script. `NedoGrabber` (C++ node; every rig gets one through `NedoRigUtil.add_camera`) casts the
   mouse ray at every body, keeps the nearest hit and drags it at the hit's depth. Rig
   `interactive_pull.tscn`; Soft Recover holds F to flatten. Tests: finite differences and a
   solver test (`test_cloth.cpp`, `test_solver.cpp`), `test_ray_pick.cpp`, GPU checks
   `cloth_gradient / attachments` and `ray_pick`, `tests/test_grab.gd` (and its GPU twin).
5. Collider triangles in DAT: mesh colliders' triangles are appended to the contact snapshot as
   kinematic primitives (upstream `BodyDAT`), so DAT clips simulated motion against them; collider
   pairs among themselves are excluded; refresh when the collider moves past the budget. Golden
   steps against `BodyDAT`, the sweep test, rig `collider_sweep.tscn`. Phase 5 reuses this for
   skinned meshes. *Done:* `src/core/dat_bodies` (`DatMesh` from a box or a polygon shape's parts,
   `ContactMesh`: the simulated faces and edges then the colliders'; detection skips pairs of two
   collider primitives, consults the filter only between simulated ones, and keeps collider
   primitives wider than upstream's threshold, 4 x the largest simulated face or 8 cm, out of the
   grid, testing up to the 64 largest directly). DAT moves a *copy* of each collider towards its pose; a copy is
   held back as a whole (upstream truncates body vertices separately; ours are rigid): every vertex
   takes the smallest step fraction of any, the copy's pose is lerp(start, target, s), contact
   planes are built against it after the start projection and after any iteration in which it
   moved (upstream JointBody). Its vertices decide a snapshot refresh after the group step. A copy
   that reached its collider is placed at that pose exactly, so a still collider proposes no motion.
   Cross contact (`cross_contact.h`, upstream `cross_contact` with `pair_contact_stiffness`):
   collider-vertex / simulated-face and simulated / collider edge pairs get the barrier and
   friction with the collider contact radius and stiffness. GPU: the collider vertices follow the
   simulated ones in the buffers DAT and detection use, `dat_bodies.glsl` keeps the copies on the
   GPU; a changed set of colliders reads them back (a stall). `colliders_in_dat` (default on) puts
   box, concave and convex polygon shapes into DAT; a collider joins only when clear of the cloth
   (`admit_dat_bodies`; inert until then); stats `dat_colliders`, `held_colliders` (copies over
   1 mm behind), `waiting_colliders`. Tests: golden steps against BodyDAT / JointBody with cross contact on a static
   box (`step_body_dat.nta`, upstream's own rounding sensitivity sets the tolerance), finite
   differences of the cross barrier, a swept plate (`test_dat_bodies.cpp`), GPU checks
   `detect_contacts / ... in DAT` and `solver step / plate in DAT`, `tests/test_collider_dat.gd`
   (and its GPU twin), rig `collider_sweep.tscn`.
6. Contact signals and exit: per-collider contact counts reduced on the GPU and read back
   asynchronously; `collider_entered(node)` / `collider_exited(node)` signals and
   `get_colliders_in_contact()`. Exit measurements, benchmarks appended to the CSV logs, findings.
   *Done:* after each tick a vertex touches a collider when it ends within 1.5 x collider_radius of
   the collider's contact plane; `ClothSolver::count_collider_contacts` counts per (group member,
   collider), on the GPU `collider_contacts.glsl` into a buffer read back asynchronously, tagged
   with the tick's sequence number (the colliders of that tick are kept by sequence, so the counts
   map to nodes a frame or two later). Colliders are reported by their CollisionObject3D (a body's
   shapes count as one): `collider_entered(node)` / `collider_exited(node)`,
   `get_colliders_in_contact()`. Colliders waiting to join DAT touch nothing. The sweep rig's
   colliders glow while touched. Gpu Diagnostics' Phase 4 scene benchmark runs the rigs and appends
   to `user://nedo_scene_benchmarks.csv`. Tests: `tests/test_contact_signals.gd` (and its GPU twin).
7. Skipping work (later; mitigates chunk 1's unmet network goal in scenes with bodies at rest or out
   of view, not in the always-moving rotating-sphere rig). In order:
   - *Measure first:* do the learned optimizer's updates shrink at rest, or does it keep making small
     corrections? Per-iteration update norms on settled cloth and soft piles decide how much the
     next item saves.
     *Done:* the CPU step stats carry, per iteration, the applied update and the residual it starts
     from (|gradient| x dt^2 / mass, the distance a vertex is still off balance), RMS and largest
     over free vertices; `measure/update_norms.gd` steps five rigs for 20 s and writes the series to
     `user://nedo_update_norms.csv`. Updates do shrink at rest, but **the update is not a
     convergence signal**: when the soft ball lands, the first iteration's update is 0.3 um and each
     next one about e times larger (to DAT's 2.1 mm cap), because the learned step scale shrank
     during free fall; a gate on the update would end the step at the impact. The residual tells
     them apart: 40-150 mm at impact, 2-5 um in free fall (solved by the initial guess), 2-90 um at
     rest (it plateaus there; contact and friction hold it). Skipping the rest of the step once the
     largest residual is below a tolerance would skip, estimated from the ungated runs:

     | Rig (iterations) | Moving (0-10 s) at 30 um | Settled (10-20 s) at 30 um / 100 um |
     |------------------|-------------------------:|------------------------------------:|
     | cloth_drop_sphere (6) | 0-52% | 46% / 91% |
     | cloth_hanging (6, swings throughout) | 4-17% | 10% / 43% |
     | cloth_on_softbody (15) | 1% | 43% / 89% |
     | soft_drop (15) | 46-73% (free fall) | 54% / 75% |
     | soft_jelly (15) | 62-96% | 68% / 80% |

     The largest update skipped is under 50 um at 30 um (mostly under 15 um), up to 150 um at
     100 um on the swinging curtain. A gate changes the optimizer history the next steps start
     from, so the real savings need the gate itself.
   - *Convergence-gated iterations:* before each iteration a gate kernel compares the largest
     residual (not the update: see above) with a tolerance and switches the remaining iterations of the substep off through the existing
     indirect-dispatch gates (`solver_gate`; switched-off dispatches cost about 0.5 us). Automatic
     and no readback; moving bodies still take every iteration. A setting for the tolerance (0 keeps
     upstream's fixed count).
     *Done (opt-in, off by default):* `convergence_tolerance` ends a step once the largest residual
     is below that fraction of the gravity step |gravity + external acceleration| x dt^2 (CPU: the
     loop breaks; GPU: `solver_converge.glsl` after each gradient switches off an "iterate" region,
     network -> DAT and the later gradients, whose grids a dry run rebuilds when the step's
     dispatches change; `solver_gate` ignores DAT's stale result once converged). Stats report
     `iterations_run`. Findings:
     - *A fraction, capped at 0.5, not metres:* a body hanging still starts each step with the
       whole gravity step (109 um at 300 Hz) as its residual (the adaptive guess has no
       acceleration yet), so a tolerance at or above it froze bodies in the air (the soft ball never
       fell at 300 um). Zero gravity gives no gate.
     - *The light sheet's floor:* its residual stays at 5-100 um in free fall however long it
       iterates (tiny forces over tiny masses); stiff contact reads far higher (metres in the GPU
       check's sheet hitting the sphere), so the gate stays shut there: it saves nothing, it does no
       harm.
     - *GPU savings: about half at 0.5 on bodies that settle* (gate benchmark,
       `measure/gate_benchmark.gd`, after 10 s, RTX 5070 Ti; iterations of the last substep of a
       sampled tick, so noisy):

       | Rig | Iterations run at 0 / 0.25 / 0.5 | GPU ms per tick at 0 / 0.25 / 0.5 |
       |-----|---------------------------------:|----------------------------------:|
       | soft_jelly (675 vertices) | 15 / 6 / 4 | 8.2 / 4.6 / 4.0 |
       | soft_drop (343, still bouncing) | 15 / 5 / 5 | 7.7 / 3.2 / 4.3 |
       | cloth_on_softbody (1,710) | 15 / 15 / 2 | 11.1 / 11.6 / 5.3 |
       | cloth_drop_sphere (529) | 6 / 2 / 3 | 3.5 / 2.3 / 2.5 |
       | cloth_hanging (441, swinging) | 6 / 3.6 / 3.1 | 3.6 / 3.1 / 2.8 |
       | rotating_sphere_layers (13,005, always moving) | 15 / 15 / 15 | 94 / 90 / 91 |

       The pile under load needs 0.5 to open the gate (stiff contact keeps the residual high).
       *Correction:* the first run of this benchmark found almost no savings ("small bodies are
       bound by dispatch latency"); that was a measurement error. `gpu_ms` came from the
       timestamps of the frame the RenderingDevice had just finished, read only when the group
       stepped; when frames outnumber physics ticks (a gated, cheaper body draws faster) that frame
       usually holds no tick, so `gpu_ms` kept the value of an earlier, slower tick (and cloth-only
       groups, which run fast, never got one). The timestamps are now read after every drawn frame
       (`RenderingServer.frame_post_draw`). The GPU step checks run two gated variants (warmed
       up ungated, fractions far above the cap so that steps end early).
     - *Default 0.1 (was 0, opt-in): the gate's trajectory change is within the scene's own
       sensitivity.* The ball's centroid ending 4-14 cm from the ungated run's looked like an
       error, but had no baseline. `measure/gate_drift.gd` runs five rigs 10 s from the same start
       as: the reference (GPU, ungated), a repeat, every vertex nudged 1 um or 30 um (three seeds
       each), the CPU backend, and the gate at 0.25 and 0.5; RMS vertex distance to the reference
       at 10 s, mm:

       | Rig | repeat | 1 um nudge | 30 um nudge | CPU | gate 0.25 | gate 0.5 |
       |-----|-------:|-----------:|------------:|----:|----------:|---------:|
       | soft_jelly | 0 | 0 | 0 | 0.02 | 0.04 | 0.01 |
       | cloth_drop_sphere | 0 | 29-34 | 32-39 | 39 | 29 | 41 |
       | cloth_on_softbody | 0.03 | 12-16 | 13-16 | 14 | 16 | 17 |
       | cloth_hanging | 0 | 9-23 | 11-23 | 25 | 9 | 18 |
       | soft_drop | 0 | 33-88 | 35-103 | 5 | 154 | 254 |

       Runs repeat exactly (cloth_on_softbody to 0.03 mm on the GPU: contact order). Cloth is
       chaotic (a 1 um nudge reaches centimetres within half a second: folds and wrinkles are
       tipping points), and the gate lies within that spread. Only soft_drop's ball drifts further
       than its nudges, 3-5x for the first 2 s. `measure/gate_plausibility.gd` then compared its
       behaviour rather than its trajectory (bounce apexes, impact times, squash, kinetic energy,
       distance rolled; gated runs nudged too): the roll is chaos (32-169 mm ungated, 59-245 mm
       gated), squash and impact times match, and the bounce loses a little energy, consistently:
       apexes 0.2-0.4 mm lower at 0.1 (inside the ungated spread of 177.4-178.1 mm), 0.6-1.3%
       lower at 0.25, 1.3-1.8% at 0.5. At 0.1 the ball runs 7.4 of 15 iterations. So 0.1 is the
       node default (`kDefaultConvergenceTolerance`; the core's `SolverConfig` keeps 0, upstream's
       fixed count, for the golden and kernel checks). A screen-space tolerance (pixels at the
       body's distance) was considered and dropped: the gate's effect is a slight damping wherever
       the body is, not an error that matters less far away. Benchmarks recorded before this (the
       Phase 4 exit table, sleep and off-screen) ran ungated.
   - *Sleeping groups:* a group whose vertices have all stayed below a speed threshold for about
     half a second skips its ticks (no GPU work; it keeps drawing its last state). The check rides
     on the asynchronous step-statistics readback. It wakes when a collider near it moves, a pin
     target moves, a setting changes, `set_simulated_positions` is called, or another group touches
     it. Signals `went_to_sleep` / `woke_up`.
     *Done:* `can_sleep` (on by default) and `sleep_speed` (2 cm/s); `is_sleeping()`, `wake_up()`,
     the signals, `sleeping` in the stats and the rig HUD. The step stats carry the largest vertex
     speed (CPU from the velocities; GPU `solver_finish` atomicMax into stats word 8, read back with
     the others). After each tick `BodyGroup` adds the tick's time to its quiet time when the speed
     is below `sleep_speed` and nothing disturbed it, and sleeps after 0.5 s. A sleeping group still
     gathers its colliders and member transforms each tick but runs no solver; it wakes when a
     collider near it moves, appears or leaves, a member node moves, gravity or external
     acceleration changes, a grab starts, or on `wake_up()`, settings, positions, attachments or a
     rebuild. The same disturbances keep an awake group's quiet time at 0, so a slowly moving
     collider keeps it awake instead of waking it every half second. `simulate_steps` follows the
     same rules (tests: `tests/test_sleep.gd` and its GPU twin). "Another group touches it" is not
     needed: separate groups pass through each other.
     - *Resting bodies never reach zero speed:* their fastest vertex flickers at 2-140 mm/s after
       20 s (the jelly at 0.3 mm/s after 4 s, 20-30 mm/s later), so the threshold is the largest
       vertex speed at 2 cm/s rather than a near-zero one; once asleep the flicker stops too.
     - *Sleep benchmark* (`measure/sleep_benchmark.gd`, GPU, after 10 s): soft_jelly asleep at
       1.2 s, cloth_layers 4.0 s, cloth_on_softbody 4.2 s, cloth_self_fold 4.9 s, cloth_drop_sphere
       9.2 s, each then at 0 GPU ms per tick (from 8.0, 4.6, 11.3, 4.4 and 3.5 ms awake); soft_drop
       (still bouncing, 20-60 mm/s) and the undamped cloth_hanging stay awake. No intersections.
       (Cloth-only groups first reported no `gpu_ms`: see the correction under the gate.)
   - *Off-screen policy* (opt-in per body): `when_off_screen = Keep | Reduce | Freeze` through
     `VisibleOnScreenNotifier3D` on the body's bounds (a shared group is visible if any member is).
     Reduce lowers the iteration count while off screen (and can take a distance-based level of
     detail later); Freeze sleeps the group until it is visible again. Check whether the notifier
     also reflects occlusion culling, or only the view frustum.
     *Done:* `when_off_screen` (Keep by default) and `off_screen_iterations` (3), `is_on_screen()`,
     `on_screen` / `frozen` in the stats and the rig HUD. A body with Reduce or Freeze owns an
     internal `VisibleOnScreenNotifier3D` whose box follows its simulated bounds after each run.
     `BodyGroup::advance` checks the members after `begin_tick` (so colliders and node transforms
     stay current): Freeze returns there, Reduce sets the solver's iteration count for the run.
     Findings and choices:
     - *Occlusion counts:* the notifier is culled like geometry, by the view frustum and, when the
       viewport has occlusion culling on, by occluders (a notifier behind a `BoxOccluder3D` went
       off screen within 30 frames, and stayed on without occlusion culling). Shadows and
       reflections do not count.
     - *Headless nothing is drawn* and every notifier stays off screen, so headless bodies count as
       on screen (a dedicated server keeps simulating).
     - *Freeze keeps the pose relative to the node:* the notifier's box is in the body's local space
       and is not updated while frozen, so it travels with the node; on resuming, each member whose
       node moved is carried rigidly by that motion (`set_positions`, a readback on the GPU, once),
       and the group wakes (what changed meanwhile went unseen). A cape left hanging where its
       character walked off screen would otherwise stay off screen for good. A group already asleep
       is not frozen: it costs nothing and would otherwise wake every time it is seen again.
     - *Savings* (`measure/off_screen_benchmark.gd`, GPU, camera turned away, can_sleep off):

       | Rig | GPU ms per tick: Keep / Reduce 3 / Freeze |
       |-----|------------------------------------------:|
       | soft_jelly (15 iterations) | 8.1 / 2.2 / 0 |
       | soft_drop (15) | 7.8 / 2.1 / 0 |
       | cloth_on_softbody (15) | 11.2 / 3.3 / 0 |
       | cloth_layers (8) | 4.5 / 2.1 / 0 |

       One iteration costs more than three (cloth_on_softbody 16 ms, the jelly 5.7 ms): the solve
       converges so little that contact work grows, hence the default of 3.
     - *The test runner awaits tests* (`await instance.call(...)`): notifiers report through
       deferred calls, so the windowed tests (`tests/gpu/test_off_screen_gpu.gd`) wait for frames
       while a camera turns away and back.
   - *Shadows count as on screen (directional lights):* the notifier sees only the body, so a
     frozen body's shadow on screen stands still. Stretch the watched box along each shadow-casting
     directional light's direction, as far as the light's shadow max distance (a per-body override
     for shorter shadows), so a body counts as on screen while its shadow may be. Conservative: it
     sometimes keeps awake a body whose shadow falls out of view. Omni and spot lights (away from the
     light, up to its range) later if needed. Occlusion: the rig floor (`NedoRigUtil.add_floor`) has
     a box occluder, since meshes alone hide nothing from occlusion culling.
     *Done (directional lights):* `off_screen_shadows` (on by default). A second internal
     notifier watches where the shadow falls: a physics ray from the body's centre along the light
     finds the receiving surface, and the body's box corners are projected along the light onto
     its plane (a flat box, lifted by the margin). No hit (or a grazing light): the sweep up to
     `PARAM_SHADOW_MAX_DISTANCE` (100 m by default, which would make nearly any body on screen).
     A shadow is skipped while the viewport's camera is behind its surface (the lit side alone
     shows it). *Found in manual test 47:* the first version stretched one box (body and shadow)
     past the hit, so it poked through the floor and, seen from beneath, never froze. Clipping it
     to the lit side was not enough: occlusion culling tests a box's whole screen rectangle against
     a depth buffer level that is coarser the bigger the box looks, and from close beneath the floor
     that level reached past the floor's edge. Hence the separate shadow box and the camera-side
     test. The body's own bounds are kept in node space after each run; the shadow box is
     recomputed every tick, frozen ticks included, so a light that turns or starts casting
     shadows while a body is frozen resumes it. The lights are cached and found again only when a
     `DirectionalLight3D` enters or leaves the tree. A sleeping body's box is not updated (it does
     no work either way). Test: `test_a_shadow_in_view_keeps_a_body_running` (a body 8 m left of
     the view, a low sun throwing its shadow into it; then a camera just beneath the floor looking
     up at the shadow freezes it, and one just above resumes it).
   - *Per-body sleep inside a shared group:* first planned as a sleeping body leaving the solver
     and becoming a static mesh collider for the bodies still awake, waking on contact. Done
     differently (step 3 below): a parked body is no collider; awake members put it back before
     they can reach it.
     *Measured first* (`measure/group_scaling.gd`: N resting 343-vertex balls, 15 iterations,
     gate off, so one moving body keeps the group iterating): a group costs about 7 ms of GPU time
     per tick plus 0.9 ms per body (1: 7.3, 4: 9.0, 16: 21.5, 64: 65 ms), so a sleeping body that
     leaves saves about 0.9 ms per tick. But leaving or joining rebuilds the group's solver, which
     stalls the game about 16 ms per body in the group (2 bodies: 38 ms, 16: 263 ms, 64: 1 s):
     taking a body out at every sleep and back at every wake would stutter. Of a rebuild at 5,145
     vertices (about 150-190 ms), creating the GPU solver is most: the self-contact filter about
     40 ms, contact buffers and the dry run sizing the gated dispatches about 60 ms, other buffers
     about 30 ms, the network weights 7 ms; reading back the old state and the members' render
     setup about 30 ms; merging the models 1 ms. So, in order:
     1. *Build once per frame.* A body's `_ready` built its group's solver at once, so N bodies
        added together built it N times (O(N^2)): 16 balls took 2.7 s to start, 64 took 39 s.
        *Done:* `_ready` and `reset_simulation` join without building and queue one deferred
        build (end of the frame, before drawing); explicit calls (`simulate_steps`,
        `set_simulated_positions`, grabs) still build at once. Until the build,
        `get_simulated_positions()` returns the start state, and a material change goes into the
        model the group will build with. Start-up is one build: 16 balls 0.38 s, 32 0.72 s, 64
        1.4 s. Stats report `group_builds`; test
        `test_bodies_added_in_one_frame_build_their_solver_once`.
        *Found while profiling it:* more than half of a rebuild was the members' render setup:
        every rebuild gave each member a new render `Shader`, which Godot parses and compiles
        again (about 12 ms per body, 186 ms of a 16-ball rebuild). The shader depends only on the
        cull mode, so one per cull mode is now shared (`render_shader`; freed at module unload).
        Rebuilds: 2 balls 38 -> 25 ms, 16 balls 264 -> 94 ms, 64 balls 1.09 -> 0.34 s; start-up
        of 64 balls 1.4 -> 0.64 s. What remains of a 5,145-vertex rebuild (about 90 ms): creating
        the GPU solver about 60% (self-contact filter 42 ms, zero-filled initial data for 91 MB of
        buffers 16 ms, the dry run 18 ms, filter rows and masks 17 ms, the state upload 16 ms; the
        buffer creation calls themselves 7 ms), reading back and reassembling the old state, and
        freeing the old solver.
        *Two quick fixes from that profile:* buffers created without data are cleared on the GPU
        (`buffer_clear`) instead of uploading zeros (16 balls 94 -> 68 ms, 64 balls 0.34 ->
        0.24 s); a merged model's self-contact filter is its bodies' own filters, shifted, each
        cached by its mesh, rest positions and settings (16 balls 68 -> 29 ms, 64 balls 0.24 ->
        0.07 s; test "a merged model's contact filter is its bodies' filters"). Start-up of 64
        balls 0.64 -> 0.40 s (identical balls at different positions do not share a cache entry).
        *Found while profiling step 2:* the shared main device was held through a weak pointer,
        so a group rebuilding with no other GPU simulation alive freed it with the old solver and
        compiled every kernel again (about 18 ms). It is now kept until module unload. Rebuilds: 2
        balls 22 -> 1.2 ms, 16 balls 29 -> 7.7 ms, 64 balls 66 -> 44 ms. What remains at 64
        (21,609 vertices): shifting the cached filter keys 12 ms, filter rows 5 ms and other
        contact buffers 3 ms, the old state readback and model merge 6 ms, network state, cloth
        and DAT buffers 5 ms, the graph, pins and vertex buffers 5 ms, render setup 3 ms.
     2. *Rebuild in the background and swap:* the old solver keeps running while the new one is
        built over a few frames (the filter, model merge and graph on a worker thread; buffers
        spread over frames on the main thread), then takes over with one state readback. A
        joining body runs alone meanwhile (or stays still if new); a leaving one is dropped at
        the swap. Removes the stall without making a rebuild cheaper. Rebuilding less often (a
        body waiting half a second to join) was considered and dropped: the waiting body would
        hang still or pass through the group it joins.
     3. *Per-body sleep with a delay:* a body that falls asleep stays in its solver; only after
        sleeping for a while (2-3 s) is it taken out, in the background. A body that wakes soon
        costs nothing; one that keeps sleeping pays one background rebuild, then saves its share
        of every tick.
        *Done, without step 2* (rebuilds now take 1-8 ms up to 16 balls, 44 ms at 64): a member
        whose largest vertex speed stays below `sleep_speed` for `BodyGroup::kParkAfter` (2.5 s),
        with nothing near it changing, while others keep the group awake, is *parked*: taken out
        of the solver (rebuilt without it at the next tick, its state kept) and drawn where it
        stopped (a GPU body keeps its render textures). It still belongs to the group and counts
        as asleep (`went_to_sleep`, `is_sleeping()`). A parked body is not a collider for the
        others: it parks only when no awake member is within twice the reach that wakes it
        (query radius + 5 cm + 0.1 s of the member's motion: bounds read back late, and the
        rebuild takes effect at the next tick), and is put back when an awake member comes within
        that reach (and, in turn, the parked bodies near it), or when disturbed: its node moves, a
        collider near it moves, appears or leaves, gravity changes, a grab, `wake_up()`,
        `set_simulated_positions`. Members parked together (a resting pile) stay as they are with
        each other. When the last awake member leaves, the parked ones are put back (then the
        group sleeps as a whole). Each member's largest speed: exact on the CPU, a new
        `member_speeds` kernel and an asynchronous readback on the GPU. Stats: `group_parked` (the
        group), `parked` (a body). Tests: `test_a_quiet_body_parks_while_another_keeps_the_group_awake`,
        `test_parked_bodies_return_when_the_last_awake_one_leaves` (both backends).
        `measure/park_benefit.gd` (N balls 0.3 m apart, one kept awake; the two beside it stay
        in): GPU ms per tick 4 balls 9.4 -> 5.3, 16 balls 21.2 -> 8.9, 32 balls 36.0 -> 7.9; the
        quiet ones park 3.2 s after they land, in one rebuild (the longest frame then 81 ms at 32
        balls, mostly the readback waiting for the GPU's queued 36 ms tick). New joiners also
        avoid starting inside a parked body.
     Caching more of each body's pieces (the uploaded weights) and reusing buffers would make a
     rebuild cheaper still; later, if background rebuilds take too many frames.
   Not planned: half precision (accuracy, and Godot may not enable it), skipping network evaluations
   on some iterations (changes the trained algorithm), a lower solver rate (slow motion, not cheaper).

**Findings so far**
- *Tiling the network's matmuls does not speed it up on the dev GPU:* the graph block (width 96,
  MLP 96 -> 384 -> 96) takes 0.223 ms per iteration at 10K vertices, 0.072 ms of it without the MLP.
  Tried: 32-vertex tiles with 4 x 4 register tiles per thread and vec4 weight loads; weights staged
  through shared memory 16 rows at a time; six tile shapes (8 to 32 vertices, 128 or 256 threads,
  chunked or whole MLP). All ran at 0.25-0.35 ms. Replacing GELU by abs changed nothing, so the
  MLP runs at about 18% of FP32 peak whatever the tiling. Tensor cores would need Vulkan's
  cooperative-matrix extension, which Godot's RenderingDevice does not enable. What remains: the
  statistics reduction with 1024 threads (0.043 -> 0.017 ms at 10K vertices; the whole network
  0.367 -> 0.347 ms, 0.676 -> 0.639 ms at 19.6K).

- *The GPU kernel check "dat / vs cpu" passes only on its fixed seed at 100K vertices:* with seeds
  1-7 it fails for 5 (errors 0.03-0.9 mm against a 0.028 mm tolerance), while the safety check (20
  random rounds, no intersection) always passes. Likely borderline vertices truncated differently
  (the GPU uses a division plane only when its own arithmetic certifies the gap, Phase 2); not
  investigated yet. New checks draw from their own random streams so they do not move it.

- *Mesh colliders cost little; the five-layer rig's cost is the cloth:* at 13,005 vertices the
  rotating-sphere rig takes about 80 ms of GPU time per tick (78 settling, 90 turning, 83 holding;
  11-12 fps) with the icosphere as a 5120-triangle mesh and the same with an analytic sphere. Five
  layers 8 mm apart at the 2 cm query radius hold about 395K vertex-triangle and 1.1M edge-edge
  contact pairs, on top of about 34 ms for the network; detections are rare (0.5 per tick).
  Friction carries the cloth on top of the sphere about 285 degrees of the sphere's full turn.
- *Godot winds front faces clockwise:* polygon shapes are reversed into the core's
  counter-clockwise, outward convention (upstream's), or every normal points inwards. An open mesh is
  solid behind its front faces (terrain).
- *Touching parts merge:* Godot polygon shapes are triangle soups, welded by position, so two parts
  that share a vertex become one part (upstream separates by topology). A vertex near the join then
  gets one contact plane instead of one per part.

- *Two filter rings let a coarse sheet fold into itself where it drapes:* a 0.8 m sheet of 2.7 cm
  cells with two rings (copied from the soft bodies' settings) self-intersected 3 times draped over
  two static spheres, alone in its solver; with one ring, never (as for coarse balls in a pile,
  chunk 1). The cloth-on-soft-body rig uses one ring on the balls and copies it to the sheet.
- *Shared solvers are per world:* the rig smoke test used to add every rig to one tree at once,
  so bodies of different rigs overlapped and shared solvers; it now frees each rig after its check.
- *Teleporting a body into another of its solver jams both:* Soft Recover (written when every soft
  body had its own solver) flattens its bodies with `set_simulated_positions`, spreading each 1.8x
  sideways; since Phase 3 chunk 6 they share one solver, and at 0.44 m apart a flattened body landed
  inside its neighbour. Intersecting bodies cannot separate (DAT keeps them as they are), so they
  stopped recovering, later flattens compounded, and the fourth tore them apart. The rig now spaces
  them 0.7 m apart; positions set by script must not put a body inside another of its solver.

- *Grabbing costs nothing measurable; the 3K-vertex curtain sustains about 190 fps while pulled:*
  the interactive-pull curtain (3025 vertices, 6 iterations) takes about 7.7 ms of GPU time per
  tick at rest and 10.3 ms while pulled (the moving cloth refreshes contacts more often), so 60
  ticks a second fit with room to spare: 194 fps with vsync off (515 at rest). With vsync on the
  dev machine's display runs at 50 Hz (an empty rig also shows 50 fps). The whole rig showed about
  35 fps: the ball and the cube did not share a solver as intended (gel and soft rubber differ in
  Poisson's ratio, which merged models must share), so three solvers of about 8 ms each ran.
  Chunk 6 gives the cube the gel's ratio: two solvers, about 17 ms, 47 fps at 50 Hz.
- *A lifted coarse sheet falls into a standing heap:* released from 27 cm, the 13 x 13 test sheet
  (3.3 cm cells) settles as a heap about 14 cm tall: its folds stand on each other. Finer sheets
  collapse further.

- *A thin collider jams against cloth without cross contact:* contact planes act on simulated
  vertices only, and a 4 mm plate meets a curtain between its vertices; DAT then stops the edges
  crossing and nothing pushes the cloth away, so the plate's copy is held back for good (upstream
  JointBody's `pair_contact_stiffness`, which its kick scene sets, exists for this). With cross
  contact at the collider contact radius and stiffness the plate carries the curtain along.
- *DAT's motion budget suffices for collider refreshes:* the snapshot is refreshed when a vertex
  (simulated or a copy's) reaches its motion budget, which is DAT's guarantee; upstream refreshes
  every iteration by default. In the sweep rig (two 1089-vertex curtains, a blade at up to 1.1 m/s
  and a paddle tip at 1.6 m/s, 5 substeps x 8 iterations) that is 0-2 detections per tick and about
  9 ms of GPU time; one detection costs about 2.3 ms, so refreshing every iteration (40 per tick)
  would cost about 90 ms. Before a held copy's refresh was decided after its group step, its free
  vertices hit their budget every projection: 16 detections and 43 ms per tick.
- *Colliders in DAT cost little in the rotating-sphere rig:* with the 5120-triangle icosphere in DAT,
  89-116 ms of GPU time per tick instead of 80-100 (the contact pairs grow by a third).
- *A collider that joins DAT across the cloth jams:* DAT keeps the crossing as it is, so its copy
  stays held, and the cloth snagged on it never recovers (found at the checklist: turning
  colliders_in_dat back on while the blade pierced the curtain). A collider now joins DAT only
  once no cloth edge crosses its triangles and none of its edges crosses the cloth
  (`count_crossings`); until then it is inert (no contact planes either: with planes alone a thin
  blade that has pierced cloth keeps it skewered, so it would never come clear). In the sweep rig
  both colliders rejoin within about a second.
- *GPU bugs found on the way:* the contact buffers took their "simulated" counts from the whole
  contact mesh, so collider primitives paired with each other; with a dense mesh collider that
  made detection 50 x slower, and long incidence lists' serial sorts ran past Windows' 2 s GPU
  watchdog, losing the device. Rows or incidence lists too long for shared memory were sorted by
  one thread with an insertion sort, quadratic: a millimetre-fine collider near coarse cloth gives
  thousands of pairs per row; they now use a heapsort. Testing every large collider primitive
  against every simulated vertex is quadratic too: only the 64 largest are, the rest go into the
  grid (coarser cells). Separately, buffers replaced while recorded work still used them (contact
  capacity growth on the main device, whose work runs at frame end) lost the device:
  `Device::retire` now keeps them until that work has run.

- *Exit measurements (RTX 5070 Ti, 50 Hz display, Phase 4 scene benchmark):*

  | Rig | Simulated vertices | Solvers | GPU ms per tick (mean / max) | FPS |
  |-----|-------------------:|--------:|-----------------------------:|----:|
  | rotating_sphere_layers (turning) | 13,005 | 1 | 99.3 / 119.4 | 9.5 |
  | interactive_pull | 3,711 | 2 | 17.0 / 19.6 | 47.5 |
  | collider_sweep | 2,178 | 1 | 9.7 / 12.2 | 50 |
  | cloth_on_softbody | 1,710 | 1 | 12.9 / 14.4 | 50 |

  The rotating-sphere scene runs at about 10 fps, not the 20 hoped for: the network takes about
  34 ms per tick (chunk 1), and five layers 8 mm apart at the 2 cm query radius hold about 1.5
  million contact pairs whose forces and DAT clipping take most of the rest (the sphere in DAT adds
  10-15%). Behaviour matches upstream's scene (layers carried round by friction, no
  intersections). The mouse-pull criterion is met: the 3,025-vertex curtain takes about 7.4 ms
  (194 fps with vsync off, chunk 4); the sweep rig shows no penetration.
- *GPU contact readbacks need the mailbox read before the next request:* the request assigned the
  mailbox's words before the readback, so a result that had arrived but was not yet read was
  zeroed (all counts read 0). A request now waits until the last result has been read.
- *Stepping a shared group ran other members' stale models:* `simulate_steps` (and, for one
  physics frame, the normal tick) readied only the body it was called on, so a member changed after
  joining (soft_jelly pins its puddings after adding them) ran its old model: two of the three
  puddings fell unpinned under `simulate_steps`. The group now readies every member before it steps
  (`ensure_group_ready`).

**Open questions**
- Mesh colliders with many triangles (terrain, level geometry): a BVH per collider is fine for
  props; whole levels may need culling to the bodies' bounds first (chunk 2 measures it).

## Phase 5: Characters

**Deliverables**
- Skinned-mesh colliders: a `NedoSkinnedCollider3D` node that follows a skinned `MeshInstance3D`
  (its `Skeleton3D` pose, `Skin` bind poses, bone weights), or a lower-resolution proxy mesh skinned
  to the same skeleton. The cloth sees it as a mesh collider whose vertices move every tick: contact
  planes against the deformed mesh, interpolated per vertex over the substeps, and its triangles in
  DAT so that cloth cannot pass through a limb, however fast. Bones can be excluded (hands, as
  upstream's `exclude_hand_contact`).
- Surface attachments: cloth (or soft body) vertices bound to a point on a skinned collider's
  surface (a triangle, barycentric weights and an offset in the triangle's frame, as upstream's body
  attachments), so a waistband or a collar stays where it was put. Built on Phase 4's attachment
  springs, with targets updated every substep.
- Garments from panels: a cloth's rest shape taken from its UVs (the sewing pattern, in metres),
  so a garment modelled in 3D keeps its pattern's proportions; vertices split only by UV seams are
  welded. Stitching energy (upstream's `StitchEnergy`: a vertex pulled onto a point of an edge,
  `x_i - (x_j + r (x_k - x_j))`, stiffness 10-1000), for panels that start apart and are sewn
  together by the simulation, and its contact filter (stitched vertices count as one).
- Garments run in shared solvers with everything else (stitches merge like the contact filter
  keys).

**Automated tests**: linear blend skinning against a hand computation and against Godot's own
pose on a test skeleton; a refitted BVH answers closest-point queries exactly as a rebuilt one;
deforming-mesh contact planes against brute force, and on the GPU against the CPU; a deforming
collider in DAT against upstream's `JointBody` with a synthetic body (golden), and a sweep test (an
elbow folding inside a sleeve leaves no intersection); attachment targets against upstream's
`attachment_targets` (golden); stitch energy and gradient against upstream (golden) and finite
differences, on the GPU against the CPU; the stitch contact filter against upstream's
`stitch_contact_filter_keys` (golden); a flat panel's UV rest gives the same model as its 3D rest.
Goldens use synthetic bodies (upstream's character scenes are SMPL-derived and non-commercial, so
no fixture comes from them).

**Manual tests / rigs**: `rigs/skinned_arm.tscn` (a procedural two-bone arm bending and twisting
inside a sleeve attached at the shoulder; no assets), `rigs/panel_sewing.tscn` (flat panels placed
around a mannequin and sewn into a skirt by stitches, upstream's "unseen stitching" case),
`rigs/character_dress.tscn` (a CC0 character looping a dance, in a dress and a short jacket over
it: two layers).

**Exit**: the character rig loops its animation with no cloth inside the body (bar excluded
bones), no intersections between or within the garments, and the garments staying on; its frame
time measured and recorded (target: 30 fps or better on the dev GPU with about 8K cloth vertices);
the skinned-arm rig shows no penetration at the elbow.

**How upstream does it** (5f9e94f)
- *Body motion*: no skinning in the solver. A scene's body is a sequence of precomputed vertex
  positions per frame (SMPL, `body.npz`), linearly interpolated in time (`Scene.body_at`); the
  solver sees it as a mesh collider whose vertices move (BVH refit) and, in its body-motion scenes
  (Franka, kick), as `BodyDAT` triangles truncated per vertex (the copy deforms). Hands can be left
  out of contact (`body_triangles_without_hands`). Body contact radius 2-5 mm, stiffness
  1000-2000; 1/300 s steps.
- *Attachments* (`scene.attachment_targets`): cloth vertex ids, each with a body triangle, its
  barycentric weights and an offset in the frame (first edge, normal x first edge, normal); the
  target is the triangle point plus the rotated offset, refreshed per step; a spring of stiffness
  1000 (basketball, breakdancing, kick).
- *Stitches* (`energy/stitch.py`, `scene.py`): rows (i, j, k, r); rest panels are 2D patterns
  aligned rigidly to their 3D starting placement per panel (`place_panels`, Kabsch). Stiffness 10
  (rumba, panels drawn slowly together) to 1000 (kick). The contact filter groups vertices joined
  by end-point stitches (r = 0 or 1) and adds stitched mid-edge vertices to their edges' and faces'
  neighbourhoods (`stitch_contact_filter_keys`), so a seam does not count as a contact.
- The network has never seen stitches (README: "unseen stitching energy"); it still converges.

**Decisions**
- *Our own skinning, on the CPU first.* Godot skins in its renderer, and that buffer cannot be read
  back. The collider runs linear blend skinning from the bone poses at the physics tick (blend
  shapes later), refits its BVH on the CPU and uploads vertices and nodes. A proxy of 5-10K
  triangles should take well under a millisecond; a GPU skinning and refit kernel comes only if
  measured too slow. Animations should run in the physics process
  (`AnimationMixer.callback_mode_process = PHYSICS`), or the pose lags a tick; the node warns.
- *A node, not a shape.* Godot has no skinned collision shape, so `NedoSkinnedCollider3D` is found
  like the `CollisionShape3D`s (by collision layer, against the bodies' mask), and holds its own
  mesh data.
- *Welded seams before stitches.* A garment modelled in 3D, split only by UV seams, is welded by
  position and each triangle takes its rest shape from its UVs (the model already stores rest per
  triangle: `dm_inverse`; bending rests flat). No stitch energy is needed and the seam is exact.
  Stitches are for panels that start apart (and for Phase 6's sewing tools).
- *Assets.* The character is CC0 (for example from Quaternius's packs, with animations) and
  committed with its licence in `THIRD_PARTY_NOTICES.md`; garments come from a generator script
  (`tools/examples/make_garments.py`). Upstream's example sequences may be used locally to compare
  behaviour, never committed.

**Chunks** (one checklist section each in `docs/manual-tests/phase5.md`)
1. Deforming mesh colliders (core and GPU): linear blend skinning in `src/core`; `ColliderMesh`
   refit (topology kept, bounds and pseudo-normals recomputed); a collider shape whose vertices
   have a start and an end position per tick, lerped per vertex over the substeps; contact planes
   with the closest point's own motion (its triangle's corners, interpolated). GPU: vertices and
   nodes uploaded each tick. Measure skinning, refit and upload at 5K, 20K and 50K triangles.
   *Done:* `skinning.h` (`skin_vertices`, normalised weights, any affine bone matrices);
   `Collider::motion` (`MeshMotion`: each vertex's position at the tick's start and end, a key
   for the GPU's slot) with `motion_start` / `motion_end` for the substep. One refit per tick
   bounds both ends, so it holds every position in between and serves every substep; the mesh
   keeps its rest pose's BVH layout. Pseudo-normals of a deforming mesh are computed where needed
   from new topology lists in `ColliderMesh` (faces per edge, corners per vertex, in face order:
   an undeformed mesh answers bit for bit as the rigid one). A plane's displacement is the
   closest point's own material motion (its barycentric weights at the substep's start). GPU:
   deforming `MeshPool` entries per collider key, of which only the nodes and vertices are
   re-uploaded when a tick's motion arrives; `body_planes` reads a 12th collider vec4. Checks: a
   kernel check (two motions of one mesh beside a rigid copy, then a second tick refreshed in
   place) and a solver step check (a sheet on a swelling, rising, twisting ball); the step checks'
   rounding sensitivity now nudges a deforming collider's vertices too, as the GPU rounds them
   differently. Not in DAT yet (chunk 3). `measure/deforming_collider.gd`, see the findings.
2. `NedoSkinnedCollider3D`: reads the `MeshInstance3D`, `Skeleton3D` and `Skin` (or a proxy mesh),
   excluded bones, margin, collision layer; found by the body groups; a reset for teleports and
   animation cuts (cloth must not be dragged across the jump). Rig `skinned_arm.tscn`.
   *Done:* a `Node3D` found in the body groups' tree walk by `collision_layer`; welds the mesh's
   vertices by position (all triangle surfaces with bone weights), one collider per connected part
   (key per part for the GPU slot). Binds from the instance's `Skin` (by bone index or name) or the
   skeleton's rest; a bind's world matrix is the mesh instance's global transform times the bone's
   global pose times the bind pose (what Godot draws: checked against
   `bake_mesh_from_current_skeleton_pose`, with the instance offset from its skeleton). Skins only
   when the pose changed (a numbered sample); each group passes the sample it saw at its last tick
   and gets the motion from it, or a still pose after a jump (`reset()`, a rebuild, a sample missed),
   so `simulate_steps` and several groups work without frames. A still collider reuses its motion
   (no GPU upload) and lets bodies sleep (the sample number stands in for the shape's transform in
   the disturbance checks). Excluded bones: triangles whose corners all have half their weight or
   more on those bones or their children. The node warns when an `AnimationMixer` does not run in
   the physics process. `MeshPool` now holds deforming meshes and motions (a freed motion could
   come back at the same address while a group sleeps). Tests (CPU and GPU): Godot's own skinning,
   welding, excluded bones, a rising arm lifting a sheet (and falling through it when disabled),
   sleep and wake, reset against a sweep, a broken mesh instance. Rig: `rigs/common/skinned_arm.gd`
   (a three-bone tube with named binds) in a pinned sleeve.
3. Deforming colliders in DAT: each vertex of the copy truncated separately, as upstream (the
   rigid copy of Phase 4 is held back as a whole); contact planes against the copy; Phase 4's
   "inert until clear of the cloth" rule carries over. Golden against `JointBody`; elbow sweep test.
   *Done:* a `DatBody` may deform: the tick's `MeshMotion` (local), the substep's fractions of it
   and the collider mesh (`surface`, its BVH layout). Deforming bodies come first after the
   simulated vertices, so DAT moves their vertices by their own fractions and decides snapshot
   refreshes for them as for the simulated ones (upstream BodyDAT); a copy counts as caught up
   when no vertex is held back, and is then placed at its target exactly. Contact planes are built
   against the copy: its vertices from where they started the step to where they are, with node
   bounds refitted once per step around every vertex's path from its start to its target (each
   moves on that straight line), so the whole step uses one refit. Unlike JointBody the copies
   also move in the start projection: with the convergence gate an at-rest cloth can skip every
   iteration, and a copy that moved only in them would stay put (the reference follows). GPU:
   `dat_bodies.glsl` gets the tick's start and end positions per body vertex, refits the BVH nodes
   (one thread per node over its contiguous face range; a first version that grew ancestors'
   bounds with atomics through parent links hung the GPU after some earlier tests, not understood)
   and writes the copy into the collider's MeshPool entry, which `body_planes` reads unchanged
   (identity poses). Skinned colliders' parts join DAT in the body groups; a jump (reset, missed
   samples) gives the part a new DAT key, so its copy starts afresh. `DatBody::start_copy` lets a
   restored solver resume another's copy (step checks). `count_collider_crossings` on deformables.
   Tests: golden steps against upstream's pieces with a box rising and bulging into a falling
   sheet, the copy held up to 13 mm (`step_body_dat_deforming.nta`, free-running: the copy is not
   part of a SolverState); GPU checks `solver step / deforming mesh ball in DAT, ..., pins` (each
   step from the CPU's state and copy) and a 90-step GPU free run (no cloth crossing the copy, nor
   the ball once caught up); `test_skinned_collider.gd`: an elbow folding to 120 degrees in 0.1 s
   inside a sleeve leaves no crossing (CPU after every tick whose copy caught up, both backends at
   the end), with planes alone hundreds. Rig: D turns DAT off in `skinned_arm.tscn`.
4. Surface attachments: binding vertices to the nearest collider triangle at bind time; the API
   (`attach_to` a collider; vertices from a vertex colour channel, as pins use red, or from a list);
   targets per substep on CPU and GPU. Soft bodies can attach too (a pad that jiggles on a bone).
   *Done:* `src/core/surface_attachments` (`SurfaceBinding`: vertex, triangle, barycentric point,
   offset in the triangle's frame (first edge, normal x first edge, normal) as upstream;
   `bind_to_surface` through `closest_on_mesh`; `surface_target`). `attach_to(collider, vertices =
   [], stiffness = 1000)` on deformables (empty: vertex colour green above 0.5), `detach_from`,
   `get_surface_attachment_count`, `get_surface_attached_vertices`. The body groups sample attached
   colliders every tick whatever their collision layer (so a moving one wakes a sleeping or parked
   body) and add a spring per vertex at the surface's position at each substep's end (the
   collider's motion the group sees: `NedoSkinnedCollider3D::surface_at`), through Phase 4's
   attachment springs, so the GPU needed nothing new. Targets follow the collider, not its DAT copy
   as in JointBody (they differ only while the copy is held back). A disabled collider still
   samples (attachments follow it; only its collision stops); a rebuilt one makes its bindings
   stale (`surface_generation`), with a warning. Found in manual testing, in order:
   - Animation cuts made the hand's targets jump 30 cm, and the springs (k dt^2 / m about 9 for the
     pad's vertices) tore the pad apart for good (67 inverted tets, 3.5 m across). Springs got a
     cap (`Attachments::reach`: linear up to it, a constant pull beyond, on CPU and GPU), first
     sized by each vertex's own mass; that bound in normal motion (a ring holding a sleeve trailed
     by 8 mm, and after a cut the sleeve slid off the shoulder), so it is now two DAT motion budgets
     of stretch, which only a jump reaches.
   - With the cap, the pad could settle on the far side of the hand after a cut: the contact
     planes outpull the capped springs. Hard attachments (`stiffness` 0): the vertices join the
     solver's pins (merge_models), their targets the surface points (`pin_indices_` keeps vertex
     order, so pins and hard attachments mix), and the group is rebuilt keeping the state when
     they change (`repin`; while out of its group a body reports its kept positions). Hard pins
     alone did not survive a cut either: DAT truncates pinned vertices too, so a 36 cm jump dragged
     the underside through the rest of the pad.
   - So a reset now carries attached bodies along (`carry_attached`): when an attached collider's
     sample jumps (or, without a previous sample, its targets moved), the body is moved at rest by
     the rigid motion that best takes its attached vertices' last targets to their new ones
     (`fit_rigid_motion`, Horn's quaternion method) before the tick. `reset_simulation` forgets the
     last targets (the body is back at rest: nothing to carry). Fixed on the way: the GPU solver's
     `set_state` cleared its DAT copies but kept the contact layout with their vertices, and when
     no collider was admitted next the stale sizes overran a buffer.
   Tests: `test_surface_attachments.cpp` (golden against upstream's `attachment_targets`, binding
   round trip, rigid motion, the rigid fit, errors), `tests/test_surface_attachments.gd` and its GPU
   twin (an attached sleeve ring follows the arm and a free one lags, a ring holding a hanging
   sleeve through shaking, green vertices, a soft pad riding on the arm, a hard pad staying on its
   spot through eight cuts, a reset carrying a sleeve and a pad along, a pad surviving teleports
   without reset, detach (springs and hard), waking, errors, attaching before any step), finite
   differences of a capped spring, the GPU kernel check with capped springs. Rig: the sleeve's
   shoulder ring is attached to the arm (springs) instead of pinned, and a soft pad is attached
   hard to the back of the hand (CPU backend, no DAT: see the findings).
5. Garments: UV rest with welded seams; stitch energy (CPU, GPU, golden); the stitch contact filter
   (golden), cached per body as the contact filter is; `set_stitches`; the garment generator. Rig
   `panel_sewing.tscn`.
   *Done:* `build_cloth_model` takes an optional pattern (a 2D triangle per face, `PatternTriangle`):
   each face's rest shape matrix, area and mass come from it (in a frame that makes a mirrored
   triangle the same shape), each edge's rest length is the mean of its faces' (a welded seam may
   differ slightly) and bending weights use it; `rest` is then only the starting placement (no
   other part of the solver reads it). Stitches live in the model (`ClothModel::stitches`, ratio and
   stiffness per stitch, so merged bodies keep their own; `add_stitches` validates them) and
   `merge_models` shifts them like faces. Energy and gradient as upstream's StitchEnergy, after the
   base energy; on the GPU each stitch writes 3 element slots after the tets' (`stitches.glsl`), so
   the per-vertex gather sums them in the CPU's order and no float atomics are needed.
   `ContactFilter::build` takes the stitches (upstream `stitch_contact_filter_keys`: end-to-end
   stitched vertices grouped, mid-edge ones added to the edge's and its faces' vertex sets); the
   solver's filter cache keys on them and splits them per body. `count_intersections` takes such
   a filter so that a closed seam (two panels' edges on top of each other, about 66 edge-face
   crossings in the skirt) is not counted; `count_self_intersections` uses it for stitched
   models. `NedoCloth3D`: `rest_from_uv`, `uv_scale`, `stitches` (pairs of points in mesh space,
   placed on the nearest vertex and the nearest point of an edge not touching it, snapped to an
   end within 1%: welding renumbers the vertices and importers may reorder them, so points, not
   indices),
   `stitch_stiffness` (a change keeps the state), `get_stitch_count`, `get_max_stitch_gap`.
   `tools/examples/make_garments.py`: a dress form, a four-panel skirt with stitches, the skirt as
   a straight tube (20 cm radius, clear of the form's hips) whose UVs are the flared pattern (JSON;
   `rigs/common/garment.gd` loads them). Found in manual testing: the tube was first modelled at
   the waistband's 12.5 cm, through the form's 18 cm hips; starting inside the collider it fell
   through it (the tests had pinned it, without the form). A garment must start clear of the body;
   `test_garments.gd` now also hangs the tube on the form unpinned.
   Tests: `test_stitches.cpp` (golden energy and gradient against upstream's warp kernel and the
   filter against `stitch_contact_filter_keys` for 1 and 2 rings, `stitches.nta`; finite
   differences; the gather bit for bit; the solver's filter alone and merged; errors; a flat panel's
   pattern rest against its 3D rest, turned and mirrored; mean edge lengths; the seam-aware
   intersection count); GPU kernel check `cloth_gradient / stitches` and step check `stitched
   layers, adaptive, self-contact, pins` (the layers' borders stitched 6 mm apart);
   `test_garments.gd` and its GPU twin (the panels sewn into a skirt that rests on the dress form's
   hips, no self-intersections; the tube's hem at the pattern's length with rest_from_uv and the
   tube's without, within 4%; a skirt sharing a solver with a sheet; stiffness and stitch changes at
   run time; a mesh without UVs; properties). Rig `panel_sewing.tscn`, `measure/garments.gd`.
6. Character rig and exit: the CC0 character and a dance loop, a dress and a jacket, HUD; a row in
   the scene benchmark; tuning (iterations, contact radii) against the exit target.
   *Done:* the character is the mannequin of Quaternius's CC0 Universal Animation Library
   (Standard, from OpenGameArt; 1.83 m, a T-pose bind, 53 bones, 13,744 triangles in a body of
   separate segments and joint rings), trimmed by `tools/examples/trim_character.py` to the mesh,
   skin and five animations (1.2 MB, `rigs/assets/character/mannequin.glb`; THIRD_PARTY_NOTICES).
   `tools/examples/make_character_garments.py` fits the garments to its T-pose: rows round the body
   at the target edge length (1.6 cm), each a set of angular intervals about the body's centre at
   that height, zipped into triangles; each row's distance is the body's (farthest ray hits,
   smoothed) dilated by the garment's gap in the (height, radius) plane, so sloping surfaces are
   cleared too. A strapless dress (4,319 vertices: a 6 mm bodice from 1.30 m, below the armpits,
   flaring from the hips to a hem above the knees; its top band attached except under the arms)
   and a short open vest over it (1,266 vertices, 2.5 cm off the body: two fronts and a back joined
   by straps and a collar round the neck, attached; fitted to the body without its arms). The
   jacket of the plan became this vest: see the findings. `rigs/common/character.gd`
   (`NedoCharacter`): the character, its skinned collider (hands excluded), the garments sharing
   one solver and attached by their green bands (`NedoGarment.mesh` paints JSON's "attached"
   vertices green), the T-pose held 0.5 s then a 1 s blend into the dance, animation in the
   physics process; `manual` mode and `tick()` step it without frames (tests); crossing counts
   with the body, between and within the garments. Cloths whose bounds overlap may now share a
   solver when neither crosses the other (`BodyGroup::accepts`: the box test stays for soft bodies,
   which could lie wholly inside another body), so layered garments collide; before, the vest
   started a solver of its own and passed through the dress. `get_simulated_faces()` on
   deformables (for crossings between two bodies). Tests: `test_character.gd` and its GPU twin
   (the garments start clear of the body and share a solver with nothing waiting; through the
   blend and, on the GPU, 3.5 s of dance: no crossing with the body, between or within the
   garments, sampled every 10 ticks, nothing waiting, both garments staying up; restart),
   `test_cloth.gd` (nested tubes share a solver, a tube through them does not; the faces). Rig
   `character_dress.tscn` (status line with the crossings; S speed, P pause, Space dress again,
   J vest on and off), `measure/character.gd`, a row in the scene benchmark.
   *Exit:* met for the dance: it loops with no cloth crossing the body (hands excluded), none
   between or within the garments, and the garments staying on (8 s on the GPU, every 10 ticks;
   the tests). Frame time: 30.8 ms of GPU time per tick (mean; 44 max), 30 fps, with 5,585 cloth
   vertices at 8 iterations; 25.0 ms and 36 fps at 6 iterations (the same result over 5 s). The
   target of 30 fps with about 8K vertices is not met: 5.6K at 30 fps. Short of it: the dance at
   double speed (a worst of 14 crossings over 6 s, under the arms, copies held for moments) and the
   dress alone without the vest (a worst of 3). Not met: the skinned arm's elbow at 130 degrees
   (chunk 3: linear blend skinning folds the crease into itself), and the character's other
   animations (idle, walk, jog: see the findings).

**Status**: complete. Manual checklist signed off 2026-12-19 (`docs/manual-tests/phase5.md`). Exit
criterion met for the character's dance (no cloth inside the body, between or within the garments,
the garments staying on) at 30 fps with 5,585 cloth vertices; short of the 8K target, and the
character's idle, walk and jog fail (see chunk 6 and the findings).

**Findings so far**
- *A skinned collider costs little on the CPU; no GPU skinning or refit kernel is needed:* a tube
  of 8 bones with 8K cloth vertices within 3 cm of it (`measure/deforming_collider.gd`, ms per
  tick on the dev machine, body_planes GPU ms per dispatch, i.e. per substep):

  | Triangles | Skin (worker pool) | Refit | Pack + upload | Uploaded | body_planes deforming / rigid |
  |----------:|-------------------:|------:|--------------:|---------:|------------------------------:|
  | 4,970 | 0.06 | 0.09 | 0.03 | 197 KB | 0.37 / 0.27 |
  | 19,880 | 0.08 | 0.27 | 0.17 | 787 KB | 0.80 / 0.67 |
  | 49,950 | 0.12 | 0.65 | 0.77 | 1.8 MB | 1.05 / 0.81 |

  The rigid column is a mesh built at the same pose (a fresh BVH). A deforming mesh costs 25-35%
  more per dispatch (interpolated corners, a refitted BVH); neither the vertex layout nor the
  normals are the cost (storing each face's corners side by side, or skipping the edge and vertex
  normals, changed nothing). A first measurement showed the deforming mesh 3-5 times slower: its
  query points were sampled around the rest pose, far from the bent tube.
- *Linear blend skinning folds a sharp crease into itself:* in `skinned_arm.tscn` (a 4.5 cm tube
  bent to 130 degrees) the forearm and upper arm overlap for about 10 cm from the elbow, and sleeve
  vertices pinched there end up to 4 cm inside one of the two tubes. Farther than 10 cm from the
  elbow the deepest was 8 mm, only at full bend just outside that zone (three bends on the GPU,
  depth against the bones' ideal cylinders). The collider's own cost is not visible in the
  rig: 7.1 ms GPU per tick with it, 10.9 ms without (the sleeve then falls into itself).
- *DAT keeps the sleeve off the arm except in the elbow's crease, and costs about twice the GPU
  time there:* in `skinned_arm.tscn` (1,300 cloth vertices, an arm of 1,034 vertices and 2,064
  triangles, 3 bends) no sleeve edge crossed an arm face, nor the reverse, more than 10 cm from the
  elbow (planes alone: up to 18), but the copy was held back on 55% of the ticks, by the cloth
  trapped where the bent tube folds into itself, and the arm then passed through the sleeve within
  10 cm of the elbow (up to 590 crossings with the skinned surface; the cloth stays outside the
  copy). GPU per tick: 15.4 ms in DAT, 7.6 ms with planes alone; paused at a bend, 31 ms against
  8.3 (the held copy keeps pushing, so the planes are rebuilt every iteration and DAT refreshes
  more). The planes' rebuilds are about a fifth of the difference while moving and two fifths
  paused; the rest is the larger contact mesh (the arm's vertices and faces in detection and DAT).
  The rig's exit (no penetration at the elbow) is not met with linear blend skinning at 130
  degrees: see the open question on penetrating poses (a smoother crease in the proxy, a smaller
  bend, or exclusion pairs). Chunk 6 tunes the cost (a coarser proxy, fewer plane rebuilds).
- *Small soft bodies cost more on the GPU than on the CPU, and attached ones gain nothing from
  DAT:* the 60-vertex pad on the skinned arm's hand (15 iterations) took 3.5 ms per tick on the
  CPU and 6.6 ms of GPU time (the GPU's cost per dispatch dominates at this size); in DAT with the
  arm (1,034 vertices, 2,064 triangles in its contact mesh) it took 7.9 ms on the CPU.
- *Stitched panels close in a fraction of a second at any upstream stiffness, and the seam's gap
  is the garment's tension over the stiffness:* the four skirt panels (924 vertices, 30 cm from
  the axis, 84 end-to-end stitches) close within 0.1 s at 10, 100 and 1000 N/m (the cloth is
  light: 0.14 kg for the skirt), and then hang on the dress form with the seams 11, 1.0 and 0.1 mm
  open, without self-intersections. A first mannequin with one column for the legs could not hold
  a skirt (below the hips it narrows again); garments need a body that holds them (a waist
  narrower than the hips, shoulders) or attachments. GPU per tick (5 substeps, 8 iterations, wall
  time with a read back): 18 ms sewing, 21 ms hanging on the form, against 9.8 ms for the panels
  falling unstitched; the flared tube hanging in folds from pins 18 ms. The stitches' own kernel is
  one dispatch of 84 threads; the difference is contact with the form (1,632 triangles) and in the
  folds. CPU: 160 / 100 ms.
- *A pattern rest keeps a carelessly modelled garment's proportions:* the straight tube (20 cm
  radius) with the flared pattern as its UVs hangs from pins with its hem at the pattern's 1.885 m
  (within 4%; the tube's own 1.26 m without rest_from_uv), folding in on itself as a hanging
  flared skirt does. Unpinned on the dress form its waistband closes from 20 to 13.5 cm and rests
  on the form; without rest_from_uv the tube slides off.
- *Every mesh collider's contact planes cost GPU time per substep:* 0.3-0.8 ms per dispatch for 8K
  cloth vertices near a 5K-50K triangle mesh, deforming or not, so a proxy of 5-10K triangles is
  the sensible default for characters (an open question below).

- *The character's dance runs at 30 fps with 5.6K cloth vertices; the skinned body costs a
  quarter:* `measure/character.gd`, GPU ms per tick over 5 s of dance (RTX 5070 Ti, 5 substeps):

  | Run | Cloth vertices | GPU ms per tick (mean / max) | FPS |
  |-----|---------------:|-----------------------------:|----:|
  | dress and vest, 8 iterations | 5,585 | 30.8 / 44.1 | 29.8 |
  | the same, 6 iterations | 5,585 | 25.0 / 42.3 | 36.1 |
  | 8 iterations, collider off | 5,585 | 21.6 / 28.7 | 41.6 |

  Iterations cost little (the contacts dominate: 100-150K vertex-triangle and 250-390K edge pairs
  between two layers 2 cm apart and the body); 4 substeps let the arm through the dress now and
  then; a 1.5 cm query radius changed nothing measurable. About 8K vertices would take about 40 ms.
  A proxy of the body's segments alone (5,700 of its 13,744 triangles, without the joint rings)
  let the cloth fall into the gaps between segments within a second: a proxy must be closed where
  cloth touches it.
- *Cloth between two body parts that come together is the main failure, and the costliest:* the
  mannequin's upper arms come within 1.2 cm of its sides in the dance. A jacket with side panels
  under the arms was pinched there and the arm pushed through it (100-200 crossings, DAT copies
  held); a dress with its top band attached under the arms the same (up to 27). A deeper armhole,
  a free band under the arms, a 6 mm bodice and a vest open to its hem at the sides (no sleeves)
  brought it to 0. In the character's idle, walk and jog the forearms hang beside the hips and
  pinch the flared skirt against the thighs: up to 4 copies held, hundreds of crossings, and
  260-600 ms per tick (held copies rebuild the contact planes every iteration). This answers the
  open question on penetrating poses: very visible and very costly, even where the limbs never
  cross the body. Garments for such animations need sleeves and cuts that move with the limbs, or
  per-bone exclusions (cloth ignoring a forearm where it meets the thigh); neither is in this
  phase.
- *Layered garments need nested bodies in one solver:* the solver-sharing rule refused any body
  whose bounds met another's (the vest's always meet the dress's), so the two layers ran in
  separate solvers and passed through each other (500-650 crossings); cloths may now join when
  neither crosses the other.
- *A garment that starts touching the body can lose it altogether:* a variant of the dress (top at
  1.26 m) made one body part wait outside DAT from the first tick (it crossed the cloth when it
  joined), and the cloth fell through it (700 crossings in the T-pose). The rig and tests check
  that `waiting_colliders` stays 0.

**Open questions**
- *Fast-moving characters*: a character running or in a vehicle drags its clothes through world
  space at full speed. Many engines simulate in the character's space and pass on only part of its
  acceleration ("inertia scale"); NeDO's predict step could take a frame's acceleration instead of
  world gravity alone. Not tried yet: the character's run and walk fail first on the pinched skirt
  (see the findings).
- *Proxy or render mesh*: game characters have 20-50K triangles; a proxy is cheaper and smoother to
  collide against but must be authored. The character's own 13,744 triangles cost about 9 ms of
  the 31 per tick; a proxy must be closed where cloth touches it (see the findings).
- *Penetrating poses*: answered for limbs that come together (see the findings): very visible and
  very costly. Whether per-bone exclusion pairs (or garments cut for the motion) are worth building
  is a later decision.

## Phase 6: Editor tools

Stitch panels into a garment, drape/settle in the editor and save the result, and bake to a vertex
animation texture for low-end playback.

**Deliverables**
- An editor plugin (`addons/nedogodot/plugin.cfg`, GDScript): a toolbar in the 3D view while a
  `NedoCloth3D` or `NedoSoftBody3D` is selected, gizmos, undo and redo for everything it changes.
- Drape in the editor: run the edited scene's bodies (against its colliders, with their pins),
  watch them live, stop by hand, on sleep or after a set time, then *Keep* the result as the
  bodies' starting shape or *Revert*. A new
  `initial_positions` property on deformables holds the starting shape (its simulated vertices),
  so the rest shape stays the mesh's (or the pattern's): a draped tablecloth is not stretched into
  its rest. Saved with the scene; ignored with a warning when the mesh no longer matches.
- Seams in the editor: pick a stretch of one panel's border, then a stretch of another's (or of
  the same panel), and the plugin stitches them, pairing points by arc length in both directions
  (each side's vertices onto the other side's edges), with a flip for seams sewn the other way
  round. Seams are drawn as lines between the paired points, can be selected and deleted, and are
  kept in the node's metadata as their two border stretches; the `stitches` property (Phase 5) is
  generated from them, so the runtime needs nothing new.
- Bake to a vertex animation texture (VAT): record a body's rendered vertices and normals over a
  run (a set number of frames, or one loop of a character's animation after a warm-up loop, its end
  crossfaded into its start) into textures, and write a plain `MeshInstance3D` with a shader that
  plays them back: no extension, no solver, no compute at run time, so it runs in the Compatibility
  renderer. A small script syncs the playback to an `AnimationPlayer` (the baked dress follows the
  character's dance).

**Automated tests**: `initial_positions` (a body starts there and keeps its mesh's rest; a size
mismatch is ignored with a warning; saved and loaded with a scene; reset returns to it); border
stretches on a mesh (the shorter way round a closed border, a chosen direction, across a welded
seam), arc-length pairing against hand-built panels (equal and unequal vertex counts, flipped), and
the skirt sewn from seams made this way as from `make_garments.py`'s stitches; the drape driver
without the editor (runs, stops on sleep and time, keeps and reverts through an undo stub); the VAT
layout (vertices wrapped over rows, frames stacked; a texture decoded on the CPU gives back the
recorded positions within half-float precision), loop crossfade, and on the GPU the shader against
the recorded frames (a rendered depth image of the baked mesh against one of the simulated mesh).

**Manual tests / rigs**: all in the editor, from `rigs/editor/` scenes: a tablecloth over a table
to drape and keep; the four skirt panels without stitches, to sew on the dress form; the character
in its dress, to bake one loop of the dance; `rigs/vat_playback.tscn` playing the baked dress on
the dancing mannequin beside the simulated one.

**Exit**: the skirt panels sewn in the editor with the seam tool alone, draped onto the dress form
and kept: the scene then runs from the draped shape with no intersections and the seams closed;
the character's dress baked to a VAT and played back on the dancing mannequin in sync, with its
cost measured against the simulation's (target: well under 1 ms per frame) and the texture sizes
recorded.

**How upstream does it** (5f9e94f)
- No editor and no baking: scenes are data files (`body.npz`, garment rest and starting positions,
  `stitch_indices` and `stitch_ratio` rows made outside the code), and `render.py` writes the
  simulated frames out for an offline renderer. Panels are placed around the body by a rigid fit
  of each 2D pattern panel to its 3D placement (`place_panels`, Kabsch), which Phase 5 already
  covers with `rest_from_uv`.

**Decisions**
- *GDScript for the editor, C++ for the work.* The plugin is UI (toolbars, gizmos, undo); the
  simulation is the existing solver, stepped with `simulate_steps`, and the heavy parts of seams
  and bakes (border search, pairing, packing textures) are small. Each tool's logic lives in a class
  that works without the editor (`NedoDraper`, `NedoSeams`, `NedoVatBaker` in the addon), so the
  headless tests cover it; only the UI needs the manual tests. C++ only where measured too slow.
- *A starting shape, not a new mesh.* Saving the drape into the mesh would make the draped shape
  the rest (stretched, its seams closed with whatever gap they had). `initial_positions` keeps
  rest and start apart, and a garment with `rest_from_uv` behaves the same either way.
- *Simulating in the editor.* Deformables do nothing in the editor today (they show the mesh). A
  drape switches the selected body (and the bodies it would share a solver with) into an editor
  run: they build their groups and step on the plugin's timer; anything that ends the run
  (Revert, closing the scene, a property change) puts them back. Colliders are what the edited
  scene has at that moment (a skinned collider in its edited pose); scripted set-up (`attach_to`
  from `_ready`) does not run in the editor, so pins are the way to hold a body during a drape.
- *VAT layout.* One texel per vertex per frame, positions (RGBA half floats, relative to the
  node, the alpha unused) and normals (RGBA8, the normal's xyz) in separate textures; vertices wrap onto
  several rows when there are more than the width (4096), frames stack below; frames are
  interpolated in the shader. Half floats are 1 mm apart between 1 and 2 m from the node's
  origin (2 mm up to 4 m); full floats only if that shows. The baked mesh is the rendered mesh (seams split, UVs kept), vertex order
  from `get_rendered_positions`, read in the shader by `VERTEX_ID`.

**Chunks** (one checklist section each in `docs/manual-tests/phase6.md`)
1. Drape and keep: `initial_positions` on deformables (CPU and GPU, reset, save and load); editor
   runs; `NedoDraper`; the plugin with Drape, Stop, Keep and Revert. Rig `rigs/editor/drape_table`.
   *Done:* `initial_positions` (node-local, one per simulated vertex, saved but not shown in the
   inspector): after a fresh build (no state carried over) it becomes the start state through the
   same hand-over a rebuild uses, so the solver-sharing check, the GPU upload and every other path
   see it like any carried-over state; a count that no longer matches is ignored with a warning
   and a configuration warning. In the editor the body draws its starting shape (the model is
   built only to map render vertices; `draw_positions` is the CPU drawing split from
   `update_render_mesh`). `stop_simulation()` takes a body out of its solver (in the editor, back
   to its starting shape). `simulate_bodies(bodies, count)` joins them all first, then steps each
   solver once; it and `simulate_steps` work in the editor, where `_physics_process` still does
   nothing, so bodies run only when the plugin steps them. A drape on the GPU swaps
   `material_override` for its GPU version, so the node puts the user's back around an editor
   save (`NOTIFICATION_EDITOR_PRE_SAVE` / `POST_SAVE`). `NedoCloth3D` now follows edits of its
   mesh resource (`changed`: a PlaneMesh's subdivisions), rebuilding at the next step and showing
   again in the editor. The addon has a plugin (`addons/nedogodot/plugin.cfg`, enabled in the
   project): `editor/draper.gd` (`NedoDraper`: real-time stepping capped at 10 steps per frame,
   ends on sleep or `max_time`, default 30 s; keep through an `EditorUndoRedoManager` or directly;
   revert) and `editor/plugin.gd` (the toolbar while a deformable is selected: Drape, Stop, Keep,
   Revert, Clear, a time limit and a status; it drapes every simulating body of the edited scene,
   and reverts on a scene change). Tests: `test_initial_positions.gd` and `test_draper.gd` with
   their GPU twins (the start through the node's transform, the rest shape kept, reset and stop,
   a mismatch, save and load, a soft body, simulate_bodies against simulate_steps, a drape over a
   box resting and kept, revert, the time limit and stop). Rig `rigs/editor/drape_table.tscn` (a
   tablecloth of 1,131 vertices and a napkin over a table; not in the launcher: an editor scene).
2. Seams: border stretches and pairing (`NedoSeams`), seams in metadata generating `stitches`; the
   seam tool (pick, flip, delete, gizmo). Rig `rigs/editor/sew_skirt`.
   *Done:* `editor/seams.gd` (`NedoSeams`): the mesh's vertices welded by position (as the cloth
   welds them), border edges (one triangle) chained into loops in their triangles' order; a side
   is the border stretch between the vertices nearest its two points, the shorter way round;
   `pair` stitches each vertex of side A onto side B at the same fraction of its length, then each
   inner vertex of B onto A unless it lands within 1% of an edge's end (a vertex of A, stitched
   already), and drops pairs of one point (a corner both sides share). Seams live in the cloth's
   metadata (`nedo_seams`: each side's start and end) and the plugin sets `stitches` from them in
   the same undoable action. The plugin's seam tool: Sew (four clicks on border vertices, picked
   within 12 pixels; a side's end must be on its start's border), selecting a seam by its lines,
   Flip (swaps side B's ends), Delete, Esc; `editor/seam_gizmo.gd` draws the border while sewing,
   the seams (stitch lines and both sides; the selected one yellow), the picks and the vertex under
   the mouse, in mesh space. Drapes settle sooner: a swaying skirt took 50 s to rest (2 cm/s for
   half a second), the tablecloth and napkin 32 s, so `NedoDraper` damps the bodies while draping
   (`damping`, default 1 per second, through a new `set_extra_damping`: a method, not a property,
   so a save during a drape cannot store it; the larger of it and `damping` applies): 6 s and
   6.5 s, at rest in much the same shape (the skirt's hem 4 mm apart at damping 1 and 3, no
   self-intersections). Rig
   `rigs/editor/sew_skirt.tscn`, written by `rigs/editor/make_sew_skirt.gd` (the panels of
   `skirt_panels.json` without stitches round the dress form). Tests: `test_seams.gd` (loops,
   welding across a UV seam, the shorter way, equal and unequal sides, a flip, a shared corner,
   the skirt's four seams giving exactly `make_garments.py`'s 84 stitches), `test_draper.gd`
   (the extra damping on while draping and off after), `tests/gpu/test_sew_skirt_gpu.gd` (the
   scene's panels sewn by four seams, draped to rest, every stitch placed, widest gap under 3 mm,
   no self-intersection or crossing of the form, the hem above 0.3 m; kept, then a second of
   running from the drape moves it under 1 cm).
3. VAT baking: `NedoVatBaker` (record, pack, crossfade, write the mesh, textures and material), the
   playback shader and the sync script; Bake in the plugin.
   *Done:* `addons/nedogodot/vat/`: `vat_baker.gd` (`NedoVatBaker`: start from the bodies'
   starting shapes, a frame per `step()` (`simulate_bodies` with 1 / fps of steps), each frame's
   rendered positions and normals node-local; the topology, UVs and colours from the body's drawn
   mesh, the user's materials (`get_source_material` since chunk 4); `looped()` blends the
   `crossfade` frames recorded past the end into the first ones, weights (i + 1) / (crossfade + 1);
   `bake()` packs positions as RGBA half floats and normals as RGBA8 rounded to the nearest step
   (8-bit channels truncate), vertices wrapped over `ceil(n / 4096)` rows of equal width, frames
   stacked; the mesh at the first frame with a custom AABB round every frame and one material per
   surface carrying the source BaseMaterial3D's colour, texture, UV transform, roughness and
   metallic; `save()` writes the two textures and the mesh as `.res` (not imported, so no
   compression touches the data) and a `.tscn` with a `NedoVatPlayer`), `vat_bake.gd`
   (`NedoVatBake`), `nedo_vat.gdshader` (`texelFetch` by `VERTEX_ID` plus the surface's offset,
   frames interpolated, looping or clamped, two-sided; the time is the `vat_time` instance
   parameter, so instances share one material) and `vat_player.gd` (`NedoVatPlayer`, a
   `MeshInstance3D` setting `vat_time` from its own clock, wrapping at the bake's length, or from an
   `AnimationPlayer`'s position). The plugin's Bake... (a dialog: seconds, frames per second, loop
   crossfade, folder and name, by default `<scene folder>/<node>_vat/`) bakes a frame per editor
   frame with the scene's other bodies simulated alongside, Stop cancels, and the folder is
   rescanned after. The tablecloth (1,131 vertices, 60 frames) bakes in 1.6 s on the GPU into
   1131 x 60 texels (543 KB of positions, 271 KB of normals) and plays in Forward+ and in the
   Compatibility renderer (`rigs/editor/vat_preview.tscn`). Tests: `test_vat.gd` and
   `tests/gpu/test_vat_gpu.gd` (layout; a pinned sheet's 12 frames decoded within 1 mm and normals
   within 0.01; the mesh, bounds and material; the crossfade's weights; save and load; the
   player's clock and an AnimationPlayer; errors; on the GPU, the baked mesh drawn at frame 7 and
   at 7.5 covers the same pixels as the recorded vertices drawn plainly, 0.1% and 0.0% differing,
   while frames 0 and 19 differ by 17.5%).
4. Character bake and exit: one dance loop baked, `rigs/vat_playback.tscn`, measurements, the exit.
   *Done:* the character's dress is baked from a script, not the plugin: its attachment to the
   body (`attach_to` from `_ready`) and the dance are set up by script, and the plugin's Bake runs
   the edited scene as it is. `NedoVatBaker` gains `tick` (a callable advancing the scene by one
   tick, `tick_rate / fps` times a frame, instead of simulating the bodies itself; the frame rate
   must divide the tick rate) and `warm_up` (frames run, not recorded). A new
   `NedoDeformable3D.get_source_material(surface)` gives the material the user set (override,
   surface, body), never the copy the GPU backend draws with: a running dress's drawn mesh already
   carries that copy, and the bake came out white. `rigs/common/character_bake.gd`
   (`NedoCharacterBake`) drives a `NedoCharacter` in manual mode (the dress alone) through the
   T-pose, the blend, `warm_up_loops` loops and one recorded loop plus 6 frames of crossfade, at
   30 fps over 60 ticks a second; the dance (1 s, keyed at 30 fps) starts on a chosen tick and the
   warm-up ends where the next frame lands on the dance's start, so recorded frame f is the dance
   at f / 30 s exactly (`warm_up_frames`). Rig `rigs/vat_playback.tscn` (in the launcher): bakes on
   its first run (8.7 s, 140 frames on the GPU) into `rigs/character_vat/` (ignored by git), then
   the simulated character on the left and, on the right, the mannequin dancing in the baked dress
   (a `NedoVatPlayer` following its `AnimationPlayer`), put in step with the simulated one once its
   dance moves (its player holds the first tick after `play()` at 0); K bakes again, M measures,
   V and S hide either dress. In the Compatibility renderer only the baked side runs. Measured
   (RTX 5070 Ti, Forward+; the reshaped figure below): the baked dress draws in 0.0022 ms of GPU
   each (100 more copies add 0.22 ms to a 0.119 ms frame; one alone is below the timer's
   resolution; 0.0022 ms in Compatibility) and 0.5 us of CPU per player, against 22 ms of GPU per
   tick and 2.2 ms of CPU to simulate it. Textures: 4,344 vertices on 2 rows of 2,172 over 30
   frames, 2172 x 60 texels, 0.99 MB of positions and 0.50 MB of normals; the mesh 187 KB; the
   bake about 9 s. The dress does not settle into a repeating swing: one loop differs from the next by up to
   13-20 cm at the hem whatever the warm-up (1, 2 or 3 loops; on the original figure), so the crossfade carries the loop's seam (5-6 cm after blending,
   under the 12-15 cm a frame moves the hem); one warm-up loop is enough. Tests:
   `test_vat.gd` (a tick driving the frames after a warm-up, the frame rate dividing the tick rate,
   the user's material while the GPU draws its copy) and `test_character_bake.gd` with its GPU twin
   (the warm-up's timing; on the GPU a whole bake: frame f at f / 30 s within 1e-4 s, no crossing
   of the body in any recorded frame, 2 rows a frame, the dress's colour, the loop's seam within
   a frame's motion).
   The character now has a feminine figure (asked for during the chunk's manual tests):
   `tools/examples/shape_character.py` warps the mannequin's bind pose into
   `rigs/assets/character/mannequin_f.glb` (a bust, a narrower upper chest, ribcage and waist,
   hips widened gently from the waist and a fuller seat, weighted by the torso's, collarbones' and
   thighs' share of each vertex's skin; slimmer shoulders, upper arms and forearms, each arm
   vertex drawn towards its bone's line by its weight on that bone, so joint rings and joins stay
   whole; hands, head and lower legs as they were; bones, weights and animations unchanged;
   normals through the warp's inverse transpose), which `NedoCharacter` loads, and
   `make_character_garments.py` fits the garments to it (the dress 4,344 vertices, the vest
   1,124). Much of the chest's front is skinned to the collarbone bones, so a bust shaped from the
   spine bones alone barely showed. Every part of the warp on its own
   (bust, waist or hips) made the dance's swinging upper arm catch the dress's free top band
   behind it, once a loop (3-21 crossings at the back of the side just below the armpit; the
   original body cleared it only just), and a narrower ribcage moved the spot inward without
   clearing it; the band is now free 70 degrees either side of the arms (was 50), which clears
   it, as would a top at 1.27 m (a top at 1.33 m to cover more of the bust did not). With the
   narrower upper chest the arm swinging back caught the vest's back panel at its armhole edge
   (up to 67 crossings); the armholes now reach 135 degrees from the front (were 125). The Phase 5
   tests pass on it unchanged.
   *Known issue (not from the reshaping; the original figure does the same):* dragging the dress
   with the mouse while the character dances can blow the shared solver up: the grab holds a patch
   still while the body moves into the cloth around it, and within a few ticks the dress is
   pulled off its band, the vest torn into strands, speeds jump to 20-40 m/s and ticks take
   0.2-1.7 s. A grab held without dragging, or a drag on the character standing still, stays
   stable; a softer (100), wider (8 cm) or force-capped grab still blew up. Pulling the dress
   away from the dancing figure and letting go does the same (the manual tests). Not fixed in
   this phase: left for a solver task of its own (a grab against a moving body). Closed in
   Phase 7 (a 1 cm `grab_reach` on the garments).
   *Exit:* met. The skirt's four panels sewn with the seam tool alone, draped onto the dress form
   and kept (chunk 2: every stitch placed, the widest gap under 3 mm, no self-intersection or
   crossing of the form; a second of running from the drape moves it under 1 cm). The character's
   dress baked over one loop of the dance and played back on the dancing mannequin in step with
   it (frame f at f / 30 s within 1e-4 s), drawn in 0.0022 ms of GPU and 0.5 us of CPU against the
   target of well under 1 ms (22 ms of GPU a tick to simulate it), its textures 2172 x 60 texels
   (0.99 MB of positions, 0.50 MB of normals). One deviation from the deliverables: the
   character's bake runs from a script (`NedoCharacterBake`, run by `rigs/vat_playback.tscn`),
   not the plugin's Bake, since its attachment and dance are set up by script.

**Status**: complete. Manual checklist signed off 2026-12-20 (`docs/manual-tests/phase6.md`). Exit
criterion met: the skirt sewn, draped and kept in the editor runs from its drape with its seams
closed and no intersections, and the character's baked dress plays in step with the dance at
0.0022 ms of GPU per dress (textures 2172 x 60 texels, 1.5 MB). The character's bake runs from a
script rather than the plugin, and dragging the dress while the character dances can blow the
solver up (chunk 4's known issue, left for later).

## Phase 7: Grab stability

Dragging a garment with the mouse can blow the solver up (Phase 6 chunk 4's known issue): the
cloth tears off its band, crosses the body and never recovers. Make the grab safe to use on any
body, with the character's dress as the hard case.

**Diagnosis** (a script probe on the dancing character in the dress and vest, the dress grabbed at
the front of the hips, 0.8 m up, then dragged and released; RTX 5070 Ti):
- *The grab's pull has no limit.* Each grab spring is linear (`grab_stiffness` 400 per kilogram,
  shared by the grabbed vertices), so the farther the drag target leads the cloth, the harder it
  pulls. Pulled 1.5 m sideways at 2 m/s, the dress stretches from 0.3 m round the body to 1.3 m and
  the solver gives way while still held; a 1 m pull in 3 frames (33 cm a frame) does it within 3
  ticks. Let go after a 60 cm sideways or upward pull and the stretched cloth snaps back hard enough
  to do the same 2 ticks after the release. A 50 cm pull straight out, a drag back through the body
  and a grab held still for 3 s of dance all stay stable.
- *How it fails:* the learned optimizer's updates outgrow DAT's motion budget on nearly every
  vertex at once (truncated on every iteration, the step's largest speed pinned at the budget's
  40.8 m/s, 16 contact refreshes a step), the guarantee against crossings no longer holds, and
  once the garments cross the body or each other (818-1,137 body crossings) the contact energy
  keeps pushing them the wrong way: the solver never settles again.
- *What fixes it in the probe:* a cap on each grab spring's stretch. Attachment springs already
  have one (`Attachments::reach`: linear up to it, a constant pull of k * reach beyond; the band
  attachments use it), but the grab passes none. With a 5 cm reach (a pull of at most
  400 x 0.05 = 20 N per kilogram, about twice the body's weight) every case above stays stable
  without any other change: the 1.5 m pull, the 1 m pull in 3 frames and the 60 cm pull with its
  release settle with no crossings and at most 11 m/s. The dress then follows the mouse only as
  far as the capped pull can stretch it. Limiting the drag target's speed to 2 m/s and easing the
  stiffness off over half a second before a release also fixed the fast pull and the release
  snap, but not the slow 1.5 m pull: the cap is the fix, the others are not needed.
  (Phase 6's attempt at a capped grab, 3-10 cm, was judged on a different probe that has since
  been lost; this one is kept as a test.) Chunk 1 found the 5 cm result was luck: see there.

**Deliverables**
- A `grab_reach` property on deformables (metres; the grab springs' largest stretch, beyond which
  they pull with a constant force), on the CPU and GPU backends, set so that the character's
  garments stay stable under any drag while the rigs' free bodies (the curtain of
  `interactive_pull`, the soft bodies) are still lifted and carried with the mouse. 0 keeps
  today's unlimited pull. (Chunk 1: no one value does both; 1 cm on the character's garments.
  Chunk 3: 5 cm by default, as an unlimited grab tears a shaken curtain.)
- The Phase 6 known issue closed in the plan and the user notes; the grab documented as a bounded
  pull (how far a grabbed garment can be stretched, how fast a free body follows).

**Automated tests**: the capped grab spring's gradient on the CPU against the GPU kernel (already
covered for attachments; extended to grabs); a grabbed sheet dragged far and fast stays finite,
its grabbed patch's pull within the cap, and follows a slow drag as before; on the GPU the
character's drag cases from the probe (1.5 m sideways at 2 m/s, 1 m in 3 frames, 60 cm with a
release, through the body, held during the dance): afterwards no body or garment crossings, the
garments on their bands, speeds back under a few m/s.

**Manual tests / rigs**: dragging and releasing the dress and vest on **Character Dress** every way
(test 35's case); the curtain in **Interactive Pull** and the soft bodies still grabbed, lifted and
carried as before.

**Exit**: on the dancing character, any drag of either garment with the mouse, released or held,
leaves the garments on their bands with no crossings, and the solver back to its usual speeds and
tick times; left alone, the garments stay calm through minutes of dance (chunk 2); free bodies are
still picked up and carried by the grab.

**Chunks** (one checklist section each in `docs/manual-tests/phase7.md`)
1. Bounded grab: `grab_reach` (property, CPU and GPU, its default chosen against the character's
   drag cases and the free bodies' feel), the tests above, the character's drag cases as a GPU
   test, the user notes.
   *Done:* `grab_reach` on `NedoDeformable3D` (0 by default: unlimited), passed to the grab's
   attachment springs as their reach, so both backends cap them as they already did the bands.
   Choosing it took a repeatable probe: the first one dragged with the mouse per rendered frame,
   so the ticks between drag steps varied and the same drag passed or failed from run to run (a
   5 cm reach passed 5 cases, then failed 4 of 10 at a second grab time). Driven tick by tick (as
   the tests are), four drags (1.5 m sideways at 2 m/s, 1 m up and out in 3 ticks, 60 cm up in 20
   ticks, 50 cm back through the body in 40, each held half a second and let go) at four grab
   times, a drag failing on body or garment crossings, 8 m/s at the end, or a tick over 0.4 s:
   unlimited 7 of 16 failed, 5 cm 5, 2 cm 2, 1 cm none (none of 16 more at four later times), 1.5
   cm 1; an 8 cm grab radius (82 vertices held, not 10) barely helped (5 cm 3, 2 cm 2). The total
   pull decides it: above about 0.4 times the dress's weight it stretches the dress against its
   band and the dancing body until the solver gives way. Free bodies need the opposite: lifting
   takes more than their weight (a 1 cm reach pulls with 0.4 of it), and with a 5 cm
   reach a sheet carried 1 m sways 13-80 cm round the target after 2 s where unlimited settles to
   2-4 cm; on a pinned sheet dragged 1.5 m the cap stops it stretching to three times its size and
   whipping at 13-18 m/s. So 0 stays the default and `NedoCharacter` sets its garments to 1 cm
   (`GRAB_REACH`): a drag tugs at the dress (at most 0.4 g) rather than carrying it. Also tried and
   dropped: a reach that holds each step's target within the reach of the vertex's start-of-step
   position, keeping the spring stiff (it lets the cloth be yanked a reach per substep, about
   15 m/s, and failed the dress's upward pull), a 2 m/s limit on the drag target and an eased
   release (neither stops a slow pull stretching the dress). A free weightless sheet held by 4 of
   its 121 vertices and dragged 1 m runs off at DAT's motion budget whatever the reach (the
   optimizer gains energy while those 4 are yanked; unlimited, it swings about the target at the
   same speed): grabs work with gravity, as all the rigs have. Tests: `test_grab.gd` and its GPU
   twin (the far drag on a pinned sheet: unlimited by default, stretched over 0.3 m; with 5 cm,
   under 3 cm and 3 m/s), `test_character.gd`'s GPU twin (the four drags at tick 100: no
   crossings, the dress's top on its band, the vest's collar up, under 8 m/s at the end; with the
   reach at 0 it fails with 1,264 and 685 body crossings).
2. The character's cloth blowing up by itself (found in chunk 1's manual test: with no grab, the
   dress and vest flew apart after 17 s of dance). A repeatable measure first, then the fix.
   *Done:* `measure/character_stability.gd`: the character stepped tick by tick with no grab,
   four runs of 60 s (the T-pose held 0.5-0.8 s, so the cloth meets the dance in different
   states), counting blow-ups (the fastest vertex over 8 m/s; the dance itself stays under about
   5), crossings each second, and runs given up as diverged. Before: every run failed, 20 blow-ups
   in 240 s, the first after 8-16 s, each starting at the same point of the 1 s dance loop. The
   chain, traced with temporary readouts on the GPU: in one tick the largest cloth gradient jumps
   from about 0.01 to 3,200 (the RMS from 0.0005 to 43), at the vest's front hem by the right
   wrist; the learned optimizer's global step size (one scale for every vertex, carried from step
   to step as upstream does) goes from about 0.15 mm to 23 mm within that tick's 40 iterations,
   stays near its cap (DAT's budget, 8.5 mm) for several ticks, and every vertex of both garments
   moves at up to 40 m/s; some blow-ups recover, some leave the cloth through the body for good.
   The cause: `NedoCharacter` left the hands out of the collider (as upstream), which leaves the
   arms' surface open at the wrists (22 open edges); cloth passing a hand reaches the forearm's
   inside, where the body contact planes it is up to a forearm's thickness behind push it with
   the cubic penalty's k p^2 / r (signed gap: unbounded). With the hands in (nothing excluded:
   13,744 triangles, the surface closed) all four runs pass with no blow-up and no crossing
   (worst 4.6-5.3 m/s). Tried first, each on the measure or a 25-40 s run, none a fix: more
   substeps (only by slowing the dance against the cloth: `substeps` keeps the step size, so the
   cloth ran 1.2-2x the body's time), a smaller true step (1/360 and 1/420 s diverge), 16
   iterations and damping (worse), a lower cap on the step size (2 below it clean over 25 s, 1
   below spikes, 3 below diverges), restarting the step size (with or without the oversized step)
   when it reaches the cap, and a bound on the body contact force (penetration at most 2r: half the
   blow-ups, two runs still through the body). Costs: the hands are 71% of the mesh's triangles;
   the dance at 8 iterations takes 39.5 ms of GPU per tick (max 61.5), 23.9 fps, where Phase 5
   measured 30.8 ms and 29.8 fps (`measure/character.gd`); a closed low-poly hand proxy would win
   most of that back (later, if wanted). Excluding only the fingers keeps 4,236 triangles but opens
   the palms (32 open edges): not tried. Uncapped grabs still fail on the new collider (4 of the
   first 8 drags), so chunk 1's 1 cm cap stays; with it, none of the 16 drags fails. Also found:
   a long stretch of ticks driven inside one `_process` call (as the probes and GPU tests do) never
   advances `Engine.get_frames_drawn`, so GPU buffers retired when the contact capacity grows are
   not released until frames are drawn: 2.4 GB held after 60 ticks of the character, and one
   process building 16 characters reached 6 GB and 8-10 s ticks; with real frames the character
   holds 310 MB and returns to 36 MB when freed. Tests: `test_character.gd` checks the collider
   excludes nothing and has no open edge (welded by position); `NedoSkinnedCollider3D`'s notes
   and the user notes warn that `excluded_bones` opens the surface.
3. A shaken curtain tearing (found in chunk 1's manual test 4: dragging Interactive Pull's curtain
   back and forth makes it "diverge"; from Phase 4, its grab being unlimited).
   *Done:* a probe (`interactive_pull`'s curtain, 55 x 55, grabbed in the middle and dragged
   along a sine on the GPU, the longest edge against its rest length): nothing flies off (no
   vertex beyond 1.3 m of the pins), but the grabbed patch tears out, edges stretched 4-13 times
   (0.3-1 m at 1-4 Hz; 1.2-1.9 for slow drags, 1.08 hanging). Unlimited, the few grabbed vertices
   race ahead of the rest faster than 6 iterations pass the tension on through the sheet. A reach
   bounds it: 1 cm 1.3, 2 cm 1.6, 3 cm 1.8, 5 cm 2.4-2.6, 10 cm 3.7-4.2 (0.3-0.5 m at 1-3 Hz).
   Lifting `interactive_pull`'s gel ball 0.5 m takes its lowest point to 0.55 m above the floor
   after 2 s unlimited or with 5 cm, 0.30 m with 3 cm. So `grab_reach` is 5 cm by default (a pull
   of at most 2 g); `NedoCharacter` keeps 1 cm. The cost: a free 40 cm sheet carried 1 m swings
   further round the mouse (0.1-0.7 m off over 4 s, where unlimited swings 0.07-0.3; neither
   settles quickly), and a fast drag leads the curtain a little more. Tests: `test_grab.gd` and
   its GPU twin shake a 60 cm curtain 40 cm side to side at 2 Hz: unlimited, edges over 2.5 times
   (3.6 measured); with the default, under 2 (1.4); the far-drag test checks the default.
4. Exit: every rig's grab checked by hand, measurements (the worst speed and tick time over the
   drag cases), the known issue closed. If chunk 1's tests show that a release still snaps or a
   fast drag still strains the solver, an eased release or a speed limit on the drag target here.
   *Done:* chunk 1-3's manual tests passed (no release snap or strained solver left, so no eased
   release or speed limit). `measure/grab.gd`, with real frames on the GPU (RTX 5070 Ti): the
   dancing character, the dress grabbed at the hips and the vest at the back, each dragged the
   four ways of chunk 1, held half a second, let go and left 1.5 s. Every case: worst 4.2-4.8 m/s
   from the grab to the end (the dance left alone: 4.7), 3.5-4.8 m/s over the last half second,
   37.6-38.8 ms of GPU a tick (max 50.0-53.6; left alone 38.1 / 51.2), no body or garment
   crossing. Interactive Pull's curtain shaken 50 cm at 3 Hz for 4 s with the default 5 cm reach:
   worst 9.4 m/s, 15.9 ms of GPU a tick (max 27.5), edges up to 2.35 times their length; its gel
   ball lifted 0.5 m: lowest point 0.40 m above the floor after 2 s, no inverted tet. The Phase 6
   known issue is closed in the plan and the user notes.

**Exit**: met. Any drag of either garment on the dancing character, held or released, leaves the
garments on their bands with no crossings, at the dance's speeds (under 5 m/s) and tick times
(about 38 ms of GPU, as with no grab); left alone, the garments stay calm through minutes of dance
(chunk 2: no blow-up in 4 x 60 s); free bodies are still lifted and carried (the gel ball 0.4 m off
the floor 2 s into a 0.5 m lift), and a shaken curtain stays whole (chunk 3).

**Status**: complete. Manual checklist signed off 2026-12-22 (`docs/manual-tests/phase7.md`). The
grab's pull is capped (`grab_reach`: 5 cm by default, 1 cm on the character's garments), and the
character's collider keeps the hands, which costs about 9 ms of GPU a tick (39.5 ms, 24 fps, from
30.8 ms and 30 fps): a closed low-poly hand proxy would win most of it back, later if wanted.

## Phase 8: Characters, finished

Phase 5 met its exit for the character's dance only, and Phase 7 added a cost to keep it stable.
This phase closes what is left: the character's other animations, the dance at speed, the frame
time target, and the hands' cost, so that a character can wear its garments through ordinary game
motion.

**Where things stand** (from Phase 5's findings and Phase 7; RTX 5070 Ti):
- *The hands cost about 9 ms a tick.* Phase 7 chunk 2 had to put them back in the collider
  (leaving them out opens the arms at the wrists, and cloth that reaches a limb's inside blows the
  solver up). They are 71% of the mesh's 13,744 triangles: the dance now takes 39.5 ms of GPU a
  tick (24 fps) where it took 30.8 (30 fps). `NedoSkinnedCollider3D` already takes a proxy mesh
  skinned to the same skeleton; a proxy must be closed wherever cloth can reach it (a proxy of
  the segments alone, without the joint rings, let cloth fall into the gaps in Phase 5).
- *The frame time target is not met:* 30 fps with about 8K cloth vertices; Phase 5 reached 5.6K
  at 30 fps (about 8K would take about 40 ms). The contacts dominate (100-150K vertex-triangle
  and 250-390K edge pairs between two layers 2 cm apart and the body); iterations cost little.
- *The idle, walk and jog failed in Phase 5:* the forearms hang beside the hips and pinch the
  flared skirt against the thighs; DAT held up to 4 copies of the body parts back, hundreds of
  crossings followed, and held copies rebuild the contact planes every iteration (260-600 ms a
  tick). On today's figure (Phase 6's slimmer arms, eased hips; the hands colliding),
  `measure/character.gd` over 5 s: the walk passes (no crossing, no copy held; 41.5 ms of GPU a
  tick, max 58.4, 22.7 fps), the idle does not (9 body crossings, 1 copy held; 30.5 / 57.0 ms),
  and the jog collapses (6,581 body crossings, 54 within the garments, 61 copies held; 2.6 s of
  GPU a tick, max 5.1 s, 1.6 fps). Five seconds is short: chunk 2 measures minutes. The
  dance at double speed fails the same way on a smaller scale (a worst of 14 crossings over 6 s,
  under the arms). Phase 7 chunk 2's lesson applies to any fix: cloth must never be left inside
  an open or ignored part of the body with contact planes pushing on it.
- *Characters that move through the world* (a walk or run with root motion, a vehicle) drag their
  garments at full speed; untried (Phase 5's open question on fast-moving characters).
- Stale: `NedoSkinnedCollider3D`'s notes still say a fast limb can pass through cloth "not in DAT
  yet"; Phase 5 chunk 3 put deforming colliders in DAT.

**Deliverables**
- A closed low-poly proxy for the character's hands (or the whole body), made by a tool script
  from the mesh and skinned to its skeleton, used by `NedoCharacter`; the user notes on authoring
  proxies (closed where cloth reaches, how coarse is safe).
- The character's idle, walk and jog in the dress and vest with no garment crossing the body or
  each other and the garments staying on, at frame times close to the dance's; the dance likewise
  at double speed. The means is chosen in chunk 2 from a diagnosis; the candidates: garments cut
  for the motion (a narrower or split skirt, room between the arms and the body), contact
  exclusion per pair (a garment region ignoring a bone, without leaving cloth inside a surface
  that still pushes), and a bound on how long DAT may hold a copy back before the stuck cloth is
  let go.
- The frame time measured against the 30 fps target with about 8K cloth vertices (the dress and
  vest refined, or a third garment), and whatever is needed to meet it from a per-kernel profile
  (`NedoGpuDiagnostics`), or the gap recorded with its causes.
- Optional (chunk 4): an inertia scale for characters that move through the world (the solver
  sees only part of the root's acceleration, as other engines do), with a walking rig.

**Automated tests**: the proxy is closed (no open edge, welded by position) and its parts cover the
mesh's hands (every hand vertex within a tolerance of the proxy); on the GPU, each animation
stepped tick by tick for several loops with no body or garment crossing, the garments on their
bands, and no blow-up (`measure/character_stability.gd`'s criteria); the dance at double speed the
same; `NedoSkinnedCollider3D` with a proxy against the full mesh (the same cloth stays out of
both); inertia scale (if built): a garment on a character translated at constant velocity behaves
as on a still one, and an accelerated one swings by the scaled amount.

**Manual tests / rigs**: **Character Dress** gains an animation switch (Dance, Idle, Walk, Jog) and
keeps its speed switch; its status line shows the GPU ms and the held copies. A walking rig if
chunk 4 is done.

**Exit**: the character runs each of its animations (dance at 1x and 2x, idle, walk, jog) in the
dress and vest for minutes with no cloth crossing the body, between or within the garments, and the
garments staying on; at 30 fps or better on the dev GPU with the hands' cost won back; the frame
time with about 8K cloth vertices measured and either at 30 fps or its gap explained.

**Chunks** (one checklist section each in `docs/manual-tests/phase8.md`)
1. Hand proxy: a tool (in `tools/examples/`, next to `trim_character.py`) that replaces the hands
   with closed low-poly mittens skinned to the hand bones (the fingers' poses in the five
   animations bound how coarse they may be) and closes the wrists; `NedoCharacter` collides with
   the proxy; the closed-collider test on it; `measure/character_stability.gd` and the grab
   measure rerun (the 1 cm grab cap may loosen); the frame time against Phase 7's 39.5 ms. Fix
   the stale note.
   *Done:* the fingers hold one curled pose in all four animations (they move under 2 mm in the
   hand's frame; 16 cm from the T-pose's open hand), so one rigid mitten would not fit both; the
   proxy has a convex hull per hand bone instead. `tools/examples/make_character_proxy.py` writes
   `mannequin_f_collider.glb` (the source's nodes and skin, the proxy as its only mesh): every
   triangle but the hands' (those whose corners all carry half their weight on a hand bone or its
   children: 9,782 of 13,744), each wrist capped by a fan skinned as its rim on average, and a
   convex hull per hand bone (16 a hand) of the vertices carrying 0.3 of their weight on it, at
   most 24 points (48 for the palm), pushed out 1 mm. Without the push the hulls shared the mesh's
   vertices and the collider welded 32 hulls and the body into 27 non-manifold parts; with it,
   37 closed parts (5 of body, 32 hulls). 5,240 triangles (1,256 in the hulls); the hand sticks
   out of the hulls by 4.3 mm at worst (7.5 with 16 points, 2.8 with 48 for 1.7 times the
   triangles). `NedoCharacter` puts the proxy's mesh and skin in a hidden `MeshInstance3D` under
   its skeleton and collides with it (`use_full_mesh()` for comparisons; `mesh_crossings()`
   counts the cloth's crossings with the drawn mesh). Results (RTX 5070 Ti): the dance at 8
   iterations 32.5 ms of GPU a tick (max 44.9), 28.5 fps, where the full mesh took 39.5 ms and
   24 fps (Phase 5's hands-out collider 30.8 and 30); `measure/character_stability.gd` 4 x 60 s,
   no blow-up, no failed run (worst 4.7-5.3 m/s); 10 s of dance without a crossing of the proxy
   or the drawn mesh. Grabs: stepped tick by tick, none of 16 drags failed unlimited or at 2 cm,
   none of 32 at 5 cm (the full mesh: 4 of the first 8 unlimited); but `measure/grab.gd` with
   real frames had the dress dragged back through the body cross it at 5 cm (27 crossings) and
   2 cm (20), not at 1 cm, so the garments keep 1 cm (with it every drag stays at the dance's
   4.1-4.8 m/s and 31-34 ms). Found on the way: the GPU character tests took 828 s (the whole GPU
   suite 165 s before), then ran out the clock. Ticks stepped without drawn frames never released
   retired GPU buffers (Phase 7's harness artifact), and each change of the colliders in DAT (19
   in a character's first second, as the arms come down) retires the 133 MB contact buffers: 3.3
   GB a character, until the 16 GB card paged (8 s ticks by the fourth). `Device::stalled()` now
   frees them after any synchronous read (RenderingDevice stalls until all work has run): 403 MB
   after the same run, the character tests 50 s. The step stats gain `dat_set_changes`. The
   stale note in `NedoSkinnedCollider3D` is fixed. Tests: `test_character.gd` (the collider
   follows the proxy, 37 parts, under 6,000 triangles, closed; the dance with no crossing of the
   drawn mesh at the end); the tool asserts no open edge and at most 5 mm of hand outside the
   hulls.
2. The other animations: a diagnosis first (per animation, where and when copies are held, the
   gap between forearm and thigh against the cloth's contact radius), then the fix chosen from
   the candidates above; the rig's animation switch; the stability measure for every animation and
   the dance at 2x.
   *Done (the jog open):* the diagnosis (a probe splitting the crossings by the body region
   crossed, then by the crossed triangles' nearest other surface) found two causes, neither the
   forearm-thigh pinch Phase 5 suspected. (1) The dress's cut: fitted to the hips (0.90 m) with
   its hem above the knees (0.50 m), the jog's rising thigh (its knee to 0.83 m, 0.44 m forward,
   at up to 8 m/s) caught it in the hip crease and the heel kicking up caught the hem behind the
   knee; at a quarter speed it still crossed, so the shape, not the speed. Slits to 0.78 m, a hem
   of 0.50 m radius or a shorter fitted skirt did not help; flaring from the waist (1.06 m) did.
   With the user's choice, the dress now flares from the waist to a hem at mid-thigh (0.74 m,
   0.30 m radius; 2,761 vertices where it had 4,344), in `make_character_garments.py` (which also
   writes LF and pins its profile grid, so the vest is unchanged). (2) The idle swings the right
   hand into the right thigh twice a loop (its hull 1.5 mm in): the skirt between them must cross
   one; a 1 mm contact radius changed nothing. `NedoCharacter.ARM_SPREAD` turns the upper arms
   out 3 degrees in the idle only, after the animation each tick (the character now advances its
   AnimationPlayer itself in the physics process, in manual mode; a paused player is not
   advanced, and the spread is not stacked on a pose the animation did not rewrite), eased in over
   the blend. Not for the jog: there it made things worse. Results (RTX 5070 Ti, dress and vest,
   3,885 cloth vertices, 8 iterations), `measure/character.gd` over 5 s with real frames: the idle
   17.8 ms of GPU a tick (45 fps), the walk 25.4 (36), the dance 22.4 (39), all without a crossing
   or a held copy; `measure/character_stability.gd` (now taking an animation and a speed) 4 x
   60 s: the dance, idle and walk no failed run and no blow-up (worst 4.7, 0.7, 2.2 m/s); the
   dance at 2x one second with crossings in 240 (none at the end, no blow-up, worst 6.5 m/s).
   `measure/grab.gd`: every drag worst under 4 m/s, GPU 22-24 ms, no crossing except 4 body
   crossings in one sample of the dress dragged back through the body. *The jog is not met:* with
   real frames over 5 s it keeps 125 body crossings at worst and 3 held copies (42.8 ms, 23 fps),
   a few ticks each stride as the thighs rise into the skirt faster than the solver moves the cloth
   (the CPU backend the same, with the copies held); stepped for a minute it diverges in every run
   (7-36 s; 52 blow-ups). More substeps (10: 93 crossings at 61 ms), stiffer body contact, more
   iterations or a 1 cm margin on the legs (a `bone_margins` tried and removed) did no better,
   and the last three made it collapse. Found on the way: the skinned mannequin crosses itself
   (210 crossings in the T-pose: its torso, legs and arms are separate closed pieces overlapping at
   the joints); the GPU's `held_colliders` reads only the last substep, the CPU's showed a held
   copy where the GPU's showed none; probes that await a frame per tick() also let the garments
   step themselves meanwhile (the measures and tests do not). The rig gains an animation switch
   (A) and shows the GPU ms and held copies. Tests: the idle, the walk and the dance at 2x through
   two loops (GPU), the spread in the idle only, eased in; the bake test no longer assumes two
   texture rows.
3. Frame time: a per-kernel profile of the dance; the cheapest wins (contact pairs between the
   layers, plane rebuilds, the query radius, substeps against crossings); the 8K-vertex
   measurement and the target.
   *Measured (the target not met at 8K):* `NedoGpuDiagnostics.set_stage_profiling()` turns on
   `GpuClothSolver`'s stage timestamps in the game path: the first substep of each tick (about 40
   timestamps; Godot allows 256 a frame, and a whole tick takes about 190), averaged into
   `gpu_stages` in the step stats. The stages are finer than before: `bodies` (the copies' new
   poses and bounds), `project` and `redetect` per initial attempt, `planes`, `iteration_detect`,
   and the detection's own `detect_grid`, `detect_pairs` and `detect_incidence`
   (`Commands::stage`, so any code given the commands can mark its parts). `NedoCharacter` takes a
   garment directory, and `measure/character_profile.gd` profiles it with real frames (animation,
   iterations, query radius, garments, substeps). The dance (RTX 5070 Ti, 8 iterations, 5
   substeps, a substep's GPU ms): at 3,885 vertices 4.8 (22.4 ms a tick, 40 fps): the network
   1.39, finding the contact pairs 0.91, the contact gradient 0.70, the body's copies 0.82 (new
   pose 0.37, planes 0.27, refresh 0.18), DAT 0.46, detection's grid and incidence 0.48. All 8
   iterations run (the convergence gate never ends a step early in the dance), and the snapshot is
   rebuilt in most substeps (0.8 a tick read from the last substep). The same garments at an
   1.1 cm edge (`make_character_garments.py` with `EDGE` = 0.011: 5,860 + 2,279 = 8,139 vertices)
   take 9.4 ms a substep, 48.8 ms a tick (20.5 fps; the target 33.3): the network 2.68, the pairs
   2.48, the gradient 1.78 (270K vertex-triangle and 680K edge-edge pairs, four times as many),
   the copies 1.12. What did not help: the query radius (1.2-4 cm: 51.3, 49.8, 48.8 ms at 1.2, 1.5
   and 2 cm; at 3.9K 22.2-22.4 ms at 1.5-2 cm and 24.4 and 30.9 at 3 and 4 cm: smaller radii
   detect more often, larger find more pairs); 6 iterations (43.4 ms) and 4 or 3 substeps (43.0,
   36.5), which save less than their share as detection runs more often (and the jog needs more
   substeps, not fewer). The pair search's cells are sized by the largest primitive in the grid,
   and the proxy's triangles reach 15 cm (none counts as large: the limit is 4 x the cloth's
   largest face or 8 cm), which makes the edge grid's cells 17 cm; but testing up to 4,096
   collider primitives over 4 cm directly cut the pair search only from 2.39 to 1.83 ms a substep
   at 8K, and a proxy split to 4 cm edges (12,480 triangles) cost more in all (50.9 ms: its copies
   0.84 ms, more pairs). With the sort skipped, the count pass costs the same: the time is in
   testing the candidates. To reach 30 fps at 8K needs about a third off: a cheaper pair search
   (fewer candidates per row, or a broad phase that does not rescan the whole snapshot every
   substep), a cheaper network per iteration, or both. *The gap is recorded* (the user's choice):
   the shipped character (3,885 vertices) runs at 40 fps; 8K stays at 20 fps until a later phase
   takes up the pair search or the network.
4. (Optional) Characters moving through the world: an inertia scale on the predict step, a rig
   walking the character round a path (root motion), the test above.
   *Done:* `NedoDeformable3D.motion_frame` (a Node3D the body moves with) and `inertia_scale`
   (0-1, default 1). Each tick the body group estimates the lead's frame velocity V and
   acceleration A from its origin over the last three ticks (`seconds` = the tick's substeps x
   dt) and adds (1 - inertia_scale) A to the solver's external acceleration, plus (1 - d) V / dt
   (d the damping factor of a substep): the inertial target then moves by dt (d v + (1 - d) V), so
   damping acts relative to the frame. Not on the predict kernel: the energy's uniform
   acceleration term does it on both backends with no kernel change. Only the origin counts (the
   frame's turning is felt in full); `reset_motion_frame()` forgets the history after a teleport;
   bodies with different frames or scales do not share a solver. Tests (`test_cloth.gd`, so CPU
   and GPU): sheets hanging from frames 1 m apart over 5 s, compared by their mean depth (single
   vertices of two still sheets settling from flat differ by up to 4 mm): a frame at a steady 1
   m/s hangs as a still one (with damping 3: 0.1 mm off on the GPU, 2.6 on the CPU; without a
   frame it is dragged back 1.9 cm); a frame accelerating at 2 m/s² sways, averaged from 0.75 to
   1.5 s, at scale 0.5 as a still sheet under -1 m/s² (GPU 17.8 against 15.8 mm, CPU 14.6 against
   16.0) and at scale 0 hardly (1.1 and 0.2 mm). Found: past about 3 m/s the cloth lags and jitters
   whatever the scale (DAT's budget, 8.5 mm a substep: a sheet carried at scale 0 jumped by over
   a centimetre from 3.5 m/s, 2.5 cm behind at 10 m/s; single ticks jitter by millimetres below
   that, the GPU's more: hence the averages). A first version accelerating to 6 m/s passed on the
   CPU and failed on the GPU. The rig
   **Character Walk** walks the character round a 1.5 m circle at the walk's stride (1.06 m/s,
   from the planted foot sliding back in place: the animations have no root motion), up to speed
   over the blend, facing its way; I switches the scale (1, 0.5, 0), S the speed, P stops it (into
   the idle). Placed after it entered the tree, the character's garments were left in the T-pose
   spot (about 1,000 crossings, the solver stuck): the rig places it first. `NedoCharacter` gains
   `set_inertia_scale()` and `elapsed()`. `measure/character_walk.gd` (real frames, 20 s): at
   1.06 m/s, scales 1, 0.5 and 0: 26.8, 27.2, 26.8 ms of GPU a tick, no crossing, no held copy,
   fastest vertex 2.8-2.9 m/s; at 1.59 m/s (scales 1 and 0.5) 33 ms, no crossing, one held copy
   at most. Found on the way: chunk 3's stage profiling overflowed Godot's 256 timestamps a frame
   in the GPU suite (every group in the scene profiled, about 80 marks a substep with the
   detection's own), and its marks were not told apart by solver; now one substep a frame is
   profiled across all simulations, and each solver tags its marks ("nedo_stage:<tag>:...") and
   reads only its own. The tick timestamps behind `gpu_ms` overflowed too once the new tests
   stepped four GPU sheets 300 ticks without a frame (two a tick each: 1,656 errors, the GPU step
   failed with every test passed): the simulations now share a budget of 240 timestamps a frame,
   and ticks past it go untimed.
   *Then, at the user's request, the figure adjusted:* `shape_character.py` narrows the shoulders
   (each arm, its joints with it, 2 cm towards the middle; the torso's upper corners narrower,
   `CHEST_SCALE` 0.90 to 0.86, and the shoulder caps slimmer, 0.84 to 0.72 across their line),
   makes the feet 20% shorter and narrower about the ankle (the toe joint with them; the sole stays
   on the floor) and the head rounder (12% shorter, 7% wider, 4% shallower about its joint:
   0.25 x 0.19 m where it was 0.28 x 0.17). A moved joint gets its new bind position in the
   inverse binds, its node's rest translation and the animations' translation keys (the
   animations key every bone's translation at its rest; Godot drops keys equal to the rest, so
   they would have put the joint back). The garments (`ARM_X` 0.20 to 0.18, 8 mm outside the
   shoulder joint as before; dress 2,759 vertices, vest 1,111) and the proxy (still 5,240
   triangles, closed) are remade from it. Measured again (RTX 5070 Ti): `measure/character.gd`
   5 s, idle 17.8 ms, walk 24.1, dance 22.4, no crossing or held copy; the stability measure 4 x
   60 s, no failed run and no blow-up for the dance (worst 4.7 m/s), the dance at 2x (6.2: before,
   one failed run), the idle (0.8) and the walk (2.2); `measure/grab.gd` every drag clean (the
   dress dragged back through the body had 4 crossings before); `measure/character_walk.gd` clean
   at every scale.
   *And again:* the shoulder muscles less pronounced where they meet the arms (the top of the upper
   arm drawn to 0.64 of its width across the bone's line, easing to the arm's 0.76 over the first
   45% of it) and the chest more like breasts than pectorals. The mannequin's chest is a plate
   jutting forward to a ledge at its lower edge, with edges of about 3.8 cm (94 vertices on its
   front): too coarse to round, and the bust bumps on it read as pectorals. The chest's front is
   now subdivided first (edges over 2.5 cm split at their middles, conformingly across UV seams,
   the middles' weights merged; 514 vertices), the plate's projection beyond z = 0.07 flattened by
   0.7 between 1.29 and 1.45 m, and the bumps deeper (5.8 cm), more separate (x 7.8 cm) and round
   (4.2 cm both ways), without their downward shift. Normals stay the warp-turned interpolated
   ones: recomputed from the subdivided surface they show the coarse facets underneath. The proxy
   grows to 6,448 triangles (the test's cap 6,000 to 7,000) and costs about 2.5 ms a tick: the
   dance 25.0 ms (36 fps), idle 19.7, walk 27.8, no crossing or held copy; stability 4 x 60 s no
   failed run or blow-up for the dance (worst 4.0 m/s), the dance at 2x (6.3), idle (0.7) and walk
   (2.3); every grab clean (GPU 25-27 ms); the walking rig clean (29-36 ms).
5. Exit: the measurements (`measure/character.gd` per animation, the stability measure), the plan's
   Phase 5 gaps closed or restated, the user notes.
   *Done (the jog recorded as the limit, the user's choice):* after the figure's adjustments the
   jog was worse than in chunk 2, and a diagnosis (a per-tick probe of the fastest vertices, the
   held copies and the crossings; the dress alone; garment variants) found two causes. (1) The
   thigh against the hem, with the dress alone as well: each stride the thigh rises faster than the
   cloth can move, its DAT copy is held behind the hem while the drawn leg passes through (70-90
   crossings for 0.3 s in one failing run), and when the copy is let go it catches up at once and
   sweeps the hem at 25-40 m/s (the leg moves at 6-8 m/s; the hips at most 1.8 m/s, with no jump
   at the loop). Sometimes it settles, sometimes the dress blows off. (2) The open vest, hanging
   from its collar alone: the forearms and the stride's bounce fling its front panels over the
   shoulders. The stability measure, 2 x 60 s of jog: the shipped garments diverged at 5 s
   (stopped there); the dress alone at 29 and 3 s (19 blow-ups); the vest's hem tied to the body
   all round (67 attached vertices, a belted look) one run at 21 s, the other survived 17
   blow-ups; the front panels' hems alone worse; the jog at 0.6 times the speed one run at 47 s,
   the other survived. Tried and reverted: a 10 m/s cap on the stored velocity (no better), and a
   limit on how fast a held copy catches up (its target half a refresh radius behind the drawn
   surface each substep: blown off by 1.6 s, the dress's band attached to the drawn body squeezing
   cloth against the lagging copy). Making a held copy let go gently without fighting the
   attachments is left for a later phase. `Character Dress` labels the jog as beyond the solver's
   limit; the user notes gain the jog's diagnosis and a section on garments that blow up (expect
   it past about 3-5 m/s, with loose panels or pinches; nothing warns; what helps).
   Results (RTX 5070 Ti, the dress and vest, 3,857 cloth vertices), `measure/character.gd` over 5 s
   with real frames, GPU ms a tick (mean / max):

   | Run | GPU ms | fps | Body | Garments | Self | Held |
   |-----|-------:|----:|-----:|---------:|-----:|-----:|
   | dance, 8 iterations | 25.8 / 35.3 | 35.6 | 0 | 0 | 0 | 0 |
   | dance, 6 iterations | 21.6 / 28.3 | 40.6 | 0 | 0 | 0 | 0 |
   | dance, collider off | 14.8 / 19.5 | 49.6 | 0 | 0 | 0 | 0 |
   | idle | 19.5 / 22.3 | 42.6 | 0 | 0 | 0 | 0 |
   | walk | 26.7 / 38.5 | 34.0 | 0 | 0 | 0 | 0 |
   | jog | 347.2 / 761.8 | 10.3 | 3,503 | 0 | 18 | 37 |

   The stability measure, 4 x 60 s each (chunk 4's last run, on the same code): no failed run and
   no blow-up for the dance (worst 4.0 m/s), the dance at 2x (6.3), the idle (0.7) and the walk
   (2.3); the dance in the dress alone (2,759 vertices, a scratch probe on the same measure) no
   failed run and no blow-up either (worst 3.9 m/s, no second with a crossing, 18.5 ms a tick). Phase 5's gaps: the dance at double speed and the idle and walk are closed;
   the dress alone (a worst of 3 crossings then) as well; the 8K target is restated (chunk 3: 20 fps at 8,139 vertices, the
   pair search and the network); the skinned arm's elbow at 130 degrees stays open (linear blend
   skinning folds the crease; no character animation bends that far). Phase 5's open questions:
   fast-moving characters answered by chunk 4 (`inertia_scale`; past about 3 m/s the cloth lags
   whatever the scale), proxy or render mesh by chunk 1 (a closed proxy, the hands as hulls),
   penetrating poses by chunk 2 (cut the garments for the motion, keep limbs apart; per-bone
   exclusions not built).

**Exit**: met except for the jog, which is recorded as beyond the solver's limit (the user's
choice). The character dances (at 1x and 2x), idles and walks in the dress and vest for minutes
with no cloth crossing the body, between or within the garments, and the garments staying on (4 x
60 s each with no blow-up; 5 s with real frames with no crossing or held copy); the dance at 25.8
ms of GPU a tick (35.6 fps) with the hands colliding as hulls, where the full hands took 39.5 ms
(24 fps); the frame time with 8,139 cloth vertices measured at 48.8 ms (20.5 fps) and its gap
explained (chunk 3). The jog crosses the body each stride and blows the garments off within
seconds to a minute.

**Status**: complete. Manual checklist signed off 2026-12-24 (`docs/manual-tests/phase8.md`). Exit
met for the dance (1x and 2x), idle and walk; the jog is recorded as beyond the solver's limit (a
held DAT copy that lets go gently is left for a later phase); 8K cloth vertices run at 20 fps.

## Phase 9: Robust fast motion

Phase 8 left the jog beyond the solver's limit: a limb faster than the cloth can move (past about
3-5 m/s) has its DAT copy held behind the cloth while the drawn limb passes through, and when the
copy is let go it sweeps the cloth at 25-40 m/s; sometimes the garment settles, sometimes it is
thrown inside the body and stays there, jittering, after the motion has stopped. This phase makes
garments survive such motion: they recover by themselves when crossed (the user's choice: a switch,
on by default), and the held copy is let go without the sweep, so the jog can pass.

**Where things stand** (Phase 8 chunk 5; RTX 5070 Ti, dress and vest, 3,857 cloth vertices):
- *The jog diverges* within seconds to a minute in every minute-long run; with real frames over 5 s
  3,503 body crossings, 37 held copies, 347 ms a tick. The dress alone diverges too (the thigh
  against the hem); the open vest adds its front panels flung over the shoulders.
- *Crossed garments never come back:* once cloth is on the wrong side of the body, another garment
  or itself, the contact energy pushes it further in (Phase 7's diagnosis). Bursts that leave it on
  the right side settle (the jog's surviving runs). Only `NedoCharacter.restart()` (the rig's
  Space) recovers, by putting the character back in its T-pose.
- *Tried in Phase 8 and reverted:* a 10 m/s cap on the stored velocity (no better); a limit on how
  fast a held copy catches up (worse: the dress's band follows the drawn body, the cloth was
  squeezed between it and the lagging copy). Earlier: more substeps, stiffer contact, more
  iterations, a margin on the legs.
- What exists to build on: `bind_to_surface` / `surface_target` (a vertex kept at an offset from a
  point on a deforming surface; the bands use it), `count_collider_crossings` on the CPU after a
  read back, the step stats' `max_speed` and `held_colliders`.

**Deliverables**
- *Re-placing crossed garments:* a property on the deformable (`recover_crossings`, on by default,
  and the time it must stay crossed, about 1 s) and a `recovered` signal. A garment attached to a
  skinned collider binds every vertex to that collider's surface when it starts (as the bands are
  bound, on the bind pose); when it has stayed crossed it is re-placed at those targets on the
  current pose, its velocity zeroed, and left to settle. Without a skinned collider, from its rest
  shape in its node's frame. The check runs about once a second (a read back), or on the GPU if
  the read back costs too much. (Built differently: see chunk 1.)
- *A held copy let go gently:* the cause of the sweep diagnosed from the copies' lag and the
  cloth's speed per substep, then a fix chosen: candidates are the attachments following the copy
  while it is held (so band and copy agree), a release eased over several substeps, a motion budget
  that grows for cloth pushed by a body (DAT's 8.5 mm a refresh is the limit the leg outruns), and
  garments cut for the jog (the vest's hem tied). (Not needed: the sweep was a contact sign error,
  and more substeps for the jog shorten the holds; see chunk 2.)
- The user notes: recovery (what it does, when it fires, turning it off), and the jog's new state.

**Automated tests**: a garment forced inside a body part is re-placed within the set time, then
stays out, and the signal fires once; with the switch off it is left alone; a garment that is not
crossed is never re-placed (the dance, idle and walk through their loops: no `recovered`); the
jog stepped tick by tick for several loops without a blow-up lasting past the recovery time (the
stability measure's criteria).

**Manual tests / rigs**: **Character Dress** shows the re-places (a count) and switches recovery
(R); the jog's label changes with its state.

**Exit**: the character jogs in the dress and vest for minutes (4 x 60 s) with the garments on, and
any crossing gone within about a second, whether the solver or a re-place removes it; the dance,
idle, walk and the walking rig as clean and as fast as in Phase 8 (no re-place, within 1 ms a tick).
If the held copy cannot be let go gently, the exit is met by recovery alone and the sweep recorded.

**Chunks** (one checklist section each in `docs/manual-tests/phase9.md`)
1. Recovery: the binding of a whole garment to a skinned collider, the check, the re-place, the
   property, the signal and the tests; the cost of the check; the rig's count and switch. The jog
   measured with it (how often it re-places, what it looks like).
   *Done (re-placed from the start state, not a binding):* the planned re-place failed. Every
   vertex bound to the collider's surface at its start (as the bands are) and put back at its
   targets on the current pose left the garments crossing the body (a probe calling `recover()`
   eight times per animation, crossings 0.1 s later: dance 920-937 with 23-49 self-intersections,
   idle 0-300, walk 0-346, jog 294-1,470): loose cloth sits up to 20 cm from its nearest triangle,
   and that offset turns with the triangle (a hem bound to one thigh swings through the other leg;
   neighbours bound to different limbs fold through each other). A rewind to the last clean
   state was rejected too: the DAT copies restart at the drawn pose (restoring them would need
   new solver state on both backends), and a copy catching up a second's motion is the sweep
   itself. What works is what every character start does: the garments go back to their start
   state (`initial_positions`, else the rest shape, in the node's frame now) at rest, and the
   collider's pose blends in bone space from the skeleton's rest pose to the live one
   (`NedoSkinnedCollider3D.begin_rest_blend` / `set_rest_blend`: each bone's local pose
   interpolated from its rest, down the hierarchy, eased in and out), so DAT fits the cloth on
   while the drawn character keeps moving. The same probe: dance, idle and walk 0 crossings at
   every sample through and after the 1 s blend (worst 1.7-3.1 m/s); the jog clean through the
   blend, its own crossings back within a second after. `NedoDeformable3D` gains
   `recover_crossings` (on), `recover_time` (1 s), `recover_blend_time` (1 s), `recover()`,
   `get_recovery_count()`, `get_recovery_collider()` and `recovered()`; the first `attach_to`
   sets the recovery collider. `BodyGroup` counts each member's crossings with its recovery
   collider every 0.25 s of simulated time (a read back of the positions, `count_crossings` on
   the CPU against the welded surface; skipped while blending) and, when one has crossed at every
   check for its `recover_time`, re-places every member on that collider in one state (the DAT
   copies start over, a grab is let go). The dress pushed 12 cm into the dancing body: re-placed
   once, 1.0 s later, clean after (5 crossings at one sample); with recovery off, 700-1,360
   crossings to the end. No false recovery: the stability measure (recovery on), 60 s each, the
   dance (2 runs), the dance at 2x, the idle and the walk no re-place and no blow-up (worst 4.4,
   6.6, 0.6, 2.3 m/s). The jog still fails (2 x 60 s: one run's seconds slowed past 15 s of wall
   time by 3 s, at 125 ms a tick; the other crossed again by 8 s; one recovery each): recovery
   does its part, the held copy is chunk 2's. The check costs nothing measurable:
   `measure/character.gd` (now taking `norecover`), the dance twice each way, 25.2 and 25.2 ms of
   GPU a tick and 33.8 and 33.1 fps with recovery on, 25.8 and 25.8 ms and 33.2 and 33.5 fps off. Found on the way: the attachment test of a
   sleeve hanging from a shaking arm had built its sleeve before turning it, so the sleeve lay
   across the arm (30 crossings throughout; the test checked only the ring): recovery re-placed
   it, and the test now rebuilds the sleeve where it hangs and checks it starts clear. The rig
   shows the re-place count and switches recovery (R). Tests (`test_surface_attachments.gd`, CPU
   and GPU): a sleeve pushed into a bent arm is re-placed once within recover_time and a check and
   is clear after the blend, and left in the arm with recovery off; `recover()` puts the body at
   its start state, lets go of a grab, blends the collider from rest to live, and detaching
   forgets the collider; the character's animations through two loops with no re-place.
2. The held copy: diagnosis (per substep, each held copy's lag, the cloth's speed near it, the
   attachments' pull), then the fix; the jog's stability measure with and without recovery.
   *Done (the blow-up was a contact sign, not the held copy):* a trace of the CPU solver per
   substep (each copy's lag and speed, the cloth's speed near it, then per iteration the largest
   gradient split by energy term) showed the copies let go gently (the thigh's held up to 3.7 cm,
   released at 3-4 m/s), and the first blow-up (1.9 s into the jog) starting with no copy held at
   all: one vest-collar vertex's body-contact gradient went from 24 to 16,000 in a substep, the
   network's step size (one per axis for the whole solver) rose sixfold and every vertex of both
   garments moved at 25-40 m/s. The jog leans the head 25 cm forward; the collar's back, 16 cm
   from the neck and outside the body (ray parity), had its closest point on the torso part at a
   fold of the skinned surface where the neck bends, whose pseudo-normal called it 16 cm inside,
   and the cubic contact force pushed it in. A plane appears only once the vertex is inside the
   part's bounds grown by the cull distance, which the jog's bounce brought about. Fix: a mesh
   collider in DAT (`Collider::dat_body`) pushes every vertex out along the line from its closest
   point, never in, since DAT keeps the cloth outside the copy (CPU `body_planes`, GPU
   `body_planes.glsl` from a flag packed in the plane-normal's w). The same CPU jog then stayed
   under 10 m/s with no crossing between strides (before: 40 m/s, 1,176 crossings by 2.6 s). The
   jog 4 x 60 s on the GPU (`measure/character_stability.gd` with recoveries): no run diverged
   past its own speed peaks (worst 9.8-10.6 m/s, was 40.8) at 46 ms a tick (was 108-125); sampled
   every 0.25 s, the cloth crossed the drawn legs 31-37 % of the time, as often as a copy was held
   (the legs through the hem each stride), the longest 0.75-1.75 s, with or without recovery.
   That share is now the held copy's, and with the sign fixed, substeps help (Phase 8 measured
   them with the blow-ups in): 30 s runs, crossed and held share and wall ms a tick, 5 substeps x 8
   iterations 31 % (44 ms), 8 x 8 14 % (53), 10 x 8 8 % (56), 12 x 8 4 % (63), 12 iterations 24 %,
   a 3 cm query radius 30 %; fewer iterations buy it back (12 x 4 8 % at 48 ms, 10 x 5 8 % at 47).
   The dance, idle and walk at 10 x 5 or 12 x 4 stay clean but cost 8 ms more and swing less (the
   dance's fastest vertex 1.2 m/s, was 4.3), so `NedoCharacter.SOLVER` sets [substeps,
   iterations] per animation when it starts (the jog [10, 5]; the rest and the T-pose [0, 8], 5
   substeps; changing them rebuilds the solver, so only on a change; `solver` per character for
   measures; `restart()` back to the default). The jog then, 4 x 60 s with recovery, 2 without,
   2 of the dress alone: crossed 8-12 % of the samples, never two in a row (no crossing lasts 0.25
   s), worst 5.9-6.4 m/s, no re-place, clean at the end, 50 ms a tick (dress alone 39).
   `measure/character.gd` (each animation at its setting): dance 24.5 ms of GPU a tick (34.7 fps;
   Phase 8 25.8), 6 iterations 21.8, collider off 14.7, idle 19.6 (19.5), walk 26.4 (26.7), the
   jog 50.8 / 114.7 at 17.6 fps (was 347 at 10.3), all 0 crossings but the jog's tick-long ones
   (41 at the worst sample, 1 copy held); the walking rig (`measure/character_walk.gd`) clean at
   29-36 ms; the stability measure 60 s each, the dance (2 runs), the dance at 2x, the idle and
   the walk: no blow-up and no re-place (worst 4.4, 6.6, 0.6, 2.3 m/s); the jog at 2x, 2 x 30 s:
   on, worst 10.3 m/s, no re-place, crossed at 8-9 of the sampled seconds. The candidates listed for
   the held copy were not needed. The rig drops the jog's "beyond the solver's limit" and shows
   the substeps and iterations. Tests: a sheet in DAT pushes a vertex behind it out on its own
   side (unit; the GPU body-plane kernel check gains a sheet in DAT); the jog 4 s on the GPU, no
   crossing in two samples running, under 10 m/s, no re-place, the garments on and the jog's
   setting applied, back to the default after `restart()`.
3. Exit: the measurements, the user notes.
   *Done:* the code is chunk 2's, so its measurements stand for the exit (RTX 5070 Ti, the dress
   and vest). The jog 4 x 60 s (`measure/character_stability.gd`, sampled every 0.25 s, recovery
   on) with the garments on throughout, no re-place, worst 5.9-6.4 m/s, crossed at 8-12 % of the
   samples and never at two running (each crossing gone within 0.25 s, the solver's doing), 50 ms
   of GPU a tick; the same without recovery and with the dress alone. Against Phase 8's figures
   after the adjusted figure, GPU ms a tick (`measure/character.gd`): dance 24.5 (25.8), idle 19.6
   (19.5), walk 26.4 (26.7), all clean, no re-place in 60 s of each or of the dance at 2x. The
   walking rig at 29-36 ms (1.06 and 1.59 m/s) was not measured in Phase 8 after the figure's
   2.5 ms (26.8 and 33 before it); it matches that sum and is clean. The user notes add that
   recovery never fires in the rig's animations, the jog included: it is a safety net for
   animations and garments of one's own.

**Exit**: met, by the solver rather than by recovery. The character jogs in the dress and vest for
minutes (4 x 60 s) with the garments on, each crossing (a leg through the hem for a tick or two a
stride) gone within 0.25 s and nothing re-placed; the blow-ups Phase 8 put down to the held copy
were a contact sign error at a fold of the skinned neck (chunk 2), and with it fixed, 10 substeps
shorten the holds. The jog costs 51 ms of GPU a tick (18 fps; Phase 8 347 ms, 10 fps). The dance,
idle, walk and walking rig are as clean as in Phase 8 and within 1 ms a tick (the dance 1.3 ms
faster). Recovery (on by default) re-places a garment that stays crossed for a second; nothing in
the rig's animations sets it off.

**Status**: complete. Manual checklist signed off 2026-12-25 (`docs/manual-tests/phase9.md`). The
jog passes; recovery is on by default as a safety net.

## Phase 10: Performance

Phase 8 recorded the frame-time gap (the user's choice): the character's garments at about 8K cloth
vertices run at 20 fps where the target is 30. This phase takes up the pair search and the network,
the two stages that grow with the cloth, so that 8K runs at 30 fps and the shipped character, its
jog included, gets cheaper with it.

**Where things stand** (Phase 8 chunk 3, `measure/character_profile.gd`; RTX 5070 Ti, the dance,
8 iterations, 5 substeps; GPU ms of one substep):

| Stage | 3,885 vertices | 8,139 vertices |
|-------|----------------|----------------|
| The network (8 iterations) | 1.39 | 2.68 |
| Contact detection: finding the pairs | 0.91 | 2.48 |
| Contact forces (8 iterations) | 0.70 | 1.78 |
| The body's copies | 0.82 | 1.12 |
| DAT | 0.46 | 0.62 |
| Detection's grid and incidence | 0.48 | 0.70 |
| A substep / a tick | 4.8 / 22.4 (40 fps) | 9.4 / 48.8 (20 fps) |

- *The target:* 33.3 ms a tick at 8K, 6.7 ms a substep: about 2.7 ms off a substep. The network
  and the pair search are 5.2 of the 9.4; neither the query radius, fewer iterations nor fewer
  substeps closed it (detection then runs more often).
- *The network* (`network_block.glsl` and its siblings) runs one workgroup of 128 threads per tile
  of 8 vertices, each reading every weight of a layer from global memory: at 8K, about 1,000 reads
  of each weight matrix per block per iteration for 8 vertices of reuse each. Likely bound by
  weight traffic rather than arithmetic; larger tiles (weights in registers or shared memory, more
  vertices per read), fused stages and 16-bit storage are the candidates.
- *Finding the pairs* (`contact_pairs.glsl`) runs one workgroup per row owner (each vertex for
  vertex-triangle, each edge for edge-edge: about 32K workgroups at 8K), its threads splitting the
  candidates in the 27 cells around the owner, a bitonic sort of the row in shared memory, and two
  passes (count, then write; rows of up to 128 kept between them). The time is in testing the
  candidates (skipping the sort cost nothing measurable). Candidates: fewer candidates per owner
  (a tighter cull before the exact distance, cells sized to the cloth rather than the largest
  primitive), less work per workgroup for short rows (one subgroup per owner), and the second
  pass replaced by writes from the first.
- The jog at its 10 substeps costs 51 ms a tick (18 fps); it gains from both.
- Constraints that stay: the GPU pair lists equal the CPU's in content and order (the kernel checks
  compare them; the solver's determinism and the golden trajectories rest on it), DAT's guarantee,
  and the network's output within the GPU checks' tolerance of the CPU's.

**Deliverables**
- A per-dispatch profile of the 3.9K and 8K dances (each kernel's GPU time, not only the stages;
  the candidates tested and found per owner; the network's time per block and head), from which
  the work of chunks 2 and 3 is chosen and ordered.
- A cheaper network per iteration on the GPU, with the same outputs (within the kernel checks'
  tolerance, and the solver's crossings and convergence unchanged on the rigs).
- A cheaper pair search, with the same pairs in the same order.
- Whatever else the profile shows is worth it at 8K (the contact gradient, the body's copies).
- `measure/character_profile.gd` and `measure/character.gd` before and after each change; the user
  notes' "Where the GPU time goes" and costs updated.

**Automated tests**: the existing GPU kernel checks (network, pairs, gradient against the CPU)
pass unchanged, extended where a new code path appears (larger tiles with a vertex count not a
multiple of the tile, rows longer than the shared limit, collider primitives in the rows); the
GPU suite's solver and character tests unchanged.

**Manual tests / rigs**: **Character Dress** as before, faster; the 8K garments measured with
`measure/character_profile.gd` (no rig of their own).

**Exit**: the character's dance with the 8K garments at 30 fps (33.3 ms of GPU a tick or less) on
the dev GPU, with no more crossings than at 3.9K; the shipped character's animations (dance, idle,
walk, jog) as clean as in Phase 9 and cheaper. If 30 fps at 8K cannot be reached, the gain and what
is left recorded with its causes.

**Chunks** (one checklist section each in `docs/manual-tests/phase10.md`)
1. Profile: per-dispatch timings and the counts behind them, at 3.9K and 8K; the targets chosen.
   *Done:* `NedoGpuDiagnostics.set_dispatch_profiling()` (with stage profiling on) times the
   profiled substep's dispatches one by one, a window of up to 200 a frame (Godot's 256
   timestamps), the next window each frame round the substep (`Commands::set_dispatch_window`,
   counted from the step's "begin" mark; the windows laid out again if the substep's dispatch count
   changes); once covered, the stats carry `gpu_dispatches` {kernel: ms a substep},
   `gpu_dispatch_calls` and `gpu_dispatch_count`. Ending each dispatch's compute list serialises
   them, so the kernels sum to about 5-10 % over the stages. `measure/character_profile.gd` takes
   `dispatches`. The dance (8 iterations, 739 dispatches a substep), ms a substep at 3,857 and
   8,081 vertices (the 8K garments made again on today's figure, `EDGE` = 0.011; 49.2 ms a tick,
   19.7 fps): `contact_pairs` 1.09 / 2.37, `network_block` 0.83 / 1.68, `contact_terms` (the
   contact gradient) 0.41 / 1.11, `dat_bodies` 0.77 / 0.81, `body_planes` 0.43 / 0.74,
   `dat_clip` 0.22 / 0.44, `contact_gather` 0.15 / 0.42, `scan` 0.20 / 0.33, the network's
   encode, head and scale 0.45 / 0.82, `contact_incidence` and its sort 0.26 / 0.53, the rest
   (fill, copy, gate, converge and the small solver kernels, about 340 dispatches) under 0.1 each;
   in all 5.5 / 10.2 (stages 4.8 / 9.6). The counts behind the pair search (a probe over the
   garments' live positions, the cloth's own primitives only, the grid's hashing ignored): the
   grid's cells are sized by its largest primitive, and the body's proxy keeps triangles up to the
   large limit (max(4 x the cloth's largest face, 8 cm): 13.7 cm at 3.9K, 11.9 at 8K) in the grid,
   so its cells are 8-9 cm (vertex-triangle) and 14-16 cm (edge-edge). Each vertex then tests
   632 / 1,125 cloth faces and finds 21 / 32 pairs; each edge tests 3,257 / 5,505 cloth edges and
   finds 19 / 27.5 (0.5 % useful at 8K). Cells sized by the cloth's own primitives (3.5-3.7 cm and
   5.0-5.4 cm) would leave 114 / 223 faces and 369 / 690 edges: 5-8 times fewer. The network
   (width 96, one graph block): the block's 9 x 96^2 multiply-adds a vertex take 0.21 ms an
   iteration at 8K, about 6.4 TFLOPS of the GPU's 40-odd: one global read of each weight per 8
   multiply-adds (8-vertex tiles). *Targets:* chunk 2 the pair search (the detection's grid,
   pairs and incidence are 3.0 ms of an 8K substep, the network 2.7; its cause is plain and the
   cut large): cells sized by the cloth, the proxy's larger triangles put into every cell they
   overlap (or a grid of their own) rather than enlarging every cell, the pairs unchanged in
   content and order. Chunk 3 the network: larger tiles, weights staged in shared memory, the
   small kernels fused.
2. The larger of the two costs the profile shows (the network or the pair search), made cheaper.
   *Done (the pair search):* the GPU grid's cell is sized by the simulated primitives alone
   (radius + half the largest simulated face for vertex-triangle, + the largest simulated edge for
   edge-edge; `contact_bounds` now keeps the largest simulated and collider extents apart). The
   simulated primitives, and collider primitives no larger than they, are bucketed by their AABB's
   centre as before; a larger collider primitive goes into each distinct bucket of the cells its
   AABB overlaps (`contact_grid`), and a query counts it only in the bucket of the cell holding the
   point of its AABB nearest the query's centre, which is among the 27 it visits whenever the pair
   is within reach, so every row holds each item once (`contact_pairs`; `grid_spanning_home` in
   `contact_grid.glsl`). The cell never falls below a third of the largest collider primitive, so
   one covers at most 4 x 4 x 4 cells and the slots are sized for 64 per collider primitive
   (`ContactBuffers`: about 23 MB more for the character's 5,240-triangle proxy). The pairs are the
   same in content and order (the kernel checks compare them with the CPU's, whose grid is
   unchanged), so the solver's results are too: the character's measures show the same counts as
   before (the jog's worst sample 41 body crossings, 1 held). The 8K dance: `contact_pairs` 2.37
   -> 0.91 ms a substep (the grid's build 0.06 -> 0.10), the tick 49.2 -> 43.0 ms (19.7 -> 22.2
   fps); at 3.9K 1.09 -> 0.44, 25.6 -> 22.1 ms (41 fps). `measure/character.gd`, GPU ms a tick:
   dance 24.5 -> 22.0 (6 iterations 21.8 -> 18.9, collider off 14.7 -> 13.9), idle 19.6 -> 19.2,
   walk 26.4 -> 22.9, the jog 50.8 -> 41.9 (21 fps); the walking rig 29-36 -> 24.6-29.0; all as
   clean as before. Tests: the kernel checks gain a variant of the body detection with a coarse
   sphere (16 segments: 224 of its faces larger than the cloth's and under the large limit, so
   they span cells), same pairs as the CPU. Left: the 8K tick needs 9.7 ms more off (33.3 ms); the
   network is now the largest stage (2.66 ms of 8.26 a substep), then the contact gradient (1.77)
   and the body's copies (1.47).
3. The other.
   *Done (the network):* the layers' activations are kept in shared memory channel by channel
   (`NET_AT`; a channel's 8 tile values are two vec4s, every thread reading the same ones), and
   each of a tile's 64 threads computes two neighbouring output channels for the whole tile in
   vec4 registers, reading its weights from global memory (coalesced, once per tile): each shared
   read now feeds 8 multiply-adds, against 1 before. The block keeps h and mlp1's sums in
   registers and makes the MLP's 384-wide layer 128 channels at a time, feeding each piece into
   mlp1's sums (which carry on in input order), so a workgroup needs 12 KB of shared memory
   instead of 28. Sums keep the CPU's order: the network checks' errors are unchanged, and the
   rigs' trajectories are the same as before (an interleaved pooled sum in `network_scale` was
   tried and dropped: its rounding alone turned the jog's worst sample from 41 body crossings to
   104). Tried and dropped: staging the weights in shared memory (32-vertex tiles; twice as slow
   as before, latency-bound on the staging with two workgroups an SM), larger tiles (16 or 32:
   no faster in isolation, slower in the dance), four outputs a thread, prefetching the weights.
   In isolation (`NedoGpuDiagnostics.benchmark`) the block costs 0.196 -> 0.143 ms an iteration
   at 8,100 vertices and 0.100 -> 0.073 at 3,844 (the network 0.300 -> 0.255 and 0.168 -> 0.139);
   with its loads replaced by constants it still costs 0.13, so its multiply-adds are most of it,
   at about a third of the GPU's FP32 peak (no tensor cores from Godot's shaders). In the dance
   the gain shows at 3.9K: the network 1.37 -> 1.17 ms a substep, the tick 22.1 -> 21.1 ms;
   `measure/character.gd` dance 22.0 -> 20.9 (6 iterations 18.9 -> 18.2, collider off 13.9 ->
   12.7), idle 19.2 -> 18.1, walk 22.9 -> 21.8, the jog 41.9 -> 40.1, the walking rig 24.6-29.0 ->
   23.4-27.8, every count as in chunk 2. At 8K it does not: the network 2.66 -> 2.73, the tick
   43.0 -> 43.3 (the block 1.68 -> 1.52 ms by dispatch, `network_scale` 0.24 -> 0.35, its
   single-workgroup layers slower with two outputs a thread); why the 8K dance does not follow the
   isolated benchmark is not established (not the neighbour gather, nor the weights' traffic:
   16-vertex tiles were slower). Left for the exit: the 8K tick is 10 ms over 33.3; no single
   stage holds it (the network 2.7 ms a substep, the contact gradient 1.8, detection 1.8, the
   body's copies 1.4, DAT 0.6).
4. Exit: the measurements, the user notes.
   *Done:* the code is chunk 3's. `measure/character_profile.gd` now gives the worst crossings and
   held copies of its unprofiled sample (every 10 ticks, as `measure/character.gd`), and passes its
   iterations through the character's `solver` (since Phase 9 the character set each animation's
   iterations as it started it, so the argument had no effect; the records above were made with
   `measure/character.gd`, which set it, and are unaffected). The dance over 60 s (RTX 5070 Ti),
   GPU ms a tick and worst crossings (body, garments, self; held): the 8K garments (8,081
   vertices) at the default 8 iterations x 5 substeps 42.0 (20.8 fps), 0 0 0, 0; at 5 iterations
   33.1 (just under 33.3), 0 0 0, 0; at 6 iterations x 4 substeps 31.1, 0 0 0, 0; the shipped
   garments (3,857) at 8 x 5 21.0, 0 0 0, 0. Over 5 s: 8K at 6 x 5 37.2; the 8K idle 37.4 and
   walk 44.4, clean. 8K is as clean as 3.9K at every setting tried. Against Phase 8's figures, GPU
   ms a tick: the 8K dance 48.8 -> 42-43.6, the shipped dance 24.5 -> 20.9, idle 19.6 -> 18.1, walk
   26.4 -> 21.8, the jog 50.8 -> 40.1, the walking rig 29-36 -> 23.4-27.8, all as clean as in
   Phase 9 (chunk 3's measures). What is left at the default setting (8.4 ms a substep, 6.7 the
   target): no one stage holds it. The network (2.7 ms) is its multiply-adds at about a third of
   the FP32 peak, which Godot's shaders cannot take to the tensor cores; the contact gradient (1.8)
   and the body's copies (1.4) were not taken up; detection (1.8) is now about half the pair
   search and half its grid and incidence.

**Exit**: met with the lighter settings (the user's choice). The 8K garments dance at 30 fps with
5 iterations (33.1 ms of GPU a tick) or 6 iterations at 4 substeps (31.1 ms), as clean as the
shipped garments; at the character's default 8 iterations x 5 substeps they take 42 ms (21 fps),
10 ms over, the rest spread over the network (its arithmetic), the contact gradient, detection and
the body's copies. The shipped character's animations are as clean as in Phase 9 and 1-11 ms a
tick cheaper (the jog the most, 50.8 -> 40.1).

**Status**: complete. Manual checklist signed off 2026-12-26 (`docs/manual-tests/phase10.md`). Exit
met at 8K with 5 iterations, or 6 iterations at 4 substeps; the character's default stays 8 x 5.

## Phase 11: Inelastic contact

The plan's "Later" notes put inelastic collisions first (the user's choice): bodies that land
without bouncing, or bounce a set amount. Today how much a body bounces is not a setting. Implicit
Euler loses some energy at each contact, but how much depends on the time step and the body's
stiffness, not on anything the user can set for that purpose: a soft ball dropped 0.5 m onto the
floor comes back up at 0.65 of its impact speed and is still wobbling 6 s later (chunk 1). The
notes proposed a contact damper; chunk 1 found it cannot stop a soft ball bouncing (the bounce is
stored in the ball's own deformation, not in the contact), and the phase was replanned around a
damping of the material itself (the user's choice): soft bodies that lose energy as they deform,
as rubber and foam do, so they land without bouncing, bounce a set amount, and stop wobbling.

**Where things stand**
- *Contact* is a cubic penalty on penetration within a radius (`contact_potential`: bodies against
  colliders' per-vertex contact planes; cloth and soft-body pairs, VT and EE, within a solver),
  with smoothed Coulomb friction on the tangential relative displacement over the step. A soft
  body's elasticity is Stable Neo-Hookean on its tets (`tet_elasticity`); the network's graph runs
  on the tet edges (`ClothModel::graph_edges`, on the GPU too). The CPU (`cloth_energy.cpp`) is the
  reference; the GPU computes the same in `cloth_gradient.glsl` and its siblings.
- *What damps a bounce now* (chunk 1): implicit Euler's own dissipation (the ball's restitution
  0.53 at 3 substeps, 0.65 at 5, 0.76 at 10) and stiffness (0.53 at 1 MPa); iterations, the
  convergence gate and the contact stiffness barely move it (0.64-0.65); sleep never comes, as
  the ball keeps wobbling. `damping` (the solver's velocity damping) slows all motion, falling too.
- *Settings:* a body's material (`friction`, `self_friction`, Poisson's ratio) must match for bodies
  to share a solver (`BodyGroup::settings_mismatch`), and only bodies sharing a solver collide; a
  body's stiffness need not (each tet carries its own weight, `tet_weight`, kept by
  `merge_tet_models`).
- *Constraints that stay:* with the damping off (the default), every trajectory is what it is today
  (the golden and kernel checks unchanged, bit for bit on the CPU), DAT's guarantee, the network's
  inputs (the term only adds to the gradient, as stitches and tets did: no retraining), and the GPU
  matching the CPU within the kernel checks' tolerance.

**The term** (chunk 1's prototype): a dashpot along each tet edge (the graph edges),
`c / (2 dt) ((delta_i - delta_j) . e)^2`, delta a vertex's motion over the step and e the edge's
direction at the step's start, so it damps how fast the body deforms and not its rigid motion
(translation exactly, rotation to first order). `c = 2 zeta sqrt(k m)`: `zeta` the setting (a
damping ratio), k the edge's axial stiffness `(lambda + 2 mu) L`, m its vertices' mean mass, so one
setting means the same at any stiffness, size and density. Its gradient is the dashpot force
`c (delta_ij . e) / dt` along the edge. It damps a body's wobble in the air as well as its impacts,
as a lossy material does. Cloth is left out: it bounces little already (0.11 off a sphere).
Each edge carries its own `c`, worked out from its body's setting, stiffness and masses when the
model is built (`ClothModel::edge_damping`, one per graph edge, empty with no damping) and kept by
`merge_tet_models`, as `tet_weight` is: so bodies with different damping share a solver and collide
(a damped ball lands on an undamped one), and the setting is not part of the group match.

**Deliverables**
- `measure/bounce.gd` (chunk 1): soft bodies dropped onto the floor and onto each other, a sheet
  onto a sphere; per bounce the restitution (from the centroid's apexes), the time to settle and to
  sleep, at several drop heights, stiffnesses, time steps, iteration counts and gate settings.
- The material damping on the CPU, with finite-difference checks of its gradient, and on the GPU,
  matching the CPU within the kernel checks' tolerance.
- The setting: `internal_damping` on `NedoSoftBody3D` (per body; bodies with different values share
  a solver; the material presets may get values of their own), and a table in the user notes of
  the restitution, settle and sleep time each value gives.
- Rigs: `soft_drop` with keys for the damping, and a rig of soft bodies dropped side by side at
  different settings.
- User notes: a section on bounce, what the setting does and doesn't do.

**Automated tests**: unit: the term's gradient against finite differences, zero damping leaving the
gradient bit for bit unchanged, no force under rigid translation, and a ball's rebound falling
monotonically with the setting; the GPU kernel checks extended to a damped variant against the CPU;
GPU suite: a soft ball at high damping does not rebound above a few millimetres and sleeps sooner
than undamped; bodies with different damping share a solver, and a damped ball dropped onto an
undamped one lands on it.

**Manual tests / rigs**: the new rig and `soft_drop` (bounce, settle, a pile coming to rest); the
existing rigs and the character unchanged with the damping off.

**Exit**: a soft ball dropped on the floor can be set to land without bouncing (no apex above
3 mm) or to bounce a chosen amount between that and today's (within the user notes' table across
drop heights and stiffness); damped bodies and piles settle and sleep sooner; with the damping off
nothing changes (golden and kernel checks, the character's measures); the term costs under 3 % of a
tick on the GPU.

**Chunks** (one checklist section each in `docs/manual-tests/phase11.md`)
1. Measure: `measure/bounce.gd`, today's restitution and how the time step, iterations, gate and
   stiffness move it; how close the gate and sleep already come to "no bounce"; the term's form
   confirmed with a CPU prototype on the ball; the setting's name and range chosen.
   *Done:* `measure/bounce.gd` (windowed; case labels as arguments, `cpu` for the CPU backend).
   Restitution is the square root of each apex of the centroid over the one before, above its
   resting height (the centroid's fastest rise over its fastest fall read the wobble of a ball in
   contact as rebound). Today, GPU, the soft ball (radius 0.15 m, default material) from 0.5 m:
   0.65, 0.70, 0.72 for its first three bounces, a 214 mm first apex, still moving at 6 s, never
   asleep; from 0.25 m 0.69, from 1 m 0.58 (faster impacts lose more); 30 kPa 0.60, 300 kPa 0.61
   (asleep at 3.3 s), 1 MPa 0.53; 3 substeps 0.53, 10 substeps 0.76 (implicit Euler's own loss);
   5 iterations 0.61, 20 0.65; gate 0 0.65, 0.5 0.64; collider stiffness 1e5 (the soft body's
   default is 1e4) 0.64; the box 0.50 (asleep at 4.5 s); a sheet onto a sphere 0.11 (cloth hardly
   bounces); a ball onto a resting ball 0.39, but the upper ball rolls off, so its heights mislead.
   The CPU agrees within 0.01. So neither the gate nor sleep comes near "no bounce", and nothing a
   user sets for it moves it far. The prototypes (CPU, an environment variable each, not kept):
   *a contact damper* (the plan's: `c = 2 zeta sqrt(k' m)` on the normal relative motion of each
   collider contact, k' the penalty's slope at the penetration) takes the ball from 0.65 to 0.57 at
   zeta 5 and levels off at 0.24-0.27 from 20 up (a 30 mm apex): the vertices in contact are at rest
   while the ball's body compresses and springs back, so a damper on them only holds them down as
   the ball lifts off. *A material damper* (the term above): restitution 0.62 at 0.02, 0.54 at 0.1,
   0.42 at 0.3 (settled at 1.4 s, asleep 1.9 s), 0.22 at 1 (one bounce, a 24 mm apex; asleep 1.2 s),
   none at 3 or 10 (settled 0.5 s, asleep 1.0 s); at 0.3 it is 0.44 from 0.25 m and 0.39 from 1 m,
   0.44 at 300 kPa and 1 MPa, the box 0.30; with the contact damper on top it adds nothing. Damped
   bodies converge sooner: the gate ends their steps after 2-4 iterations where the undamped ball
   runs 9. The setting: `internal_damping` (a damping ratio, 0 by default; `damping` is taken by the
   solver's velocity damping), 0-10 in the inspector; a table rather than a `bounce` setting, as
   the same value gives 0.30-0.44 across shapes. Per-collider absorbency left out (the user's
   choice: alone it only gets a ball down to about 0.25).
2. CPU: the term in `cloth_energy` (gradient and energy), the per-edge coefficients built with the
   model and kept when models merge, unit tests.
   *Done:* `TetMaterial::internal_damping` (a damping ratio, 0 by default, finite and not negative
   or the build fails); `build_tet_model` fills `ClothModel::edge_damping`, one coefficient per
   graph edge, `c = 2 zeta sqrt((lambda + 2 mu) L m)` from the rest length and the vertices' mean
   mass (lambda after the shift, as the prototype; `stiffness_scale` does not change it), and
   leaves it empty when undamped. `merge_models` keeps each part's coefficients and gives an
   undamped part's edges 0 when any part is damped; the damping is not part of `models_mergeable`.
   `cloth_gradient` adds the dashpot forces after the tets, `cloth_energy` reports them as a new
   term, `kMaterialDamping`; edges of zero length at the step's start are skipped. Unit tests
   (`test_material_damping.cpp`): the coefficients against the formula; the gradient against
   central differences of the energy (double); an undamped model's gradient and energy bit for
   bit those of a damped model with its coefficients removed; no force under a rigid translation,
   and positive work against a deformation; merged models keeping each body's damping, a damped
   body's force in a merge its own; and a CPU ball (radius 0.15 m, from 0.2 m, 300 Hz) rebounding
   90 mm above its radius undamped, 28 mm at 0.3 and never lifting off at 3 (restitution about
   0.67 and 0.38, as chunk 1's prototype). The GPU ignores the coefficients until chunk 3; no node
   sets them until chunk 4.
3. GPU: the term on the GPU (the tet edges and their lagged directions), kernel checks against the
   CPU, its cost.
   *Done:* no kernel of its own: the per-vertex gather (`cloth_gradient.glsl`) adds, last, the
   dashpot forces of the vertex's damped edges from a per-vertex list (`DamperGather`: its
   neighbours ascending, each with its edge's coefficient; built with the model's buffers, empty
   and unbound when undamped). Each edge's force is computed at both ends from the edge's own
   orientation and negated at its second vertex, so each end adds what the CPU adds; the CPU's
   term moved after the stitches, and its mirror (`gather_dampers`) reproduces `cloth_gradient`
   bit for bit. A first version gave each edge a kernel and two gradient slots, like the stitches:
   the kernel was cheap (about 1 % of a substep) but the gather's extra slots cost more (2.2K ball:
   0.10 to 0.16-0.18 ms a substep), 3.4-3.9 % of a substep on a 5K ball, over budget; computing
   each edge twice in the gather, its vertex's own positions loaded once, costs less. Kernel
   checks: a damped variant of the tet check (its step start drifted from x), within tolerance at
   every size (error 1.1e-4 to 2.2e-4, tolerance 6e-4 to 9e-4). Cost (a ball resting on the
   floor, damping 1 against 0, the gate off so both run 15 iterations; the setting set by an
   uncommitted probe): 2.2K vertices 12.41 to 12.72 ms a tick (+2.5 %, the gather 0.11 to 0.17 ms
   a substep), 4.9K +0.5 to 2.5 %, 9.3K within noise. With the gate on, a resting damped ball's
   steps often end after 1 iteration where the undamped ball runs 13-15. Found on the way: with
   dispatch profiling on, an undamped 5K or 9K ball stalls once it reaches the floor (the
   damped one does not, and nothing else changes for undamped bodies, so it predates this phase;
   not investigated).
4. The setting on `NedoSoftBody3D` (and the presets), the rigs, the user notes' table.
   *Done:* `NedoSoftBody3D.internal_damping` (Material group, 0-10 in the inspector or greater;
   negative or non-finite values become 0); a change rebuilds the coefficients and replaces the
   running model, keeping the state and the solver (the GPU re-uploads the body's buffers, the
   damper list among them). The presets leave it alone: it is a choice of bounce, not of material,
   and giving Soft Rubber (the default) a value would change every existing scene. The HUD's soft
   body line shows it. Rigs: `soft_drop` steps it with D (0, 0.3, 1, 3); `soft_bounce` drops five
   30 cm balls side by side at 0, 0.3, 1, 3 and 10, labelled with their rebound and sleep, with keys
   for the drop height and the preset. `measure/bounce.gd` gained the `damped` cases, and its `run`
   column now averages the awake ticks only (asleep, the stats repeat the last step's). The user
   notes' table (GPU, from 0.5 m): restitution 0.65 / 0.54 / 0.41 / 0.21 / none / none at 0 / 0.1 /
   0.3 / 1 / 3 / 10, first apex 213 / 149 / 86 / 22 / 0 / 0 mm, asleep never / 2.9 / 2.0 / 1.3 /
   1.1 / 1.0 s; at 1 the ball hops once from every height (0.21-0.22), a 1 MPa ball keeps 0.33 and
   the box 0.18; iterations per substep while awake 9.4 undamped, 6.1 at 1, 7.2 at 3, 10.9 at 10.
   Tests (`test_soft_body.gd`, so both backends): a 0.1 m ball from 0.2 m rises under 3 mm at 3
   (1.7 mm measured) and sleeps within 2 s, undamped rebounds over 50 mm (80 measured) and is still
   awake then; damping set in flight damps the landing; a damped ball dropped on an undamped one
   shares its solver and rests on it; a live change keeps the positions and the solver, and a
   negative value clamps to 0.
5. Exit: the measurements, the user notes.
   *Done:* `measure/bounce.gd` gained the exit's cases (GPU, RTX 5070 Ti). *No bounce:* at 3 the
   Soft Rubber ball does not bounce from 0.25, 0.5 or 1 m, nor at 30 kPa (no apex above 3 mm), but
   the box hops 4.5 mm and a 1 MPa ball keeps 0.25 (31 mm), 0.26 at 10 and 0.38 at 30: more
   damping, more bounce. The cause is the contact: heavily damped, the body lands almost rigid and
   bounces off the collider's penalty spring (`collider_stiffness`, 1e4 for soft bodies), which
   nothing damps. 1e5 removes it (the 1 MPa ball none at 10 and 0.15 at 3, the box and the ball
   none at 3), 3e3 makes it worse (0.37 at 10), 40 iterations hardly help (0.24). The Rubber preset
   (Poisson 0.45 too) still hops about 12 mm at 1e5. So stiff bodies need the stiffer contact as
   well, which the user notes say and `soft_bounce` shows (C); a contact damper (chunk 1's first
   prototype, useless while the body itself bounced) would address this regime: added as chunk 6
   (the user's choice). *Piles:* six balls (four on the floor, two dropped onto them; one solver), 15 s:
   undamped still moving at 15 s, 0.3 settled at 9.4 s (not asleep by 15), 1 settled 4.7 s and
   asleep 10.9 s, 3 settled 4.2 s and asleep 5.5 s (balls rolling off the heap set the times;
   every substep runs all 15 iterations while the heap is awake). *Off:* the golden, kernel and
   suite checks pass (chunk 4's gate); the character as in Phase 10: the dance 20.9 / 26.1 ms a
   tick (Phase 10 20.9), at 6 iterations 18.2, without the collider 12.8, idle 18.0 (18.1), walk
   21.9 (21.8), the jog 40.7 (40.1), all 0 crossings but the jog's known worst sample (41 body
   crossings, 1 held, as in Phases 9 and 10). *Cost:* chunk 3's, 2.5 % of a tick at 2.2K vertices,
   within noise at 9.3K, nothing when off. The table and the stiff-body advice are in the user
   notes.
6. Contact damping (added after the exit, the user's choice): stiff, heavily damped bodies bounce
   off the collider's penalty spring (chunk 5). A dashpot on each collider contact's normal motion,
   `c / (2 dt) (r . n)^2`, r the vertex's motion over the step relative to the collider's
   (`BodyPlanes::displacement`), n the contact plane's normal; `c = 2 zeta sqrt(k' m)`, k' the
   penalty's slope at the penetration (`2 k p / radius`) and m the vertex's mass, so it fades to
   nothing as the contact opens (no pull as the body lifts off). The coefficient is held fixed in
   the gradient, as friction's load is (chunk 1's prototype). First a solver setting, as
   `collider_stiffness` (part of the group match), then per body, as internal_damping (the user's
   choice: bodies with different values would not collide); on the CPU and in the GPU's
   per-vertex gather; unit tests, a kernel check, node tests on both backends; `bounce.gd`'s cases,
   a key in `soft_bounce`, the user notes.
   *Done:* `ClothModel::contact_damping` (a ratio per vertex, empty when none; kept by
   `merge_models`, 0 for undamped parts), `NedoDeformable3D.collider_damping` (Contact group, 0-10
   in the inspector or greater; negative or non-finite values become 0), which the group writes
   into its body's vertices when it merges the models; not part of the group match, and a change
   on a running body keeps its state and its solver. `cloth_energy` reports it as
   `kContactDamping`; on the GPU, `cloth_gradient.glsl` adds it after each contact's penalty, the
   ratio from a per-vertex buffer (uploaded only when some vertex is damped, flagged in the push
   constant's old padding): no kernel. Off (0, the default) its branch is skipped, so nothing
   changes bit for bit. Unit tests (`test_contact_damping.cpp`): off, the energy and gradient
   unchanged; on, a term of its own, along each contact's normal only and only for damped
   vertices in contact; its gradient minus the energy's derivative in the step's start (where the
   lagged coefficient is constant) and the formula, ratios varying by vertex; positive work, and no
   force on a vertex moving or sliding with its collider; merging keeps each part's ratios; a CPU
   ball (0.1 m, 1 MPa, internal_damping 10, from 0.2 m) rising 20 mm above its radius without,
   11 mm at 1, 1 mm at 3, never above it at 10. Kernel check: a damped variant of the body contact
   check, a ratio per vertex up to 6 and a quarter of them 0 (error 1.3e-6 to 6.8e-6, tolerance
   1.6e-5 to 3.5e-5). Node tests (`test_collider_damping.gd`, the soft body tests' helpers moved
   to `soft_body_case.gd`, as `test_soft_body.gd` had reached gdlint's 20 public methods; a GPU
   twin): a Rubber ball at internal_damping 10 rebounds 27-29 mm without and 0.3 mm at 10 on both
   backends, not sinking; a damped ball dropped on an undamped one shares its solver and rests on
   it, a change on the running bodies keeps their state and the shared solver, negative clamps
   (and set on a running Rubber ball, it rebounds 0.5 mm). Measured (`bounce.gd`'s `contact damped` cases, GPU, the 30 cm ball from
   0.5 m): the 1 MPa ball at internal_damping 3 0.25 / 0.20 / 0.14 / none / none at collider_damping
   0 / 1 / 3 / 10 / 30 (asleep 1.42 s against 0.93 s at 10); at internal_damping 10 0.10 at 3 and
   none at 10, from 1 m too; the box at 3 none at 10; the Rubber preset at internal_damping 3 none
   at 10, at 10 5 mm at 10 and none at 30 (asleep 1.2 s); Soft Rubber at 3 unchanged. It damps
   less damped bodies' bounce too (collider_damping 10: undamped 0.65 to 0.44, 0.3 0.41 to 0.23, 1
   0.21 to 0.11), so the user notes' table is at 0, and alone it still cannot stop a soft ball (as
   chunk 1). A pile at internal_damping 3 settles at 2.9-3.2 s with it against 3.7-4.2 s without;
   its sleep time varies between runs (5.5-10.7 s, with or without). Cost: within noise at 0.7K,
   2.2K and 4.9K vertices (a resting ball, the gate off, 10 against 0), as a solver setting and
   again per body.

**Exit**: met. A soft ball (up to about 100 kPa) lands without bouncing at internal_damping 3
from every drop height tried, and bounces a chosen amount below that (0.1-1, the user notes'
table, within a few hundredths across heights and stiffness up to 100 kPa); boxes and stiffer
bodies also need `collider_damping` 10 (30 for the Rubber preset at internal_damping 10), or
`collider_stiffness` 1e5. Damped bodies settle and sleep sooner (the ball 1-3 s instead of never;
a pile 5.5 s at 3, never undamped). With the damping off nothing changes (golden and kernel
checks, the character's measures as in Phase 10). The material damping costs 2.5 % of a tick on
the GPU at its worst, the contact damping nothing measurable.

**Status**: complete. Manual checklist signed off 2026-12-28 (`docs/manual-tests/phase11.md`). Exit
met: internal_damping 3 stops a soft body bouncing, and stiff bodies also take collider_damping 10.

## Later: re-placing a garment that has crossed the body

Done in Phase 9 (chunk 1: re-placed from the start state as the collider blends from its rest
pose, not from a binding to the moving surface). The original notes: a garment the solver has thrown to the wrong
side of a surface (inside a body part, through the other layer or itself) never comes back: the
contact energy pushes it further in, and it jitters there, holding the body's DAT copies back, long
after the motion that caused it has stopped (Phase 7's diagnosis, Phase 8's jog). Bursts that leave
the cloth on the right side settle by themselves (the jog's surviving runs). Left crossed, the
garment looks worse than one that visibly jumps back, so:
- A switch on the garment (or its body group), on by default: when it has stayed crossed for a
  while (crossings above 0 for a second or two, or `max_speed` high after the body has slowed),
  re-place it from its rest shape on the current pose, as `NedoCharacter.restart()` does by hand.
- The check reads positions back from the GPU, so it runs every second or so, not every tick; a
  GPU-side count would avoid the read back.
- To decide: whether to re-place only the crossed region or the whole garment, how to pose a
  garment modelled on the bind pose onto the current pose without crossing again (skin it with the
  body's nearest bones, then let it settle), and a signal for the game (to hide the jump, or count
  it).
- Tests: a garment forced inside a body part comes back out within the set time and stays out;
  with the switch off it is left alone.

## Later: inelastic contact, compression and fracture

Inelastic contact is taken up in Phase 11, as a damping of soft bodies' material (a contact damper
cannot stop a soft ball bouncing: Phase 11 chunk 1); compression and fracture are not scheduled.
Stiff, heavily damped bodies bouncing off the collider's penalty spring (found in Phase 11 chunk 5)
was taken up in chunk 6 as `collider_damping`.
Notes for a future phase. None of it is in upstream's code. Each is a new energy or
a topology change; the learned optimizer only proposes steps on the energy we hand it, so new
energies need no retraining (as tets and stitches showed), though fine-tuning against them becomes
possible with upstream's self-supervised training (see "Upstream sync").
- *Inelastic collisions* (bodies that land without bouncing, or bounce a set amount): implicit
  Euler already loses energy, but the amount depends on the step and iteration count, not on a
  material. A contact damping term (a dissipation potential on the normal velocity of each contact,
  lagged like friction) would give a restitution setting per body or collider. Check first how
  close the convergence gate and sleep already get to "no bounce".
- *Compression (plasticity)*: dents that stay, such as a car body crumpled in a crash. A plastic
  rest state per element: when a triangle's or tet's deformation passes a yield limit, its rest
  shape (`dm_inverse`) moves towards the deformed one, between steps, so the energy stays smooth
  within a step. A car panel is a thin metal shell, so the main case is cloth-like shells with
  plastic bending too (the rest dihedral angle, flat today, follows the bent one past a yield
  angle) and much stiffer materials than cloth; check whether the network converges on them, as it
  did on unseen tets. Volumes (a can, foam) use the tet version; volume loss must stay bounded
  (Stable Neo-Hookean already guards tets near inversion). A damaged shell would drive the
  rendered car body (a render mesh embedded in it, as soft bodies' are in tets).
- *Fracture and tearing*: elements whose strain passes a threshold are removed, or their vertices
  split along the crack. That changes the model, the contact filter and the graph, so it costs a
  rebuild (1-44 ms now, Phase 4 chunk 7; the background rebuild would hide it). New crack faces
  start touching, so the pairs across a fresh crack must be excluded until they separate, like a
  collider that joins DAT across cloth (Phase 4 chunk 5). Render meshes embedded in tets need
  their cut faces generated. Start with cloth tearing (simplest topology), then tets.

## Out of scope

Training our own weights (upstream released its training code on 2026-12-08; see "Upstream sync";
fine-tuning may become useful for new materials), two-way coupling into Jolt rigid bodies (maybe
later).

## Licensing

Upstream NeDO and the DAT code adapted from Newton are Apache-2.0. Ported files keep attribution
headers, and `THIRD_PARTY_NOTICES.md` lists them. The pretrained checkpoint was trained on HOOD /
ContourCraft / VTO data; check those terms before any commercial release.
