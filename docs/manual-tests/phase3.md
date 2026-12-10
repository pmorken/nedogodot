# Phase 3 manual tests: volumetric soft bodies

Phase 3 lands in chunks (see `docs/PLAN.md`). Each chunk adds its section here, and the phase is
signed off once every section passes.

**Build first:** `python -m SCons` from the repo root, with the Godot editor closed (it locks the
extension DLL). If the editor stays open, use Project > Reload Current Project after building.

## Chunk 1: tet model, Stable Neo-Hookean energy, generated meshes (`rigs/tet_inspector.tscn`)

The solver cannot step tets yet (chunk 2); this rig shows the meshes and the energy the solver
will use. Orbit with the right mouse button, zoom with the wheel.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Tet Inspector** from the rig launcher. | A smooth, lit cream ball. The HUD reads "ball, 6 cells across: 343 vertices (218 on the surface), 1296 tets, 432 surface faces"; volume about -2.8% of the exact sphere; elastic energy 0.000 J and largest vertex force 0.00 N. | ✅ |
| 2 | Press Right four times (explode 40%). | Every tet shrinks towards its centre, showing a lattice of small, near-white tetrahedra through the whole ball (inside too, not only a shell). No dark or inside-out (black) faces. | ✅ |
| 3 | Press Up a few times (8, 10, 12 cells), then Down back to 6. | The resolution steps by 2 (the ball needs an even count). Counts grow; the volume error shrinks (about -1.6% at 8, -0.7% at 12); "tet volumes" stays within a factor of about 1.4 (e.g. 3.6 .. 5.1 cm^3 at 8). | ✅ |
| 4 | Press Tab (box), with explode still on. | A 30 cm cube, 6 cells across, of identical tets (all white); volume exactly 0.02700 m^3 (+0.0%), mass 27.00 kg; all tet volumes equal. Left back to 0% explode shows a plain lit cube. | ✅ |
| 5 | Press Tab back to the ball, Left to 0% explode, then Q twice (squash 10%). | The ball flattens vertically from its bottom. Energy about 14.7 J (at 6 cells, medium material); the largest vertex force is non-zero. | ✅ |
| 6 | Press Q twice more (20%), then A four times (0%). | Energy about 59 J at 20% (four times the 10% value: quadratic for small squashes); back at 0% it is 0.000 J again. | ✅ |
| 7 | At 20% squash, press M (stiff), M (soft), M (medium). | Stiff (300 kPa): about 177 J, three times the medium value; soft gel (30 kPa, Poisson 0.45): about 31 J. The mu / lambda line updates each time. | ✅ |
| 8 | Run `python tools/check.py`. | Every step ok (the unit step includes the new tet golden tests against upstream). | ✅ |

## Chunk 2: the CPU solver on tets (`rigs/soft_lab.tscn`)

`NedoTetDemo` runs the CPU solver on preset scenes; the node comes in chunk 3. The ball scenes run
slower than real time on the CPU (the HUD shows the factor; the GPU port is chunk 5). Keys 1-6 pick
the scene; the HUD shows counts, timing, contacts, intersections and inverted tets.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 9 | Open **Soft Lab**. Scene 3 (ball_drop) starts: a 30 cm peach ball drops from 50 cm onto the grey floor. | It falls, hits the floor and bounces a few times (an elastic ball: the first bounce rises roughly 15-20 cm), visibly squashing at each impact, then rests on the floor without sinking into it. HUD: about 40% of real time, intersections 0, inverted tets 0, smallest volume never below about 80%. | ✅ |
| 10 | Press Up twice (resolution 10) and watch the drop again. | The same motion with a smoother ball (1331 vertices); slower (roughly 10-15% of real time). Down twice returns to 6. | ✅ |
| 11 | Press ] twice (E x4 = 400 kPa), then [ four times (25 kPa). | Stiffer: smaller squash, bouncier. Softer: a jelly-like ball that squashes deeply on impact and wobbles, but never inverts (inverted tets 0) or goes through the floor. | ✅ |
| 12 | Press 1 (beam_stiffness). | A 40 cm square beam (yellow with red bands) pinned at its left end droops: the soft yellow bands bend, the stiff red ones stay straight. It sways and settles within about 3 s, at about real time; intersections 0, inverted tets 0. | ✅ |
| 13 | Press 2 (beam_mass). | The beam hangs from its top end; the heavy red bands stretch the light yellow ones below them. It bounces briefly and settles. | ✅ |
| 14 | Press 4 (flat_recover). | A ball flattened into a disc pops back into a ball within about half a second and stays still (no gravity). The HUD's inverted tets drop to 0 and the smallest volume returns to about 100%. | ✅ |
| 15 | Press 5 (jitter_recover). | A ball whose vertices start scrambled (rough, partly inside out: inverted tets in the hundreds for the first frame) smooths back into a round ball within about 0.2 s. | ✅ |
| 16 | Press 6 (hanging). | A 20 cm column pinned at the top stretches slightly and settles; after about 2 s the HUD reads a bottom stretch of about 9.8 mm against theory 9.81 mm. | ✅ |
| 17 | Press P, wait, press P. | The simulation freezes and resumes; the real-time percentage is not dragged down by the pause. | ✅ |
| 18 | Run `python tools/check.py`. | Every step ok (the unit step includes golden steps of upstream's beam scenes and a tet drop). | ✅ |

## Chunk 3: NedoSoftBody3D and NedoTetMesh (`rigs/soft_drop.tscn`, `rigs/soft_beam.tscn`)

Soft bodies run on the CPU for now (`backend` defaults to CPU; the GPU path is chunk 5). The HUD
lists every body, with a line for tets, inverted tets and material.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 19 | In the editor, open `rigs/soft_drop.tscn` and select **Body**. | The viewport shows a tilted orange ball at 55 cm. The inspector shows a NedoSoftBody3D section with Shape (shape Ball, radius 0.15, resolution 6, surface material), Material (preset Soft Rubber, E 100000, Poisson 0.4, density 1000, lame shift on, friction), and below them the shared Solver / Contact / Pins groups (time step 0.0033, collider stiffness 10000). | ✅ |
| 20 | Still in the editor, set Shape to Box, change size and resolution, then back to Ball and resolution 4. | The viewport preview follows each change (a box, then a coarser ball); only the properties of the current shape are shown (size for Box, radius for Ball). Revert the scene without saving. | ✅ |
| 21 | Run the scene (F6) or open **Soft Drop** from the launcher. | The ball falls, bounces and comes to rest on the floor without visibly sinking into it. HUD: Body [CPU, ...], 343 verts, 1296 tets, inverted 0, intersections 0; about 20-25 FPS on the CPU. | ✅ |
| 22 | Press 1, then Space; then 3 and Space. | 30 kPa: the ball squashes deeply on impact and wobbles; 300 kPa: it barely deforms and bounces higher. The HUD's E follows (30 / 300 kPa); inverted tets stay 0. | ✅ |
| 23 | Press 4 (Gel), then Space. | E 15 kPa, Poisson 0.45: a jelly ball that sags visibly while resting and jiggles; it does not collapse or invert. | ✅ |
| 24 | Press Tab four times, waiting for each shape to land: box, torus (.msh), torus (.node / .ele), bracket (.json). | Each drops and rests on the floor. The two tori behave the same (1920 tets each: the same mesh from two file formats). The L-shaped bracket lands without its inner corner folding into itself. Intersections 0, inverted 0 throughout. | ✅ |
| 25 | Press B. | The HUD stays [CPU]; the Output shows once that the GPU backend is unavailable for this body type (expected until chunk 5). | ✅ |
| 26 | Open **Soft Beam**. | Two banded beams (yellow and red): left, a cantilever pinned to a grey support droops at its soft yellow bands; right, a beam hangs from a support, its heavy red bands stretching the light yellow ones. Both settle within about 3 s at full frame rate (2 substeps, time step 1/120 s); intersections 0, inverted 0. | ✅ |
| 27 | Press [ twice (band stiffness ratio 1), then ] three times (1000). | Ratio 1: the cantilever is uniformly soft and droops in a smooth curve. Ratio 1000: the stiff red bands stay straight and it bends only at the yellow bands, like a chain. | ✅ |
| 28 | In the FileSystem dock, right-click `rigs/assets/tet` > New Resource > NedoTetMesh and save it as `torus_mesh.tres` (Godot saves resources only as `.tres` / `.res`). Then, in the inspector, click the Source File field and pick `torus.msh`. | The resource's vertices (600) and tets (7680 indices) fill in. Assign it to a new NedoSoftBody3D (shape Tet Mesh) in a test scene: the torus shows in the viewport. Discard the test files afterwards. | ✅ |
| 29 | Open **Cloth Drop Sphere** and the other cloth rigs briefly. | Cloth behaves as before (the shared base class was extracted from NedoCloth3D); the HUD looks as before. | ✅ |
| 30 | Run `python tools/check.py`. | Every step ok. | ✅ |

## Chunk 4: embedded meshes (`rigs/soft_recover.tscn`, `rigs/soft_jelly.tscn`)

A soft body made from any closed mesh: the mesh is voxelised into tets, the tets' boundary is
fitted onto the surface, and the mesh is drawn embedded in them. Still CPU only.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 31 | In the editor: Scene > New Scene > Other Node > NedoSoftBody3D. Set Shape to Mesh and Source Mesh to New TorusMesh. | The viewport shows an orange torus. The Shape group shows source mesh, resolution, fit surface and show tets (no size, radius or tet mesh). | ✅ |
| 32 | Turn Show Tets on, then off. Then open the TorusMesh and change its inner radius. | On: a lumpy voxel version of the torus (the tets); off: the smooth torus again. The preview follows the radius change. Close the scene without saving. | ✅ |
| 33 | Open **Soft Recover**. | Four gel bodies (orange torus, blue capsule lying down, green sphere, pink prism) drop, bounce softly and rest on the floor. They look like the original meshes (smooth shading; the prism keeps sharp edges), not like voxels. HUD: inverted 0, intersections 0 for all; roughly 10-20 FPS on the CPU. | ✅ |
| 34 | Press F. | Each body is squashed flat and wide, then springs back to its shape within about a second, with a small hop; they stay apart. | ✅ |
| 35 | Press J (several times, waiting in between). | Each body is twisted and warped, then untwists back to its shape. Inverted 0 and intersections 0 throughout. | ✅ |
| 36 | Press T, F, then T again. | T shows the tets (blocky, roughly fitting each shape) and the motion carries on without a jump; the second T returns to the meshes. | ✅ |
| 37 | Open **Soft Jelly**, press Space a few times. | Three translucent puddings on a plate: red 5 kPa, orange 15 kPa (Gel), green 50 kPa. Each push makes them wobble: red widest and slowest, green least and fastest; they settle after a few seconds and their bases stay on the plate. | ✅ |
| 38 | Press S, watch, press S again. | Continuous shaking: the puddings sway and jiggle; highlights slide over the moving surfaces and the edge between top and side stays sharp. S again: they settle. T shows the tets, R resets. | ✅ |
| 39 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 5: soft bodies on the GPU (`rigs/soft_recover.tscn`, `rigs/soft_jelly.tscn`, `rigs/soft_drop.tscn`)

Soft bodies now run on the GPU by default (like cloth); B switches a rig between GPU and CPU.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 40 | Open **Soft Recover**. | Every HUD line says `[GPU, ...]` with a GPU time of roughly 7-8 ms per tick per body. The bodies drop and rest as on the CPU: smooth shading, the prism's sharp edges, inverted 0 and intersections 0. About 25-35 FPS (on the CPU it was 7-11). | ✅ |
| 41 | Press F, then J (wait in between), then T, then T again. | Same as steps 34-36: flattened bodies spring back within a second, twisted ones untwist, T shows the tets and back. Inverted 0 and intersections 0 throughout. | ✅ |
| 42 | Press B, wait, press B again. | B switches every body to the CPU (HUD `[CPU, ...]`, lower FPS) and back to the GPU; the bodies carry on where they were, without a jump or a flash of the wrong shape. | ✅ |
| 43 | Open **Soft Jelly**, press Space, then S, then S again. | As steps 37-38, on the GPU: translucent puddings wobble on the plate, highlights slide over them, bases stay on the plate. | ✅ |
| 44 | Open **Soft Drop**; press Tab through the shapes (ball, box, torus .msh, torus .node, bracket .json), then 4. | Each body drops and rests on the GPU; lighting is right (lit from the same side as the floor, no inside-out or black faces); the bracket lands without folding into itself. Intersections 0, inverted 0. | ✅ |
| 45 | Open **Gpu Diagnostics**: Run GPU kernel checks, then Run solver checks. | Every row passes, including `cloth_gradient/tets`, `detect_contacts/tet surfaces` and the three `soft balls` solver rows (8 solver checks in all). | ✅ |
| 46 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 6: shared solvers, soft stress rig, side by side, benchmark (`rigs/soft_stress.tscn`, `rigs/soft_side_by_side.tscn`)

Soft bodies with the same settings now share one solver: on the GPU a group costs about as much as
one body, and its bodies collide with each other. `NedoSoftBody3D.share_solver = false` keeps a body
on its own (the beam rig does, to match upstream). The HUD adds "(solver shared by N bodies)"; the
times and contacts on such a line are the whole group's. New rigs: **Soft Stress** and **Soft Side
By Side**; Gpu Diagnostics has a **Run soft body benchmark** button.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 47 | Open **Soft Recover**. | All four HUD lines say `[GPU, ...]` and "(solver shared by 4 bodies)", each with the same GPU time of about 8 ms per tick (before: about 8 ms per body). Intersections 0, inverted 0. | ✅ |
| 48 | Press F, wait, press J. | As steps 34-35. Flattened bodies now push each other apart when they spring back instead of passing through each other. Inverted 0 and intersections 0. | ✅ |
| 49 | Press B, wait, press B again. | Every body switches to the CPU (still shared by 4, much lower FPS) and back to the GPU, carrying on where it was, without a jump. | ✅ |
| 50 | Open **Soft Jelly**, press Space and S, then S again. | As step 43; the HUD says "(solver shared by 3 bodies)" and the puddings still wobble differently (red widest, green least): sharing keeps each pudding's stiffness. | ✅ |
| 51 | Open **Soft Beam**. | Two HUD lines without "shared": the beams run on their own solvers, as upstream. About 2 ms of GPU time per tick each. | ✅ |
| 52 | Open **Soft Stress**. | Four coloured balls (resolution 4) drop into a grey tray and come to rest touching each other without passing through. The info says "4 bodies ... in 1 solver", about 8 ms per tick (blue line), well under the red line. | ✅ |
| 53 | Press Up until 16 bodies, then 32. | 16: a 4 x 4 layer, about 12 ms per tick; 32: two layers, the upper one landing on the lower, about 17 ms. Still 1 solver; intersections 0, inverted 0. | ✅ |
| 54 | Press Up once more (64 bodies), watch, then Down back to 16. | Four layers piling up; much slower (about 70 ms per tick, 10-15 FPS; expected). Intersections should stay 0 (a coarse ball crushed under three layers can rarely fold; note it if it happens). Back at 16 it is fast again. | ✅ |
| 55 | Press G at 16 bodies, wait, press G again. | Separate: "16 solvers", about 120 ms per tick (the blue line off the top), and the balls fall through each other into one heap. Shared again: "1 solver" and fast. | ✅ |
| 56 | Press Right (resolution 6), then B, wait, B again. | Finer balls drop again. On the CPU the time per tick is far higher; back on the GPU it is low; the balls carry on without a jump. | ✅ |
| 57 | Press L, wait about 5 s, press L again. | The Output prints "soft stress log written: ..."; the file has a header and a row per frame (time, backend, shared, bodies, solvers, vertices, ms). | ✅ |
| 58 | Open **Soft Side By Side**, watch, then press Space, then B. | Two tilted squishy balls (red CPU left, blue GPU right) drop from 0.5 m, bounce and settle alike but not identically; 0 intersections. Space drops both again; B swaps the labels and both carry on. | ✅ |
| 59 | Open **Gpu Diagnostics**, press **Run soft body benchmark** (about 30 s). | A table of 1, 4 and 16 balls, shared and separate, dropped and resting. Shared rows grow slowly with the count (about 14, 16 and 31 ms dropped); separate rows grow with it (about 35 and 130 ms). A line of GPU ms per substep for 16 shared balls (network the largest). The header names the CSV file the rows went to. | ✅ |
| 60 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Sign-off

Tester: project owner  Date: 2026-12-10  Build (commit): f880589  Notes: All 60 steps passed.
