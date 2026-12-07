# Phase 1 manual tests: CPU solver and NedoCloth3D

**Build first:** `python -m SCons` from the repo root. Open `project/` in Godot 4.7 and press F5.
Every rig has a HUD showing vertices, substeps × iterations, frame time, contact pairs (VT/EE),
detections, truncated vertices, colliders, and the **self-intersection count**, which must stay 0.
Esc returns to the launcher and R restarts the rig.

> The CPU backend is slower than real time on heavier rigs. Physics is capped at one tick per frame
> (`max_physics_steps_per_frame=1`), so slow rigs run in slow motion rather than stuttering. Real time
> comes with the GPU backend in Phase 2.

## Launcher

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run the project (F5). | The launcher lists Cloth Drop Sphere, Cloth Hanging, Cloth Layers, Cloth Self Fold and Phase0 Diagnostics. | ✅ |

## Cloth Drop Sphere (`rigs/cloth_drop_sphere.tscn`)

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 2 | Open the rig and watch for about 10 s. | The blue sheet falls, drapes over the orange sphere, its edges reach the floor, and it settles into folds. It rests on the surfaces, never inside them. | ✅ |
| 3 | Watch the HUD throughout. | "intersections 0" and "max self-intersections seen: 0" the whole time. VT/EE contact counts rise once folds form. | ✅ |
| 4 | Press Space twice. | The simulation pauses and resumes. | ✅ |
| 5 | Press I to restart the drop with 4 iterations, then press I again for 12 (a third press returns to the default 6). The HUD's "substeps × iterations" shows the current count. | Each version drapes without intersections. The 4-iteration version may look slightly stretchier or bouncier. The frame time scales with the iteration count. (R reloads the scene, which restores the default of 6 iterations.) | ✅ |
| 6 | Record "frame ms" and "ms/step" in the table below. | | ✅ |

## Cloth Hanging (`rigs/cloth_hanging.tscn`)

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 7 | Open the rig and watch for 10 s. | The red sheet hangs from its two top corners, sags into a catenary with vertical folds, and comes to rest without jittering. | ✅ |
| 8 | Press W. Wait 5 s, then press W again. | Gusty wind billows the sheet towards +Z. When the wind turns off, it swings back and settles. | ✅ |
| 9 | Hold the arrow keys, then PgUp/PgDn. | The pinned corners move with the node and the sheet trails and swings behind them. A quick back-and-forth doesn't make it explode or tangle. | ✅ |
| 10 | Press C and watch two capsule swings. | The blue capsule sweeps through the sheet, pushes it aside, and the sheet slides off. The capsule doesn't tunnel through the cloth at this speed. Intersections stay 0. | ✅ |

## Cloth Self Fold (`rigs/cloth_self_fold.tscn`)

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 11 | Open the rig and watch for 10 s. | The tall green sheet buckles as it lands and piles into stacked folds on the floor. "truncated" is above 0 while it collapses (DAT is working). Intersections stay 0. | ✅ |
| 12 | Press R and immediately T (self-collision off). Watch it collapse. | Folds now pass through each other and the HUD intersection count rises above 0. This shows what self-collision prevents. | ✅ |
| 13 | Press T again (back on). | Existing intersections aren't undone, because DAT assumes an intersection-free start. Press R for a clean run with self-collision on. | ✅ |

## Cloth Layers (`rigs/cloth_layers.tscn`)

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 14 | Open the rig and watch for 15 s. | Three layers (red bottom, yellow middle, blue top) drape over the sphere and keep their order. No colour shows through another layer, and intersections stay 0. | ✅ |

## Editor

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 15 | Open `rigs/cloth_drop_sphere.tscn` in the editor and select **Cloth**. | The viewport shows the flat plane at y = 0.6. The inspector has Pins, Material, Solver and Contact groups with sensible defaults (iterations 6, self_contact_filter_rings 1). | ✅ |
| 16 | Clear **cloth_mesh** on the Cloth node. | A configuration warning icon appears on the node. Undo (Ctrl+Z) restores the mesh and the preview. | ✅ |
| 17 | Create a new 3D scene and save it outside `rigs/` (for example `res://scratch/test.tscn`). Add a NedoCloth3D, set **cloth_mesh** to a new PlaneMesh (subdivide width/depth 10), and add a Camera3D at (0, 0, 3), which looks down −Z at the sheet. Run it with **Run Current Scene** (F6). | The inspector shows **cloth_mesh** but not the inherited **mesh**. The sheet appears and falls freely out of view (there are no colliders), with no errors in the Output panel. | ✅ |

## Reference numbers (dev machine: Core Ultra 9 285K, debug build, CPU backend)

| Rig | Vertices | Iterations | ms/step (headless) | Frame ms at 5 substeps (HUD) |
|-----|----------|------------|--------------------|------------------------------|
| Cloth Hanging | 441 | 6 | 3.8 | 21 |
| Cloth Drop Sphere | 529 | 6 | 4.8 | 17 |
| Cloth Self Fold | 435 | 8 | 8.9 | 65 |
| Cloth Layers | 507 | 8 | 14 | 73 |

## Sign-off

Tester: project owner  Date: 2026-12-07  Build (commit): 0a859e3  Notes: All 17 steps passed. Step 10: pushing the pinned corners into the capsule lets it show through the stretched cloth. This is expected, because collider contact is per vertex and pins override it; face/edge contact and compliant pins are planned for Phase 4.
