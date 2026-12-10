# Phase 4 manual tests: colliders and interaction

Run each rig from the rig launcher (`project/rigs/rig_launcher.tscn`) unless a step says otherwise.
Mark each step pass or fail; note anything unexpected.

## Chunk 1: network statistics, soft stress pile (`rigs/soft_stress.tscn`)

The network's statistics reduction is wider (about 5% faster on large meshes; the attempt to tile
its matmuls gave nothing, see docs/PLAN.md). The Soft Stress balls now use one self-contact filter
ring, so a crushed bottom ball no longer folds into itself. Coarse (resolution-4) balls resting on
each other keep a few inverted tets (a mesh limitation, see docs/PLAN.md), so the pile is checked
at resolution 6.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Gpu Diagnostics**: Run kernel checks, then Run solver checks. | Every row passes, as in Phase 3 step 45. | ✅ |
| 2 | Press **Run GPU benchmark**. | At 100 x 100 the network column is about 0.35 ms (it was about 0.37). | ✅ |
| 3 | Open **Soft Stress**, press Right once (resolution 6), then Up until 64 bodies, and watch for 20 s. | Four layers pile up in the tray; intersections 0 throughout. Inverted tets 0 once the balls rest (one may flash briefly as a layer lands). About 75-80 ms per tick (slow; expected). At resolution 4 (Left) a few inverted tets stay in the pile: expected, see the chunk notes. | ✅ |
| 4 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: mesh colliders (`rigs/rotating_sphere_layers.tscn`)

`ConcavePolygonShape3D` and `ConvexPolygonShape3D` now work as colliders for cloth and soft bodies
(static or moved through their node), as upstream's body meshes do. Only colliders near a body are
included each tick, and vertices far from a mesh skip the search. New rig **Rotating Sphere Layers**
(upstream's sphere scene).

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 5 | Open **Rotating Sphere Layers** and watch for 6 s. | Five coloured layers (51 x 51 each, 13,005 vertices) drop onto a striped sphere and settle (2 s). The sphere turns once (2 s): the cloth on top turns most of the way with it, the hanging skirts swing and wrap; then everything holds. Nothing passes through the sphere or another layer; the HUD shows 0 intersections. About 80 ms per tick, 11-12 FPS (slow; expected, see the PLAN findings). | |
| 6 | Press Down twice (15 x 15), then Space; then B, Space. | The same motion with coarser layers, much faster. On the CPU (B) it behaves alike. | |
| 7 | In the editor: a new 3D scene with a MeshInstance3D holding a TorusMesh (Mesh menu > Create Trimesh Static Body), and a NedoCloth3D above it (Cloth Mesh: a PlaneMesh of size 1.5 x 1.5 with 30 x 30 subdivisions, position y = 0.6). Run the scene (F6). | The cloth falls onto the torus, drapes over the ring and sags into its hole without passing through. | |
| 8 | Delete the static body; on the MeshInstance3D use Mesh > Create Single Convex Collision Sibling instead, and run again. | The cloth now lies on the torus's convex hull: flat across the hole, draped over the outside. | |
| 9 | Open **Gpu Diagnostics** and press Run kernel checks. | Every row passes, including the new `body_planes / mesh colliders`. | |
| 10 | Run `python tools/check.py` (editor closed). | Every step ok. | |
