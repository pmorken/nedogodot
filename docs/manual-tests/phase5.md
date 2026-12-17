# Phase 5 manual tests: characters

Run each rig from the rig launcher (`project/rigs/rig_launcher.tscn`) unless a step says otherwise.
Mark each step pass or fail; note anything unexpected.

## Chunk 1: deforming mesh colliders (no node yet)

Mesh colliders can now deform every tick (the groundwork for skinned characters). Nothing in the
rigs uses it yet: the skinned collider node and its rig come in chunk 2, so this chunk is checked
through the GPU diagnostics and a measurement.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Gpu Diagnostics** and press Run kernel checks. | Every row passes, including the new `body_planes / deforming meshes`. | ✅ |
| 2 | Press Run solver checks and wait (about a minute). | Every row passes, including the new "deforming mesh ball, adaptive, self-contact". | ✅ |
| 3 | Run `godot --path project -s res://measure/deforming_collider.gd` (windowed, from the repository root). | A table of three rows (about 5K, 20K and 50K triangles). Skinning, refit and upload each well under a millisecond at 5K; the deforming `planes ms` about a third above the rigid one in every row (see the Phase 5 findings in docs/PLAN.md). | ✅ |
| 4 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: NedoSkinnedCollider3D and the skinned arm

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 5 | Open **Skinned Arm**. | A skin-coloured arm sticks out from the shoulder at the origin, inside a blue sleeve pinned at the shoulder. The arm bends at the elbow (to 130 degrees every 4 s), twists its forearm and raises a little; the sleeve slides over it and hangs from it. The HUD shows 1 collider and 0 self-intersections. | ✅ |
| 6 | Watch a few bends from several sides (orbit with the right mouse button). | The sleeve bunches in the crook of the elbow and stays on the outside of the arm along the upper arm and forearm. In the crease itself, at full bend, a little cloth may be pinched inside (the skinned tube folds into itself there; see the Phase 5 findings). | ✅ |
| 7 | Press X (collider off), wait, then X again. | Off: the sleeve falls through the arm and hangs from its pins. On again: the arm pushes out the cloth that is not trapped across it (some may stay inside; it is not in DAT yet). Press Space to start over. | ✅ |
| 8 | Press C a few times (animation cut: the pose jumps half a cycle and the collider resets). | The arm jumps; the sleeve is not flung along with it (it may end up partly inside the arm and is pushed out over the next ticks). | ✅ |
| 9 | Press S for speed x2, then B (CPU backend), then B again. | Same behaviour at double speed (at x2 a fast elbow may poke through: no DAT yet) and on both backends; no errors in the output. | ✅ |
| 10 | In the editor, add a NedoSkinnedCollider3D to a new scene without setting mesh_instance. | A warning icon on the node: "Set mesh_instance to a skinned MeshInstance3D...". | ✅ |
| 11 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
