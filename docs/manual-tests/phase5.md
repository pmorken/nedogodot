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
