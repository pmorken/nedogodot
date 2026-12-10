# Phase 4 manual tests: colliders and interaction

Run each rig from the rig launcher (`project/rigs/rig_launcher.tscn`) unless a step says otherwise.
Mark each step pass or fail; note anything unexpected.

## Chunk 1: network statistics, soft stress pile (`rigs/soft_stress.tscn`)

The network's statistics reduction is wider (about 5% faster on large meshes; the attempt to tile
its matmuls gave nothing, see docs/PLAN.md). The Soft Stress balls now use one self-contact filter
ring, so a crushed bottom ball no longer folds into itself.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Gpu Diagnostics**: Run kernel checks, then Run solver checks. | Every row passes, as in Phase 3 step 45. | |
| 2 | Press **Run GPU benchmark**. | At 100 x 100 the network column is about 0.35 ms (it was about 0.37). | |
| 3 | Open **Soft Stress**, press Up until 64 bodies and watch for 20 s. | Four layers pile up in the tray; intersections 0 and inverted tets 0 throughout (Phase 3 step 54 could show a few). | |
| 4 | Run `python tools/check.py` (editor closed). | Every step ok. | |
