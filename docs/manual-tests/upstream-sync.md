# Upstream sync manual tests (branch `upstream-sync`)

The upstream submodule moves to 5f9e94f (training-code release): the optimizer's stored step size
is capped at DAT's budget, and a second pretrained checkpoint (2026-12-08) ships and can be
switched with W in every rig. See `docs/PLAN.md`, "Upstream sync".

**Build first:** `python -m SCons` from the repo root, with the Godot editor closed.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open Gpu Diagnostics; press **Run kernel checks**, then **Run solver checks**. | Everything **pass**. The network rows now say "warm history, capped". | ✅ |
| 2 | Open **Cloth Drop Sphere**. | The HUD line for each cloth reads `[GPU, 2026-12-05]`; the help line mentions "W: weights". The cloth drapes as before, intersections 0. | ✅ |
| 3 | While the cloth falls, press **W**. | The HUD changes to `2026-12-08`; the cloth continues from where it was, without a jump or restart. | ✅ |
| 4 | Press **R** (restart), then **W** before the drop, and watch it drape; press R and compare with 2026-12-05. | Both drape plausibly over the sphere with 0 intersections. Small differences in the folds are expected. | ✅ |
| 5 | Open **Cloth Layers**; press W a few times while the layers settle. | Both weights keep the layers apart (intersections 0); the switch never resets the scene. | ✅ |
| 6 | Press **B** with 2026-12-08 active, then W. | Backend and weights switch independently; the HUD shows both, e.g. `[CPU, 2026-12-08]`. | ✅ |
| 7 | Open **Stress**, Up to 55 x 55, wait until settled; note the blue line; press W and wait again. | Both settle to a few ms per tick with 0 intersections (the two checkpoints may differ slightly). | ✅ |
| 8 | In the editor, select a NedoCloth3D and look at **Weights Path**. | The file picker offers both `.nedow` files. | ✅ |
| 9 | Run `python tools/check.py`. | Every step ok. | ✅ |

## Sign-off

Tester: project owner  Date: 2026-12-09  Build (commit): 970af8b  Notes: All 9 steps passed.
