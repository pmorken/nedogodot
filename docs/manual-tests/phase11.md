# Phase 11 manual tests: inelastic contact

## Chunk 1: measure

A measure of how much soft bodies bounce; no change to the solver. Its findings replanned the phase
around damping the soft body's material.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `godot --path project -s res://measure/bounce.gd` (windowed; a few minutes). | 16 rows. The ball from 0.5 m: restitution about 0.65, 0.70, 0.72, a first apex about 214 mm, settle 6.00 s and not asleep. 10 substeps about 0.76, 3 substeps about 0.53; the gate rows within 0.01 of the default; the box about 0.50; cloth on sphere about 0.11. || ✅ |
| 2 | Run `godot --path project -s res://measure/bounce.gd -- "ball 0.5" cpu`. | One row, within about 0.01 of step 1's. || ✅ |
| 3 | Read Phase 11 in `docs/PLAN.md`. | The material damping, its setting and the chunks read as what you chose. || ✅ |
| 4 | Run `python tools/check.py` (editor closed). | Every step ok. || ✅ |

## Chunk 2: CPU term

The material damping on the CPU solver, with unit tests. No node sets it yet (chunk 4), and the GPU
does not apply it yet (chunk 3), so nothing changes in the editor or the rigs.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `bin/nedo_tests.exe --no-intro -tc="*material damping*,*rebound*"` (half a minute). | 6 test cases pass; the rest are reported skipped (the filter selects only these; step 3 runs them all). The message reads about 90 mm undamped, 28 mm at 0.3, below 0 at 3. || ✅ |
| 2 | Read chunk 2 in Phase 11 of `docs/PLAN.md`. | The term, the coefficients and how merged bodies keep them read as planned. || ✅ |
| 3 | Run `python tools/check.py` (editor closed). | Every step ok. || ✅ |

## Chunk 3: GPU term

The material damping on the GPU, checked against the CPU. Still no node sets it (chunk 4), so
nothing changes in the editor or the rigs.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `bin/nedo_tests.exe --no-intro -tc="*material damping*,*damper*,*rebound*"`. | 7 test cases pass (the rest reported skipped). | ✅ |
| 2 | Run `python tools/check.py` (editor closed). | Every step ok; the GPU step includes the kernel checks' new `cloth_gradient/tets, damped` rows. | ✅ |
| 3 | Open `rigs/soft_drop.tscn` and drop the bodies as before. | They bounce and settle as before (the damping is off). | ✅ |
| 4 | Read chunk 3 in Phase 11 of `docs/PLAN.md`. | The design, the checks and the cost read as planned. | ✅ |

## Chunk 4: the setting, the rigs, the user notes

`internal_damping` on `NedoSoftBody3D`, the `soft_bounce` rig, the D key in `soft_drop`, and the
bounce section of the user notes.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | In the editor, select a `NedoSoftBody3D` (e.g. the Body in `rigs/soft_drop.tscn`) and look at the Material group. | `internal_damping` sits after `lame_shift`, 0 by default, with a slider from 0 to 10. Changing the material preset leaves it as it is. | ✅ |
| 2 | Run `rigs/soft_bounce.tscn` (F6, or from the rig launcher). | Five balls fall side by side, below the HUD (which lists one ball, "4 more bodies not listed", and the preset and drop height), each with its label on the floor in front of it; nothing overlaps. From left to right (damping 0, 0.3, 1, 3, 10): the first keeps bouncing high, the second bounces a few times lower, the third hops once, the last two land without bouncing. Once settled the labels read roughly 210, 85, 20, 0 and 0 mm, and every ball but the first shows `asleep` within a few seconds. | ✅ |
| 3 | In `soft_bounce`, press H a few times (drop height 1 m, 0.25 m, back to 0.5 m), then P through the presets. | Each press drops them again. Higher drops bounce higher, but the order stays the same; damping 3 and 10 never bounce visibly. Rubber (stiff) bounces more at the same setting; Gel and Foam less. No ball crumples or passes through the floor. | ✅ |
| 4 | Grab a resting damped ball (damping 3) with the mouse, squash or fling it, and let go. | It moves freely while held, and springs back to its shape slowly without wobbling; the undamped ball wobbles. | ✅ |
| 5 | Run `rigs/soft_drop.tscn` and press D a few times, watching the HUD's soft body line. | `damping` in the HUD steps through 0.00, 0.30, 1.00, 3.00 and back; each press drops the body again, and it bounces less at each step. Tab (other shapes) keeps the setting. | ✅ |
| 6 | Run the other soft rigs (`soft_side_by_side`, `soft_jelly`, `soft_beam`) and `character_walk`. | As before (their damping is 0). | ✅ |
| 7 | Run `python tools/check.py` (editor closed). | Every step ok, including the two new `internal_damping` tests in both the godot and gpu steps. | ✅ |
| 8 | Read "Soft bodies: bounce and internal_damping" at the end of `docs/user-notes.md` and chunk 4 in the plan. | The table and the advice match what you saw in the rigs. | ✅ |

## Chunk 5: exit

The exit's measurements, the stiff-body advice in the user notes, and C (collider stiffness) in
`soft_bounce`.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `rigs/soft_bounce.tscn`, press P twice (Rubber) and let the balls settle. | The damping 3 and 10 balls still hop a few centimetres (labels about 35-50 mm); 10 no better than 3. | ✅ |
| 2 | Press C (the HUD reads collider stiffness 100000). | They drop again; the damping 3 and 10 balls now hop about 12 mm, the others less than before too. Press C again to go back to 10000. | ✅ |
| 3 | Press P back to Soft Rubber, with C at 100000. | The damping 3 and 10 balls land without bouncing (0 mm); nothing passes into the floor. | ✅ |
| 4 | Optional: run `godot --path project -s res://measure/bounce.gd -- pile` (windowed, about a minute). | The undamped pile is still moving at 15 s (settle 15.00s, asleep -); damped 1 and 3 settle in under 5 s and sleep (about 11 s and 5.5 s). | ✅ |
| 5 | Optional: run `godot --path project -s res://measure/character.gd`. | The dance about 21 ms a tick at 8 iterations, all crossings 0, as in Phase 10. | ✅ |
| 6 | Read "Stiff bodies: raise `collider_stiffness` too" in `docs/user-notes.md`, and chunk 5, the exit and the status of Phase 11 in `docs/PLAN.md`. | They match what you saw; the exit is met with the stiffer contact for stiff bodies. | ✅ |

## Chunk 6: contact damping

`collider_damping` (a damper on each collider contact's normal motion), K in `soft_bounce`, the
`contact damped` measure cases.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `rigs/soft_bounce.tscn`, press P twice (Rubber) and let the balls settle. | As in chunk 5: the damping 3 and 10 balls hop a few centimetres (labels about 35-50 mm). | ✅ |
| 2 | Press K (the HUD reads collider damping 10). | They drop again; the damping 3 and 10 balls land without bouncing (0-1 mm); the others bounce much less than in step 1 (the undamped one about 17 mm instead of about 140). Nothing passes into the floor. | ✅ |
| 3 | Press K again (30). | All five 0-7 mm. Press K again to go back to 0. | ✅ |
| 4 | Press P back to Soft Rubber, then K (10). | The damping 3 and 10 balls land as before (0-3 mm); the undamped one now bounces about 85 mm instead of about 210, damping 1 about 6 mm instead of 22. | ✅ |
| 5 | Select a soft body in the editor (e.g. in `rigs/soft_drop.tscn`). | `collider_damping` under Contact, 0 by default, 0-10 on the slider (higher typed in). | ✅ |
| 6 | Optional: run `godot --path project -s res://measure/bounce.gd -- "contact damped"` (windowed, a few minutes). | The 1 MPa ball at internal_damping 3: about 0.20 / 0.14 at collider_damping 1 / 3, no bounce at 10 and 30; the box and Rubber at 3 no bounce at 10; Rubber at 10 about 5 mm at 10 and none at 30; the undamped ball about 0.44. | ✅ |
| 7 | Read "Stiff bodies: damp the contact too" in `docs/user-notes.md`, and chunk 6, the exit and the status of Phase 11 in `docs/PLAN.md`. | They match what you saw. | ✅ |
