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
