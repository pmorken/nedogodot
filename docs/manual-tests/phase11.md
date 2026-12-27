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
