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
