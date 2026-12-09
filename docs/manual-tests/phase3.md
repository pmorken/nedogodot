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
