# Phase 0 manual tests: foundations

**Rig:** `project/rigs/phase0_diagnostics.tscn` (open the project, press F5, choose
"Phase0 Diagnostics" in the launcher). **Build first:** `python -m SCons` from the repo root.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open `project/` in the Godot 4.7 editor. | No errors in the Output panel about `nedogodot.gdextension` or missing DLLs. | ✅ |
| 2 | In the editor, use *Create New Node* and search "Nedo". | `NedoDiagnostics` doesn't appear (it's a RefCounted, not a Node). Open *Help → Search Help* for "NedoDiagnostics" and the class docs page lists `load_weights`, `benchmark_network`, `benchmark_cloth_gradient`. | ✅ |
| 3 | Run the project (F5). | The rig launcher lists "Phase0 Diagnostics". | ✅ |
| 4 | Open the rig. | The first line shows the version (`0.1.0-dev`) and upstream commit (`df8f894`). Next comes a green **Weights OK: 113574 parameters, width 96, depth 1**. | ✅ |
| 5 | Click **Reload weights**. | The green "Weights OK" line appears again. Nothing is printed to the Godot error log. | ✅ |
| 6 | Click **Run CPU benchmark**. | A table with 4 rows (16², 32², 55², 100²) fills in gradually while the UI stays responsive between rows. The network column grows roughly linearly with vertex count. The gradient column is 100× or more smaller than the network column. | ✅ |
| 7 | Read the "est. ms/frame" column. | The 16x16 row may be green. The 55x55 (~3K vertex) row is far above the 16.7 ms budget. This is expected: it shows why Phase 2 (GPU) is needed. Record the numbers below. | ✅ |
| 8 | Press **Esc**. | Returns to the launcher. | ✅ |
| 9 | *Corruption check:* copy `addons/nedogodot/weights/nedo_2026-12-05.nedow` to a temp name, flip one byte in the middle with a hex editor, and point `WEIGHTS` in `phase0_diagnostics.gd` at the copy. Run the rig. | A red **Weights FAILED: tensor archive: checksum mismatch (file is corrupt)**. No crash. Revert the script change afterwards. | ✅ |
| 10 | *Hot reload:* with the editor open, rebuild with `python -m SCons` after changing `kVersion` in `src/core/version.h`. | The editor reloads the extension (Output: "Reloading extension"). Re-running the rig shows the new version. Revert afterwards. | ✅ |

## Reference numbers (dev machine: Core Ultra 9 285K, debug build, single thread)

| Grid | Vertices | Network ms/iter | Gradient ms | Est. ms/frame (25 iters) |
|------|----------|-----------------|-------------|--------------------------|
| 16×16 | 256 | 7.5 | 0.04 | 185.3 |
| 32×32 | 1024 | 29.8 | 0.16 | 739.5 |
| 55×55 | 3025 | 93.7 | 0.50 | 2194.1 |
| 100×100 | 10000 | 287.48 | 1.70 | 7229.4 |

## Sign-off

Tester: project owner  Date: 2026-12-07  Build (commit): 9b26df0  Notes: all 10 steps passed.
