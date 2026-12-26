# Phase 9 manual tests: robust fast motion

Run the rigs from the rig launcher (`project/rigs/rig_launcher.tscn`, F6 with it open, or run the
project). Mark each step pass or fail; note anything unexpected.

## Chunk 1: recovery

A garment that stays crossed with the body for a second is now put back: it returns to its modelled
shape and re-fits as the body's collision shape blends from the T-pose to the live pose over a
second, while the character keeps moving. Close and reopen the editor first so the rebuilt
extension is loaded.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and watch the dance, idle and walk (**A**) for a minute each. | As in Phase 8: counts 0, held 0. A third status line reads "Recovery on, garments re-placed 0 times" throughout. GPU as before (dance about 26 ms). | ✅ |
| 2 | Press **A** until the jog and watch for a minute. | The jog still crosses the body each stride. When the garments are thrown inside the body and stay there, within about a second they jump back to their modelled shape and re-fit onto the body over a second (the re-placed count goes up); in between, the jog may blow them off again. The frame rate drops while body parts are held. | ✅ |
| 3 | Press **R** (recovery off) and **Space** (dress again), and watch the jog for half a minute. | "Recovery off": once the garments are inside the body they stay there, jittering, and the count stays where it was. | ✅ |
| 4 | Press **R** (on) again. | Within a couple of seconds the garments are re-placed (if they were still crossed) and re-fit. | ✅ |
| 5 | Press **A** to the dance; grab the dress and drag it back through the body and hold it there for two seconds, then let go. | Held through the body for over a second, the dress is let go of and re-placed (it jumps back on and re-fits; the count goes up). The counts return to 0. | ✅ |
| 6 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: the jog

The jog's blow-ups came from a contact bug, not from the held thigh: where the jog bends the neck
forward, a vest-collar vertex well off the body was taken to be deep inside it and thrown, and the
whole of both garments with it. Body parts now only push cloth out. The jog also runs at 10
substeps (5 iterations) instead of 5, which shortens the moments the legs pass through the hem.
Close and reopen the editor first so the rebuilt extension is loaded.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress**; watch the dance, idle and walk (**A**) for a minute each. | As before: counts 0, held 0, no re-place. The status line now starts with "5 substeps x 8 iterations". GPU about 25, 20 and 26 ms. | ✅ |
| 2 | Press **A** to the jog and watch for two minutes. | No "beyond the solver's limit" label; "10 substeps x 5 iterations". The garments stay on and swing with the stride. Now and then, for a tick or two, a leg pokes through the hem (body crossings above 0, held 1), gone by the next update. No re-place (the count stays 0). GPU about 50 ms, with spikes. | ✅ |
| 3 | Press **S** twice (x2.0) on the jog and watch for half a minute. | The legs pass through the hem more often (about every third update shows body crossings, held 1-2) and the frame rate drops, but the garments stay on and nothing is re-placed. Press **S** again to return to x1.0. | ✅ |
| 4 | Press **R** (recovery off), **Space** (dress again) and watch the jog for a minute. | As in step 2: it no longer depends on recovery. | ✅ |
| 5 | Press **A** back to the dance. | The status line returns to "5 substeps x 8 iterations"; the dance as in step 1. | ✅ |
| 6 | Open **Character Walk** and watch for half a minute. | As in Phase 8: it walks round its circle, the garments stay on, counts 0, held 0; GPU about 29-36 ms. | ✅ |
| 7 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 3: exit

No code changes: the exit is met by chunk 2's measurements, and the user notes say recovery is a
safety net the rig's animations never set off.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and watch each animation (**A**) for two minutes; the dance also at double speed (**S**). | Dance, idle and walk: counts 0 and held 0 (the dance at 2x at most a moment's crossings), "5 substeps x 8 iterations", GPU about 25, 20 and 26 ms. The jog: "10 substeps x 5 iterations", the garments on, a leg through the hem for a tick or two now and then, GPU about 50 ms. The re-placed count stays 0 throughout. | ✅ |
| 2 | Run `godot --path project -s res://measure/character.gd` (windowed), then with `-- Idle`, `-- Walk` and `-- Jog_Fwd`. | Dance rows about 25, 22 and 15 ms (8 iterations, 6, collider off), idle about 20, walk about 26, the jog about 51; body, garments, self, held and waiting 0 in each but the jog (a few dozen body crossings and 1 held at its worst sample). | ✅ |
| 3 | Run `godot --path project -s res://measure/character_walk.gd` (windowed). | Five rows; body, garments and self 0 in each; GPU about 29 ms at 1.06 m/s, about 35 at 1.59. | ✅ |
| 4 | Read "When garments blow up" and "Recovery" in `docs/user-notes.md`. | They read as guidance a user could act on, and match what you saw. | ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
