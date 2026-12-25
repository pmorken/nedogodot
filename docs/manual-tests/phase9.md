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
