# Phase 7 manual tests: grab stability

Run the rigs from the rig launcher (`project/rigs/rig_launcher.tscn`, F6 with it open, or run the
project). Every rig grabs with the left mouse button. Mark each step pass or fail; note anything
unexpected.

## Chunk 1: bounded grab

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress**. Once the dance has started, grab the dress at the front of the hips and drag it far to one side, hold it a moment, and let go. Then the same upwards, then quickly in a wide circle, then back through the body. | The dress tugs towards the mouse but stays on its band (it no longer follows the mouse far: the pull is capped at 0.4 of its weight). After each release it falls back into the dance within a second or so. The status line keeps body crossings 0 (worst 0), between garments 0, within 0; the frame rate stays as before. | |
| 2 | Still in **Character Dress**, grab the vest (an open front edge or the back) and drag it about the same ways, then grab the dress's hem and drag it down and out. | As in 1: both garments stay on, the counts stay 0. | |
| 3 | Open **Interactive Pull**; grab the curtain, drag it far and fast, and let go. | As before this phase: the curtain follows the mouse closely (its grab has no cap), swings and settles. | |
| 4 | Open **Soft Jelly** (or any soft-body rig); grab a body and lift it, carry it about and drop it. | As before: it is lifted and carried. | |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | |
