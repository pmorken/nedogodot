# Phase 8 manual tests: characters, finished

Run the rigs from the rig launcher (`project/rigs/rig_launcher.tscn`, F6 with it open, or run the
project). Mark each step pass or fail; note anything unexpected.

## Chunk 1: hand proxy

The character now collides with a proxy: its body as before, each hand a set of convex hulls (one
per finger segment and the palm). Close and reopen the editor first so the new
`mannequin_f_collider.glb` is imported.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and leave it dancing for two minutes. | The dress and vest stay calm and on; the status line keeps body crossings 0 (worst 0), between garments 0, within 0. The frame rate is higher than in Phase 7 (about 28 fps where it was about 24 on the dev machine). | ✅ |
| 2 | Watch the hands as they pass the skirt and the vest's hem; pause (P) where a hand touches the cloth and orbit close. | The cloth slides over the hands; where it touches a hand it rests on a slightly fuller, faceted shape round the fingers (the hulls: about 1-4 mm off the fingers), never through the hand. | ✅ |
| 3 | Press **Space** (dress again), and **S** for double speed for a minute, then back to normal. | As in 1 at normal speed. At double speed a few crossings under the arms may show for moments, as before this phase (chunk 2's subject). | ✅ |
| 4 | Grab the dress and the vest and drag them about, far and fast, back through the body, and let go. | As in Phase 7: the mouse tugs at the garments (1 cm grab reach), they stay on, the counts stay 0. | ✅ |
| 5 | Run `godot --path project -s res://measure/grab.gd` (windowed). | Every character row: worst under 8 m/s, body 0, garments 0, GPU ms about 31-34 (the "left alone" row about 31). | ✅ |
| 6 | Run `python tools/check.py` (editor closed). | Every step ok; the gpu step takes about 3 minutes (not 15 or more). | ✅ |
