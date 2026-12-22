# Phase 7 manual tests: grab stability

Run the rigs from the rig launcher (`project/rigs/rig_launcher.tscn`, F6 with it open, or run the
project). Every rig grabs with the left mouse button. Mark each step pass or fail; note anything
unexpected.

## Chunk 1: bounded grab

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress**. Once the dance has started, grab the dress at the front of the hips and drag it far to one side, hold it a moment, and let go. Then the same upwards, then quickly in a wide circle, then back through the body. | The dress tugs towards the mouse but stays on its band (it no longer follows the mouse far: the pull is capped at 0.4 of its weight). After each release it falls back into the dance within a second or so. The status line keeps body crossings 0 (worst 0), between garments 0, within 0; the frame rate stays as before. | ✅ |
| 2 | Still in **Character Dress**, grab the vest (an open front edge or the back) and drag it about the same ways, then grab the dress's hem and drag it down and out. | As in 1: both garments stay on, the counts stay 0. | ✅ |
| 3 | Open **Interactive Pull**; grab the curtain, drag it far and fast, and let go. | The curtain follows the mouse, swings and settles. (On chunk 3's build it may lag a fast drag a little more.) | ✅ |
| 4 | Still in **Interactive Pull**, grab the gel ball (orange) and lift it off the floor, carry it about and drop it; then the cube. Then open **Soft Jelly** and drag a pudding sideways and up. | As before this phase: the ball and the cube are lifted and carried, hanging below the grabbed spot, and drop and bounce when released. The puddings are pinned to the plate by their bases, so they stretch towards the mouse and spring back but cannot be lifted off. | ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: the character's cloth left alone

Chunk 1's tests 1 and 2 could not pass before this chunk (the garments blew up on their own after
some seconds of dance); run them again on this build, then these.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 6 | Open **Character Dress** and leave it dancing for two minutes without touching anything. | The dress and vest stay calm: nothing flies apart. The status line keeps body crossings 0 (worst 0), between garments 0, within 0. The frame rate is a little lower than before this chunk (the hands now collide: about 24 fps where it was about 30 on the dev machine). | ✅ |
| 7 | Press **Space** (dress again) and leave it another minute; then press **J** twice (vest off, vest on) and leave it another minute. | As in 6 after each. | ✅ |
| 8 | Watch the hands as they pass the skirt and the vest's hem. | The cloth slides over the hands instead of through them. | ✅ |
| 9 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 3: a shaken curtain

Every body's grab is now capped at 5 cm by default (a pull of at most twice its weight; the
character's garments keep 1 cm). Rerun chunk 1's tests 3 and 4 on this build, then these.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 10 | Open **Interactive Pull**; grab the curtain's middle and drag it quickly back and forth, side to side and towards and away from you, for several seconds; let go. | The curtain swings with the mouse and stays whole: the grabbed spot stretches a little but does not tear out into long spikes, and the curtain hangs as before once let go. | ✅ |
| 11 | Grab the curtain's lower edge and fling it up and around. | As in 10. | ✅ |
| 12 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 4: exit

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 13 | From the rig launcher, open each rig with simulated bodies in turn (the Cloth, Soft, Character, Collider Sweep, Rotating Sphere Layers, Skinned Arm, Panel Sewing and Stress rigs) and grab, drag and let go of a body in each, quickly as well as slowly. | Every grabbed body follows the mouse and settles after the release; nothing tears out or flies apart; pinned bodies (Soft Jelly's puddings, the hanging cloths) stretch towards the mouse and spring back. | ✅ |
| 14 | Run `godot --path project -s res://measure/grab.gd` (windowed). | Every character row: worst under 8 m/s, end under 8 m/s, body 0, garments 0, GPU ms close to the "left alone" row; the curtain's edges under 3 times; the ball's lowest point above 0.2 m and inverted tets 0. | ✅ |
| 15 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
