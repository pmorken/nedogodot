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

## Chunk 2: the other animations

The dress now flares from the waist to a hem at mid-thigh; in the idle the character's arms turn
out 3 degrees. **A** in Character Dress switches between the dance, idle, walk and jog. The status
line also shows the GPU ms a tick and the body parts held back. The jog is not fixed yet (see 5).

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and leave it dancing for two minutes. | A shorter dress, flaring from the waist to mid-thigh. Body crossings 0 (worst 0), between garments 0, within 0, held 0; GPU about 22 ms, about 40 fps. || ✅ |
| 2 | Press **A** (Idle) and watch for two minutes; orbit to the right hand as it swings by the hip. | The character blends into the idle; its arms open slightly over a second. The hand passes close to the skirt without going through it; counts and held stay 0; GPU about 18 ms. || ✅ |
| 3 | Press **P** to pause for a few seconds, then **P** again. | The character freezes (arms not drifting out), then carries on. || ✅ |
| 4 | Press **A** (Walk) and watch for two minutes. | The arms come back in as it blends into the walk; counts and held stay 0; GPU about 25 ms. || ✅ |
| 5 | Press **A** (Jog) and watch for half a minute. | The known limit: each stride the thighs push into the hem and for a moment pass through it; body crossings flicker (worst up to a few hundred), held up to a few; GPU about 40 ms or more. It may get worse over time (stepped for a minute it blows up). || ✅ |
| 6 | Press **A** (Dance), then **S** twice (double speed) for a minute, then **S** (normal). | Counts stay 0 (at most a moment's crossings). || ✅ |
| 7 | Grab the dress and vest and drag them about, back through the body, and let go. | As in Phase 7: the garments tug and stay on; at most a moment's few crossings as the dress goes through the body. || ✅ |
| 8 | Open **VAT Playback** and press **K** (bake again). | After the bake the baked dress on the right is the new short dress, in step with the simulated one. || ✅ |
| 9 | Run `python tools/check.py` (editor closed). | Every step ok. || ✅ |

## Chunk 3: frame time

The GPU time of a tick can now be split by solver stage. Nothing in the rigs changes.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `godot --path project -s res://measure/character_profile.gd` (windowed). | The dance with 3,885 cloth vertices: GPU about 22 ms a tick (profiled about the same), about 40 fps; a table of stages whose shares put the network first (about 29%), then detect_pairs (about 19%) and gradient (about 15%); the stages add up to about 4.8 ms, a fifth of the tick. || ✅ |
| 2 | Open **Character Dress** and watch it dance for a minute. | As in chunk 2: counts 0, GPU about 22 ms (the profiling is off unless a measure turns it on). || ✅ |
| 3 | Run `python tools/check.py` (editor closed). | Every step ok. || ✅ |

## Chunk 4: characters moving through the world

The garments can move with a node (`motion_frame`) and feel only part of its acceleration
(`inertia_scale`). A new rig, **Character Walk**, walks the character round a circle.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Walk** and watch for a minute. | The character holds its T-pose, then walks off round a circle as it blends into the walk; the camera follows. The dress and vest stay on and swing a little; counts 0, held 0; GPU about 27 ms. || ✅ |
| 2 | Press **P** (stop), wait, then **P** again; repeat with **I** at 0.5 and at 0 (the status line shows the scale). | Stopping and setting off swing the skirt forward and back at scale 1, about half as far at 0.5, and hardly at all at 0. Counts stay 0. || ✅ |
| 3 | Press **S** for 1.5 times the speed and watch for a minute. | A faster walk round the circle; counts 0 (held at most 1 for a moment); GPU about 33 ms. || ✅ |
| 4 | Press **Space** (dress again) while walking. | The character stops, returns to the T-pose where it stands with the garments as modelled, and walks on. || ✅ |
| 5 | Run `godot --path project -s res://measure/character_walk.gd` (windowed). | Five rows; body, garments and self 0 in each; GPU about 27 ms at 1.06 m/s, about 33 at 1.59. || ✅ |
| 6 | Run `python tools/check.py` (editor closed). | Every step ok. || ✅ |

## The figure adjusted

The mannequin has narrower shoulders with smaller shoulder muscles, a bust instead of pectorals,
smaller feet and a rounder head; the garments and the collision proxy are remade to fit. The GPU
time is about 2.5 ms a tick more than before (the dance about 25 ms). Close and reopen the editor first so the new
`mannequin_f.glb` and `mannequin_f_collider.glb` are imported.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress**, press **J** (vest off), and look at the figure as it dances, close and from the front and side. | Shoulders narrower than before, with smaller shoulder muscles where they meet the arms; the chest as breasts (two rounded mounds, the upper chest flatter) rather than pectorals; the feet smaller, the head rounder; nothing torn or creased at the shoulders, chest, ankles or neck in any pose. | ✅ |
| 2 | Press **J** (vest on) and watch each animation (**A**) for a minute; the dance also at double speed (**S**). | As before: dance, idle and walk with counts 0 and held 0 (the dance at 2x at most a moment's crossings); the jog still the known limit. GPU about 25 ms dancing. | ✅ |
| 3 | Open **Character Walk** and watch for a minute. | As in chunk 4: counts 0. | ✅ |
| 4 | Open **VAT Playback** and press **K** (bake again). | The baked dress matches the new figure. | ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |


## Chunk 5: exit

The jog is recorded as beyond the solver's limit: Character Dress labels it so, and the user notes
explain why and what helps with garments that blow up. Nothing else changes.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and watch each animation (**A**) for two minutes; the dance also at double speed (**S**). | Dance, idle and walk: counts 0 and held 0 throughout (the dance at 2x at most a moment's crossings); GPU about 26, 20 and 27 ms. | ✅ |
| 2 | Press **A** until the jog. | The status line reads "Jog_Fwd (beyond the solver's limit)"; the legs pass through the hem each stride, the counts climb and the garments may blow off within seconds. **Space** (dress again) recovers. | ✅ |
| 3 | Run `godot --path project -s res://measure/character.gd` (windowed), then with `-- Idle` and `-- Walk`. | Dance rows about 26, 22 and 15 ms (8 iterations, 6, collider off), idle about 20, walk about 27; body, garments, self, held and waiting 0 in each. | ✅ |
| 4 | Read "When garments blow up" in `docs/user-notes.md`. | It reads as guidance a user could act on. | ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
