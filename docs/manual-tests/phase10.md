# Phase 10 manual tests: performance

Run the measures from the project folder with the editor closed or open (they open their own
window). Mark each step pass or fail; note anything unexpected.

## Chunk 1: profile

The GPU can now be timed kernel by kernel. No behaviour changes. The 8K garments are not in the
repository: make them first with

```
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'tools/examples'); import make_character_garments as m; m.EDGE = 0.011; w = m.write; out = m.ROOT / 'project' / 'scratch' / 'g8k'; out.mkdir(exist_ok=True); m.write = lambda n, d: (setattr(m, 'CHARACTER', out), w(n, d))[1]; m.main()"
```

(the project's virtual environment, which has numpy; it writes `project/scratch/g8k/dress.json`
and `vest.json`, 8,081 vertices in all; delete the folder afterwards).

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `godot --path project -s res://measure/character_profile.gd -- Dance 8 0 - 0 dispatches` (windowed). | "739 dispatches a substep" and a table of kernels, longest first: `contact_pairs` about 1.1 ms, `network_block` about 0.8, `dat_bodies` about 0.8; total about 5.5. GPU about 25 ms a tick. | ✅ |
| 2 | Run it again with `res://scratch/g8k/` in place of `-`. | 8,081 cloth vertices, GPU about 49 ms a tick (20 fps); `contact_pairs` about 2.4, `network_block` about 1.7, `contact_terms` about 1.1; total about 10. | ✅ |
| 3 | Run it with `res://scratch/g8k/` and without `dispatches`. | The stage table as in Phase 8: `detect_pairs` about 2.2, `network` about 2.7, `gradient` about 1.8; total about 9.6. | ✅ |
| 4 | Open **Character Dress** and watch the dance for half a minute. | As in Phase 9 (counts 0, GPU about 25 ms). | ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: the pair search

Finding the contact pairs no longer tests the cloth against cells sized for the body's largest
triangles. It finds the same pairs, so nothing looks different; it is only faster. Close and reopen
the editor first so the rebuilt extension is loaded.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and watch the dance, idle, walk and jog (**A**) for a minute each. | As in Phase 9 (counts 0 and held 0 but the jog's moments; no re-place), faster: GPU about 22, 19, 23 and 42 ms. || ✅ |
| 2 | Run `godot --path project -s res://measure/character_profile.gd -- Dance 8 0 res://scratch/g8k/ 0 dispatches` (windowed; the 8K garments from chunk 1). | GPU about 43 ms a tick (22 fps); `contact_pairs` about 0.9 ms a substep (was 2.4), `network_block` the largest at about 1.7. || ✅ |
| 3 | Run `godot --path project -s res://measure/character.gd` (windowed), then with `-- Idle`, `-- Walk` and `-- Jog_Fwd`. | Dance rows about 22, 19 and 14 ms; idle about 19, walk about 23, the jog about 42; counts 0 but the jog's (a few dozen body crossings and 1 held at its worst sample). || ✅ |
| 4 | Run `godot --path project -s res://measure/character_walk.gd` (windowed). | Five rows, counts 0; GPU about 25 ms at 1.06 m/s, about 29 at 1.59. || ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. || ✅ |

## Chunk 3: the network

The network's layers are laid out to read less from shared memory per multiply-add. It computes
the same values in the same order, so nothing looks different; the shipped character is about 1 ms
a tick cheaper (the 8K garments are not). Close and reopen the editor first so the rebuilt
extension is loaded.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Character Dress** and watch the dance, idle, walk and jog (**A**) for a minute each. | As in chunk 2 (counts 0 and held 0 but the jog's moments; no re-place); GPU about 21, 18, 22 and 40 ms. | ✅ |
| 2 | Run `godot --path project -s res://measure/character_profile.gd -- Dance 8 0 res://scratch/g8k/ 0 dispatches` (windowed). | GPU about 43 ms a tick (22 fps); `network_block` about 1.5 ms a substep (was 1.7). | ✅ |
| 3 | Run `godot --path project -s res://measure/character.gd` (windowed), then with `-- Idle`, `-- Walk` and `-- Jog_Fwd`. | Dance rows about 21, 18 and 13 ms; idle about 18, walk about 22, the jog about 40; counts 0 but the jog's (41 body crossings and 1 held at its worst sample, as in chunk 2). | ✅ |
| 4 | Run `godot --path project -s res://measure/character_walk.gd` (windowed). | Five rows, body, garments and self 0; GPU about 23 ms at 1.06 m/s, about 28 at 1.59. | ✅ |
| 5 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 4: exit

No solver changes: `measure/character_profile.gd` now prints the worst crossings, and its
iterations argument takes effect (the character overrode it before). The 8K garments reach 30 fps
with fewer iterations; at the default they stay at about 42 ms.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Run `godot --path project -s res://measure/character_profile.gd -- Dance 8 0 res://scratch/g8k/` (windowed). | GPU about 42-44 ms a tick; "iterations run 8.0"; "worst crossings: body 0, garments 0, self 0; held 0". | ✅ |
| 2 | The same with `-- Dance 5 0 res://scratch/g8k/`, then `-- Dance 6 0 res://scratch/g8k/ 4`. | GPU about 33 and 31 ms a tick (30 fps); "iterations run" 5.0 and 6.0; crossings 0 and held 0 in both. | ✅ |
| 3 | The same with `-- Dance 8 0 -` (the shipped garments). | GPU about 21 ms; crossings 0 and held 0. | ✅ |
| 4 | Open **Character Dress** and watch each animation (**A**) for a minute. | As in chunk 3: GPU about 21, 18, 22 and 40 ms; counts 0 and held 0 but the jog's moments; nothing re-placed. | ✅ |
| 5 | Read "Where the GPU time goes" and the character's **Cost** in `docs/user-notes.md`. | They match what you saw, and say how to reach 30 fps at 8K. | ✅ |
| 6 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
