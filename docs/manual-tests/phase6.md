# Phase 6 manual tests: editor tools

These run in the Godot editor (open `project/` in Godot 4.7), from the scenes in
`project/rigs/editor/` unless a step says otherwise. The nedogodot plugin must be enabled (Project
Settings > Plugins; the project enables it). Mark each step pass or fail; note anything unexpected.

## Chunk 1: drape and keep

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open `rigs/editor/drape_table.tscn` and select **Tablecloth**. | A flat cream tablecloth floats just above a wooden table, a small red napkin above it. The 3D view's toolbar shows Drape, Stop, Keep (greyed), Revert (greyed), Clear (greyed), "Max s 30" and an empty status. Selecting the table hides the bar. | ✅ |
| 2 | Select the tablecloth and press **Drape**. | Both cloths fall in the editor: the tablecloth settles over the table with its corners and sides hanging in folds, the napkin lands on top of it. The status counts up ("Draping 2 bodies: 3.4 s") and ends with "2 bodies at rest after ... s: Keep or Revert" (or "stopped at 30.0 s" if they never come to rest). Nothing passes through the table or through the other cloth. | ✅ |
| 3 | Press **Revert**. | Both cloths are back flat above the table, as before the drape. The scene is not marked as changed by this. | ✅ |
| 4 | Press Drape again, then **Stop** after a second or two. | The cloths freeze mid-fall; the status says "stopped at ... s". Keep and Revert are available. | ✅ |
| 5 | Press Drape, wait for it to come to rest, press **Keep**. | The cloths stay draped (the editor now shows them draped when not running); the scene is marked as changed; the status says "Starting shape: draped" with the tablecloth selected, and Clear is available. | ✅ |
| 6 | Press Ctrl+Z, then Ctrl+Shift+Z (or Ctrl+Y). | Undo: both cloths flat again. Redo: draped again. | ✅ |
| 7 | Save the scene, close it and open it again. | The cloths are still draped. | ✅ |
| 8 | Run the scene (F6). | The game starts with the cloths draped, as kept, and they barely move (no fall, no jump, no pop through the table). | ✅ |
| 9 | Back in the editor, select the napkin and press **Clear**. | The napkin is flat again above the table, the tablecloth stays draped; Ctrl+Z brings the napkin's drape back. | ✅ |
| 10 | With the tablecloth draped (kept), change its cloth mesh's Subdivide Width in the inspector (Cloth Mesh > PlaneMesh) from 37 to 30. | The tablecloth shows flat (its starting shape no longer matches) and a warning icon appears on the node: "initial_positions has ... positions but the body has ... simulated vertices ...". Undo the change: draped again, the warning gone. | ✅ |
| 11 | Press Drape and, while it runs, save the scene (Ctrl+S). Then Revert, close and reopen the scene. | The scene saves without errors; after reopening, the cloths' materials are the cream and red ones (not a GPU shader material) and their shapes are the starting shapes from before the drape. | ✅ |
| 12 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: seams

Restart the editor (or Project > Reload Current Project) first: the plugin changed.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 13 | Open `rigs/editor/drape_table.tscn`, select the tablecloth and press Drape. | The toolbar now also has "Damping 1", Sew, Flip and Delete (Sew enabled for a cloth, Flip and Delete greyed). The cloths settle within about 6-7 s (before: about 30 s) into the same kind of drape as in chunk 1. Revert. | ✅ |
| 14 | Open `rigs/editor/sew_skirt.tscn` and select **Skirt**. | Four flat red panels (trapezoids, narrow at the top) hang apart round a pale dress form, 30 cm from its axis, with gaps between them. No seam lines yet. | ✅ |
| 15 | Press **Sew**. | Thin blue-grey lines outline each panel's border; moving the mouse near a border vertex shows a small white cross on it. The status says "Click side A's start". Clicking in the view no longer selects other nodes. | ✅ |
| 16 | Click the top corner of the facing panel's left edge, then its bottom corner. | Cyan crosses at both; a cyan line runs down that edge between them (the shorter way round the panel). Status: "Click side B's start". | ✅ |
| 17 | Click the top corner, then the bottom corner, of the nearer edge of the panel to the left of it (round the form). | Orange lines join the two edges, one per row (21), top to top and bottom to bottom; the seam is yellow (selected). Status: "1 seam, 21 stitches \| seam 1 selected". | ✅ |
| 18 | Press **Flip**. | The lines now cross from top to bottom and bottom to top (an X across the gap). Press Flip again (or Ctrl+Z): back as before. | ✅ |
| 19 | Try a side whose end is on another panel: click a corner of one panel, then a corner of another. | The second click is refused: "That vertex is not on the same border as the side's start". Press Esc: the cyan picks disappear. | ✅ |
| 20 | Sew the other three gaps the same way, each edge to its neighbour's (orbit round; top corners to top corners). | Four seams, 84 stitches. | ✅ |
| 21 | Click one seam's lines (it turns yellow), press **Delete** (the button or the Delete key), then Ctrl+Z. | Delete: that seam's lines disappear (3 seams, 63 stitches). Undo: back. Ctrl+Z once more removes the last seam sewn; Ctrl+Shift+Z brings it back. | ✅ |
| 22 | Turn Sew off and press **Drape**. | The panels are drawn together into a flared skirt that drops onto the form's hips and comes to rest within about 6 s; the seams close (no gaps, no flaps), nothing passes through the form. Press **Keep**. | ✅ |
| 23 | Orbit round the kept skirt, then select it and turn Sew on. | The skirt shows draped and sewn. The seam lines are drawn where the panels are in the mesh (apart, round the form), not on the draped skirt: the seams belong to the mesh. | ✅ |
| 24 | Save, close and reopen the scene; select the skirt and turn Sew on. Then run the scene (F6). | The four seams are still there (and the skirt still draped). Running: the skirt starts sewn and draped on the form and stays there. | ✅ |
| 25 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 3: baking to a vertex animation texture

Reload the project in the editor first (Project > Reload Current Project): the plugin changed.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 26 | Open `rigs/editor/drape_table.tscn` and select the tablecloth (flat: Clear its starting shape if it has one). | The toolbar ends with **Bake...** after Delete. | ✅ |
| 27 | Press **Bake...**. | A dialog "Bake to a vertex animation texture": Seconds 2, Frames per second 30, Loop crossfade 0, Folder `res://rigs/editor/tablecloth_vat`, Name `tablecloth`. | ✅ |
| 28 | Press **Bake**. | Both cloths fall as in a drape, faster or slower than real time, while the status counts "Baking: frame 12 of 60"; then they are back flat and the status says "Baked 60 frames (1131 x 60 texels) to res://rigs/editor/tablecloth_vat/tablecloth.tscn". The FileSystem dock shows the folder with `tablecloth.tscn`, `tablecloth_mesh.res`, `tablecloth_positions.res` and `tablecloth_normals.res`. | ✅ |
| 29 | Open `tablecloth.tscn` from that folder. | A NedoVatPlayer node showing the tablecloth in the editor, playing its fall over and over at its own position (no table in this scene). In the inspector: Playing on, Speed 1, Length 2. | ✅ |
| 30 | Run `rigs/editor/vat_preview.tscn` (F6 with it open). | The tablecloth falls onto the table and drapes over it, then starts again from flat, every 2 seconds; no solver runs (only the baked mesh). The label shows `forward_plus`, the frame rate and the time. Space pauses and resumes. | ✅ |
| 31 | Close the editor and run `godot --path project --rendering-method gl_compatibility res://rigs/editor/vat_preview.tscn` (from the repo root). | The same in the Compatibility renderer (the label says `gl_compatibility`; the lighting differs a little, brighter). | ✅ |
| 32 | Back in the editor, Bake... the tablecloth again with Seconds 1 and Loop crossfade 10 into Name `tablecloth_loop`, then open its scene. | Status: "Baked 30 frames ...". The loop runs without a hard jump back to flat: the end blends into the start over the first third of a second. | ✅ |
| 33 | Bake... the tablecloth with Seconds 30 into Name `tablecloth_long` (about 25 s of baking) and press **Stop** (next to Drape) while the status counts frames. | The status says "Bake cancelled", the cloths are back flat and no new files appear. | ✅ |
| 34 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 4: the character's dress baked, and the exit

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 35 | Open **Character Dress** from the rig launcher and orbit round the character in its T-pose, then through several loops of the dance. | The mannequin now has a feminine figure: a bust, narrower shoulders and upper chest, slimmer upper arms and forearms, a narrower ribcage and waist easing into wider hips, and a fuller seat (the same segmented style, hands, head and lower legs). The dress fits it (its top under the bust), the vest over it; both stay on through the dance. The status line keeps body crossings 0 (worst 0), between garments 0, within 0. | ✅ |
| 36 | Delete `project/rigs/character_vat/` if it is there, then open **Vat Playback** from the rig launcher. | A mannequin in a red dress, in a T-pose, then dancing, while the status counts "Baking the dress: frame N of 140"; after about 9 s it says "Baked 30 frames in ... s to res://rigs/character_vat/dress.tscn". Then two mannequins dance in red dresses: the simulated one on the left (it starts with half a second of T-pose), the baked one on the right. | ✅ |
| 37 | Watch several loops, orbiting close round the right one (hips, thighs, under the arms). | The baked dress moves with its mannequin's dance with no lag: it swings with the hips and bounces with the steps, once a second. It may look the same every loop (it is one loop played over). No body part shows through it, except perhaps for a moment as a loop starts (its first fifth of a second is blended from the loop's end). Once the left one dances, the status shows both at the same position in the dance ("baked dress at 0.433 s of the dance, simulated 0.433 s"). | ✅ |
| 38 | Press V, V, then S, S. | V hides the baked dress (the mannequin keeps dancing) and shows it again. S hides the simulated character and pauses it; the frame rate goes up to the monitor's refresh; S again brings it back, carrying on. | ✅ |
| 39 | Press M and wait about 4 s. | For 2 s, 100 more baked dresses (no mannequins) dance in rows behind. Then the status reads about "Baked dress: 0.002 ms GPU to draw each (...), 0.5 us CPU", "Simulated dress: GPU 21 ms per tick, CPU 2 ms" (on the dev GPU) and "Textures: 2172 x 60 texels, positions 0.99 MB, normals 0.50 MB". | ✅ |
| 40 | Press K. | Both characters vanish and the bake runs again as in 36, then both come back. | ✅ |
| 41 | Close the game and run `godot --path project --rendering-method gl_compatibility res://rigs/vat_playback.tscn` (from the repo root). | Only the baked mannequin, centred, dancing in its dress (the label says `gl_compatibility`; brighter lighting). M measures it (no simulated line). | ✅ |
| 42 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
