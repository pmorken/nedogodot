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
