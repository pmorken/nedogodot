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
