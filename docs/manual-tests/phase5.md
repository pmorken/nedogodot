# Phase 5 manual tests: characters

Run each rig from the rig launcher (`project/rigs/rig_launcher.tscn`) unless a step says otherwise.
Mark each step pass or fail; note anything unexpected.

## Chunk 1: deforming mesh colliders (no node yet)

Mesh colliders can now deform every tick (the groundwork for skinned characters). Nothing in the
rigs uses it yet: the skinned collider node and its rig come in chunk 2, so this chunk is checked
through the GPU diagnostics and a measurement.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Gpu Diagnostics** and press Run kernel checks. | Every row passes, including the new `body_planes / deforming meshes`. | ✅ |
| 2 | Press Run solver checks and wait (about a minute). | Every row passes, including the new "deforming mesh ball, adaptive, self-contact". | ✅ |
| 3 | Run `godot --path project -s res://measure/deforming_collider.gd` (windowed, from the repository root). | A table of three rows (about 5K, 20K and 50K triangles). Skinning, refit and upload each well under a millisecond at 5K; the deforming `planes ms` about a third above the rigid one in every row (see the Phase 5 findings in docs/PLAN.md). | ✅ |
| 4 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: NedoSkinnedCollider3D and the skinned arm

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 5 | Open **Skinned Arm**. | A skin-coloured arm sticks out from the shoulder at the origin, inside a blue sleeve pinned at the shoulder. The arm bends at the elbow (to 130 degrees every 4 s), twists its forearm and raises a little; the sleeve slides over it and hangs from it. The HUD shows 1 collider and 0 self-intersections. | ✅ |
| 6 | Watch a few bends from several sides (orbit with the right mouse button). | The sleeve bunches in the crook of the elbow and stays on the outside of the arm along the upper arm and forearm. In the crease itself, at full bend, a little cloth may be pinched inside (the skinned tube folds into itself there; see the Phase 5 findings). | ✅ |
| 7 | Press X (collider off), wait, then X again. | Off: the sleeve falls through the arm and hangs from its pins. On again: the arm pushes out the cloth that is not trapped across it (some may stay inside; it is not in DAT yet). Press Space to start over. | ✅ |
| 8 | Press C a few times (animation cut: the pose jumps half a cycle and the collider resets). | The arm jumps; the sleeve is not flung along with it (it may end up partly inside the arm and is pushed out over the next ticks). | ✅ |
| 9 | Press S for speed x2, then B (CPU backend), then B again. | Same behaviour at double speed (at x2 a fast elbow may poke through: no DAT yet) and on both backends; no errors in the output. | ✅ |
| 10 | In the editor, add a NedoSkinnedCollider3D to a new scene without setting mesh_instance. | A warning icon on the node: "Set mesh_instance to a skinned MeshInstance3D...". | ✅ |
| 11 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 3: deforming colliders in DAT

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 12 | Open **Skinned Arm** and watch a few bends from several sides. | The HUD shows 1 collider in DAT. Along the upper arm and forearm the sleeve never shows the arm through it. Near full bend the HUD shows the collider held, and the arm may show through the sleeve in the crook of the elbow (the cloth trapped in the folded crease holds the DAT copy back; see the Phase 5 findings); it clears as the elbow opens. | ✅ |
| 13 | Press S for speed x2 and watch a few bends; then D (DAT off) and watch again; D again. | In DAT the fast elbow does not poke through the sleeve away from the crease. With DAT off (HUD: 0 in DAT) the elbow pokes through the sleeve at x2, and some cloth may stay inside the arm. | ✅ |
| 14 | Press C a few times (animation cut). | The arm jumps; the sleeve is not dragged along. If the new pose crosses the sleeve the HUD shows the collider waiting until they are apart. | ✅ |
| 15 | Press B (CPU backend) and watch two bends, then B again. | The same behaviour on the CPU, slower; no errors in the output. | ✅ |
| 16 | Open **Gpu Diagnostics** and press Run solver checks (about a minute). | Every row passes, including "deforming mesh ball in DAT, adaptive, self-contact, pins" and the "deforming mesh ball in DAT, pins: 90 GPU steps" free run (crossings 0). | ✅ |
| 17 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 4: surface attachments

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 18 | Open **Skinned Arm** and watch a few bends. | The sleeve's shoulder end stays on the arm as the shoulder raises and lowers (it is attached, no longer pinned in the air); the red pad on the back of the hand (attached hard) rides with the hand and wobbles as it swings, its underside always on the same spot of the hand. | ✅ |
| 19 | Press X (collider off), wait, then X again. | Off: the sleeve falls through the arm but stays attached at the shoulder; the pad stays on the hand. On again: as in chunk 3 (the arm waits until clear of the sleeve, then pushes it out). | ✅ |
| 20 | Press Space (restart), then C a few times. | The sleeve and pad start over on the arm. At each cut the pad jumps with the hand, whole and on its spot (never on another side of the hand), and the sleeve's shoulder end jumps with the shoulder; if the new pose crosses the sleeve, the sleeve may drop off the forearm and hang from the shoulder (the arm waits outside DAT while it crosses, as in test 14). No warnings or errors in the output. | ✅ |
| 21 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 5: garments (stitches, rest from UVs)

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 22 | Open **Panel Sewing**. | Left: four flat red panels around a dress form are drawn together within a fraction of a second into a flared skirt, which drops a few centimetres and rests on the form's hips (the waistband just below the narrow waist). The status line shows 84 stitches and a widest gap of about 1 mm once sewn. The seams look closed, with no panel edge showing through its neighbour. HUD: 0 self-intersections. | ✅ |
| 23 | Watch the right side. | The blue straight tube (rest from UVs) closes its waistband onto the second form's waist within a fraction of a second, drops a few centimetres onto the hips and stays there, its hem flaring out wider than its waistband and hanging in folds. | ✅ |
| 24 | Press U, then U again. | U (rest from its 3D shape): the tube starts over, keeps its straight shape (wider than the form's hips) and slides down off the form to the floor. U again: it starts over and stays on the form as in test 23. | ✅ |
| 25 | Press T a few times (each restarts the sewing), watching the status line. | 1000 N/m: the seams close to about 0.1 mm. 10 N/m: the panels still close in a fraction of a second, but the seams stay about 1 cm open (the skirt's tension against the weak stitches), visibly gaping; the skirt still rests on the hips. 100 N/m: as in test 22. No self-intersections in any. | ✅ |
| 26 | Drag the skirt's hem down and to the side with the mouse, then let go. | The skirt stretches and swings back; the seams stay closed (the gap stays a few millimetres at most). | ✅ |
| 27 | Press B (CPU backend), watch a sewing (Space), then B again. | The same on the CPU, much slower; no errors in the output. | ✅ |
| 28 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 6: the character rig

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 29 | Open **Character Dress**. | A mannequin in a T-pose wearing a red strapless dress to just above the knees and a short blue vest open at the front and sides. After half a second it lowers its arms over a second into a bouncy dance that loops every second. The skirt swings and flares with the bounce; the vest's fronts swing; neither garment slides down. | ✅ |
| 30 | Watch several loops, orbiting the camera round the character (close up at the armpits and hips). | No body part shows through either garment (the hands may pass through the cloth: they are excluded from contact), the vest does not pass through the dress, and neither garment folds through itself. The status line: body crossings 0 (worst 0), between garments 0, within 0. HUD: about 30 fps, no "held" or "waiting" for more than a moment. | ✅ |
| 31 | Press S twice (half speed, then double speed), then S again. | Half speed: the same, calmer. Double speed: the skirt flies higher; now and then an arm presses into the cloth under it for a moment (a worst body count of a dozen or so, "held" flickering), the garments stay on. Back to normal speed. | ✅ |
| 32 | Press Space. | The character snaps back to the T-pose with the garments as modelled, then blends into the dance again after half a second; the worst count starts over at 0. | ✅ |
| 33 | Press J, then J again. | J: the character starts again in the dress alone (more frames per second; the worst body count may reach 2 or 3 for a moment, under the arms). J again: with the vest again. | ✅ |
| 34 | Press P, orbit round, then P again. | P: the dance stops and the cloth settles on the still body. P again: the dance carries on. | ✅ |
| 35 | Open **Gpu Diagnostics**, press "Run Phase 4 scene benchmark" and wait (about 40 s). | Five rows; the new one, character_dress, about 30 ms per tick and about 30 fps with 5,585 vertices in 1 solver (on the dev GPU). | ✅ |
| 36 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
