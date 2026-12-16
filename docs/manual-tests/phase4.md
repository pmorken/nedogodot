# Phase 4 manual tests: colliders and interaction

Run each rig from the rig launcher (`project/rigs/rig_launcher.tscn`) unless a step says otherwise.
Mark each step pass or fail; note anything unexpected.

## Chunk 1: network statistics, soft stress pile (`rigs/soft_stress.tscn`)

The network's statistics reduction is wider (about 5% faster on large meshes; the attempt to tile
its matmuls gave nothing, see docs/PLAN.md). The Soft Stress balls now use one self-contact filter
ring, so a crushed bottom ball no longer folds into itself. Coarse (resolution-4) balls resting on
each other keep a few inverted tets (a mesh limitation, see docs/PLAN.md), so the pile is checked
at resolution 6.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 1 | Open **Gpu Diagnostics**: Run kernel checks, then Run solver checks. | Every row passes, as in Phase 3 step 45. | ✅ |
| 2 | Press **Run GPU benchmark**. | At 100 x 100 the network column is about 0.35 ms (it was about 0.37). | ✅ |
| 3 | Open **Soft Stress**, press Right once (resolution 6), then Up until 64 bodies, and watch for 20 s. | Four layers pile up in the tray; intersections 0 throughout. Inverted tets 0 once the balls rest (one may flash briefly as a layer lands). About 75-80 ms per tick (slow; expected). At resolution 4 (Left) a few inverted tets stay in the pile: expected, see the chunk notes. | ✅ |
| 4 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 2: mesh colliders (`rigs/rotating_sphere_layers.tscn`)

`ConcavePolygonShape3D` and `ConvexPolygonShape3D` now work as colliders for cloth and soft bodies
(static or moved through their node), as upstream's body meshes do. Only colliders near a body are
included each tick, and vertices far from a mesh skip the search. New rig **Rotating Sphere Layers**
(upstream's sphere scene).

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 5 | Open **Rotating Sphere Layers** and watch for 6 s. | Five coloured layers (51 x 51 each, 13,005 vertices) drop onto a striped sphere and settle (2 s). The sphere turns once (2 s): the cloth on top turns most of the way with it, the hanging skirts swing and wrap; then everything holds. Nothing passes through the sphere or another layer; the HUD shows 0 intersections. About 80 ms per tick, 11-12 FPS (slow; expected, see the PLAN findings). | ✅ |
| 6 | Press Down twice (15 x 15), then Space; then B, Space. | The same motion with coarser layers, much faster. On the CPU (B) it behaves alike. | ✅ |
| 7 | Build the torus scene (see "Torus test scene" below) and run it with F6. | The cloth falls onto the torus, drapes over the ring and sags into its hole without passing through. | ✅ |
| 8 | In that scene delete **StaticBody3D** (the child the trimesh step made under **Torus**); select **Torus** and use **Mesh > Create Collision Shape...**, Collision Shape Placement: Static Body Child, Collision Shape Type: Single Convex, then Create (Sibling would leave the shape outside any physics body: Godot warns, and NeDO ignores it as Godot's physics does). Save and run again (F6). | The cloth now lies on the torus's convex hull: flat across the hole, draped over the outside. | ✅ |
| 9 | Open **Gpu Diagnostics** and press Run kernel checks. | Every row passes, including the new `body_planes / mesh colliders`. | ✅ |
| 10 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

### Torus test scene (steps 7 and 8)

1. Scene > New Scene, then click **3D Scene** in the Scene dock (root `Node3D`).
2. Right-click the root > Add Child Node > **MeshInstance3D**; rename it **Torus**. In the Inspector
   set Mesh to **New TorusMesh** (default size: tube from radius 0.5 to 1.0, top at y = 0.25).
3. With **Torus** selected, open the **Mesh** menu in the 3D viewport's toolbar and choose
   **Create Collision Shape...**; set Collision Shape Placement to **Static Body Child** and Collision
   Shape Type to **Trimesh**, then Create. This adds a StaticBody3D with a ConcavePolygonShape3D under
   the torus. (Older Godot versions name this "Create Trimesh Static Body".)
4. Add a child of the root: **NedoCloth3D**. Set Position to (0, 0.6, 0) and Cloth Mesh to
   **New PlaneMesh**; click the PlaneMesh and set Size to (1.5, 1.5), Subdivide Width and Subdivide
   Depth to 30.
5. Add a **Camera3D** to the root: Position (0, 1.5, 2.5), Rotation (-30, 0, 0) degrees.
6. Add a **DirectionalLight3D** to the root: Rotation (-50, 30, 0) degrees.
7. Save the scene (Ctrl+S, e.g. `res://scratch/torus_test.tscn`) and press **F6** (Run Current
   Scene). Delete the file afterwards (or keep it out of git).

## Chunk 3: cloth and soft bodies in one solver (`rigs/cloth_on_softbody.tscn`)

Every body now has `share_solver` (on by default): cloth and soft bodies whose solver settings match
share one solver and collide with each other. Their defaults differ, so `copy_solver_settings(other)`
copies them; when bodies of different solvers touch, the Output shows a warning (once per pair)
naming the settings that differ.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 11 | Open **Cloth On Softbody**. | A blue sheet drops onto two gel balls (orange, green), drapes over both and sags between them; the balls dent under it and wobble. The HUD lines say "(solver shared by 3 bodies)"; intersections 0, inverted 0. No warning in the Output. | ✅ |
| 12 | Press M. | The sheet is replaced by one with the cloth defaults ("Sheet (defaults)") and falls straight through the balls onto the floor. The Output shows two warnings, one per ball, naming the differing settings (iterations, damping, query_radius, collider_stiffness) and suggesting copy_solver_settings(). | ✅ |
| 13 | Press M again, then Space; then B, wait, B. | Matched again: the sheet drapes over the balls; Space drops it again. On the CPU (B) the same, slower; back on the GPU it carries on. | ✅ |
| 14 | Open **Cloth Layers**, **Cpu Gpu Side By Side** and **Soft Recover** in turn. | They behave as before (each cloth or set of balls as in Phase 2 and 3); no warnings in the Output. | ✅ |
| 15 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 4: attachment springs, compliant pins, grabbing (`rigs/interactive_pull.tscn`)

Attachment springs pull vertices towards targets. They make compliant pins (`pin_stiffness`), mouse
grabbing (`grab` / `drag_to` / `release`, and the `NedoGrabber` node that every rig now has: left
drag) and springs from script (`set_attachments`). On the GPU the grab's hit is read back
asynchronously, so a grab takes hold a frame or two after the click.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 16 | Open **Interactive Pull**. | A blue curtain hangs from its top edge; a gel ball (orange) and a soft rubber cube (green) rest on the floor to the right. HUD: intersections 0, inverted 0. | ✅ |
| 17 | Left-drag on the curtain and move the mouse around, then let go. | The patch under the mouse follows it at the same depth (a frame or two after the click); the curtain stretches and folds around it without crossing itself; on release it swings back and settles. The FPS stays at the display's rate (the curtain alone runs far faster than that with vsync off). | ✅ |
| 18 | Press K (compliant pins), drag the curtain's middle down hard and let go; then K again and repeat. | With compliant pins the top edge gives and dips a few centimetres where you pull, then springs back up; with hard pins (K again) it does not move at all. | ✅ |
| 19 | Drag the gel ball up off the floor and let go; then the cube. | The ball lifts, hanging and wobbling below the grabbed spot (the spot stretches), and drops and bounces when released; the cube likewise, stiffer. Inverted 0 throughout. | ✅ |
| 20 | Drag the ball into the curtain. | They pass through each other (different solvers: the curtain keeps the fast cloth settings), and the Output shows the warning once, naming the settings that differ. | ✅ |
| 21 | Press B (CPU), wait, and repeat step 17; then B again. | Grabbing works the same on the CPU (the hit is immediate; the rig is slower); back on the GPU it carries on. | ✅ |
| 22 | Open **Soft Recover**; hold F for a second or two, release; repeat a few times quickly. | While F is held the four bodies stay flattened on the floor (about a third of their height); on release they spring back (a little overshoot) and settle in their shapes. Repeated holds behave the same; inverted 0 and intersections 0. | ✅ |
| 23 | Left-drag a body in **Soft Recover** and in **Cloth On Softbody** (lift the sheet off the balls). | Grabbing works in every rig: the bodies follow the mouse and are released on letting go; right drag still orbits the camera. | ✅ |
| 24 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 5: collider triangles in DAT (`rigs/collider_sweep.tscn`)

With `colliders_in_dat` (on by default) the triangles of box and polygon colliders take part in
DAT: no cloth vertex or edge passes through them, however thin or fast. Where cloth cannot get out
of the way, the collider's copy in the simulation is held back (HUD: "held").

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 25 | Open **Collider Sweep**. | Two curtains hang side by side. A thin grey blade slides back and forth through the left one at mid-height; a yellow paddle swings through the right one's lower part. HUD: "colliders 3 (in DAT 2, held 0, waiting 0)" most of the time; intersections 0. | ✅ |
| 26 | Watch the blade for a few passes, orbiting the camera to look along it. | The curtain folds over the blade's edge and is carried forward and back; the blade never comes out through the cloth (a fold of cloth always lies on its front edge). The paddle slaps the right curtain aside without cutting it. | ✅ |
| 27 | Press D (colliders in DAT off), watch, then D again. | Off: both colliders cut straight through their curtains (the blade may skewer its curtain and drag it along); "in DAT 0". On again: a collider still through the cloth shows as "waiting" and passes through it without contact, so the curtain falls free and hangs normally; within about a second "waiting 0", and from then on they push the cloth again. | ✅ |
| 28 | Press S twice (2x speed, then 0.5x), then S again (1x). | At 2x the cloth is thrown further and "held" may show 1-2 for moments; the FPS may drop (more contact detections); still no cutting. At 0.5x the cloth is pushed gently. | ✅ |
| 29 | Press B (CPU), wait a few seconds, then B again. | On the CPU the same (slower); back on the GPU it carries on. | ✅ |
| 30 | Open **Rotating Sphere Layers** and let it run once (Space restarts). | As in chunk 2: the five layers settle on the sphere and turn with it, intersections 0; the HUD shows "in DAT 1". The GPU time per tick is a little higher than before (about 90-115 ms). | ✅ |
| 31 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 6: contact signals and Phase 4 exit

Bodies report the colliders they touch (`collider_entered` / `collider_exited`,
`get_colliders_in_contact()`); on the GPU a frame or two late. Gpu Diagnostics gains a Phase 4
scene benchmark.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 32 | Open **Collider Sweep** and watch a few passes. | The blade glows while the left curtain touches it and stops glowing when it slides clear; the paddle likewise with the right curtain. Press D (DAT off): they still glow while they pass through the cloth's surface. | ✅ |
| 33 | Press B (CPU), watch, then B again. | The glow behaves the same on the CPU (a little earlier: no readback delay). | ✅ |
| 34 | Open **Interactive Pull**. | The ball and the cube now share a solver: their HUD lines say "(solver shared by 2 bodies)". Drag the ball onto the cube: they collide instead of passing through. The FPS is higher than before (about 47 at a 50 Hz display, from about 35). | ✅ |
| 35 | Open **Gpu Diagnostics**, press "Run Phase 4 scene benchmark" and wait (about 30 s; each rig appears in turn). | Four rows: rotating_sphere_layers about 100 ms per tick (about 10 fps), interactive_pull about 17 ms, collider_sweep about 10 ms, cloth_on_softbody about 13 ms (on the dev GPU). The rows are appended to the CSV file named above them. | ✅ |
| 36 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 7: convergence gate and sleeping

Bodies at rest fall asleep (no simulation, no GPU work) and wake when something near them moves.
The HUD line of a sleeping body ends in "ASLEEP".

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 37 | Open **Soft Jelly** and wait. | After about a second the three puddings' HUD lines say ASLEEP; they stay drawn, exactly still. | ✅ |
| 38 | Press S (shake). | They wake at once (ASLEEP goes) and wobble with the plate; press S again: they settle and fall asleep again within a few seconds. | ✅ |
| 39 | Open **Cloth On Softbody** and wait about 5 s. | The sheet and balls fall asleep in place; nothing visibly jumps or freezes mid-motion. Press Space (drop again): they wake and drop. | ✅ |
| 40 | Open **Cloth Hanging**. | It keeps swinging; never ASLEEP. Arrow keys move the pins as before. | ✅ |
| 41 | In **Soft Jelly**, run from the editor, switch the Scene dock to **Remote**, select `SoftJelly/Plate/Pudding1` and set Convergence Tolerance to 0.5; click back into the game and shake (S). | It wobbles as before (no visible difference). Its HUD line no longer says "solver shared", and shows "15 iters (N run)" with N below 15 at times, more often at rest. | ✅ |
| 42 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 7: off-screen policy

`when_off_screen` (Solver group): Keep, Reduce (fewer iterations) or Freeze while no camera shows
the body. In the rigs, middle drag pans the camera and right drag orbits it.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 43 | Run **Cloth Hanging** from the editor. In the Remote scene tree select `ClothHanging/Curtain` and set When Off Screen to Freeze. Click back into the game and pan or orbit until the curtain is out of view. | Its HUD line ends in "FROZEN (off screen)" and the GPU time stops changing. Bring it back into view: within a frame it swings on from where it stopped (no jump). | ✅ |
| 44 | Pan it out of view again, hold the Right arrow for about a second (the curtain's node moves right), then bring it back into view. | The curtain is at its new place, hanging from its pins: it moved with its node instead of staying behind, and it does not stretch or snap. | ✅ |
| 45 | Set When Off Screen to Reduce (Off Screen Iterations 3) and pan it out of view. | The HUD line ends in "off screen" and shows "3 iters" instead of 6; the GPU time drops by about half. Back in view: 6 iters. | ✅ |
| 46 | Set it back to Keep and pan it out of view. | Nothing changes: it keeps swinging at 6 iterations, no "off screen" on the HUD. | ✅ |
| 47 | Turn on Project Settings > Rendering > Occlusion Culling > Use Occlusion Culling. In **Cloth Hanging** set the curtain to Freeze again and orbit below the floor, looking up at the curtain through the floor's middle. | The HUD line ends in "FROZEN (off screen)" within a few frames (the floor's occluder hides it); orbit back above: it swings on. With occlusion culling off it never freezes there. | ✅ |
| 48 | In **Cloth Hanging** (curtain on Freeze) orbit so the curtain is just out of view but its shadow on the floor is in view. | Not frozen while the shadow is in view; turn so the shadow leaves the view too: FROZEN. In the Remote tree, untick Off Screen Shadows on the curtain: it freezes as soon as the curtain itself is out of view. | ✅ |
| 49 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 7: convergence gate on by default

`convergence_tolerance` now defaults to 0.1 (it was 0): bodies at rest run fewer iterations, with no
measurable change in how they move (see the user notes). HUD lines may now show "(N run)" after
the iteration count in every rig.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 50 | Open **Soft Jelly** and wait until the puddings rest. | Their HUD line shows "15 iters (N run)" with N well below 15 (often 1-6), and the GPU time is about half what it was (about 4 ms instead of 8). Shake (S): N rises while they wobble, and they wobble as before. | ✅ |
| 51 | Open **Soft Drop** and watch the ball land and bounce. | It bounces and settles as before (about four visible bounces, then rolls a little). In the Remote tree set the body's Convergence Tolerance to 0 and press Space: the HUD shows "15 iters" without "(N run)", and the bounce looks the same. | ✅ |
| 52 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 7: shared solvers build once per frame

Bodies added or reset in the same frame now build their shared solver once, at the end of the frame,
instead of once each, and each rebuild is about ten times faster (shared render shaders,
buffers cleared on the GPU, each body's contact filter cached). The HUD does not show it; the stalls
do.

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 53 | Open **Soft Stress** (GPU) and press Up until 64 balls. | Each step up shows its balls within about half a second at 64 (it used to freeze for many seconds: 39 s at 64 balls in the benchmark). The balls fall and pile as before. | ✅ |
| 54 | With 64 balls press Space (drop again). | They reappear at the top within about half a second and fall again (one rebuild, not 64). | ✅ |
| 55 | Open **Cloth On Softbody**, press Space a few times, then M twice. | The sheet drops again each time over the two balls, which reset with it; with M the sheet switches between matched and default settings as before. | ✅ |
| 56 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |

## Chunk 7: per-body sleep

A body that rests for 2.5 s while others in its shared solver keep moving is parked: taken out of
the solver and drawn where it stopped. Soft Stress's info line counts them ("(N parked)"); a body's
HUD line in the other rigs ends in "PARKED".

| # | Step | Expected | Pass? |
|---|------|----------|-------|
| 57 | Open **Soft Stress** (GPU), press Up to 16 balls and wait until they rest in the tray. Grab a ball on top (left mouse), lift it about half a metre above the pile and hold it there. | About 3 s after the others come to rest the info line shows "(15 parked)" and the bodies' time drops (blue line: about 21 ms to 8 ms per tick, or lower). The parked balls look exactly as they were. | ✅ |
| 58 | Still holding it, lower the ball slowly onto the pile. | The parked count drops back before it touches (the balls it nears return to the solver, with one short hitch at most), and it presses into them and they move as before: no ball passes through another. | ✅ |
| 59 | Release it and wait. | Everything settles and the bodies' time drops to almost nothing (the whole group asleep). Grab any ball: everything wakes as before. | ✅ |
| 60 | Press Space (drop again) with 16 balls, then grab one ball and drag it around the tray floor in circles while the others rest. | Balls far from the dragged one park after about 3 s; balls it comes near return first and are pushed aside, never passed through. | ✅ |
| 61 | Run `python tools/check.py` (editor closed). | Every step ok. | ✅ |
