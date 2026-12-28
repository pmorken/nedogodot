# User notes

Practical notes for using nedogodot in a project. Design and development details are in
[PLAN.md](PLAN.md).

## Performance: how fast the cloth moves matters

On the GPU backend, the cost of a frame depends less on the vertex count than on how often the
solver has to re-detect contacts.

- **Why:** self-collision safety (DAT) only certifies motion within a budget around the positions
  where contacts were last detected: `0.85 × query_radius / 2`, about 8.5 mm at the default 2 cm
  `query_radius`. When a vertex reaches that budget, the solver detects contacts again before it
  continues. At the default 300 steps per second, cloth moving faster than about 2.5 m/s re-detects
  in almost every substep.
- **One fast vertex is enough:** the whole cloth is re-detected when any single vertex reaches its
  budget, so a large cloth with a flapping edge or a sliding fold keeps re-detecting even when most
  of it is at rest.
- **Cost:** one detection costs about as much as a few solver iterations, more where cloth lies
  densely on itself (measured on an RTX 5070 Ti: about 0.8 ms at 3,000 vertices on two stacked
  layers).

Measured on an RTX 5070 Ti, 5 iterations x 5 substeps per frame (Phase 2 chunk 6):

| Scene | Vertices | Detections per frame | Time per frame (ms) |
|-------|----------|----------------------|---------------------|
| One sheet draped over a sphere, 2-8 s after the drop | 3,025 | about 0 | 6.3-7.7 (GPU time) |
| Two stacked layers on a sphere and floor, falling | 3,042 | 7.6 | 16 (record + GPU + wait) |
| The same, 2 s after the drop (the layers keep sliding) | 3,042 | 7.9 | 17.5 |
| The same, settled | 242 / 1,058 / 10,082 | 0 / 0.1 / 0.15 | 6.1 / 7.0 / 25.7 |

Reproduce the two-layer rows with Gpu Diagnostics (Run GPU benchmark), and a single sheet with the
Stress rig.

What you can adjust:

- `query_radius`: a larger radius gives a larger motion budget, so fewer re-detections for fast
  cloth, but each snapshot holds more contact pairs (more memory, slower detection and contact
  forces). A smaller radius does the opposite.
- `iterations` and `substeps`: the per-iteration cost is paid `iterations x substeps` times per
  physics tick.
- `self_collision`: off skips detection and DAT entirely, if the cloth cannot fold onto itself.

The HUD in the test rigs shows the detections per step and the GPU time per tick, which makes the
effect of these settings visible.

**Where the GPU time goes:** `NedoGpuDiagnostics.set_stage_profiling(true)` makes the GPU body
groups time the stages of one substep a frame (Godot records at most 256 timestamps a frame), and
`get_last_step_stats()` then carries `gpu_stages` (stage name to GPU ms) next to `gpu_ms`. It needs
drawn frames and slows the step a little. With several groups, the first to step in a frame is the
one timed, so profile one at a time for a steady reading.
`NedoGpuDiagnostics.set_dispatch_profiling(true)`, with stage profiling on, times each kernel
instead: a window of up to 200 dispatches a frame, round the substep in a few frames, then
`gpu_dispatches` {kernel: GPU ms of one substep}, `gpu_dispatch_calls` and `gpu_dispatch_count`
in the stats (the kernels serialised, so they sum a little over the stages).
`measure/character_profile.gd` prints the character's profile (any animation; iterations, query
radius, garments and substeps as arguments; `dispatches` for the kernels). The character's
dance, one substep of five (RTX 5070 Ti; Phase 10):

| Stage | 3,857 vertices (ms) | 8,081 vertices (ms) |
|-------|---------------------|---------------------|
| The network (8 iterations) | 1.17 | 2.73 |
| Contact forces (`gradient`, 8 iterations) | 0.72 | 1.80 |
| The body's copies: new pose and bounds, contact planes, refresh | 1.14 | 1.43 |
| Contact detection: finding the pairs | 0.44 | 1.00 |
| Contact detection: grid, incidence | 0.41 | 0.79 |
| DAT projections | 0.40 | 0.63 |
| A substep in all | 4.3 | 8.4 |
| A tick (5 substeps) | 21.1 (43 fps) | 43.3 (22 fps) |

Detection runs in most substeps of the dance (the cloth moves past its motion budget), and finding
the pairs is the testing of the candidates in the grid's cells around each vertex and edge. The
grid's cells are sized by the cloth; a body's triangles larger than the cloth's go into every cell
they overlap rather than enlarging every cell (before Phase 10 they did, and each edge tested 5,500
candidates to find 27 pairs: 2.5 ms of an 8K substep). A 1.5-2 cm `query_radius` costs the same
(smaller ones detect more often, larger ones find more pairs); 6 iterations, or 4 or 3 substeps a
tick, save less than their share, as detection runs more often. Still, for 30 fps at 8K: the dance
at 5 iterations takes 33.1 ms a tick, at 6 iterations and 4 substeps 31.1, both as clean as the
default (set them in `NedoCharacter.solver`, which applies each animation's when it starts). The
network's layers run at about a third of the GPU's 32-bit arithmetic peak; Godot's compute
shaders cannot use the tensor cores, which is what would make them much cheaper.

## Bodies share one solver (and only then collide)

On the GPU, a body's step costs about the same whatever its size (about 7-8 ms per tick on an
RTX 5070 Ti at upstream's 15 iterations x 5 substeps): the time goes into the chain of dispatches,
not the vertices. So bodies (`NedoCloth3D` and `NedoSoftBody3D`) whose settings match are merged
into one solver automatically, and the whole group costs about as much as one body. **Bodies collide
with each other only within one solver.**

- **Which bodies share:** same backend, weights, time step, substeps, iterations, damping,
  self-collision, query radius, filter rings, contact and collider settings, gravity scale,
  external acceleration, collision mask and friction (soft bodies also Poisson's ratio, Lame shift
  and rest exclusion radius, but not internal_damping; cloths the ratio of stretch to area stiffness), in the same World3D,
  and not overlapping each other when they join. Cloths may lie inside each other's bounds (a vest
  over a dress) as long as neither passes through the other; a soft body may not overlap another
  body's bounds (it could lie wholly inside it without any crossing). Density, Young's modulus,
  cloth stiffness and bending may differ. A body whose setting changes at runtime moves to another group (its motion
  carries over).
- **Cloth with soft bodies:** their defaults differ (cloth: 8 iterations, 2 cm query radius, one
  filter ring, collider stiffness 1000; soft: 15, 5 mm, two, 10000), so by default a cloth passes
  through soft bodies. `cloth.copy_solver_settings(ball)` gives the cloth the ball's settings. With
  two filter rings a coarse cloth can fold into itself where it drapes; one ring on both avoids it.
- **A warning when it matters:** when bodies of different solvers touch, the Output says so once per
  pair and names the settings that differ.
- **They collide with each other**, which separate bodies do not.
- **They are coupled a little:** contacts are re-detected for the whole group when any of its
  vertices moves fast, and the optimizer's step size is shared, so a body does not move exactly as
  it would alone.
- **Opting out:** `share_solver = false` simulates a body on its own (it then passes through other
  bodies).
- **Coarse bodies under heavy load:** a body is never checked against surface pairs within
  `self_contact_filter_rings` of each other, and on a coarse mesh (a 4-cell ball) two rings cover
  much of it. Shared bodies can pile up and crush each other, which can fold such a body into itself
  for a moment. Use `self_contact_filter_rings = 1` or a finer mesh for bodies that get stacked.
- **Coarse bodies resting on each other:** contact concentrates on single surface vertices of a
  coarse mesh and can keep a few of its tets inverted (a 4-cell ball in a pile, even when barely
  squashed). Resolution 6 or finer avoids it; more iterations only reduce it.
- `get_last_step_stats()` reports the group: `group_bodies`, `group_vertices`, `group_id`,
  `group_builds`; the times and contact counts in it are the whole group's.
- **Joining, leaving and resetting rebuild the group's solver,** which stalls the game: about 1 ms
  for two 343-vertex balls, 8 ms for 16, 44 ms for 64 (dev machine, GPU). Bodies added or reset in
  the same frame build it once, at the end of that frame (`group_builds` counts the builds), so
  spawn a pile at once rather than one body per frame. Until then, `get_simulated_positions()`
  returns the start state; `simulate_steps(0)` builds at once.

Measured (Soft Stress rig, resolution-4 balls, GPU ms per tick): 4 balls 7.8 shared vs 30 separate,
16 balls 11.8 vs 119, 32 balls 17 shared. Larger groups are limited by the network (about 0.2 ms
per iteration at 5,000 vertices).

## Pins, grabbing and springs

- **Compliant pins:** `pin_stiffness` (N/m per pinned vertex) turns pins into springs, so they give
  under load; 0 (default) keeps them exact. Switching between 0 and non-zero rebuilds the solver
  (the motion carries over).
- **Grabbing with the mouse:** add a `NedoGrabber` node anywhere in the scene: left drag grabs the
  nearest body under the mouse and drags it at the depth where it was hit. From script:
  `body.grab(ray_origin, ray_direction)` (then the `grabbed(point, distance)` or `grab_missed()`
  signal), `body.drag_to(point)`, `body.release()`.
- **The grab takes hold a frame or two late on the GPU:** the hit is found on the GPU and read back
  asynchronously (no stall); `is_grab_pending()` is true meanwhile.
- **How hard a grab pulls:** `grab_stiffness` is per kilogram of the body (400 by default, so a body
  hanging from the grab sags about g / 400 = 2.5 cm, light or heavy), shared by the vertices within
  `grab_radius` (3 cm) of the hit point. Heavy soft bodies stretch at the grabbed spot; a larger
  `grab_radius` spreads the load.
- **Capping the pull:** `grab_reach` (metres, 5 cm by default) is how far each grab spring may
  stretch; beyond it the spring pulls with a constant force, so dragging the mouse far away pulls
  no harder than `grab_stiffness` x `grab_reach` per kilogram (400 x 0.05 = 20 N/kg, 2 g). With no
  cap (0) a fast drag tears the grabbed patch out: the grabbed vertices race ahead of the rest
  faster than the solver passes the tension on (a curtain shaken with the mouse stretches its
  edges to 4-13 times their length; about 2.5 at 5 cm). A free body needs more than its weight to
  be lifted (over 2.5 cm at the default stiffness); below about 5 cm it rises slowly, and a capped
  grab carries a free sheet with a wider swing round the mouse. A garment attached to a moving
  body needs less: an uncapped drag, or one pulling with more than about the garment's weight,
  stretches it against its band until the solver gives way (the cloth tears off and through the
  body).
- **Springs from script:** `set_attachments(vertices, targets, stiffness)` pulls simulated vertices
  towards world-space targets until `clear_attachments()` (Soft Recover holds bodies flattened this
  way).

## Mesh colliders

`ConcavePolygonShape3D` and `ConvexPolygonShape3D` collide with cloth and soft bodies like the
other shapes (sphere, capsule, box, world boundary), static or moved through their node (rigid
motion only; for skinned meshes see the next section).

- **Concave shapes are solid behind their front faces.** A closed mesh works as expected; an open
  one (terrain, a wall) pushes bodies out through its front side, so face its front towards them.
- **Separate pieces in one shape are separate colliders** (one contact per vertex and piece); pieces
  that touch at a vertex count as one.
- **Contact planes act per simulated vertex**: a sharp edge or a thin feature smaller than the
  spacing of the vertices could poke between them; colliders_in_dat (below) prevents that.
- **Only nearby colliders cost anything:** each tick a body checks only colliders within 0.5 m of
  it, and vertices more than 10 cm from a mesh's bounds skip the search. The step statistics'
  `colliders` counts the colliders included (one per piece).
- A shape's mesh is prepared once and reused; editing the shape's data rebuilds it at the next tick.

## Skinned colliders: NedoSkinnedCollider3D

A character's body collides through a `NedoSkinnedCollider3D` node: point its `mesh_instance` at
the skinned `MeshInstance3D` (or at a hidden, lower-resolution proxy skinned to the same skeleton)
and give it a `collision_layer` the bodies' `collision_mask` includes. Each tick it skins its own
copy of the mesh on the CPU (Godot's skinned vertices stay on the GPU) and the cloth collides with
it as with a mesh collider whose vertices move.

- **Animate in the physics process.** The pose is read when the cloth steps. Set the
  `AnimationPlayer` / `AnimationTree`'s `callback_mode_process` to Physics, or the collider is a
  tick away from what is drawn (the node warns in the editor). A script that poses bones should do
  so in `_physics_process`.
- **Call reset() after a jump** (a teleport, an animation cut): the collider then starts the next
  tick at the new pose. Without it the jump is one tick's motion and sweeps the cloth along.
- **Prefer a proxy of 5-10K triangles.** Every mesh collider costs GPU time per substep, about
  0.3-0.8 ms for 8K cloth vertices near 5K-50K triangles; skinning and uploading the mesh cost
  well under a millisecond on the CPU.
- **excluded_bones** leaves out the triangles that mostly follow those bones or their children,
  such as the hands, which often clip into clothes in animations. **But it opens the surface
  where the part joined** (leaving out the hands opens the forearms at the wrists): cloth that
  reaches an open part's inside is pushed by contact it is deep behind, with a force growing as
  the square of the depth, and the solver blows up (the whole garment flies apart for a moment and
  may end up through the body). Keep the surface closed wherever cloth can reach it: leave a part
  out only if cloth never comes near it, or give it a closed low-poly stand-in instead.
- **A proxy for detailed parts:** hands and other many-triangled parts can be replaced in a proxy
  by a convex hull per bone, bound to that bone alone (`tools/examples/make_character_proxy.py`
  does it for the character's hands: the body as it is, each wrist capped, a hull of 24 points
  per finger segment and 48 for the palm). Neighbouring hulls overlap at the joints, so they follow
  any finger pose. Keep each hull a separate shell (no vertex shared with another; the tool pushes
  them out by 1 mm), or the collider welds them into one non-manifold part. The proxy goes under
  the character's `Skeleton3D` as a hidden `MeshInstance3D` with the mesh's `Skin`.
- **Creases pinch.** Where a limb bends sharply (an elbow past 90 degrees), linear blend skinning
  folds the mesh into itself and cloth caught in the crease can end up inside one of the two
  surfaces.
- **In DAT** (with `colliders_in_dat`, the default): not even a fast limb cuts through the cloth.
  Its DAT copy is held back vertex by vertex where cloth is in the way, so only the part of the
  body that pushes into the cloth lags. In a crease that folds into itself (see above) the cloth
  trapped there holds the copy back for as long as the limb stays bent: the skinned surface then
  passes through the cloth in the crease (the cloth stays outside the copy) and the step costs more
  (see the Phase 5 findings: about twice the GPU time in `skinned_arm.tscn`). A `reset()` starts
  the copies afresh at the new pose; a copy that would start across the cloth waits outside DAT
  until the two are apart, as any DAT collider does.
- **Counting crossings:** `count_collider_crossings(get_skinned_vertices(), get_triangles())` on a
  cloth or soft body counts the edges of either that pass through the faces of the other.

## Surface attachments: attach_to

`attach_to(collider, vertices, stiffness)` on a cloth or soft body binds simulated vertices to the
nearest point of a `NedoSkinnedCollider3D`'s surface, where they are when you call it, and from
then on holds each to that point as the body moves.

- **Springs or hard (`stiffness`):** above 0 (1000 N/m per vertex by default, as upstream) each
  vertex is pulled towards its point by a spring, so the attachment gives a little: a waistband, a
  collar, a sleeve's shoulder seam. 0 attaches hard, as pins with `pin_stiffness` 0: the vertices
  are placed on their points every substep and never drift (attaching or detaching hard rebuilds
  the body's solver, keeping its state). Use hard for an object fixed to the body (a pad strapped
  to the hand, a watch, armour): springs only approximate the position, and after a jump the
  contact with the collider can outpull them and leave such an object resting on the wrong side.

- **Which vertices:** a list of simulated vertex indices, or none for the vertices whose vertex
  colour has green above 0.5 (as pins use red; white counts as both).
- **Bind where they should stay:** the binding keeps each vertex's offset from its triangle, in the
  triangle's frame, so place the cloth on the body (or simulate it into place) first. Calls add up;
  `detach_from(collider)` (or `detach_from()` for all) lets go.
- **Independent of collision:** the collider need not be in the body's collision mask, and a
  disabled collider still carries its attachments. Rebuilding the collider's mesh (another mesh,
  skin, skeleton or excluded bones) makes its attachments stale: they stop pulling, with a warning,
  until `attach_to` is called again.
- **A small attached soft body is cheaper on the CPU** (`backend = CPU`), and an attached pad does
  not need `colliders_in_dat`: with a skinned arm's 2,000 triangles in its DAT, a 60-vertex pad's
  step costs more than twice as much.
- **Call `reset()` on the collider after a jump** (an animation cut, a teleport): the attached
  bodies then jump with it, at rest, by the rigid motion that best takes their attached vertices to
  their new points (on the GPU this reads the state back once). The attachments start where they
  belong instead of dragging the body across, through the collider. A jump of the collider that is
  not reset is a very fast motion to the cloth: springs pull no harder than at two DAT motion
  budgets of stretch (1.7 cm at the default query radius; normal tracking stays far below), so the
  body is drawn there over a few ticks rather than torn apart, but it may come to rest off its
  spot, and hard-attached vertices are dragged across by DAT a budget at a time.
- Targets are the collider's surface at the end of each substep (upstream takes them from the DAT
  copy, which differs only while the copy is held back).
- **The first `attach_to` also turns on recovery** against that collider: a body that stays crossed
  with it is put back at its start state (see "When garments blow up" under "Dressing a
  character"). Set `recover_crossings = false` on bodies meant to pass through it.

## Garments: rest_from_uv and stitches

Two ways to make a garment from a sewing pattern, both on `NedoCloth3D` (group *Garment*):

- **A garment modelled in 3D, its UVs the pattern (`rest_from_uv`):** each triangle's rest shape
  is its UV triangle times `uv_scale` (metres per UV unit) instead of its shape in the mesh, so the
  cloth keeps the pattern's proportions however carelessly the 3D shape was modelled: a straight
  tube whose UVs are a flared skirt's pattern hangs flared. Vertices split only by UV seams are
  welded (by position, as always), so a seam is exact and needs no stitches. Only lengths and
  angles of the UV triangles count (they may be mirrored or turned, and panels may lie anywhere in
  UV space); the node's scale is not applied to them. Bending still rests flat, as upstream.
- **Panels that start apart (`stitches`):** pairs of points in the mesh's space. The first point
  of each pair is taken to the nearest simulated vertex, the second to the nearest point of an edge
  not touching that vertex (within 1% of an end, the end itself), and a stitch pulls the vertex onto
  that point with `stitch_stiffness` N/m (upstream's StitchEnergy; 100 by default, upstream uses
  10 to 1000). The skirt's tension holds a seam open by about tension / stiffness: in the
  `panel_sewing` rig about 1 cm at 10 N/m, 1 mm at 100 and 0.1 mm at 1000. Points more than 5 mm from the
  mesh give a warning. Stitched vertices are not contacts (upstream's stitch contact filter: a
  vertex stitched onto a vertex counts as that vertex, one stitched inside an edge as a vertex of
  that edge and its faces), so a closing seam is not pushed apart, and `count_self_intersections`
  does not count a closed seam. `get_stitch_count()` and `get_max_stitch_gap()` (metres; on the
  GPU a read back) tell how the sewing goes. Changing `stitch_stiffness` keeps the simulation;
  changing `stitches` rebuilds it.
- A stitched garment shares a solver with other bodies like any cloth.
- `tools/examples/make_garments.py` writes the examples used by the `panel_sewing` rig: a dress
  form, a skirt in four panels with its stitches, and the flared tube.
- **Cost:** in `panel_sewing.tscn` the 924-vertex skirt takes about 18-21 ms per tick on the GPU
  (5 substeps, 8 iterations, wall time with a read back) while sewing and hanging on the dress form
  (its 1,632 triangles in contact and DAT); the stitches themselves are one small dispatch.

## Dressing a character

The `character_dress` rig puts these together: a CC0 mannequin (`mannequin.glb`, given a feminine
figure by `tools/examples/shape_character.py` as `mannequin_f.glb`) dancing, idling, walking or
jogging in a dress and an open vest (`NedoCharacter` in `rigs/common/character.gd` does the
set-up). What it took:

- **Reshaping a skinned character for its garments** (`shape_character.py`): a smooth warp of the
  bind pose weighted by the bones that carry each vertex keeps the animations working. Moving a
  part (narrower shoulders: the arms 2 cm in; smaller feet) moves its joints too: the skin's
  inverse binds, the joint's rest translation and the animations' translation keys (glTF exports
  often key every bone's translation at its rest, and those keys would put the joint back). Then
  remake the proxy and the garments from the result, and measure again: the arms 2 cm in left the
  cloth as clean as before. A low-poly source cannot take a rounded shape (a bust on edges of
  4 cm reads as pectorals): subdivide the region first, splitting edges by their ends' positions
  so the surface stays closed across UV seams. The proxy grows with it (the subdivided chest cost
  about 2.5 ms a tick).

- **The collider on a proxy of the character's mesh** (`mannequin_f_collider.glb`: the body as it
  is, each hand a convex hull per bone; 5,240 triangles in 37 parts where the mesh has 13,744),
  the animation in the physics process. The mannequin is built of separate segments with joint
  rings between them; a proxy of the segments alone (5,700 triangles) let the cloth fall into the
  gaps at the joints. A proxy must be closed where the cloth touches it. Leaving the hands out
  (as upstream does) opened the arms at the wrists and blew the solver up every few seconds of
  dance, where the vest's hem passes the hands; the full hands cost about 9 ms of GPU per tick,
  the hulls about 2 (the dance with the earlier, longer dress and the vest: 32.5 ms, 28.5 fps;
  39.5 ms and 24 fps on the full mesh). `NedoCharacter.mesh_crossings()` counts the cloth's
  crossings with the drawn mesh.
- **Garments modelled around the bind pose, clear of the body.** Hold the bind pose for a moment
  (the garments settle) and blend into the animation (the rig: 0.5 s, then a 1 s blend). A body
  part that crosses a garment when it would join DAT waits outside it and the cloth falls through
  it (`waiting_colliders` in the stats: it should stay 0).
- **Bands attached** with `attach_to` (green vertices: the dress's top, the vest's collar), so the
  garments stay where they were put however the character moves. A band that passes under the
  arm is better left free there, and well round to the back: the arm drags it into the armpit,
  and a swinging arm catches it behind (the dress's band is free 70 degrees either side of the arm;
  the vest's armholes reach 135 degrees from the front, for the same reason).
- **Grabbing a garment on a moving character:** give the garment a `grab_reach` of about 1 cm
  (`NedoCharacter` does). Without one, dragging it far or fast, or letting go after pulling it out,
  tears it off its band and through the body; with it the mouse only tugs at the garment. On the
  proxy, 2 and 5 cm still let a drag back through the body pull the dress into it.
- **Layers in one solver:** the vest and the dress share it (they collide; `group_bodies` is 2).
  `dress.count_collider_crossings(vest.get_simulated_positions(), vest.get_simulated_faces())`
  counts crossings between them.
- **Room between the limbs and the body.** Cloth caught between two body parts that come together
  (an arm against the side, a hand against the thigh) holds their DAT copies back: the body visibly
  passes through it, and each held copy costs (a tick of hundreds of milliseconds once several
  are held). The mannequin's upper arms come within 1.2 cm of its sides in the dance, so the dress
  fits within 6 mm there and the vest has no side panels or sleeves. Where the animation itself
  brings two parts together, no garment fits between them: the idle swings the right hand into the
  thigh (its proxy 1.5 mm in), so `NedoCharacter` turns the upper arms out 3 degrees in the idle
  (`ARM_SPREAD`, after the animation each tick; eased in). Find such contacts by measuring the
  proxy's parts against each other over a loop.
- **Cut for the motion.** A skirt fitted over the hips is caught in the hip crease when the thigh
  rises, and a hem near the knee is caught behind it as the heel kicks up: the jog crossed the
  body thousands of times and slowed the solver to a second a tick. The dress flares from the
  waist to a hem at mid-thigh instead. Slits, a fuller hem or a shorter skirt fitted to the hips
  did not help.
- **The jog runs at 10 substeps** (`NedoCharacter.SOLVER`: [substeps, iterations] per animation,
  set when it starts; the rest at 5 substeps a 60 Hz tick and 8 iterations). Its thighs rise into
  the skirt at 6-8 m/s, faster than 5 substeps let the cloth move out of their way: their DAT
  copies were held behind the hem a third of the time while the drawn legs passed through it. At 10
  substeps and 5 iterations (about the same GPU time a tick) that is 8-12 % of the time, a tick or
  two per stride, each crossing gone within 0.25 s; jogged for minutes the garments stay on and
  nothing needs re-placing. The other animations stay at 5 substeps: 10 would cost them 8 ms a
  tick and damp their swing. Phase 8 found more substeps no help for the jog, but a contact bug
  (see "When garments blow up") blew the garments up before the substeps could show.

- **Cost** (RTX 5070 Ti, the dress and vest, 3,857 cloth vertices, 8 iterations): the dance about
  21 ms of GPU per tick (40 fps), the idle 18 (42), the walk 22 (39), the jog at its 10 substeps
  40 (22 fps; spikes to 70 while a copy is held); the walking rig 23-28.
  The same garments twice as fine (8,081 vertices) dance at 42 ms (21 fps), as clean; 33 ms at 5
  iterations, 31 at 6 iterations and 4 substeps (30 fps); see "Where the GPU time goes" above.
  Smaller collider triangles do not make detection cheaper: a proxy split to 4 cm
  edges (12,480 triangles) cost more in all (the body's copies and contact pairs).

### When garments blow up

Expect to meet this with your own characters and animations. The solver moves each vertex at most
8.5 mm per contact refresh (DAT's budget; with a 2 cm query radius), which is what keeps cloth out
of the body, and a body part faster than the cloth can follow is held back as a copy behind it
while the drawn part passes through. Nothing warns you: watch `max_speed`, `held_colliders` and
the crossings (`count_collider_crossings`) in a measure of your own over a minute or more of each
animation (`measure/character_stability.gd` is a template). The usual causes and remedies:
- *Fast limbs against loose cloth* (past about 3-5 m/s: runs, kicks, spins): more substeps for
  that animation (the jog's 10 instead of 5; trade iterations for them to keep the cost), a cut
  that gives the limb room (a skirt flared from the waist, no hem where a knee rises), slower
  animation, or the garment attached closer to the moving part. Watch `held_colliders`: the
  share of ticks with a copy held is the share the drawn body crosses the cloth.
- *Loose panels* (an open front, a cape) hanging from a single band: they are flung over the body
  and tangle. Attach their hems or corners as well.
- *Cloth pinched between two body parts* that come together (arm against side, hand against
  thigh): give the garment room or move the limbs apart (`NedoCharacter.ARM_SPREAD`).
- *Grabs*: give the garment a `grab_reach` (1 cm on a character).
- More iterations or contact stiffness seldom help a fast limb and can make it worse.
- *Cloth far from a folding body part*: fixed in Phase 9. A body mesh's contact planes decided
  inside from the closest feature's normal, which errs where a skinned surface folds (a neck bent
  forward called a vest collar 16 cm off it 16 cm deep inside the torso); the force grows with the
  square of the depth, and since the solver's step size is shared by the whole garment, one such
  vertex threw both garments at 25-40 m/s. Body parts in DAT now push cloth out only (DAT keeps it
  outside them). A mesh collider that is not in DAT (self-collision off) still decides inside, so
  keep such colliders closed and unfolded.

**Recovery** (`recover_crossings`, on by default). Cloth thrown inside the body never comes back
by itself: contact pushes it further in, and it jitters there, holding the body's DAT copies back,
long after the motion that put it there. So a body attached to a `NedoSkinnedCollider3D` (its
first `attach_to` makes that the recovery collider) is checked about every 0.25 s for crossings
with that collider's surface (a read back from the GPU), and once it has crossed at every check
for `recover_time` (1 s) it is re-placed: every body on that collider in its solver goes back to
its start state (`initial_positions`, else its rest shape) at rest, and the collider's pose blends
from the skeleton's rest pose to the live one over `recover_blend_time` (1 s), so DAT fits the
cloth back onto the body as it did at the start, while the character keeps moving. A grab is
let go. Each body emits `recovered()` (`get_recovery_count()` counts them; `recover()` does it
on demand).
- It is a safety net. Nothing in the `character_dress` rig sets it off, the jog included (minutes
  of each animation with no re-place): the solver removes its own crossings within a tick or two.
  Expect it with animations faster than your garments were cut for, or a drag through the body.
- It relies on the garments starting clear of the collider's rest pose, as garments modelled on
  the T-pose do; attach them in that state.
- Re-placing from where the cloth was bound on the moving surface does not work: loose cloth sits
  up to 20 cm from the nearest body triangle, and that offset turns with the triangle, so a hem
  bound to one thigh swings through the other leg (hundreds of crossings after every re-place).
- The garment visibly jumps and re-fits over the blend. Turn it off where that is worse than a
  crossing (`recover_crossings = false`), or hide the moment with the signal.
- During the blend, everything that collides with that collider sees it blending from the rest
  pose, not only the re-placed garments.
- A body crossing itself or another garment, but not the body, is not re-placed.

## Characters moving through the world: motion_frame and inertia_scale

A garment on a character that walks, runs or rides through the world is dragged at the
character's full speed. Two properties of the garment change what it feels:

- `motion_frame`: the Node3D it moves with, usually the character's root (for a garment that is
  the character's child, `NodePath("..")`; `NedoCharacter.set_inertia_scale()` sets both).
- `inertia_scale`: how much of that node's acceleration the garment feels. 1 (the default) is all
  of it, as without a frame; 0.5 swings it half as far when the character starts, stops or turns;
  0 moves it with the character as if it stood still. Other engines offer the same setting for
  the same reason: real-time characters accelerate far harder than people do.
- With a frame, `damping` slows the garment relative to the frame, not to the world, so a
  character moving steadily drags nothing back (without one, damping acts like a head wind).
- Only the frame's origin counts: its turning on the spot is felt in full.
- The frame's motion is estimated from its origin over the last ticks, so a teleport reads as a
  huge acceleration: call `reset_motion_frame()` after moving the character in one jump.
- Bodies sharing a solver must have the same frame and scale (otherwise they get separate solvers
  and do not collide).
- Place a character, and turn it, before it enters the tree, where its garments are attached.
  Moving it afterwards in one jump leaves the garments where they were (about 1,000 crossings in
  the walking rig before this was fixed).
- **Speed limit:** cloth moving faster than about 3 m/s outruns DAT's motion budget (8.5 mm a
  substep at the default `query_radius` and time step) and lags and jitters whatever the scale:
  a sheet carried rigidly (inertia scale 0) by a frame accelerating at 2 m/s² stays put up to
  3 m/s, then jumps about by over a centimetre (2.5 cm behind at 10 m/s). The scale does not
  change that: it changes how the garment swings relative to the character, not how fast it moves
  through the world.

The Character Walk rig walks the character round a circle at its walk's stride (1.06 m/s; I
switches the inertia scale). Measured with real frames (RTX 5070 Ti, 20 s per row,
`measure/character_walk.gd`): no crossing at any scale; 27 ms of GPU a tick at 1.06 m/s, 33 at
1.6 m/s. At walking pace on a 1.5 m circle (0.75 m/s² towards its middle) the scale changes little.

## Thin and fast colliders: colliders_in_dat

With `colliders_in_dat` (on by default), the triangles of box, concave and convex polygon shapes
and of skinned colliders (`NedoSkinnedCollider3D`) take part in DAT, so no simulated vertex or edge passes through them, however thin or fast they
are: a 4 mm blade pushes a curtain along instead of cutting it. Spheres, capsules and world
boundaries keep the contact planes only (they are round or unbounded, and cannot cut).

- **A collider can be held back.** When the cloth cannot get out of the way (pinned above and pushed
  hard, or trapped between two colliders), the simulation holds the collider's copy back until the
  cloth gives way: on screen the collider seems to pass into the cloth for a moment. The step
  statistics' `held_colliders` counts colliders more than 1 mm behind (the HUD shows "held").
- **A collider that crosses the cloth waits.** DAT keeps a crossing that is already there, so a
  collider that crosses the cloth when it would join DAT (it starts inside it, it pierced the cloth
  while colliders_in_dat was off, or it comes near already through it) stays out: it passes
  through the cloth without any contact until the two are apart, then joins. The HUD shows it as
  "waiting" (`waiting_colliders` in the step statistics). On the GPU each check reads the cloth
  back (a short stall, every 5th substep while one waits).
- **Fast colliders cost more:** a collider moving farther than DAT's motion budget (about 8.5 mm
  per substep at the default 2 cm query_radius) makes the contacts be detected again (about 2 ms
  each for a few thousand vertices). Slower colliders, or more substeps, avoid that.
- **Large colliders are cheap, many large triangles are not:** triangles much larger than the
  cloth's (over 4 times its largest face, or 8 cm: a floor, a big box) are tested against every
  simulated vertex directly instead of through the detection grid, up to 64 of them; beyond that
  they go into the grid. On the GPU a collider triangle larger than the cloth's goes into every
  grid cell it overlaps (up to 64), and the cells grow only to a third of the largest such
  triangle; on the CPU the cells grow to fit it, and detection slows. For level geometry made of
  many big triangles, prefer simple shapes near the cloth or turn colliders_in_dat off.
- Turning it off (`colliders_in_dat = false`) leaves only the contact planes: cheaper, and fine for
  round or thick colliders. Bodies with different values do not share a solver.
- When the set of colliders in DAT changes (one comes within 0.5 m, or leaves), the GPU solver
  rebuilds its contact buffers and reads the colliders' state back: a short stall.

## Sleeping

A body whose vertices all move slower than `sleep_speed` (2 cm/s by default) for half a second,
while nothing near it moves, falls asleep: it stops simulating (no GPU work) and keeps drawing its
last state. `is_sleeping()`, `went_to_sleep` / `woke_up`; `can_sleep = false` turns it off.

- It wakes when a collider near it moves, appears or leaves, its node moves (its pins follow), gravity
  or `external_acceleration` changes, it is grabbed, or on `wake_up()`, a settings change,
  `set_simulated_positions` or `set_attachments`. Changing anything else from a script (a collider's
  shape resource, say) does not wake it: call `wake_up()`.
- Bodies sharing a solver need the same `can_sleep` / `sleep_speed`. They sleep together when all
  rest; and a body that rests for 2.5 s while others keep moving is *parked*: taken out of the
  shared solver (which then costs less: about 0.9 ms of GPU time per tick per 343-vertex ball) and
  drawn where it stopped. It counts as asleep (`went_to_sleep`, `is_sleeping()`; stats `parked`,
  and `group_parked` on the others). It is only parked while no moving body is near it, and is put
  back (one solver rebuild, a few ms) when a moving body comes near, before they can touch, or when
  disturbed as above. A resting pile parks together; a body touching one that keeps moving stays
  in.
- Resting cloth never quite stops (single vertices flicker at a few cm/s), which is why the threshold
  is not near zero; a sleeping body stops that flicker too.
- `simulate_steps` follows the same rules: a sleeping body is not stepped unless disturbed.

## Off screen: when_off_screen

`when_off_screen` (Solver group) says what a body does while no camera shows it:

- **Keep** (default): simulates as usual.
- **Reduce**: runs `off_screen_iterations` iterations (3 by default) instead of `iterations`. The
  body keeps moving and colliding, a little softer and stretchier. A soft jelly at 15 iterations
  takes about a quarter of the GPU time at 3. Do not go below 3: at 1 iteration the solver
  converges so poorly that contacts cost more than the iterations saved.
- **Freeze**: stops simulating (no GPU work) until a camera shows the body again. It keeps its pose
  relative to its node: a cape on a character who walks off screen comes along when the character
  is seen again, instead of hanging where it froze. It then wakes, like a sleeping body woken. A
  body already asleep stays asleep instead (it costs nothing either way).

Things to know:

- "On screen" is decided by a `VisibleOnScreenNotifier3D` around the body's bounds. It counts the
  view frustum of every camera (split screen, SubViewports) and, when the viewport has occlusion
  culling on, occluders (`OccluderInstance3D`: ordinary meshes hide nothing).
- **Shadows of directional lights count** (`off_screen_shadows`, on by default): a second box is
  watched where the body's shadow falls from each shadow-casting `DirectionalLight3D` (visible,
  its cull mask including the body, the body casting shadows): on the collider a physics ray from
  the body along the light meets, or, with no collider in reach, all the way to the light's shadow
  max distance. So a body whose shadow may be in view keeps simulating. A shadow on a surface whose
  back faces the camera (seen from under the floor) doesn't count. It is conservative (a shadow
  that lands out of view, or on something with no collider, can still keep a body running), and
  it follows lights that turn or start casting shadows while a body is frozen. Only the camera of
  the body's own viewport is checked for the side of the surface. Shadows from omni and spot lights, and reflections, do not count yet.
- `is_on_screen()` reports it (always true with Keep). It reacts a frame or two late, so a body
  entering the view at speed can be seen frozen for a frame.
- A body frozen with its node standing still resumes exactly where it was; what moved into it
  meanwhile (a collider, another body) was not simulated and may end up inside it.
- Headless (a dedicated server) nothing is drawn, so every body counts as on screen.
- Bodies sharing a solver need the same `when_off_screen` and `off_screen_iterations`; the group
  counts as on screen while any of them is.
- `get_last_step_stats()` has `on_screen` and `frozen`.

## Fewer iterations at rest: convergence_tolerance

`convergence_tolerance` (Solver group, 0.1 by default) ends a step before its last iteration once
every free vertex is close to balance: its residual (force x dt^2 / mass, how far a vertex is still
off) is below this fraction of how far gravity moves a body in one step (|g| x dt^2, 0.1 mm at
300 Hz). `get_last_step_stats()["iterations_run"]` shows how many ran (on the GPU, of a step a frame
or two ago). 0 runs every iteration, as upstream does.

- At the default 0.1 it about halves the GPU time of bodies that settle (soft jelly 8.2 -> 4.0 ms
  per tick, a cloth on a sphere 3.4 -> 2.4 ms) with no measurable change in behaviour: a bouncing
  ball's bounce heights, impact times and squash stay within what a 1 um nudge to its start
  changes.
- Higher values save a little more and damp bounces slightly: at 0.25 the ball bounces about 1%
  lower, at 0.5 about 1.5%. A cloth pile resting on soft bodies saves nothing below 0.5 (stiff
  contact under load keeps the residual high).
- The exact trajectory differs from an ungated run, but so does any run nudged by a micrometre:
  a ball's roll and a cloth's folds are chaotic (centimetres apart within seconds). Runs repeat
  exactly on the same backend at any value.
- Stiff contact (layers pressed together, a pile under load) keeps the residual high, so those steps
  run every iteration as before.
- It is capped at 0.5: at 1 or more a body hanging still would never start to fall. With zero
  gravity there is no gate.
- Bodies sharing a solver need the same value.

## Contact signals

A body reports the colliders it touches: `collider_entered(node)` and `collider_exited(node)` when
that changes, and `get_colliders_in_contact()` for the current set. `node` is the collision object
(StaticBody3D, AnimatableBody3D, RigidBody3D, ...) whose shape is touched; several shapes of one
body count as one.

- **Touching** means a simulated vertex ends the physics tick within 1.5 x `collider_radius` of the
  collider's surface (the contact force acts within 1 x).
- **On the GPU the signals come a frame or two late** (the counts are read back asynchronously) and
  sample every frame or two, so a very brief touch (a bounce) can be missed, or a resting body that
  bounces be reported as leaving and touching again.
- Bodies sharing a solver each report their own contacts.
- A collider waiting to join DAT (it crosses the cloth) touches nothing until it joins.

## Reading GPU positions stalls the game

With the GPU backend (the default), a cloth or soft body lives in graphics memory and is drawn
straight from there; nothing is copied back to the CPU. That is where the speed comes from.

- `get_simulated_positions()`, `count_self_intersections()`, `count_inverted_tets()` and
  `get_rendered_positions()` / `get_rendered_normals()` break that: the game waits until the GPU
  has finished all its queued work, then copies the data back.
- That is fine in tests or now and then. The rig HUDs do it every 15 frames to count intersections.
- Avoid calling them every frame in game code, for example to attach objects to the cloth. There is
  no delayed (asynchronous) position readback yet; step statistics and the culling box already arrive
  that way, a frame or two late, and positions could follow the same pattern if a use needs it.
- On the CPU backend these calls are cheap.

## Draping in the editor: initial_positions

A body starts at its rest shape (its mesh, or its pattern with `rest_from_uv`) unless it has a
starting shape: `initial_positions`, node-local, one position per simulated vertex. The rest shape
stays the mesh's either way, so a tablecloth draped over a table is not stretched into its rest.
Setting it while the game runs starts the body again from it; `reset_simulation()` returns to it.

The nedogodot editor plugin (enabled in Project Settings > Plugins) makes one: with a
`NedoCloth3D` or `NedoSoftBody3D` selected, the 3D view's toolbar has

- **Drape**: simulates every body of the edited scene (those with `simulating` on) in the editor,
  against the scene's colliders and pins, until they all come to rest (sleep) or *Max s* seconds
  of simulation pass, with extra *Damping* (1 per second by default) so they settle sooner: where
  they come to rest does not depend on it. **Stop** halts it where it is.
- **Keep**: makes where the bodies are their starting shape (one undoable action; saved with the
  scene). **Revert** puts them back at the starting shape they had.
- **Clear**: drops the selected body's starting shape.

Things to know:
- A drape is the scene as it stands in the editor: scripts do not run, so set-up done in
  `_ready` (such as `attach_to`) does not happen; hold bodies with pins instead. A skinned
  collider is in its edited pose.
- Bodies rest only if `can_sleep` is on; otherwise the drape runs to its time limit. Settling
  undamped can take long: the tablecloth and napkin in `rigs/editor/drape_table.tscn` take about
  32 s of simulation without the drape's damping, 6.5 s with it; the sewn skirt 50 s and 6 s.
  The damping is `set_extra_damping()`, a method rather than a property, so it is never saved.
- When the mesh changes (another vertex count) the starting shape no longer matches: the body
  starts at its rest shape and the node shows a warning until it is draped again or cleared.
- `NedoDeformable3D.simulate_bodies(bodies, count)` steps several bodies, each solver once, and
  `stop_simulation()` takes a body out of its solver (in the editor, back to showing its starting
  shape); the plugin's `NedoDraper` is built on them and works without the editor too.

## Seams in the editor

Panels that start apart are sewn by `stitches` (see "Garments"); the plugin's seam tool makes them.
With a `NedoCloth3D` selected (its panels in one mesh, as separate pieces or a piece sewn to
itself), press **Sew** and click four vertices on the panels' borders (the border is drawn, and
the vertex under the mouse marked): side A's start and end, then side B's start and end. Each side
runs the shorter way round its border between its two clicks, and the two sides are sewn start to
start and end to end, paired by length along them: each vertex of one side is stitched onto the
other side at the same fraction of its length (both sides' vertices, so sides with different
vertex counts sew evenly). Then:

- Click a seam's lines to select it; **Flip** sews its side B the other way round, **Delete** (or
  the Delete key) removes it; Esc drops the clicks so far. Everything can be undone.
- The seams are kept in the node's metadata (`nedo_seams`: each side's start and end point) and
  set its `stitches`; the first seam replaces any stitches the cloth had (the status says how
  many). Changing the mesh keeps the seams' points and re-finds their borders.
- Seams belong to the mesh: they are drawn on the mesh's shape, also when the cloth shows a draped
  starting shape.
- Sew, then Drape and Keep: `rigs/editor/sew_skirt.tscn` has the four skirt panels of the
  `panel_sewing` rig without stitches.
- `NedoSeams` does the work and needs no editor (`NedoSeams.from_mesh(mesh).stitches(seams)`).

## Baking to a vertex animation texture

A baked body plays back without the extension: no solver, no compute, any renderer (Compatibility
too), so it suits low-end targets and many copies. With a body selected, the plugin's **Bake...**
asks for the length, frames per second, a loop crossfade and a folder, then runs the scene from its
starting shapes (the other bodies simulated alongside, as in a drape) and records the body's drawn
vertices and normals every frame. It writes:

- `<name>_positions.res` and `<name>_normals.res`: one texel per vertex per frame (positions as
  half floats relative to the node, about 1 mm apart within 2 m of it; normals in 8 bits).
- `<name>_mesh.res`: the mesh with a `nedo_vat.gdshader` material per surface that takes the
  source material's colour, texture, UV scale and offset, roughness and metallic (other materials
  give white: edit the shader's parameters, or copy the shader for anything more).
- `<name>.tscn`: a `NedoVatPlayer` (a `MeshInstance3D`) showing it. Its clock loops at the bake's
  length (`playing`, `speed`, `time`), or set `animation_player` (and `animation`) to follow an
  `AnimationPlayer`'s position, so a baked garment keeps in step with its character.

Things to know:
- A loop needs **Loop crossfade**: that many frames are recorded past the end and blended into the
  first ones, so the last frame leads into the first. Without it the playback jumps back.
- The bake is in the body node's space: place the player where the body was.
- Size: 8 bytes per vertex per frame for positions and 4 for normals; the tablecloth's 1,131
  vertices over 60 frames take 0.8 MB.
- `NedoVatBaker` does the work without the editor (see its header); the `vat_time` instance
  parameter lets copies of one baked mesh play at different times.
- Cost: the character's earlier dress (4,344 vertices) draws in about 0.002 ms of GPU and 0.5 us
  of CPU per copy, against 22 ms of GPU per tick to simulate it (RTX 5070 Ti). Its loop of 30
  frames takes 1.5 MB of textures.

**A character's garment.** The plugin's Bake runs the edited scene as it stands, where scripts do
not run: a garment attached with `attach_to` from `_ready`, on a character an `AnimationPlayer`
moves, is baked from a script instead. Set the baker's `tick` to a callable that advances the
animation and then the bodies by one tick (`tick_rate / fps` calls a frame) and `warm_up` to the
frames to run before recording. `rigs/common/character_bake.gd` does this for the dress over one
loop of the dance, timing the warm-up so that frame f is the dance at f / fps, which is what a
`NedoVatPlayer` following the `AnimationPlayer` shows (`rigs/vat_playback.tscn` plays it beside
the simulated dress). A garment rarely swings the same way twice (the dress's hem differs by up to
20 cm from one loop to the next), so keep a short crossfade (6 frames, 0.2 s) to hide the seam.

## Choosing the pretrained weights

Two upstream checkpoints ship in `addons/nedogodot/weights/`: `nedo_2026-12-05.nedow` (the default)
and `nedo_2026-12-08.nedow`. Set `NedoCloth3D.weights_path` to choose; changing it while the cloth
runs keeps the simulation going. In measurements neither is better everywhere: 2026-12-08 settles
freely hanging cloth a little faster, 2026-12-05 handles cloth landing on colliders better (see
`docs/PLAN.md`, "Upstream sync"). In the rigs, W switches every cloth between them.

## Soft bodies (NedoSoftBody3D)

- **Any closed mesh (shape Mesh):** set `source_mesh` to a Mesh (imported model, PrimitiveMesh...).
  It is voxelised into tets (`resolution` cells along its longest side) and drawn embedded in them:
  every vertex follows its tet, normals turn with the deformation (tangents too on the CPU
  backend; the GPU's built-in material has no normal maps), and each surface keeps its material
  (unless `surface_material` is set). Custom ShaderMaterials work as for cloth (include
  `nedo_cloth.gdshaderinc`; with several surfaces each gets a copy with its own vertex offset). The mesh must be closed (UV seams are
  fine) and made of triangles. `fit_surface` (on) pulls the tets' boundary onto the surface, so
  the body touches the floor where the mesh does; `show_tets` draws the tets instead (handy to
  choose `resolution`). Details thinner than a cell are carried by the cell around them. Pins
  (`pin_vertices_in_box`) select tet vertices. `NedoTetMesh.create_from_mesh()` makes the same
  tet mesh for saving or editing.
- **Shape:** a generated box or ball (`shape`, `size` / `radius`, `resolution`), or a `NedoTetMesh`.
  To use your own model, tetrahedralise it (TetGen, fTetWild or Gmsh can) and set the mesh's
  `source_file` in the inspector to the `.msh` (Gmsh, ASCII format 2 or 4), `.node` / `.ele`
  (TetGen) or `.json` file: the data is copied into the resource, so the file is not needed at
  runtime. `NedoTetMesh.load_file()` reads a file from script instead; files read at runtime must
  be included in an export (add `*.msh, *.node, *.ele` to the export's non-resource filter).
- **Material:** presets set Young's modulus, Poisson's ratio and density: Gel (15 kPa), Soft rubber
  (100 kPa, upstream's squishy ball), Rubber (1 MPa), Foam (50 kPa, light). Editing a value
  switches to Custom. `lame_shift` (on by default, as upstream's squishy ball) makes the body as
  stiff as its Young's modulus; off, it is about 10% softer (upstream's beam demos).
- **Per tet / per vertex:** `NedoTetMesh.tet_density` and `tet_stiffness_scale` vary the material
  inside one body (the banded beams in `rigs/soft_beam.tscn`); `vertex_colors` paints the surface
  for a material with vertex colours as albedo.
- **Bounce:** `internal_damping` (0 by default) damps the material's own motion, so the body loses
  energy each time it is squashed or wobbles; see "Soft bodies: bounce and internal_damping" below.
- **Contact:** the floor and other colliders push with `collider_stiffness` per vertex (10000 by
  default for soft bodies); heavy or coarse bodies press further in, so raise it if they sink.
  `collider_damping` (0 by default) damps that push, for stiff bodies that bounce off it (see
  "Stiff bodies" below).
- **Cost:** on the GPU (the default) a small body (100-700 vertices) takes about 7.5 ms of GPU
  time per physics tick at 5 substeps x 15 iterations, nearly independent of its size, plus about
  2 ms of CPU; several bodies add up. On the CPU (or without a RenderingDevice) the same bodies
  take 27-47 ms per tick. To save time, raise `time_step` (1/120 s halves the substeps; fine
  without self-contact) or lower `iterations`.
- **Bodies collide with each other only when they share a solver** (see "Bodies share one solver"
  above); they always collide with colliders and with themselves.
- **Resetting the shape from script:** `set_simulated_positions()` moves every simulated vertex
  (world space) and stops it; the body then recovers its rest shape. Keep the surface from
  crossing itself in the new positions, and keep the body out of the other bodies of its solver: a
  crossing that exists at the start stays, and intersecting bodies stay stuck in each other.

### Soft bodies: bounce and internal_damping

Undamped, a soft body bounces a lot: the 30 cm Soft Rubber ball dropped from 0.5 m rebounds to
two thirds of its impact speed and is still bouncing 6 s later. The time step, iterations,
convergence gate and stiffness move this little. `internal_damping` (a damping ratio per body,
0 to 10 in the inspector) adds a dashpot along each tet edge: it resists the material stretching
or squashing (not moving or turning as a whole, so the body still falls and rolls freely), and
takes energy out of every impact and wobble.

The 30 cm Soft Rubber ball dropped from 0.5 m onto the floor (GPU, 300 Hz, 15 iterations;
`measure/bounce.gd`'s `damped` cases). Restitution is the rebound speed over the impact speed, per
bounce; apex is how high the first rebound lifts the centre above where it rests; settled is
when the mean vertex speed stays under 2 cm/s.

| internal_damping | Restitution (bounces) | First apex | Settled | Asleep |
|---|---|---|---|---|
| 0 | 0.65, 0.70, 0.72, ... | 213 mm | not within 6 s | no |
| 0.1 | 0.54, 0.59, 0.64 | 149 mm | 2.3 s | 2.9 s |
| 0.3 | 0.41, 0.47, 0.58 | 86 mm | 1.4 s | 2.0 s |
| 1 | 0.21 (one bounce) | 22 mm | 0.7 s | 1.3 s |
| 3 | no bounce | 0 | 0.5 s | 1.1 s |
| 10 | no bounce | 0 | 0.5 s | 1.0 s |

The same value gives about the same bounce across drop heights, stiffness and shape, but not
exactly:
- **Drop height** (0.25 / 0.5 / 1 m): restitution 0.43 / 0.41 / 0.38 at 0.3, and 0.22 / 0.21 / 0.21
  at 1 (apex 12 / 22 / 43 mm). Faster impacts lose a little more. At 3 the ball does not bounce
  from 1 m either.
- **Stiffness** (30 kPa / 100 kPa / 1 MPa): 0.35 / 0.41 / 0.43 at 0.3, 0.17 / 0.21 / 0.33 at 1.
  Stiffer bodies keep more of their bounce for the same value. A 1 MPa ball keeps about 0.25 at 3
  and at 10 (and 0.38 at 30): see "Stiff bodies" below.
- **Shape**: the 30 cm box bounces less than the ball at low values (0.30 at 0.3, 0.18 at 1) but
  still hops 4.5 mm at 3 and 13 mm at 10.
- **Piles**: six balls dropped into a heap (four on the floor, two dropped onto them) settle in
  4.7 s at 1 and 4.2 s at 3 and sleep at 10.9 s and 5.5 s; undamped they are still moving after
  15 s, and at 0.3 they settle at 9.4 s without sleeping by 15 s. (Balls that roll off the heap
  keep rolling a while: the damping does not slow rolling.)

**Stiff bodies: damp the contact too.** A heavily damped body hits the floor almost rigid, and
then bounces off the contact itself: colliders push with a spring (`collider_stiffness`, 10000 by
default for soft bodies). Raising internal_damping further then makes it worse, not better (more
iterations hardly help: 0.26 -> 0.24 at 40). `collider_damping` (a damping ratio, 0 by default, 0
to 10 in the inspector or more) adds a dashpot to each vertex's contact with a collider, resisting
its motion towards or away from the collider (not sliding along it, which is friction's). 10 is
the value to start from:

| 30 cm ball, from 0.5 m | collider_damping 0 | 1 | 3 | 10 | 30 |
|---|---|---|---|---|---|
| 1 MPa, internal_damping 3 | 0.25 (31 mm) | 0.20 | 0.14 | no bounce | no bounce |
| 1 MPa, internal_damping 10 | 0.26 (35 mm) | | 0.10 | no bounce | |
| Rubber preset, internal_damping 3 | 35-50 mm | | | no bounce | |
| Rubber preset, internal_damping 10 | 35-50 mm | | | 5 mm | no bounce |

At 10 the 1 MPa ball lands from 1 m without bouncing too, the 30 cm box at internal_damping 3 as
well, and the 1 MPa ball at 3 falls asleep at 0.9 s instead of 1.4 s. Soft bodies that the material
damping already stops (Soft Rubber at 3) are unchanged. It takes energy out of every contact, so
less damped bodies bounce less too: at collider_damping 10 the undamped Soft Rubber ball keeps 0.44
(0.65 without), 0.23 at internal_damping 0.3 (0.41) and a 6 mm hop at 1 (22 mm); the table above
is at 0. Alone it cannot stop a soft body bouncing, as its bounce is stored in the body's own
squash. A pile at internal_damping 3 settles at 2.9-3.2 s with it (3.7-4.2 s without); when the
pile falls asleep varies from run to run (5.5-10.7 s, with or without). It costs nothing
measurable on the GPU, and nothing when 0. Like internal_damping it is per body: bodies with
different values share a solver and collide as usual, so damp only the stiff ones. Changing it on
a running body takes effect at once, keeping the body's state.

A stiffer contact works too: at `collider_stiffness` 100000 the 1 MPa ball lands without bouncing
at 10 (0.15 at 3), and the box and the Soft Rubber ball at 3, but the Rubber preset still hops
about 12 mm; a softer contact (3000) bounces more (0.33 at 3 for the 1 MPa ball). That one is a
solver setting: bodies share a solver (and collide with each other) only with the same value.
`rigs/soft_bounce.tscn` steps the collider stiffness with C and the collider damping with K.

Choosing a value:
- **0**: as before (lively, keeps bouncing; never sleeps on its own in the 6 s above).
- **0.1 to 0.3**: a rubber ball, a few bounces that die out in 2 to 3 s.
- **1**: one small hop, then still. A good default for "squishy but not bouncy".
- **3**: a soft body (up to about 100 kPa) lands and stays (no apex above 3 mm). For boxes and
  stiffer bodies, set `collider_damping` to 10 as well (above), rather than raising this.
  Up to 3 the damped body's steps converge sooner than an undamped one's (6-7 iterations a substep
  while it moves, against 9); at 10 a little later (11).

It does not change how soft the body looks at rest or how far it sags, only how fast it moves to
its shape: a heavily damped body springs back from a squeeze slowly, like foam. It damps the
body's own wobble, not its fall: for air drag use `damping` (which bodies must share to share a
solver). Bodies with different internal_damping share a solver and collide as usual. Changing it
on a running body takes effect at once, keeping the body's state. It costs about 2.5 % of a tick
on the GPU for a small ball, and nothing when 0. The material presets leave it as it is.
`rigs/soft_bounce.tscn` drops five balls side by side at 0, 0.3, 1, 3 and 10.
