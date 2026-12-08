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
  densely on itself (measured on an RTX 5070 Ti: about 1 ms at 3,000 vertices on two stacked layers).

Measured on an RTX 5070 Ti, 5 iterations x 5 substeps per frame, two stacked layers dropped onto a
sphere resting on a floor (Phase 2 chunk 6, before its optimisations):

| Vertices | State | Detections per frame | Frame (ms, record + GPU + wait) |
|----------|-------|----------------------|---------------------------------|
| 242 | settled (2-4 s after the drop) | 0 | 9 |
| 3,042 | falling | 8 | 21-25 |
| 3,042 | 2-4 s after the drop | 5-11 | 22-30 |

What you can adjust:

- `query_radius`: a larger radius gives a larger motion budget, so fewer re-detections for fast
  cloth, but each snapshot holds more contact pairs (more memory, slower detection and contact
  forces). A smaller radius does the opposite.
- `iterations` and `substeps`: the per-iteration cost is paid `iterations x substeps` times per
  physics tick.
- `self_collision`: off skips detection and DAT entirely, if the cloth cannot fold onto itself.

The HUD in the test rigs shows the detections per step and the GPU time per tick, which makes the
effect of these settings visible.

## Reading GPU cloth positions stalls the game

With the GPU backend (the default), the cloth lives in graphics memory and is drawn straight from
there; nothing is copied back to the CPU. That is where the speed comes from.

- `get_simulated_positions()` and `count_self_intersections()` break that: the game waits until the
  GPU has finished all its queued work, then copies the positions back.
- That is fine in tests or now and then. The rig HUDs do it every 15 frames to count intersections.
- Avoid calling them every frame in game code, for example to attach objects to the cloth. There is
  no delayed (asynchronous) position readback yet; step statistics and the culling box already arrive
  that way, a frame or two late, and positions could follow the same pattern if a use needs it.
- On the CPU backend these calls are cheap.
