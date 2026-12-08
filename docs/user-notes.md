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
- **Cost:** one detection costs about as much as a few solver iterations, more where cloth lies
  densely on itself (measured on an RTX 5070 Ti: about 1 ms at 3,000 vertices on two stacked layers).
- **Worst case:** cloth in free fall or whipped around quickly. A 3,000-vertex sheet falling onto a
  sphere re-detects about 8 times per frame (5 iterations x 5 substeps) and takes about 21 ms per
  frame on that GPU.
- **Usual case:** hanging, draped or gently moving cloth re-detects rarely, so the frame cost is
  mostly the solver iterations.

What you can adjust:

- `query_radius`: a larger radius gives a larger motion budget, so fewer re-detections for fast
  cloth, but each snapshot holds more contact pairs (more memory, slower detection and contact
  forces). A smaller radius does the opposite.
- `iterations` and `substeps`: the per-iteration cost is paid `iterations x substeps` times per
  physics tick.
- `self_collision`: off skips detection and DAT entirely, if the cloth cannot fold onto itself.

The HUD in the test rigs shows the detections per step and the GPU time per tick, which makes the
effect of these settings visible.
