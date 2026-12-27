# Why do gradient checks fail on the rectangular-mesh likelihoods?

Adaptation shift, 2026-12-27. Cards: `gradient-imaging-rectangular`, `gradient-interferometer-rectangular`.
Each plan below was committed before its deciding runs.

## Imaging: plan, written before the deciding runs

**Question.** The gradient check fails on `imaging/rectangular` for all four instruments. What causes it?

**What was known.** The default mesh is placed by the rank of each source coordinate, and the
[property checks](adaptation_imaging_properties.md) blamed the roughness on rays swapping order. That was read
from the code and never tested by removing it. Nor was it tied to the gradient check.

**Three things that can look alike, and how they are told apart.**

- *Steps*: the log likelihood changes by a fixed amount however close two models are, and only where rays swap.
- *Rounding noise*: it scatters between models even where no ray swaps.
- *A wrong derivative*: between steps, the measured slope is steady but is not the gradient.

**Experiment.** `scripts/misc/gradient/rank_order.py` runs the repo's own check (same directions, step sizes,
rules and two points as `gradient.json`) on Euclid, JAX CPU, standard size, sparse, fp64. Runs:

1. `library`: nothing changed. It must fail, as the committed record does.
2. `fixed_order`: one thing removed. The rays keep the order they have at the point being checked, so the mesh
   still moves with them but no two swap.
3. `library` again, first point: the thing put back.
4. The kernel mesh (`--rect-mesh rtu`), first point. This is a possible remedy, not the test of the cause.

**Rule.**

- **Yes**, order swaps are the cause: run 1 fails, run 2 passes at both points, run 3 fails.
- **No:** run 2 fails with the same kind and size of steps as run 1.
- **Unclear:** anything else. A run 2 that is much smoother but still fails counts as unclear.

The kernel mesh gets its own yes or no: does the check pass at the first point?

**Stop** after these four runs, or 30 minutes of running.

**Limits.** One instrument, one model and its neighbour 1% away, CPU, the sparse route. The timings in the check
are not used (another three jobs share the machine). The library has moved on since the committed record, so its
numbers will differ; the failure is what must reproduce.

**Pilot, before this plan.** One run of `library` with no check: a forward call takes 1.2 s and a gradient
4.1 s. Nine models within 1e-11 of the point, with no swap between them, follow a straight line.
