# Why does the gradient check fail on the rectangular likelihoods with several galaxies?

Adaptation shift, 2026-12-28. Cards: `gradient-group-rectangular`, `gradient-multi-galaxy-rectangular`.
Each plan below was committed before its deciding runs. It follows
[the note on single lenses](adaptation_gradient_rectangular.md).

## Plan for both questions, written before the deciding runs

**Question.** The gradient check fails on `group/rectangular` (Euclid) and `multi_galaxy/rectangular` (HST). Is the ranked
mesh the cause, as it is with one lens?

**What was known.** With one lens (Euclid imaging) the default ranked mesh fails, and the smooth kernel mesh
`RectangularRTUAdaptImage` passes. Neither was tried with several galaxies. The committed failures are from
2026-11-01. Since then `Adapt` counts rays smoothly by default (PyAutoArray#802), so they must first be reproduced.

**Experiment.** `scripts/misc/gradient/rank_parts.py` runs the repo's step sweep on the cell's own likelihood (standard
size, sparse, fp64, JAX on the CPU): same three directions, 13 step sizes, tolerance and two points as `gradient.json`. The
first point is draw 0 of the cell's sequence. The second, `ordinary`, is about 1% away. Per cell:

1. `library`, both points. It must fail.
2. `kernel`, both points: the ranked table, and nothing else, is replaced by the kernel sum of `RectangularRTUAdaptImage`.
3. `library` again at the first point: the ranked table put back.

**Rule, for each cell on its own.**

- **Yes**, the ranked table is the cause: run 1 fails at both points, run 2 passes at both, run 3 fails.
- **No:** run 1 fails and run 2 fails at both points.
- **Unclear:** anything else. If run 1 passes at both points, the failure is gone since #802, and that is reported instead.

**Two savings that cannot change a verdict.** A sweep starts at the finest step and stops when three steps in a row agree,
because the class is then decided. A point stops at the first direction that fails, except `library` at the first point.

**Stop** after these runs, or after 30 minutes of running for each cell.

**Limits.** One simulated dataset, two models each, CPU and sparse route only. A pass says that the gradient matches the
likelihood over very small moves. It does not show that the likelihood has no jumps further away. The kernel run
evaluates its sum again in the reverse pass instead of storing it, because the library's way would need tens of GB here. The
values are the same.

**Pilot, before this plan.** Group: one likelihood call takes 7 s on a shared core, and the log likelihood at the first point
is 27659.6 (27663.2 in the committed record, before #802). No finite difference was computed.

**Amendment, 11:48 UTC, before any difference or gradient was computed.** The rules and the runs do not change. The library's
kernel sum takes 104 s per likelihood call on the group cell, so a check would take over half an hour per point. The
`kernel` runs therefore take the same sum at 2,048 evenly spaced places per axis, with its slope, and a smooth cubic in
between. A unit test holds it to 1e-9 of the library's sum. It counts as the library's mesh only if the
log likelihood at the group's first point is within 1e-4 of the library's sum, 27558.80692.

**Second amendment, 12:05 UTC, before any result.** The machine is busier than planned, so every run now stops at the
first direction that fails, `library` at the first point too. The verdicts do not change, but the failures are seen in one
direction only. The group's gradient also ran out of memory (8 GB with the ranked mesh, 6 GB of it the blocks of the sparse
curvature matrix), so the reverse pass now computes those blocks again. No value changes.

## Follow-up plan: which part of the ranked table does the harm? Written before any deciding run

Only for the group cell, and only after both questions above have an answer.

**Reading the code.** The table lists the rays in order. Its value at a ray is the summed weight of the rays up to there, and
between two rays it is a straight line. The sub-pixels of the image are looked up in it. Two things can go wrong:

- *Unequal weights.* When two rays swap, the table's value at the lower of the two places changes from one ray's weight to
  the other's. Sub-pixels just below then jump by part of the difference. This is a true step, however small the move.
- *A new slope at every ray.* Each sub-pixel moves at the slope between its two neighbouring rays. When it passes a ray, the
  slope changes suddenly. The likelihood does not jump, but its gradient does. With 17,692 rays and 71,920 sub-pixels
  this happens all the time.

The `fixed_order` test of the single-lens note could not separate these. It keeps the rays from overtaking, so it piles them
on each other, and a pile is itself a step in the table.

**Experiment.** Group, first point, one part replaced at a time. Neither changes the value or the gradient at the point.

- `slot_weights`: each place in the order keeps its weight, so a swap no longer swaps weights.
- `fixed_gaps`: each sub-pixel keeps the pair of places it lies between, so its slope no longer changes suddenly.
- `slot_weights+fixed_gaps`: both.

**Rule.**

- A part is **the cause** if replacing it alone makes the check pass, and the library fails.
- **Both are needed** if each alone still fails and the two together pass.
- **No:** the two together still fail. The harm is then elsewhere in the table.

The verdict is for the first point. The second is run only for the combination that passes.

**Prediction.** `slot_weights` alone removes the true steps but still fails, and the two together pass.

**Stop** after these runs, or 30 minutes of running.
