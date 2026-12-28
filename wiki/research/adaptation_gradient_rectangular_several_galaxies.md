# Why does the gradient check fail on the rectangular likelihoods with several galaxies?

Adaptation shift, 2026-12-28. Cards: `gradient-group-rectangular`, `gradient-multi-galaxy-rectangular`.
Each plan below was committed before its deciding runs. It follows
[the note on single lenses](adaptation_gradient_rectangular.md).

## Result

**Group (Euclid): the ranked mesh is the cause. Yes, by the rule.** The check fails at both points with the default ranked
mesh, passes at both with the smooth kernel mesh (`RectangularRTUAdaptImage`), and fails again when the ranked
mesh is put back.

**Several galaxies (HST): the ranked mesh is not the whole cause. No, by the rule.** The check fails at both points with the ranked
mesh, and with the kernel mesh too. The kernel mesh comes much closer: at a step of 1e-6 its error is 1.6e-4 and 3.8e-4,
where the limit is 1e-4 and the ranked mesh is wrong by 0.2 and 1.8. What is left was not identified.

| Cell | Mesh | Point | Check | Error at 1e-6 | at 1e-7 | at 1e-8 | Log likelihood |
|---|---|---|---|---:|---:|---:|---:|
| Group, Euclid | ranked (library) | first | **fail** | 2.8 | 4.0e-3 | 4.4e-5 | 27659.6 |
| | ranked (library) | 1% away | **fail** | 1.1 | 2.1e-7 | 5.4e-6 | 22784.2 |
| | kernel | first | **pass** | 6.5e-7 | 1.3e-6 | 7.6e-6 | 27558.8 |
| | kernel | 1% away | **pass** | 4.2e-5 | 6.5e-7 | 4.5e-6 | 22715.5 |
| Several galaxies, HST | ranked (library) | first | **fail** | 1.8 | 1.8 | 1.7e-2 | 2553.6 |
| | ranked (library) | 1% away | **fail** | 0.22 | 0.13 | 5.9e-6 | -14807.0 |
| | kernel | first | **fail** | 3.8e-4 | 7.4e-5 | 3.7e-8 | 2307.7 |
| | kernel | 1% away | **fail** | 1.6e-4 | 3.3e-10 | 6.2e-9 | -14859.4 |

The error is the relative difference between the finite difference and the gradient. For a pass it is the largest of the three
directions, for a fail that of the first direction, where the run stopped. A pass needs three steps in a row below 1e-4.

- **The smooth ray counts of PyAutoArray#802 did not cure either cell.** Both still fail on today's library.
- **No sign of a wrong gradient.** At the finest step (1e-8) the difference agrees with the gradient to 1e-4 in every run of the table but
  one: the ranked mesh with several galaxies at the first point, where it is off by 2%.
- **What remains with several galaxies looks like sudden changes of slope, not jumps.** With the kernel mesh the part of the change
  that a smooth curve does not explain grows in step with the size of the move: 2e-7 in log likelihood at 1e-7 and 1e-5 at 1e-6 at
  the first point. This was read from the numbers afterwards. It was not tested. A sub-pixel that crosses into the
  next mesh pixel changes its slope in just this way, on either mesh.
- At these models the kernel mesh has a lower log likelihood, by 52 to 246. No model was fitted with it, so
  this does not say which mesh fits better.
- The kernel mesh is slow here. One group likelihood takes 104 s on one shared core with the library's sum, and 7 s with the ranked mesh.
  With the sum at 2,048 places and a cubic between them it takes 10 to 13 s, and the log likelihood agrees
  to 2e-9. This is a rough timing on a busy machine, and a lead for the library, not a result.
- The gradient of the group cell needs 8 GB with the ranked mesh. About 6 GB is the stored blocks of
  the sparse curvature matrix. Computing them again in the reverse pass (`jax.checkpoint` on the loop body) brought the whole
  process to 5.3 GB. Its cost in time was not measured.

**Which part of the ranked table does the harm: not only the two suspected parts.** Three runs, group, first point.
`slot_weights` keeps each place's weight when two rays swap. `fixed_gaps` keeps each sub-pixel between the same two places,
so its slope does not change suddenly. The check fails with either one, and still fails with both. By the rule the answer is
**no**: some of the harm is elsewhere in the table.

| Relative error, first direction | 1e-5 | 1e-6 | 1e-7 | 1e-8 | Direction |
|---|---:|---:|---:|---:|---|
| Library | 1.6 | 2.8 | 4.0e-3 | 4.4e-5 | fails |
| `slot_weights` | 5.3e-3 | 8.3e-3 | 4.0e-3 | 4.4e-5 | fails |
| `fixed_gaps` | 1.6 | 2.8 | 8.1e-6 | 3.6e-5 | fails |
| both | not run | 8.5e-5 | 8.1e-6 | 3.6e-5 | **passes** |
| both, *second* direction | 7.4e-3 | 5.2e-4 | 1.4e-5 | 1.7e-5 | fails |

- **The two parts do different things,** as predicted: swapped weights make the errors at moves of 1e-6 and above, and the
  changing slope makes the one at 1e-7. Together they cure the first direction.
- **The prediction that both together pass was wrong.** The second direction misses the 1e-4 limit at 1e-6 by a factor of 5, and by more at
  larger moves. What causes that was not looked for. The third direction was not run, because the run stops at
  a failure.

`slot_weights` ran during the shift. The other two ran at 13:22 to 13:34 UTC, while the results were being
put together, with the plan and script unchanged.

**Not tested:** the cause of what remains with several galaxies, the `multi_galaxy` library put back (its verdict does not
need it), the GPU and dense routes, real data, and any search. Files: `results/misc/gradient/rank_parts/`.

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
