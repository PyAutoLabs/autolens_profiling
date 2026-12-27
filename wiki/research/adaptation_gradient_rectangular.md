# Why do gradient checks fail on the rectangular-mesh likelihoods?

Adaptation shift, 2026-12-27. Cards: `gradient-imaging-rectangular`, `gradient-interferometer-rectangular`.
Each plan below was committed before its deciding runs.

## Result

**RTU gradients are correct, but its likelihood still has steps that no gradient can see.** On Euclid imaging the
repo's check passes for `RectangularRTUAdaptImage` at both points tried: near the truth and 1% away. Autodiff matches
finite differences to about 1 part in 10^8. But the check looks at very small moves. Over a move of 0.002 near the
truth, the log likelihood also steps once by 2.8, between two models 8e-10 apart.

**The step comes from the `Adapt` regularization, not from the mesh.** `Adapt` divides the signal in each mesh pixel
by the number of rays that touch it. When one ray crosses into the next pixel, that whole number changes. If it changes
the brightest pixel, every regularization weight moves with it. With the counts kept fixed, the same two models differ
by 1e-6. With the change removed, the step is back. So a gradient search on RTU can trust the slope but not the surface:
between steps it is smooth, and a step of 2.8 is large enough to matter to a sampler (a change of 0.5 is one sigma).

### Euclid imaging, all five meshes, same parameters and directions

| Mesh | Near truth | 1% away | Best agreement | Agrees from | Largest change | Log likelihood | Likelihood | With gradient |
|---|---|---|---:|---|---:|---:|---:|---:|
| `RectangularRTUAdaptImage` | **pass** | **pass** | 5e-8 | 1e-8 to 1e-6 | 2.7 | 6914.2 | 3.8 s | 11.7 s |
| `RectangularRTUAdaptDensity` | **pass** | not run | 4e-8 | 1e-8 to 3e-6 | not run | 4676.2 | 3.1 s | 8.4 s |
| `RectangularBilinearAdaptImage` | **fail** (steps) | **fail** (steps) | 6e-5 | 1e-8 only | 3.2 | 7049.1 | 1.3 s | 4.3 s |
| `RectangularBilinearAdaptDensity` | **fail** (steps) | not run | 3e-6 | 1e-8 only | 0.73 | 4677.2 | 1.2 s | 4.1 s |
| `RectangularUniform` | **pass** | **fail** (steps) | 5e-9 | 1e-8 to 3e-5 | 0.18 | 4566.5 | 1.3 s | 4.3 s |

`RectangularRTUAdaptDensity` was run after the agents' deadline, 13:00 to 13:06 UTC, as cut down in the plan below: near the
truth only, and without the 21 models. It uses `Adapt` too. Whether its likelihood steps as much as `RectangularRTUAdaptImage`
was not measured. The 2.8 step was also run a second time, and came out the same.

- *Best agreement* is the largest error among the three directions at the best step size near the truth. *Agrees from* is
  the range of step sizes where all three are within the check's 1e-4.
- *Largest change* is between 21 models 1e-4 apart near the truth, beyond the usual change between them.
- At this one model the log likelihood of the image-adapting meshes is about 2,300 higher. No search was run.
- Every autodiff gradient matched the finest differences, so no failure here is a wrong derivative. For RTU, models 1e-7 apart
  follow a smooth curve to 1e-8, so it is not rounding noise either.
- Costs were measured on a busy four-core machine, on one core. They are rough.

### A smooth count removes the step on RTU

Run after the shift, 20:00 to 20:22 UTC, once the human had said that `Adapt` should count rays smoothly. No rule was written
beforehand. `weight_counts` divides each pixel's signal by the summed interpolation weights of its rays, not by their number.
RTU, Euclid, near the truth:

| | Library | Summed weights |
|---|---:|---:|
| Largest unusual change, 21 models 1e-4 apart | 2.7 | 0.08 |
| The same place narrowed to 8e-10 | 2.8 | 4e-7 |
| Gradient check | pass | pass |
| Agrees within 1e-4 from | 1e-8 to 1e-6 | 1e-8 to 3e-6 |
| Log likelihood at this model | 6914.2 | 6944.4 |

- The error of the finite differences now shrinks steadily with the step size, from 0.23 at 0.003 to 4e-5 at 3e-6. With the
  library it is still 0.3 at 3e-6.
- **It changes the likelihood:** by +30 here, with the regularization coefficients left as they were. A fit would choose
  new ones, so this is not the change in evidence.
- One mesh, one model and one slice, JAX only. A pixel that a ray first touches goes from no signal to that ray's
  signal, which could still step. None was found on this slice.

### Why the ranked (Bilinear) mesh fails

Not settled. Putting the smooth kernel in place of the rank table makes the check pass at both points, and going back to
ranks makes it fail at both. So the rank table is what separates the two meshes. Which part of it does the harm is open:

- Keeping the order of the rays fixed did not help at draw 0: still a step of 12. **No** by the rule.
- Keeping the ray counts fixed left the largest step near the truth at 3.54. Two rays swap order there. **No.**
- Keeping both fixed made small moves smoother (the error at a step size of 1e-7 fell from about 2 to between 4e-6 and
  1e-3), but the check still failed and a change of 3.4 remained. **No** by the rule. That change was not narrowed
  down, and a fixed order may add steps of its own this far from the point where it was fixed.

### Interferometer (SMA)

The log likelihood here barely depends on the lens near the truth. Among 21 models 1e-4 apart
no change exceeds 0.0004, far too small to matter to a search. Further out, over moves of 0.02, it can change by 0.08.

| Mesh | Near truth | 1% away | Gradient for the seven lens values | Likelihood | With gradient |
|---|---|---|---|---:|---:|
| `RectangularRTUAdaptImage` | **pass** | **fail** (steps) | real | 1.5 s | 3.9 s |
| `RectangularBilinearAdaptImage` | **fail** (steps) | **fail** (steps) | zero | 1.1 s | 2.5 s |

- **The filed rounding noise is not what makes the check fail: no by the rule.** Bilinear already fails at a step size
  of 1e-3 and above, where 1e-7 of scatter is far too small to matter.
- **The scatter is not solver noise either, but ray counts.** Near the truth the log likelihood flips between two values
  1.15e-7 apart as rays that sit on the edge of a mesh pixel fall to either side. A hundredfold tighter solver leaves
  it at 1.15e-7. Fixed counts bring it to 2e-12. The filed 1e-6 was at another point (draw 0), which was not rerun.
- **Bilinear gives a search no gradient at all for the lens.** This likelihood has one ray per image pixel, so each ray
  sits at its own rank and nothing moves until two swap. The seven lens values of the gradient are 1e-17 or less.
  Bilinear fails even with fixed counts, which fits swaps. Removing the swaps was not tried here.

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

**Amendment, 10:50 UTC, during run 1 and before run 2.** The rule and the runs do not change. Two facts found while
fixing a crash in the script:

- The Euclid cell uses the mesh that adapts to the *density* of the rays (`RectangularBilinearAdaptDensity`), where
  every ray has the same weight. In a unit test, two such rays swapping order moves this mesh by nothing. With
  adapt-image weights a swap does move it. So run 2 may well fail, and the rule then gives **no** for swaps.
- If so, run 4 still tests the wider statement "the rank table is the cause", because the kernel replaces only that
  table. It will be reported separately and does not change the verdict on swaps.

**Correction, 11:05 UTC, before run 4.** The amendment above is wrong about the cell. Its standard-size preset always
builds `RectangularBilinearAdaptImage`, with rays weighted by the adapt image, so a swap does move the mesh. It also
refuses `--rect-mesh`. Run 4 therefore uses `rank_order.py --mesh rtu_image`, which gives the cell
`RectangularRTUAdaptImage`. The rule does not change.

**Verdict of runs 1 to 3: no.** `fixed_order` failed at both points with steps as large as the library's (11.9 and
11.8 in log likelihood, at the same place). Rays changing order are not why the check fails.

## All rectangular meshes, RTU first: plan, written before its runs

**Why.** A human asked for this during the shift: the RTU mesh (`RectangularRTUAdaptImage`, placed by a smooth kernel)
is the one meant for gradient searches, so it leads. How the others compare is useful too.

**Question.** On which rectangular meshes does the repo's gradient check pass near the truth? If RTU fails, why?

**Meshes.** All five in the library: `RectangularRTUAdaptImage`, `RectangularRTUAdaptDensity`,
`RectangularBilinearAdaptImage`, `RectangularBilinearAdaptDensity`, `RectangularUniform`. (`RectangularSharedMesh` only
passes one of these between datasets.)

**Same for every mesh.** Euclid imaging, JAX CPU, sparse, fp64, 35x35, the `Adapt` regularization, the same adapt
image, directions and step sizes. The mesh weights stay at the cell's own values (power 5.0, floor 0.0012); the three meshes
that have none carry them as two unused parameters, so all are checked along the same 172-value directions. Two points:

- *Near truth*: the simulated lens, each value moved by 0.2 prior widths times a normal draw (seed 0). It avoids the
  exact truth, where the lens centre sits on a grid point and gives a gradient of 2e9 (PyAutoArray#671).
- *1% away*: the check's own second point.

**Suspected cause, from reading the code.** `Adapt` divides the signal in each mesh pixel by the *number* of rays that
touch it (`mapper_util.adaptive_pixel_signals_from`). That is a whole number, so it steps when a ray crosses into
the next mesh pixel. This does not depend on how the mesh is placed, so RTU should step too. The run above
shows steps where no ray changed place in the order, including one of about 12 in log likelihood.

**Runs.** Each mesh unchanged (five runs). Then RTU `fixed_counts` (each pixel's number of rays is kept as it is at the
point being checked; the value and gradient there do not change), and RTU unchanged again at the first point.

**Rules.**

- A mesh passes when the repo's check passes at both points.
- The cause is confirmed for RTU (**yes**) if RTU fails, passes at both points with `fixed_counts`, and fails when put
  back. **No** if `fixed_counts` fails with steps as large. **Unclear** otherwise, for example much smoother but
  still failing. Then one follow-up, planned separately.

**Stop** after these seven runs, or an hour of running (30 minutes for the two RTU meshes with the cause, 30 for the
other three). RTU with the adapt image runs first.

**Amendment, 11:34 UTC, after the first of these runs and before any result of the others.** RTU passed the check at
both points, so the rule for its cause cannot apply. But it still holds a step: one of 2.7 in log likelihood among 21
models 1e-4 apart. The check passes because it needs only three neighbouring step sizes to agree, and
those were the finest. A search moves much further than that, so the step matters more than the pass.

- **New question for RTU:** do the ray counts of `Adapt` cause that step? **Yes** if `fixed_counts` lowers the largest
  step of the same 21 models at least a hundredfold, and it returns when the change is removed. **No** if it lowers it
  by less than half. **Unclear** between.
- RTU costs 3.8 s a call here, so seven full runs do not fit. From now on a run makes the same pass-or-fail sweep
  but skips the extra numbers that name a cause (`--sweep-only`). RTU `fixed_counts` runs at the first
  point only, and the put-back run repeats only the 21 models. The other meshes keep both points.

**RTU with `fixed_counts`, 11:42 UTC.** The largest change off the trend among the 21 models fell from 2.73 to
0.077, a factor of 35, so the rule gives **unclear**. The rule was badly put: 0.077 is a gentle bend over several
models, not a step.

**Follow-up, planned before its run.** The step itself, with no bend in the way. `--pin` narrows the largest step of
the unchanged library to two models 1e-9 apart, then compares the same two models with `fixed_counts`. **Yes** if the
library still differs there by more than 1 and `fixed_counts` by less than 0.001. **No** if `fixed_counts` differs by
more than half as much as the library. **Unclear** otherwise. RTU first, then the ranked mesh. About two minutes each.

**Result for RTU: yes** (11:49 UTC). The two models are 8e-10 apart and no ray changed place in the order. One ray
crossed into the next mesh pixel. The library's log likelihood differs by 2.79, `fixed_counts` by 1e-6.

**Result for the ranked mesh: no** (11:59 UTC). Its largest step near the truth is 3.54, and `fixed_counts` leaves it at
3.54. There, two rays swap order and no count changes. So this mesh has two causes: swaps here, and at draw 0 a step of
12 that keeping the order did not remove.

**Follow-up for the ranked mesh, planned before its run.** Remove both: `fixed_order+fixed_counts`, near the truth, one
point. **Yes** (the two together are the cause) if the check passes, given that the library fails there and that
keeping the order alone failed at draw 0. **No** if steps above 1 remain. **Unclear** otherwise.

**Time cut, 12:05 UTC.** `RectangularRTUAdaptDensity` will be checked near the truth only.

**Second cut, 12:37 UTC, before either had a result.** The same for `RectangularBilinearAdaptDensity`, and no 21 models
for `RectangularRTUAdaptDensity`.

## Interferometer (SMA), RTU and Bilinear: plan, written before its runs

**Question.** The check fails on `interferometer/rectangular` for all four instruments. The filed cause is rounding
noise of about 1e-6 in the log likelihood. Is that it, or the ray counts found on imaging? And does RTU pass?

**What the code says.** This likelihood has one ray per image pixel. In the ranked mesh each ray then sits at its own
rank, so moving the lens changes nothing until two rays swap. The module says the gradient with respect to the lens is
then exactly zero. If so, the gradient is no use to a search, whatever the noise.

**Experiment.** The same script, near the truth and 1% away, SMA, JAX CPU, sparse, fp64, 12 parameters. The mesh weights
are the cell's own. Only the two image-adapting meshes, because time is short. For each: the check, 21 models over
2e-3, and 21 models over 2e-9, where any scatter is noise.

1. Bilinear unchanged. 2. RTU unchanged. 3. Bilinear with the positive-only solver stopping at a hundredth of its
usual tolerance (`tight_solver`), near the truth only. That tolerance, about 1e-9 for each of 1,225 pixels, could by
itself move the log likelihood by 1e-6.

**Rules.**

- **Noise is the cause of the Bilinear failure (yes)** if run 3 lowers the scatter at least tenfold and the check then
  passes, while run 1 fails. **No** if the check still fails with the scatter that much lower, or if run 1 fails at step
  sizes where noise is too small to matter (1e-3 and above). Otherwise **unclear**.
- The zero-gradient claim holds if all seven lens values of the gradient are zero in Bilinear and not in RTU.
- RTU passes when the check passes at both points.

**Stop** after these three runs, or at 12:35 UTC.

**Follow-up, planned at 12:13 UTC after run 1 and before the others.** In run 1 the scatter near the truth is not noise.
Over 21 models 1e-10 apart the log likelihood takes two values, 1.15e-7 apart, and each change comes with a new
count of rays in 8 mesh pixels. Without that it scatters by 1e-12. So run 4 is Bilinear with `fixed_counts`, near the
truth. **Yes** (the "noise" is the ray counts) if the 1.15e-7 changes vanish, to below 1e-10. **No** if they stay.

**Not run:** run 4 of the first imaging plan (the kernel mesh at draw 0). The cell refused `--rect-mesh`, and the near-truth
runs replaced it when RTU became the main subject.
