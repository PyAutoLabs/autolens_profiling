# Are the pixelized likelihoods with several galaxies (HST) repeatable, finite and smooth?

Two cards from `pyauto-brain adaptation suggest`: `check-multi-galaxy-delaunay` and
`check-multi-galaxy-rectangular`, worked in the shift of 2026-12-28. The plan is shared with the two group
likelihoods, which another worker ran, and was committed first, in
[adaptation_group_pixelized_properties.md](adaptation_group_pixelized_properties.md). This part was committed before
either likelihood here was checked.

## Answer

| | Delaunay | Rectangular |
|---|---|---|
| Same model again | identical | identical |
| Failed prior draws, of 256 | 25 | 6 |
| Smooth at the ordinary point | no | no |
| Steps followed | 12, of 4 to 53 in log likelihood | 10, of 0.004 to 0.7 |
| Cause of the steps | an edge flip, all 12 | a rank swap in 8, not found in 2 |
| By the rule | **no** | **no** |

- **The Delaunay steps are large:** a median of 19 in log likelihood between models that are the same to 2e-11. The
  largest reported for one lens was 2.6 ([adaptation_imaging_properties.md](adaptation_imaging_properties.md)). That is
  large enough that nested sampling could notice, which was not tested. Why they are larger here was not found.
- **The failed draws all have an outer regularization coefficient far above the inner one,** by 2e5 times or more. They
  are poor models, and a search rejects them and carries on.
- **Not done:** the exact truth. No core came free for it before the shift ended.

The plans and runs follow in the order they happened.

## Plan, written before the runs

**Question.** Is each likelihood repeatable, finite across its priors and smooth?

**First experiment.** The six property checks and the six prior-width slices, `hst`, numba, memo off, library `main`
(PyAutoArray `1c08d3b5`):

    python scripts/multi_galaxy/<mesh>/likelihood_runtime_numba.py --instrument hst --properties --prior-width-slices

for `delaunay` and then `rectangular`, at draw 0 of the cell's seeded sequence, from the central 20% of each prior.
This is an ordinary point near the truth, and **it decides**. The twelve slices at the exact truth (the median of
each prior) are reported only.

**Decision rule,** copied from the shared plan, for each likelihood at its ordinary point:

- **Yes:** the same model never changes by more than 1e-6 in log likelihood, none of 256 prior draws fails
  numerically, and all twelve slices are `smooth` or `below_rounding`.
- **No:** any one of the three is broken. A slice breaks it when it is `broken`, `jump`, `rough`, `spike`,
  `kink` or `flat`.
- **Unclear:** anything else.

**If a slice is not smooth,** the shared search for its cause: the two most irregular intervals of each slice are
halved to about 1e-9 of the slice, and a change of 1e-4 or more left there is a **step**. An edge flip (Delaunay) or a
rank swap (rectangular) is the cause only if holding it fixed removes at least 90% of the step. For the others, the
two models are compared to see what else differs: rays or crosses that leave the mesh, source pixels that switch to
or from zero, the regularization. Two causes known from one lens are not assumed.

**Prediction.** As in the shared plan: repeatable and finite, not smooth. Edge flips and rank swaps cause most steps.
None comes from having more than one galaxy.

**Not covered.** A fix for any step, gradients, JAX, GPU, other instruments and the memo switched on. The priors are
narrow and centred on the truth.

**Stop** after one run of each likelihood at each point and one search for its steps, or 30 minutes of running for
each likelihood.

## At the ordinary point: no, for both

Run 2026-12-28, 11:11 to 11:44 UTC. Records: `results/misc/hazards/multi_galaxy_pixelized_properties/`.

| Check | Delaunay | Rectangular |
|---|---|---|
| Same model again, 24 calls | identical | identical |
| 256 prior draws | **25 failed** | **6 failed** |
| At and just inside the prior limits | 2 of 12 failed | 20 finite |
| Six standard slices | 3 jumps, 3 spikes | 3 rough, 3 spikes |
| Six prior-width slices | cut off by the time limit | 3 rough, 3 spikes |
| Largest change between models 1e-5 apart (narrow standard slices) | 28 | 2.5 |

By the rule the answer is **no** for both, on finiteness and on smoothness. The Delaunay run reached the 30-minute
limit during its prior-width slices, which cannot change that answer. Finiteness was predicted, so that part of the
prediction was wrong.

## Follow-up, planned before its runs

The answers above stand. Three things are left, with a limit of 15 more minutes of running for each likelihood.

**1. What are the steps?** The shared search (`pixelized_steps.py`), following one interval of each slice instead of
two, to fit the limit. For Delaunay the prior-width slices are first sampled at their first spacing only. The shared
test decides the cause: holding it must remove 90% of a step. For a step it does not explain, the parts of the two
models that differ are swapped one at a time.

**2. Why do prior draws fail?** Every failed draw raises "Matrix is not positive definite". The guess is the size of
the regularization coefficients. They have a prior from 1e-6 to 1e6 and enter the matrix at the fourth power, and the
library already says that `Adapt` fails from about 1e4. `failed_draws.py` repeats each failed draw with (a) the
coefficients of the ordinary point, (b) the ordinary point with only the draw's coefficients, and (c) the 1e-8 on
the diagonal that PyAutoArray#792 removed. The coefficients are the cause if (a) always works and (b) fails in at
least 90% of the draws. #792 matters if (c) works in at least one.

**3. The exact truth.** The twelve slices at their first spacing and the same search. Reported only.

**Prediction.** Edge flips and rank swaps cause at least three quarters of the steps. The coefficients cause every
failure, and the old diagonal does not cure them.

## Delaunay: every step followed is an edge flip, and they are large

Run 11:57 to 12:04 UTC. Records: `delaunay/steps.json` and `delaunay/failed_draws.json` in the folder above.

**Steps.** One interval was followed in each of the twelve slices, down to models less than 2e-11 apart. All twelve
still hold a step, of 4 to 53 in log likelihood (median 19). Each time two triangles differ, which is one edge that
flips, and holding the triangulation leaves less than 1e-5 of the step. No other part of the calculation is needed to
explain them. (Some slices may cross the same flip.) The flip gives 22 to 174 image points new weights, and the steps are mostly in chi-squared, with part of
it returned by the regularization term.

With whole ray counts, as before PyAutoArray#802, the same twelve steps are 1.1 to 1.6 times larger. So #802 made them
smaller here, and did not remove them.

**Failed draws.** All 25 fail because of the coefficients, but not because these are large, so half of the guess was
wrong. With the coefficients of the ordinary point all 25 work, and the ordinary point fails with the coefficients of
any of them. What they share is an outer coefficient at least 2e5 times the inner one:

| Outer / inner coefficient | Draws | Failed |
|---|---:|---:|
| below 1e4 | 201 | 0 |
| 1e4 to 1e6 | 24 | 2 |
| 1e6 to 1e8 | 22 | 14 |
| above 1e8 | 9 | 9 |

The coefficients enter the matrix at the fourth power, so a ratio of 1e4 already spans 1e16, which is all that double
precision holds. The largest coefficient alone does not decide it: one draw fails with 6e-6 and 3.

**PyAutoArray#792 made about half of them fail.** With the old 1e-8 on the diagonal 12 of the 25 give a value. #792
removed it because it made the evidence wrong at small coefficients, and its record already says that some fits with
very small coefficients would now fail. A search rejects such a model and draws another. No draw came near the best
fit: with the old diagonal these 12 are at -20,900 or lower, against 6264 at the ordinary point.

## Rectangular: most steps are rank swaps, and they are small

Run 13:13 to 13:18 UTC. Records: `rectangular/steps.json` and `rectangular/failed_draws.json`.

**Steps.** Ten of the twelve intervals followed hold a step, of 0.004 to 0.66 in log likelihood (median 0.3), almost
all of it in chi-squared. The other two do not, although they were the most irregular of their slices. In eight of
the ten, two rays swap order along one axis, and holding those two removes the step.

**Two steps, of 0.35 and 0.43, are not explained.** No rays swap order, none leaves the mesh and no source pixel
switches to or from zero, yet 26 and 35 image points get new weights. A likely cause, **not tested here**: the
library treats coordinates closer than 1e-12 as equal (`_tied_coordinates_shared_from`), so the mesh also steps when two
rays come that close, just before they swap. The other worker tested that on the group likelihood, and it explained the
steps there that had no swap ([adaptation_group_pixelized_properties.md](adaptation_group_pixelized_properties.md)). The
same test for these two is `pixelized_steps.py multi_galaxy rectangular --witness <properties.json> --recheck <steps.json>`.

Whole ray counts instead of smooth ones change these steps by about 1% or less, so PyAutoArray#802 did not matter here.

**Failed draws.** All six have an outer coefficient at least 1e7 times the inner one, and all six work with the
coefficients of the ordinary point. But the ordinary point fails with only four of the six sets of coefficients, below
the 90% of the rule. So the coefficients are needed for a failure, and the rest of the model also matters. Of the 31
draws with a ratio above 1e6, 25 work. With the old diagonal four of the six give a value.

## Was the prediction right?

- Repeatable, not smooth, and caused mostly by flips and swaps (20 of the 22 steps): yes.
- Finite: no.
- "The old diagonal does not cure the failed draws": no. It gives a value for 16 of the 31.
- "No step comes from having more than one galaxy": none was seen that needs it.

## What was not tested

- **The exact truth,** although it was planned, so nothing here says whether the steps are smaller at the best fit.
- One ordinary point and one interval in each slice. These are examples of steps, not their number.
- For Delaunay, the prior-width slices have only their first spacing, because the first run was cut off.
- Whether a value close to a failure is accurate. Between ratios of 1e4 and 1e7 the matrix is already near the
  limit of double precision.
- A sampler, JAX, a GPU and other instruments. No fix was tried.
