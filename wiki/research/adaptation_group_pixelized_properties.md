# Are the pixelized group likelihoods repeatable, finite and smooth?

Four cards from `pyauto-brain adaptation suggest`: `check-group-delaunay`, `check-group-rectangular`,
`check-multi-galaxy-delaunay` and `check-multi-galaxy-rectangular`, worked in the shift of 2026-12-28. The plan
below was committed before any of the four likelihoods was checked.

## Answer

| Likelihood | Repeatable | Finite in 256 prior draws | Smooth at the ordinary point | By the rule |
|---|---|---|---|---|
| Group Delaunay (Euclid) | yes, identical | no, 23 failed | no, 9 of 12 slices | **no** |
| Group rectangular (Euclid) | yes, identical | no, 10 failed | no, 12 of 12 slices | **no** |

- **Failed draws.** They fail only where the outer regularization coefficient is over 5 million times the inner one. The
  adapt image's signal-to-noise is capped at 3, so about half of the source pixels have the largest signal and only the
  tiny inner coefficient holds them. Without the cap all 33 failed draws give a value. Searches reject such a model
  and carry on, and the ones that could be compared fit far worse than the ordinary point.
- **Delaunay steps** come from edge flips, as for a single lens: 18 of 18 at the ordinary point and 8 of 8 at the truth.
- **Rectangular steps** come from two rays reaching the same coordinate, as for a single lens. One such step is small
  (0.002 to 0.02 in log likelihood), but they are very many.
- **Nothing found points to having several galaxies.** No ray jumped at any step, and none left the mesh. A single lens
  with the capped adapt image was not run.
- **Smooth ray counts (PyAutoArray#802) removed larger steps.** The largest irregularity in a slice fell from 125 to 3 in
  log likelihood for Delaunay, and from 2.7 to 1.1 for rectangular. Neither became smooth.

The plans and runs follow in the order they happened. The first plan was committed before any likelihood was run, and
each follow-up before its own runs.

**Scope, changed on 2026-12-28 before any result.** This note reports the two group likelihoods. Another worker
ran the two with several galaxies, with the same method and rule.

## Plan, written before the runs

**Question.** Is each likelihood repeatable, finite across its priors and smooth? A search assumes all three.
The single-lens versions were repeatable and finite but not smooth
([adaptation_imaging_properties.md](adaptation_imaging_properties.md)). The Gaussian-light versions with several
galaxies were smooth or nearly so ([adaptation_mge_properties.md](adaptation_mge_properties.md)).

**Method.** The six property checks (`scripts/misc/hazards/`), through a new `--properties` flag on the numba
runtime scripts of the four cells. That is the route designated for these likelihoods on a CPU. Standard size,
solver memo off, library `main` (PyAutoArray `1c08d3b5`). Group at `euclid`, several galaxies at `hst`.

**Where.** Two points, as the earlier notes did:

| Point | Used for |
|---|---|
| Ordinary: draw 0 of the cell's seeded sequence, from the central 20% of each prior | all checks; **this decides** |
| Exact truth: the median of each prior | twelve slices, reported only |

**Slices.** The standard slices move a parameter in proportion to its value. In the group two velocity
dispersions near 200 take nearly all of the move. So six more slices move every parameter in proportion to its
prior width, up to 0.2 widths (wide) and 0.002 (narrow). A coefficient with a log-uniform prior is moved in
proportion to its value instead, or the slice would take it below zero.

**Decision rule,** for each likelihood at its ordinary point:

- **Yes:** the same model never changes by more than 1e-6 in log likelihood, none of 256 prior draws fails
  numerically, and all twelve slices are `smooth` or `below_rounding`.
- **No:** any one of the three is broken. A slice breaks it when it is `broken`, `jump`, `rough`, `spike`,
  `kink` or `flat`.
- **Unclear:** anything else.

1e-6 is this experiment's limit, as before. The tool itself will say `inconclusive`, because the agreed limit
covers other likelihoods. Twelve slices instead of six make the rule stricter than the card's.

**If a slice is not smooth: what changes between the two nearest models?** In each slice the two intervals that
differ most from their neighbours are halved until the two models are about 1e-9 of a slice apart. A **step** is
a change of at least 1e-4 in log likelihood left there. For each step, record which term of the evidence moves,
and what differs: triangles, order of the rays, rays or crosses that leave the mesh, rays moved to the border,
largest ray movement, and source pixels at zero. Then repeat the second model with one thing held as in the first:

- **Edge flip** is the cause of a step if holding the triangulation removes at least 90% of it.
- **Rank swap** is the cause if holding only the rays that swapped order removes at least 90% of it.
- Otherwise the step has another cause, to be named from what else differs, or left open.

Each step is also measured with whole ray counts in the regularization, as before PyAutoArray#802, to say whether
that change removed steps.

**Prediction.** Repeatable and finite, all four. Not smooth, all four. Edge flips for Delaunay and rank swaps for
rectangular cause most steps. No step comes from having more than one galaxy.

**Not covered.** The JAX likelihoods, GPU, other instruments, and the memo switched on. The priors are narrow and
centred on the truth, so "finite across the priors" is a weaker statement than for a first fit.

**Stop** after one run of each likelihood at each point and one search for its steps, or 30 minutes of running for
each likelihood.

## Group Delaunay at the ordinary point: no

Run 11:07 to 11:36 UTC. Records: `results/misc/hazards/group_pixelized_properties/ordinary_point/`.

| Check | Group Delaunay |
|---|---|
| Same model again, 24 calls | identical |
| 256 prior draws | 233 finite, **23 failed** |
| At and just inside the prior limits, 12 models | 12 finite |
| Six standard slices | 2 jumps, 1 spike, 3 smooth |
| Six prior-width slices | 4 jumps, 2 spikes |

By the rule the answer is **no**, on two counts. The single-lens Delaunay likelihood had no failed draw on 2026-12-26.

## Follow-up, planned before its runs: why do draws fail?

**What the failures share.** The error is `Matrix is not positive definite`. In all 23 the outer regularization
coefficient is more than 5 million times the inner one, and nothing else about the lens stands out.

**Suspected cause, a guess.** PyAutoArray added 1e-8 to the diagonal of these regularization matrices until
2026-12-26 (`72558904`, PyAutoArray#792). Its authors found that some fits then fail at coefficients of about 1e-4
and below, and that searches reject those models. The single-lens check above is older than that change.

**Method.** `scripts/misc/hazards/pixelized_failed_draws.py`: the 23 failed draws, and the 10 others with the most
extreme ratio, as shipped and with the 1e-8 put back. Then the single-lens Delaunay checks once more on today's
library: the same script, point and draws as in the older note.

**Rule.** Removing the 1e-8 is the cause if all 23 give a value with it, and it is not if none does. Anything
between is partly. More galaxies are not the cause if single-lens draws now fail too.

**Prediction.** The 1e-8 rescues the draws with a tiny inner coefficient, and the single lens now fails too.

**A change to the plan for the exact truth.** Six workers share three cores, so its twelve slices are sampled without
the check's finer sampling. The halving of their most irregular interval says instead whether each one holds a step.

**Did smooth ray counts (PyAutoArray#802) remove steps?** The steps followed above are ones that remain, so they
cannot say. The same twelve slices are therefore sampled again with whole counts
(`pixelized_steps.py --compare-counts`), and the irregular intervals (above 0.01) counted in both. It removed steps if
the narrow slices have fewer of them, or a smaller largest one, with the smooth counts.

## The 1e-8 is part of the answer, and the single lens fails elsewhere

Run 12:16 to 12:28 UTC. With the 1e-8 put back, 17 of the 23 group draws give a value and 6 still fail. The matrix that
fails is the regularization matrix itself in 22 of 23.

The single-lens Delaunay likelihood now fails too, in 6 of 256 draws, where it had none before the 1e-8 was removed. But
its failures are different: there both coefficients are small (below 0.002), and all 31 draws with an extreme ratio are
fine. So the group fails at an extreme ratio for another reason.

## Second follow-up, planned before its run: is the signal-to-noise cap the reason?

**Suspected cause, a guess.** The regularization of a source pixel is set by the inner coefficient if its signal is the
largest, and mostly by the outer one if not. The preset of the group cells caps the signal-to-noise of the adapt image
at 3, as production fits do. So a whole region of source pixels has the largest signal, and only the inner coefficient
holds it. The single-lens Euclid preset has no such region. If the outer coefficient is a million times the inner, the
squares differ by 1e12 or more, and rounding is then as large as the regularization of that region.

**Method.** The same failed draws, on the same mesh, with the adapt image not capped.

**Rule.** The cap is the reason if at least 90% of the failed draws give a value without it. It is not if fewer than
half do. **Prediction.** It is.

## The cap is the reason in group Delaunay

Run 12:35 to 12:37 UTC. Record: `results/misc/hazards/group_pixelized_properties/failed_draws/delaunay.json`.
All 23 failed draws give a value when the adapt image is not capped. At the first draw 625 of the 1,280 source pixels have the
largest signal with the cap, and one without it.

## Third follow-up, planned before its run: the rectangular steps without a rank swap

In some of the group rectangular steps no ray changes its order, but 20 or more rays change their weights.

**Suspected cause, a guess.** The rank transform treats rays within 1e-12 of each other as tied, and gives them one
shared position. So the transform already steps when two rays come that close, just before they swap. The halving can
end at that step instead of at the swap.

**Method.** `pixelized_steps.py --recheck`: the same pairs of models, with only the rays that enter or leave a tie held
at their first position. **Rule.** The tie is the cause of a step if that removes at least 90% of it.
**Prediction.** It explains all of them.

## Group rectangular at the ordinary point: no

Run 11:52 to 12:20 UTC, by the first plan.

| Check | Group rectangular |
|---|---|
| Same model again, 24 calls | identical |
| 256 prior draws | 246 finite, **10 failed** |
| At and just inside the prior limits, 20 models | 19 finite, 1 failed (outer coefficient just below 1e6) |
| Six standard slices | 3 rough, 2 spikes, 1 jump |
| Six prior-width slices | 4 rough, 2 spikes |

**The failed draws have the same cause as in Delaunay.** All 10 have an outer coefficient more than 18 million times the
inner one, and all 10 give a value without the cap. With the 1e-8 put back 7 give a value. A few draws with an even more
extreme ratio did not fail, so the ratio is needed but does not decide it alone.

## What the steps are

| | Delaunay, ordinary | Delaunay, truth | Rectangular, ordinary | Rectangular, truth |
|---|---:|---:|---:|---:|
| Intervals followed | 24 | 12 | 24 | 12 |
| Steps left at the end | 18 | 8 | 24 | 12 |
| Explained by an edge flip | 18 | 8 | - | - |
| Explained by a rank swap | - | - | 8 | 4 |
| Explained by a tie | - | - | 16 | 8 |
| Largest step | 1.2 | 3.4 | 0.023 | 0.004 |

**Delaunay.** At each step two triangles change, and 16 to 346 rays get new weights although none moves by more than
2e-11 arcsec. Holding the triangulation removes the step to below 1e-6. The jump is in chi-squared at some steps and in
the determinant of the curvature matrix at others. The three narrow standard slices are smooth: they are so short that no
edge flips in them.

**Rectangular.** At each step 1 to 68 rays get new weights, by at most 0.006. The mesh is placed by the cumulative weight
of the rays in order of coordinate, so when two rays with unequal weights meet, the rays beside them are placed
differently. The transform calls rays within 1e-12 of each other tied, so it steps once as they tie and again as they
part in the other order. That is why some steps show a tie and no swap: the 16 at the ordinary point failed the first
test (rank swap) and passed the second (tie), which was planned before it was run. The irregularity of a whole interval
(up to 1.1) is far larger than any one step, so it must hold many of them.

**The truth is not special here.** The single-lens rectangular likelihood was 0.3 to 0.5 higher at the exact truth than
beside it. The group shows no such spike in its narrow slices (0.004 at most).

## Did smooth ray counts remove steps? Yes, in both

The largest irregularity in each kind of slice at the ordinary point, in log likelihood:

| Slices | Delaunay, whole counts (before) | Delaunay, smooth (now) | Rectangular, whole (before) | Rectangular, smooth (now) |
|---|---:|---:|---:|---:|
| Standard, wide | 15 | 1.9 | 1.8 | 0.40 |
| Prior-width, wide | 125 | 2.9 | 2.7 | 1.1 |
| Standard, narrow | 0.004 | 6e-5 | 0.42 | 0.032 |
| Prior-width, narrow | 8.3 | 0.36 | 0.43 | 0.040 |

The number of irregular intervals falls only a little, because the edge flips and rank swaps remain. The log likelihood
of the ordinary point itself changes too, by 170 for Delaunay and 66 for rectangular, so old and new evidences must not
be compared.

**The older notes could not have seen this.** Their single-lens points have equal inner and outer coefficients, and then
the ray counts do not enter the regularization at all. Repeated today, the single-lens Delaunay slices have the same
steps as on 2026-12-26: 9, 19 and 18 in the narrow slices, with the same sizes. So the change removed none of the steps
those notes describe, and a check of adaptive regularization should use unequal coefficients.

## What this does not show

- How many rays were moved to the border was not recorded, though the plan said it would be. It does not affect the causes:
  each step goes when its cause is held.
- One simulated group and one ordinary point. The check of the draws uses narrow lens priors centred on the truth, but
  the full priors of the coefficients.
- The JAX likelihood was not run. Where NumPy raises an error, JAX would give NaN; that was not checked.
- The failures were traced only for draws that fail. No fit was run, so the effect on a search is not measured.
- The single-lens Delaunay failures (6 of 256, both coefficients below 0.002) are like those the library change described.
  They were not studied further.

**For a human to weigh.** The failed draws lie in a corner of the coefficient priors, which each span 12 orders of
magnitude. Narrower priors or a limit on their ratio would avoid them. Neither was tried.
