# Are the pixelized likelihoods with several galaxies repeatable, finite and smooth?

Four cards from `pyauto-brain adaptation suggest`: `check-group-delaunay`, `check-group-rectangular`,
`check-multi-galaxy-delaunay` and `check-multi-galaxy-rectangular`, worked in the shift of 2026-12-28. The plan
below was committed before any of the four likelihoods was checked.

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
