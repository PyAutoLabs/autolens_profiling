# Are the pixelized likelihoods with several galaxies (HST) repeatable, finite and smooth?

Two cards from `pyauto-brain adaptation suggest`: `check-multi-galaxy-delaunay` and
`check-multi-galaxy-rectangular`, worked in the shift of 2026-12-28. The plan is shared with the two group
likelihoods, which another worker ran, and was committed first, in
[adaptation_group_pixelized_properties.md](adaptation_group_pixelized_properties.md). This part was committed before
either likelihood here was checked.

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
