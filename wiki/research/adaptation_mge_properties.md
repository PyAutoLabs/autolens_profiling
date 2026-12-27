# Are the Gaussian-light (MGE) likelihoods repeatable, finite across their priors and smooth?

Three cards from `pyauto-brain adaptation suggest`: `check-imaging-mge`, `check-group-mge` and
`check-multi-galaxy-mge`, worked in the shift of 2026-12-27. The plan below was committed before any of
the three likelihoods was checked.

## Plan, written before the runs

**Question.** Is each likelihood repeatable, finite across its priors and smooth? A search assumes all
three. The same question was answered for the pixelized likelihoods in
[adaptation_imaging_properties.md](adaptation_imaging_properties.md).

**Method.** The six property checks (`scripts/misc/hazards/`), through a new `--properties` flag on the
three runtime scripts. JAX on CPU, fp64, dense mapping, library `main`. Instruments: `euclid` for imaging
and group, `hst` for several galaxies.

**Where.** The Gaussian light has a real kink at a perfect circle, and that is already known
([mge_circle_kink](../../results/misc/gradient/mge_circle_kink/README.md)). The true group lens and its two
extra galaxies are round, so the exact truth says nothing new. Each likelihood is therefore checked at two
points, and **only the ordinary point decides**:

| Likelihood | Ordinary point (decides) | Exact truth (reported) |
|---|---|---|
| Imaging | truth, each parameter moved by about 0.003 prior widths (seed 0) | simulated lens and source light |
| Group | draw 0 of the cell's seeded sequence, from the central 20% of each prior | prior medians |
| Several galaxies | the same | prior medians |

A move of 0.003 widths would leave the group light within 1e-4 of a circle, so it uses the draw.

**Extra slices.** The standard slices move a parameter in proportion to its value. The group model has two
velocity dispersions near 200, which would take nearly all of the move. So six more slices move every
parameter in proportion to its prior width, up to 0.2 widths (wide) and 0.002 (narrow).

**Decision rule,** for each likelihood at its ordinary point:

- **Yes:** the same model never changes by more than 1e-6 in log likelihood, none of 256 prior draws fails
  numerically, and all twelve slices are `smooth` or `below_rounding`.
- **No:** any one of the three is broken. A slice breaks it when it is `broken`, `jump`, `rough`, `spike`,
  `kink` or `flat`.
- **Unclear:** anything else.

1e-6 is this experiment's limit, as before. The agreed one covers weak lensing and point sources only, so
the tool itself will say `inconclusive`. The twelve slices make the rule stricter than the card's.

**If a slice is not smooth,** find what steps and how large the step is in log likelihood.

**Prediction.** Smooth at the ordinary point. A kink at the exact truth of the group only.

**Not covered.** The numba and sparse likelihoods, GPU, other instruments, and a free mass in the imaging
cell, which fixes it. The group and several-galaxy cells have narrow priors centred on the truth, so
"finite across the priors" is a weaker statement for them than for a first fit.

**Stop** after one run of each likelihood at each point, or 30 minutes of running.
