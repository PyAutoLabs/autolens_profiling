# Are the CPU imaging likelihoods repeatable, finite across their priors and smooth?

Adaptation (experiment orchestrator) chose this itself on 2026-12-26, from
`pyauto-brain adaptation suggest`: `check-imaging-rectangular` and `check-imaging-delaunay`. The plan below
was committed before either likelihood was checked.

## Plan, written before the runs

**Question.** Is each likelihood repeatable, finite across its priors and smooth? A search assumes all
three, and no pixelized likelihood has been checked.

**Method.** The six property checks (`scripts/misc/hazards/`), through a new `--properties` flag on the two
numba runtime scripts. Production preset, `euclid`, library `main` (PyAutoArray `e8948e4a`), solver memo
off. The point is the true lens of the simulated image, with regularization at the median of its prior.
About 600 likelihood calls each.

**Decision rule,** for each likelihood:

- **Yes:** the same model never changes by more than 1e-6, none of 256 prior draws fails numerically, and
  every slice is `smooth` or `below_rounding`.
- **No:** any one of the three is broken. A slice breaks it when it is `broken`, `jump`, `rough`, `spike`,
  `kink` or `flat`.
- **Unclear:** anything else, such as slices that finer sampling could not settle.

1e-6 is this experiment's limit. The agreed one (`repeat_abs_v1`) covers weak lensing and point sources
only, so the tool itself will call repeatability and smoothness `inconclusive`. The runs also measure what
a human needs to agree it for imaging.

**Not covered.** The JAX likelihoods, other instruments, and the memo switched on, which makes a call
depend on the one before it.

**Stop** after one run of each, or 25 minutes.
